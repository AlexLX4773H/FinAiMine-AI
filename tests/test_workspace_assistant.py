from contextlib import contextmanager
from dataclasses import replace
import inspect
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from agent.countries import MarketData, result_country, result_uses_us
from agent.gate import Ticket
from agent.runner import _TurnState
from agent.tools import make_tools
from api.routes_workspace_assistant import COUNTRY_RULE, NO_MATCH, NO_US_ACCESS, SYSTEM_PROMPT
from core import wiki
from core.markets import US
from core.warehouse import Warehouse
from tests.fakes import ScriptedChatModel
from tests.test_agent_tools import ctx
from tests.test_routes_chat import build_app, models

ASK = "/api/workspace/assistant/ask"
WORKSPACE = {"X-FinAiMine-Session-Scope": "workspace"}
ENTRIES = [
    {"id": "table:features", "kind": "table", "title": "Stock features", "summary": "Daily indicators",
     "text": "Opening text. " * 100 + "RSI uses the stock closes.", "href": "/wiki?entry=table%3Afeatures"},
    {"id": "source:amfi", "kind": "source", "title": "AMFI", "summary": "Mutual fund NAVs",
     "text": "Official daily NAV file.", "href": "/wiki?entry=source%3Aamfi"},
]


def fake_workspace(monkeypatch, *, role: str = "reader"):
    calls = []

    @contextmanager
    def stream(method, url, *, headers, timeout, follow_redirects, trust_env):
        path = httpx.URL(url).path
        scope = headers["X-FinAiMine-Session-Scope"]
        calls.append((path, scope, headers["Cookie"]))
        assert method == "GET" and not follow_redirects and not trust_env
        if path == "/api/whoami":
            data = {"user": role, "role": role}
        else:
            assert path == "/api/wiki"
            data = {"entries": ENTRIES}
        yield httpx.Response(200, json=data, request=httpx.Request(method, url))

    monkeypatch.setattr(wiki.httpx, "stream", stream)
    return calls


def test_workspace_answer_is_read_only_and_uses_workspace_cookies(tmp_path, wh_root, config_root, models, monkeypatch):
    calls = fake_workspace(monkeypatch)
    model = models.push(ScriptedChatModel([AIMessage(content="The wiki says RSI uses stock closes. [1]")]))
    client = TestClient(build_app(tmp_path, wh_root, config_root, models))
    client.cookies.update({"finaimine_session": "workspace-token", "finaimine_ui_session": "ui-token"})
    response = client.post(ASK, headers=WORKSPACE, json={"question": "What does RSI use?"})

    assert response.status_code == 200, response.text
    assert response.json() == {
        "answer": "The wiki says RSI uses stock closes. [1]",
        "sources": [{"id": "table:features", "kind": "table", "title": "Stock features",
                     "href": "/wiki?entry=table%3Afeatures"}],
    }
    assert response.headers["cache-control"] == "private, no-store"
    assert calls == [(path, "workspace", "finaimine_session=workspace-token") for path in ("/api/whoami", "/api/wiki")]
    messages = model.calls[0].messages
    assert model.calls[0].tools == []
    assert "RSI uses the stock closes" in messages[-1].content
    assert "workspace-token" not in messages[-1].content


def test_workspace_api_refuses_ui_only_and_skips_model_when_wiki_has_no_match(
    tmp_path, wh_root, config_root, models, monkeypatch,
):
    calls = fake_workspace(monkeypatch)
    model = models.push(ScriptedChatModel([AIMessage(content="Should not run.")]))
    client = TestClient(build_app(tmp_path, wh_root, config_root, models))
    client.cookies["finaimine_ui_session"] = "ui-token"
    assert client.post(ASK, headers=WORKSPACE, json={"question": "Where are the penguins?"}).status_code == 401
    assert calls == []

    client.cookies["finaimine_session"] = "workspace-token"
    response = client.post(ASK, headers=WORKSPACE, json={"question": "Where are the penguins?"})
    assert response.status_code == 200 and response.json()["sources"] == []
    assert model.calls == []


def test_workspace_api_refuses_viewer_role(tmp_path, wh_root, config_root, models, monkeypatch):
    calls = fake_workspace(monkeypatch, role="viewer")
    model = models.push(ScriptedChatModel([AIMessage(content="Should not run.")]))
    client = TestClient(build_app(tmp_path, wh_root, config_root, models))
    client.cookies["finaimine_session"] = "viewer-workspace-token"
    response = client.post(ASK, headers=WORKSPACE, json={"question": "What does RSI use?"})
    assert response.status_code == 403
    assert calls == [("/api/whoami", "workspace", "finaimine_session=viewer-workspace-token")]
    assert model.calls == []


def test_dashboard_wiki_tool_uses_ui_scope(ctx, monkeypatch):
    calls = fake_workspace(monkeypatch)
    settings = replace(ctx.settings, workspace_url="http://workspace.test")
    tools = make_tools(replace(ctx, settings=settings, session_cookie="ui-token"))
    tool = next(item for item in tools if item.name == "search_workspace_wiki")
    result = json.loads(tool.invoke({"query": "AMFI NAVs"}))
    assert calls == [("/api/wiki", "ui", "finaimine_ui_session=ui-token")]
    assert result["entries"][0]["id"] == "source:amfi"


def test_lineage_ranks_active_price_tables_writers_and_sources_above_readers_and_backups():
    def entry(kind, key, title, summary, **other):
        return {"id": f"{kind}:{key}", "kind": kind, "title": title, "summary": summary, **other}

    def refs(*entries):
        return [{"id": item["id"], "title": item["title"]} for item in entries]

    yahoo = entry("source", "yahoo_finance", "Yahoo Finance", "Daily prices and corporate actions.")
    nse = entry("source", "nse_index", "NSE index close archive", "Official Nifty 50 closes.")
    ingest = entry("job", "ingest_prices", "Ingest prices", "Fetches historical prices from Yahoo Finance.")
    transform = entry("job", "transform_silver", "Transform Silver", "Standardizes prices and delivery data.")
    rebuild = entry("job", "rebuild_state", "Rebuild state", "Rebuilds stock prices ingestion state from existing tables.")
    backup = entry("table", "backup_bronze_prices", "backup.bronze_prices", "Recovery mirror of bronze.prices.")
    features = entry("table", "gold_stock_features", "gold.stock_features", "Stock indicators from prices and sentiment.")
    bronze = entry("table", "bronze_prices", "bronze.prices", "Daily OHLCV and corporate actions.", links={
        "Sources": refs(yahoo, nse), "Primary producer": refs(ingest), "Read by": refs(rebuild),
    })
    silver = entry("table", "silver_prices", "silver.prices", "Clean equity and index bars.", links={
        "Upstream tables": refs(bronze), "Primary producer": refs(transform),
    })
    entries = [rebuild, features, backup, yahoo, ingest, transform, bronze, nse, silver]

    results = wiki._excerpts(entries, "Which sources and jobs populate the stock prices table?")
    assert [item.id for item in results] == [bronze["id"], silver["id"], ingest["id"], transform["id"], yahoo["id"], nse["id"]]
    assert "Primary producer: Ingest prices" in results[0].excerpt
    assert "Sources: Yahoo Finance, NSE index close archive" in results[0].excerpt
    assert "Primary producer: Transform Silver" in results[1].excerpt
    assert wiki._excerpts(entries, "Which job writes silver.prices?")[0].id == silver["id"]


def _mixed_entries():
    def entry(kind, key, title, summary, market=None, text="", **other):
        item = {
            "id": f"{kind}:{key}",
            "kind": kind,
            "title": title,
            "summary": summary,
            "text": text,
            "href": f"/wiki?entry={kind}%3A{key}",
            **other,
        }
        if market is not None:
            item["market"] = market
        return item

    def refs(*items):
        return [{"id": item["id"], "title": item["title"]} for item in items]

    in_src = entry("source", "nse_index", "NSE index close archive", "Official Nifty 50 closes.", "in")
    in_job = entry("job", "ingest_prices", "Ingest prices", "Loads NSE prices.", "in")
    in_transform = entry("job", "transform_silver", "Transform Silver", "Writes silver.prices.", "in")
    in_bronze = entry("table", "bronze_prices", "bronze.prices", "Daily Indian OHLCV.", "in", links={
        "Sources": refs(in_src), "Primary producer": refs(in_job),
    })
    in_silver = entry("table", "silver_prices", "silver.prices", "Clean Indian price bars.", "in", links={
        "Upstream tables": refs(in_bronze), "Primary producer": refs(in_transform),
    })
    in_news_src = entry("source", "in_rss", "Indian RSS feeds", "Headlines for NSE stocks.", "in")
    in_news_job = entry("job", "in_news_job", "Ingest Indian news", "Loads Indian headlines.", "in")
    in_news = entry("table", "silver_news", "silver.news", "Scored Indian news headlines.", "in", links={
        "Sources": refs(in_news_src), "Primary producer": refs(in_news_job),
    })

    us_src = entry("source", "sec_edgar", "SEC filings", "Official SEC filings for S&P 500 companies.", "us")
    us_job = entry("job", "us_ingest_prices", "Ingest US prices", "Loads US equity prices.", "us")
    us_transform = entry("job", "us_transform_silver", "Transform US Silver", "Writes us_silver.prices.", "us")
    us_bronze = entry("table", "us_bronze_prices", "us_bronze.prices", "Daily US OHLCV.", "us", links={
        "Sources": refs(us_src), "Primary producer": refs(us_job),
    })
    us_silver = entry("table", "us_silver_prices", "us_silver.prices", "Clean US price bars.", "us", links={
        "Upstream tables": refs(us_bronze), "Primary producer": refs(us_transform),
    })
    us_news_src = entry("source", "us_rss", "US news feeds", "Headlines for S&P 500 stocks.", "us")
    us_news_job = entry("job", "us_news_job", "Ingest US news", "Loads US headlines.", "us")
    us_news = entry("table", "us_silver_news", "us_silver.news", "Scored US news headlines.", "us", links={
        "Sources": refs(us_news_src), "Primary producer": refs(us_news_job),
    })

    shared = entry(
        "doc", "scheduling", "Pipeline schedule", "Shared scheduling overview for all pipelines.",
        "both", text="All pipelines run on a daily schedule.",
    )
    in_ops = entry("doc", "in_ops", "India schedule notes", "Runs after NSE close.", "in",
                   text="The pipeline schedule starts after Mumbai trading ends.")
    us_ops = entry("doc", "us_ops", "US schedule notes", "Runs after New York close.", "us",
                   text="The pipeline schedule starts after New York trading ends.")
    in_note_a = entry("doc", "in_guide_a", "India retention guide A", "Retention policy for Indian bars.", "in",
                      text="Retention policy keeps ten years of history.")
    in_note_b = entry("doc", "in_guide_b", "India retention guide B", "Retention policy for Indian news.", "in",
                      text="Retention policy keeps ten years of headlines.")
    in_note_c = entry("doc", "in_guide_c", "India retention guide C", "Retention policy for Indian funds.", "in",
                      text="Retention policy keeps ten years of NAVs.")
    in_note_d = entry("doc", "in_guide_d", "India retention guide D", "Retention policy for Indian logs.", "in",
                      text="Retention policy keeps ten years of logs.")
    us_note_a = entry("doc", "us_guide_a", "US retention guide A", "Retention policy for US bars.", "us",
                      text="Retention policy keeps ten years of US history.")
    us_note_b = entry("doc", "us_guide_b", "US retention guide B", "Retention policy for US news.", "us",
                      text="Retention policy keeps ten years of US headlines.")

    return [
        in_src, in_job, in_transform, in_bronze, in_silver, in_news_src, in_news_job, in_news,
        us_src, us_job, us_transform, us_bronze, us_silver, us_news_src, us_news_job, us_news,
        shared, in_ops, us_ops,
        in_note_a, in_note_b, in_note_c, in_note_d, us_note_a, us_note_b,
    ]


def fake_wiki(monkeypatch, entries, *, role: str = "reader", us_access=None):
    calls = []

    @contextmanager
    def stream(method, url, *, headers, timeout, follow_redirects, trust_env):
        path = httpx.URL(url).path
        scope = headers["X-FinAiMine-Session-Scope"]
        calls.append((path, scope, headers["Cookie"]))
        if path == "/api/whoami":
            data = {"user": role, "role": role}
            if us_access is not None:
                data["us_access"] = us_access
        else:
            assert path == "/api/wiki"
            data = {"entries": entries}
        yield httpx.Response(200, json=data, request=httpx.Request(method, url))

    monkeypatch.setattr(wiki.httpx, "stream", stream)
    return calls


def test_question_markets_classification():
    # US triggers
    for text in (
        "How is us_bronze.prices filled?",
        "What about US stocks?",
        "U.S. market hours",
        "USA pipelines",
        "American equities",
        "S&P 500 closes",
        "S&P500 index",
        "the SEC filings job",
        "New York close time",
        "us_silver.fx_rates",
        "US_BRONZE.prices",
    ):
        assert wiki.question_markets(text) == frozenset({"US"}), text

    # India triggers
    for text in (
        "Where do Nifty prices come from?",
        "nifty50 index",
        "India market",
        "Indian equities",
        "NSE bhavcopy",
        "BSE filings",
        "AMFI NAVs",
        "price in rupee",
        "price in rupees",
        "mutual fund returns",
        "mutual funds overview",
        "Which job writes bronze.prices?",
        "silver.news schema",
        "gold.x columns",
    ):
        assert wiki.question_markets(text) == frozenset({"IN"}), text

    # Neither / false positives
    for text in (
        "tell us about news",
        "Can you show us the jobs?",
        "USD",
        "USE",
        "use the API",
        "a few sec",
        "sector breakdown",
        "status_ok field",
        "What fills the prices table?",
    ):
        assert wiki.question_markets(text) == frozenset(), text

    # Both
    for text in (
        "compare the US and Indian news jobs",
        "compare bronze.prices and us_bronze.prices",
    ):
        assert wiki.question_markets(text) == frozenset({"IN", "US"}), text


def test_search_picks_right_country_and_gives_fair_share(monkeypatch):
    entries = _mixed_entries()

    us_only = wiki._excerpts(entries, "How is us_bronze.prices filled?", us_access=True)
    assert us_only
    assert {item.market for item in us_only} == {"us"}
    assert us_only[0].id == "table:us_bronze_prices"

    in_only = wiki._excerpts(entries, "Where do Nifty prices come from?", us_access=True)
    assert in_only
    assert {item.market for item in in_only} == {"in"}
    assert "table:bronze_prices" in [item.id for item in in_only]

    mixed_lineage = wiki._excerpts(entries, "Which sources and jobs populate the prices table?", us_access=True)
    assert len(mixed_lineage) == wiki.MAX_LINEAGE_SOURCES
    assert {item.market for item in mixed_lineage} == {"in", "us"}
    assert sum(1 for item in mixed_lineage if item.market == "in") == 3
    assert sum(1 for item in mixed_lineage if item.market == "us") == 3

    direct_lineage = wiki._lineage(entries, "Which sources and jobs populate the prices table?")
    assert len(direct_lineage) == wiki.MAX_LINEAGE_SOURCES
    assert wiki._table_family("us_bronze.prices") == wiki._table_family("bronze.prices") == "prices"

    mixed_keywords = wiki._excerpts(entries, "retention policy", us_access=True)
    assert len(mixed_keywords) <= wiki.MAX_SOURCES
    assert {item.market for item in mixed_keywords} == {"in", "us"}

    mixed_news = wiki._excerpts(entries, "compare the US and Indian news jobs", us_access=True)
    mixed_ids = {item.id for item in mixed_news}
    assert "table:silver_news" in mixed_ids
    assert "table:us_silver_news" in mixed_ids
    assert "table:us_bronze_prices" not in mixed_ids


def test_prefer_and_fallback_without_named_country():
    entries = _mixed_entries()

    pref_us = wiki._excerpts(entries, "What fills the prices table?", us_access=True, prefer="US")
    assert pref_us and {item.market for item in pref_us} == {"us"}

    pref_in = wiki._excerpts(entries, "What fills the prices table?", us_access=True, prefer="IN")
    assert pref_in and {item.market for item in pref_in} == {"in"}

    # Fallback to all allowed when preferred country + both has no match
    in_only_doc = [
        {"id": "doc:deliv", "kind": "doc", "title": "Delivery percentage", "summary": "Settled volume.",
         "text": "Tracks settled volume.", "href": "/wiki?entry=doc%3Adeliv", "market": "in"},
        {"id": "table:us_bronze_prices", "kind": "table", "title": "us_bronze.prices", "summary": "US OHLCV.",
         "text": "Daily US bars.", "href": "/wiki?entry=table%3Aus_bronze_prices", "market": "us"},
    ]
    fallback = wiki._excerpts(in_only_doc, "delivery percentage", us_access=True, prefer="US")
    assert [item.id for item in fallback] == ["doc:deliv"]


def test_missing_or_unknown_market_counts_as_india_and_both_fits_every_question():
    entries = [
        {"id": "doc:no_mkt", "kind": "doc", "title": "Legacy runbook", "summary": "No market field.",
         "text": "Legacy pipeline details.", "href": "/wiki?entry=doc%3Ano_mkt"},
        {"id": "doc:bad_mkt", "kind": "doc", "title": "Unknown market doc", "summary": "Weird market.",
         "text": "Pipeline details.", "href": "/wiki?entry=doc%3Abad_mkt", "market": "mars"},
        {"id": "doc:shared", "kind": "doc", "title": "Shared architecture", "summary": "Both countries.",
         "text": "Common medallion pipeline details.", "href": "/wiki?entry=doc%3Ashared", "market": "both"},
    ]
    res_in = wiki._excerpts(entries, "India pipeline details", us_access=True)
    assert {item.id for item in res_in} == {"doc:no_mkt", "doc:bad_mkt", "doc:shared"}
    by_id = {item.id: item for item in res_in}
    assert by_id["doc:no_mkt"].market == "in"
    assert by_id["doc:bad_mkt"].market == "in"
    assert by_id["doc:shared"].market == "both"

    res_us = wiki._excerpts(entries, "US pipeline details", us_access=True)
    assert [item.id for item in res_us] == ["doc:shared"]


def test_never_follows_cross_country_links_and_drops_us_without_access():
    entries = [
        {
            "id": "table:bronze_prices", "kind": "table", "title": "bronze.prices",
            "summary": "Indian prices.", "market": "in",
            "links": {
                "Primary producer": [
                    {"id": "job:in_job", "title": "India job"},
                    {"id": "job:us_secret_job", "title": "US secret job"},
                ],
                "Sources": [{"id": "source:shared_src", "title": "Shared source"}],
            },
        },
        {"id": "job:in_job", "kind": "job", "title": "India job", "summary": "Writes IN.", "market": "in"},
        {"id": "job:us_secret_job", "kind": "job", "title": "US secret job", "summary": "Writes US.", "market": "us"},
        {"id": "source:shared_src", "kind": "source", "title": "Shared source", "summary": "Shared.", "market": "both"},
    ]
    res_with = wiki._excerpts(entries, "Which job writes bronze.prices?", us_access=True)
    ids_with = {item.id for item in res_with}
    assert "job:us_secret_job" not in ids_with
    assert "US secret job" not in res_with[0].excerpt
    assert "job:in_job" in ids_with
    assert "source:shared_src" in ids_with

    res_without = wiki._excerpts(entries, "Which job writes US secret job?", us_access=False)
    assert res_without == []


def test_search_wiki_requires_us_access_and_never_caches(monkeypatch):
    sig = inspect.signature(wiki.search_wiki)
    assert "us_access" in sig.parameters
    assert sig.parameters["us_access"].default is inspect.Parameter.empty

    with pytest.raises(TypeError):
        wiki.search_wiki("http://workspace.test", "workspace", "tok", "prices")

    calls = fake_wiki(monkeypatch, _mixed_entries(), us_access=True)
    wiki.search_wiki("http://workspace.test", "workspace", "tok-1", "prices", us_access=True)
    wiki.search_wiki("http://workspace.test", "workspace", "tok-2", "prices", us_access=False)
    assert calls == [
        ("/api/wiki", "workspace", "finaimine_session=tok-1"),
        ("/api/wiki", "workspace", "finaimine_session=tok-2"),
    ]


def test_workspace_api_reader_without_us_access_gets_denial_and_mixed_answers_india(
    tmp_path, wh_root, config_root, models, monkeypatch,
):
    # Even if Data erroneously sends US entries to a reader without us_access:
    calls = fake_wiki(monkeypatch, _mixed_entries(), role="reader", us_access=False)
    model = models.push(ScriptedChatModel([AIMessage(content="Indian news answer. [1]")]))
    client = TestClient(build_app(tmp_path, wh_root, config_root, models))
    client.cookies["finaimine_session"] = "reader-token"

    denied = client.post(ASK, headers=WORKSPACE, json={"question": "How is us_bronze.prices filled?"})
    assert denied.status_code == 200
    assert denied.json() == {"answer": NO_US_ACCESS, "sources": []}
    assert denied.headers["cache-control"] == "private, no-store"
    assert model.calls == []

    calls.clear()
    both = client.post(ASK, headers=WORKSPACE, json={"question": "compare the US and Indian news jobs"})
    assert both.status_code == 200
    body = both.json()
    assert body["sources"]
    assert all(not src["id"].startswith("table:us_") and not src["id"].startswith("job:us_")
               and not src["id"].startswith("source:us_") for src in body["sources"])
    assert all(set(src.keys()) == {"id", "kind", "title", "href"} for src in body["sources"])
    sent_payload = json.loads(model.calls[0].messages[-1].content)
    assert all("country" not in p and "market" not in p for p in sent_payload["excerpts"])
    assert model.calls[0].messages[0].content == SYSTEM_PROMPT
    assert "country" not in SYSTEM_PROMPT

    # Writer with us_access and no US entries gets today's NO_MATCH
    fake_wiki(monkeypatch, ENTRIES, role="writer", us_access=True)
    no_us = client.post(ASK, headers=WORKSPACE, json={"question": "How is us_bronze.prices filled?"})
    assert no_us.status_code == 200
    assert no_us.json() == {"answer": NO_MATCH, "sources": []}


def test_workspace_api_labels_country_for_us_and_mixed_excerpts(
    tmp_path, wh_root, config_root, models, monkeypatch,
):
    fake_wiki(monkeypatch, _mixed_entries(), role="writer", us_access=True)
    model = models.push(ScriptedChatModel([AIMessage(content="Mixed answer. [1][2]")]))
    us_model = models.push(ScriptedChatModel([AIMessage(content="US answer. [1]")]))
    shared_model = models.push(ScriptedChatModel([AIMessage(content="Shared answer. [1][2]")]))
    client = TestClient(build_app(tmp_path, wh_root, config_root, models))
    client.cookies["finaimine_session"] = "writer-token"

    resp = client.post(ASK, headers=WORKSPACE, json={"question": "What fills the prices table?"})
    assert resp.status_code == 200
    body = resp.json()
    assert all(set(src.keys()) == {"id", "kind", "title", "href"} for src in body["sources"])

    assert model.calls[0].messages[0].content == f"{SYSTEM_PROMPT}\n{COUNTRY_RULE}"
    sent_payload = json.loads(model.calls[0].messages[-1].content)
    countries = {p["country"] for p in sent_payload["excerpts"]}
    assert countries == {"India", "US"}
    assert all("market" not in p for p in sent_payload["excerpts"])

    # US-only question for a Writer with access labels every US excerpt "US" and shared "both".
    us_resp = client.post(ASK, headers=WORKSPACE, json={"question": "How is us_bronze.prices filled?"})
    assert us_resp.status_code == 200
    us_sent = json.loads(us_model.calls[0].messages[-1].content)
    assert us_sent["excerpts"]
    assert {p["country"] for p in us_sent["excerpts"]} == {"US"}
    assert all("market" not in p for p in us_sent["excerpts"])

    us_shared_resp = client.post(ASK, headers=WORKSPACE, json={"question": "US pipeline schedule"})
    assert us_shared_resp.status_code == 200
    us_shared_sent = json.loads(shared_model.calls[0].messages[-1].content)
    by_id = {p["id"]: p for p in us_shared_sent["excerpts"]}
    assert by_id["doc:us_ops"]["country"] == "US"
    assert by_id["doc:scheduling"]["country"] == "both"


def test_dashboard_wiki_tool_marks_uses_us_without_cross_country(ctx, monkeypatch):
    entries = _mixed_entries()
    fake_wiki(monkeypatch, entries)
    settings = replace(ctx.settings, workspace_url="http://workspace.test")

    # Without US access: US entries dropped and output matches legacy shape (no market/country/uses_us).
    no_us_tools = make_tools(replace(ctx, settings=settings, session_cookie="ui-token", other=None))
    no_us_wiki = next(item for item in no_us_tools if item.name == "search_workspace_wiki")
    raw_no_us = no_us_wiki.invoke({"query": "How is us_bronze.prices filled?"})
    assert json.loads(raw_no_us) == {"source": wiki.WIKI_SOURCE, "as_of": None, "entries": []}
    assert result_uses_us(raw_no_us) is False
    assert result_country(raw_no_us) is None

    raw_in_only = no_us_wiki.invoke({"query": "Where do Nifty prices come from?"})
    parsed_in = json.loads(raw_in_only)
    assert "uses_us" not in parsed_in and "country" not in parsed_in
    assert all("market" not in e and "country" not in e for e in parsed_in["entries"])

    # With US access: India screen prefers India, but explicit US query sets uses_us=True, NOT country.
    other = MarketData(ctx.warehouse, ctx.universe, ctx.today)
    with_us_tools = make_tools(replace(ctx, settings=settings, session_cookie="ui-token", other=other))
    with_us_wiki = next(item for item in with_us_tools if item.name == "search_workspace_wiki")

    raw_pref_in = with_us_wiki.invoke({"query": "What fills the prices table?"})
    parsed_pref_in = json.loads(raw_pref_in)
    assert "uses_us" not in parsed_pref_in and "country" not in parsed_pref_in
    assert all(e["id"].startswith(("table:bronze", "table:silver", "job:ingest", "job:transform", "source:nse"))
               for e in parsed_pref_in["entries"])

    raw_us = with_us_wiki.invoke({"query": "How is us_bronze.prices filled?"})
    parsed_us = json.loads(raw_us)
    assert parsed_us["uses_us"] is True
    assert "country" not in parsed_us
    assert result_uses_us(raw_us) is True
    assert result_country(raw_us) is None
    assert all(e["country"] == "US" and "market" not in e for e in parsed_us["entries"])

    # With US access on the US screen: prefers US entries when question names no country.
    us_wh = Warehouse(ctx.warehouse.root, market=US)
    us_tools = make_tools(replace(ctx, warehouse=us_wh, settings=settings, session_cookie="ui-token", other=other))
    us_wiki = next(item for item in us_tools if item.name == "search_workspace_wiki")
    raw_pref_us = us_wiki.invoke({"query": "What fills the prices table?"})
    parsed_pref_us = json.loads(raw_pref_us)
    assert parsed_pref_us["uses_us"] is True
    assert "country" not in parsed_pref_us
    assert all(e["country"] == "US" for e in parsed_pref_us["entries"])
    assert all("us_" in e["id"] or e["id"] == "source:sec_edgar" for e in parsed_pref_us["entries"])


def test_runner_sets_uses_us_but_not_cross_country_for_us_wiki(monkeypatch):
    state = _TurnState(market="IN")
    state.note_country(json.dumps({
        "source": wiki.WIKI_SOURCE,
        "as_of": None,
        "uses_us": True,
        "entries": [{"id": "table:us_bronze_prices", "kind": "table", "title": "us_bronze.prices",
                     "href": "/wiki?entry=table%3Aus_bronze_prices", "excerpt": "US OHLCV", "country": "US"}],
    }))
    assert state.uses_us is True
    assert state.cross_country is False


@pytest.mark.parametrize("query", ["tell us about pensions", "show us the pensions"])
def test_the_word_us_in_a_request_finds_no_us_entries(query):
    assert wiki._excerpts(_mixed_entries(), query, us_access=True) == []
    assert wiki._excerpts(_mixed_entries(), query.replace(" us", ""), us_access=True) == []


def test_us_names_never_reach_an_account_without_access():
    """Not from entries whose country is missing, and not from links to them or text that names them."""
    job = {"id": "job:us_ingest_prices", "kind": "job", "title": "Ingest US prices", "summary": "yfinance prices.",
           "text": "yfinance prices into us_bronze/prices"}  # fmt: skip
    unlisted = {"id": "table:us_silver_prices", "title": "American bars"}
    source = {
        "id": "source:yahoo", "kind": "source", "title": "Yahoo Finance", "summary": "yfinance prices.", "market": "both",
        "links": {"Ingestion jobs": [{"id": job["id"], "title": job["title"]}, {"id": "job:ingest_prices", "title": "Ingest prices"}],
                  "Downstream tables": [unlisted, {"id": "table:bronze_prices", "title": "bronze.prices"}]},
        "text": "yfinance prices. Used by Ingest US prices, Ingest prices, American bars, bronze.prices and us_bronze.prices.",
    }  # fmt: skip
    table = {"id": "table:bronze_prices", "kind": "table", "title": "bronze.prices", "summary": "Indian prices."}
    entries = [job, source, table, {"id": "job:ingest_prices", "kind": "job", "title": "Ingest prices", "summary": "NSE."}]
    for query in ("yfinance prices", "Which jobs use the yahoo source for prices?"):
        reader = wiki._excerpts(entries, query, us_access=False)
        shown = json.dumps([item.model_dump() for item in reader])
        assert reader and "bronze.prices" in shown
        for name in ("Ingest US prices", "American bars", "us_bronze"):
            assert name not in shown, (query, name)
    writer = json.dumps([item.model_dump() for item in wiki._excerpts(entries, "yfinance prices", us_access=True)])
    assert "Ingest US prices" in writer and "us_bronze" in writer


def test_a_queued_workspace_question_is_checked_again(tmp_path, wh_root, config_root, models, monkeypatch):
    entries = _mixed_entries()

    async def wait(self):
        fake_wiki(monkeypatch, entries, role="writer", us_access=False)
        yield 1

    fake_wiki(monkeypatch, entries, role="writer", us_access=True)
    monkeypatch.setattr(Ticket, "wait", wait)
    model = models.push(ScriptedChatModel([AIMessage(content="secret")]))
    client = TestClient(build_app(tmp_path, wh_root, config_root, models))
    client.cookies["finaimine_session"] = "workspace-token"
    response = client.post(ASK, headers=WORKSPACE, json={"question": "How is us_bronze.prices filled?"})
    assert response.json() == {"answer": "US stocks are not available to this account.", "sources": []}
    assert model.calls == []
