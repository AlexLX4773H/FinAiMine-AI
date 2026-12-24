from contextlib import contextmanager
from dataclasses import replace
import json

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from agent.tools import make_tools
from core import wiki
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
