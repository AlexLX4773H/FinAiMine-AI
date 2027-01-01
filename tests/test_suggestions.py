import asyncio
import json
import sqlite3
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.suggestions import Topic, choose, topic_for
from api.deps import current_user
from core.auth import SessionChecker, User
from core.chat_store import ChatStore
from core.chat_visibility import without_predictions
from core.universe import Universe, UniverseStock
from tests.test_routes_chat import Models, build_app, ollama_client


def test_reader_plus():
    for access in (False, True):
        body = {"user": "test", "role": "reader_plus", "us_access": access}
        checker = SessionChecker("http://test", transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body)))
        assert checker.check("test") == User("test", "reader_plus", True, access)
        checker.close()


def test_v2_upgrade_preserves_every_chat(tmp_path):
    db = tmp_path / "chat.db"
    store = ChatStore(db)
    chats = []
    for owner, market in [("one", "IN"), ("one", "US"), ("two", "IN")]:
        chat = store.create_session(owner, None, market=market)
        msg = store.add_message(owner, chat.id, role="assistant", text=market, uses_us=market == "US")
        chats.append((owner, chat.id, msg))
    with sqlite3.connect(db) as conn:
        conn.execute("ALTER TABLE chat_messages DROP COLUMN suggestions_json")
        conn.execute("PRAGMA user_version=2")
    reopened = ChatStore(db)
    for owner, session, msg in chats:
        assert reopened.messages(owner, session) == [msg]


@pytest.mark.parametrize("bad", [
    "How did AAPL do?", "How did Tesla do?", "How did bogus do?", "How did FAKE do?",
    "Should I buy TCS?", "Should I sell TCS?", "Should I hold TCS?", "What will TCS do next?",
    "What is the model guess for TCS?", "HOW DID TCS DO LAST MONTH?", "x" * 91,
])
def test_replacements(bad):
    topic = Topic("IN", ("TCS",), False, False)
    good = "What is the latest news about TCS?"
    result = choose(topic, [bad, good, good], ["How did TCS do last month"])
    assert good in result and bad not in result and len(set(result)) == 3
    assert all("TCS" in q and len(q) <= 90 for q in result)


def test_funds_and_us():
    assert all("fund" in q for q in choose(Topic("IN", (), True, False), [], []))
    bad = "Which mutual funds rose today?"
    assert bad not in choose(Topic("US", (), False, True), [bad], [])


@pytest.mark.parametrize("market, raw, shown", [
    ("IN", "Which stocks were the top gainers in the Nifty 50 today?", "Which stocks were the top gainers today?"),
    ("US", "How many stocks in the S&P 500 are up today?", "How many stocks are up today?"),
    ("IN", "How many stocks in the index are up or down?", "How many stocks are up or down?"),
    ("IN", "How did the Nifty 50 change over the last week?", "How did the Nifty 50 change over the last week?"),
])
def test_stock_lists_are_not_called_index_members(market, raw, shown):
    """The lists cover every tracked stock; the index has fewer."""
    assert choose(Topic(market, (), False, False), [raw], [])[0] == shown


def test_cache_visibility_and_status(tmp_path, wh_root, config_root):
    calls = []

    def answer(request):
        body = json.loads(request.content)
        calls.append(body)
        assert body["options"]["num_ctx"] == 16384 and body["options"]["num_predict"] <= 200
        assert body["format"]["properties"]["suggestions"]["maxItems"] == 3
        return httpx.Response(200, json={"message": {"content": "invalid"}})

    app = build_app(tmp_path, wh_root, config_root, Models(), client=ollama_client(answer))
    store = app.state.chat_store
    user = User("test", "reader_plus", True, True)
    app.dependency_overrides[current_user] = lambda: user
    session = store.create_session("test", None).id
    url = f"/api/chat/sessions/{session}"
    with TestClient(app) as client:
        for status in ["failed", "stopped", "complete"]:
            store.add_message("test", session, role="user", text="How is the market?")
            msg = store.add_message("test", session, role="assistant", text="Stocks rose.", status=status,
                                    uses_us=True, sources=[{"table": "gold_predictions", "as_of": None}])
            path = f"{url}/messages/{msg.id}/suggestions"
            assert client.post(path).status_code == 415
            result = client.post(path, json={}).json()["suggestions"]
            if status != "complete":
                assert not result and not calls
        assert len(result) == 3
        assert client.post(path, json={}).json()["suggestions"] == result
        assert client.get(url).json()["messages"][-1]["suggestions"] == result
        for restricted in [replace(user, predictions=False), replace(user, us_access=False)]:
            app.dependency_overrides[current_user] = lambda: restricted
            assert not client.post(path, json={}).json()["suggestions"]
            assert not client.get(url).json()["messages"][-1]["suggestions"]
        app.dependency_overrides[current_user] = lambda: replace(user, username="other")
        assert client.post(path, json={}).status_code == 404
        assert len(calls) == 1


def test_gate_preempts_real_http_and_deduplicates(tmp_path, wh_root, config_root):
    async def run():
        started, closed = asyncio.Event(), asyncio.Event()

        async def stall(reader, writer):
            headers = await reader.readuntil(b"\r\n\r\n")
            length = next(int(h.split(b":")[1]) for h in headers.lower().splitlines() if h.startswith(b"content-length"))
            await reader.readexactly(length)
            started.set()
            assert await reader.read() == b""
            closed.set()
            writer.close()

        async with await asyncio.start_server(stall, "127.0.0.1", 0) as server, httpx.AsyncClient() as client:
            port = server.sockets[0].getsockname()[1]
            app = build_app(tmp_path, wh_root, config_root, Models(), client=client, OLLAMA_URL=f"http://127.0.0.1:{port}")
            store = app.state.chat_store
            session = store.create_session("dev", None).id
            store.add_message("dev", session, role="user", text="How is the market?")
            msg = store.add_message("dev", session, role="assistant", text="Stocks rose.")
            path = f"/api/chat/sessions/{session}/messages/{msg.id}/suggestions"
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
                pending = asyncio.create_task(http.post(path, json={}))
                await asyncio.wait_for(started.wait(), 3)
                assert (await asyncio.wait_for(http.post(path, json={}), 1)).json() == {"suggestions": []}
                gate = app.state.run_gate
                assert not gate.busy
                assert gate.claim_session("another")
                ticket = gate.try_join()
                await asyncio.wait_for(closed.wait(), 1)
                assert (await pending).json() == {"suggestions": []}
                assert (await http.post(path, json={})).json() == {"suggestions": []}
                ticket.release()
                assert not store.messages("dev", session)[-1].suggestions

    asyncio.run(run())


def test_topics_only_include_tracked_and_visible_stocks(tmp_path):
    store = ChatStore(tmp_path / "chat.db")
    session = store.create_session("test", None).id
    question = store.add_message("test", session, role="user", text="Compare TCS and AAPL with FAKE")
    answer = store.add_message("test", session, role="assistant", text="Both rose today.", uses_us=True)
    user = User("test", "reader_plus", False, True)

    def universe(market):
        symbols = ["TCS"] if market == "IN" else ["AAPL", "ALL", "NOW"]
        return Universe([UniverseStock(s, s, s) for s in symbols], [])

    assert topic_for("IN", user, question, answer, universe).symbols == ("TCS", "AAPL")
    assert topic_for("IN", replace(user, us_access=False), question, answer, universe).symbols == ("TCS",)
    assert topic_for("US", user, replace(question, text="All stocks now?"), answer, universe).symbols == ()


def test_reworded_questions_and_old_prediction_suggestions(tmp_path):
    topic = Topic("IN", ("TCS", "INFY"), False, True)
    previous = ["Compare TCS and INFY over a year", "What is the RSI of TCS?"]
    raw = ["What is the current RSI for TCS?", "What is the model guess for TCS?"]
    questions = choose(topic, raw, previous)
    assert raw[0] not in questions and raw[1] in questions
    assert not any("compare over a year" in q for q in questions)
    store = ChatStore(tmp_path / "chat.db")
    session = store.create_session("test", None).id
    answer = store.add_message("test", session, role="assistant", text="Both rose.")
    assert store.save_suggestions("test", session, answer.id, questions)
    assert not store.save_suggestions("test", session, answer.id, questions)
    visible = without_predictions(store.messages("test", session))
    assert visible[0].text == answer.text and not visible[0].suggestions


def test_access_rechecked_while_generating(tmp_path, wh_root, config_root):
    identity = {"user": "test", "role": "reader_plus", "us_access": True}

    def revoke(request):
        identity["us_access"] = False
        return httpx.Response(503)

    app = build_app(tmp_path, wh_root, config_root, Models(), auth="session", client=ollama_client(revoke))
    app.state.session_checker = SessionChecker("http://test", transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json=identity)))
    store = app.state.chat_store
    session = store.create_session("test", None).id
    store.add_message("test", session, role="user", text="How is the index?")
    msg = store.add_message("test", session, role="assistant", text="The index rose.")
    with TestClient(app) as client:
        client.cookies.set("finaimine_ui_session", "test")
        path = f"/api/chat/sessions/{session}/messages/{msg.id}/suggestions"
        assert client.post(path, json={}).json() == {"suggestions": []}
        assert not identity["us_access"] and not store.messages("test", session)[-1].suggestions
