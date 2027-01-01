"""The chat routes of design §7: session CRUD, the status route and the streamed turn."""

import asyncio
import json
import time
from collections.abc import Callable

import anyio
import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.messages.tool import tool_call
from starlette.websockets import WebSocketDisconnect

from agent.gate import RunGate
from agent.runner import ChatEvent, TurnRequest, TurnRunner
from api.chat_schemas import ChatMessageOut, ChatSessionDetailOut, ChatSessionOut, ChatSessionsOut, ChatStatusOut
from api.deps import get_turn_runner
from api.routes_chat import PendingTurn
from config.settings import load_settings
from core.auth import SessionChecker
from core.chat_store import DEFAULT_TITLE
from core.chat_visibility import HIDDEN_ANSWER_TEXT
from main import create_app
from tests.fakes import ScriptedChatModel

UI_ORIGIN = "http://casaos.local:5173"
FOREIGN_ORIGIN = "http://evil.example"
WORKSPACE = "http://workspace.test:8090"
MODEL = "qwen3.5:9b"
BASE = "http://testserver"
JSON_HEADERS = {"Content-Type": "application/json"}
BUSY = {"detail": "This chat is already answering."}
FULL = {"detail": "The assistant is busy. Try again in a minute."}
NO_CHAT = {"detail": "No such chat."}


# ---- helpers -----------------------------------------------------------------------------


def ollama_handler(tags: tuple[str, ...] = (MODEL,), running: tuple[str, ...] = (MODEL,)):
    def handler(request: httpx.Request) -> httpx.Response:
        names = running if request.url.path == "/api/ps" else tags
        return httpx.Response(200, json={"models": [{"name": name, "model": name} for name in names]})

    return handler


def ollama_client(handler: Callable[[httpx.Request], httpx.Response] | None = None) -> httpx.AsyncClient:
    """An Ollama that never leaves the process: no test may reach a real one."""
    return httpx.AsyncClient(transport=httpx.MockTransport(handler or ollama_handler()))


class Models:
    """The model factory: hands out the scripted models in order, then a fresh one-line answer each time."""

    def __init__(self) -> None:
        self._queue: list[ScriptedChatModel] = []

    def push(self, model: ScriptedChatModel) -> ScriptedChatModel:
        self._queue.append(model)
        return model

    def __call__(self) -> ScriptedChatModel:
        return self._queue.pop(0) if self._queue else ScriptedChatModel([AIMessage(content="Noted.")])


def whoami(request: httpx.Request) -> httpx.Response:
    cookie = request.headers.get("cookie", "")
    users = {
        "finaimine_ui_session=alice": {"user": "alice", "role": "reader", "predictions": True},
        "finaimine_ui_session=bob": {"user": "bob", "role": "reader", "predictions": True},
        "finaimine_ui_session=viewer": {"user": "viewer", "role": "viewer", "predictions": False},
    }
    if cookie in users:
        return httpx.Response(200, json=users[cookie])
    return httpx.Response(401, json={"detail": "login required"})


def build_app(
    tmp_path,
    wh_root,
    config_root,
    models: Models,
    *,
    auth: str = "dev",
    client: httpx.AsyncClient | None = None,
    **env: str,
):
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": auth,
            "WORKSPACE_URL": WORKSPACE,
            "UI_ORIGINS": UI_ORIGIN,
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
            "CHAT_DB_PATH": str(tmp_path / "state" / "chat.db"),
            "CHAT_WARMUP": "false",
            **env,
        }
    )
    checker = SessionChecker(WORKSPACE, transport=httpx.MockTransport(whoami)) if auth == "session" else None
    return create_app(
        settings,
        session_checker=checker,
        model_factory=models,
        ollama_client=client or ollama_client(),
    )


@pytest.fixture
def models() -> Models:
    return Models()


@pytest.fixture
def app(tmp_path, wh_root, config_root, models):
    return build_app(tmp_path, wh_root, config_root, models)


@pytest.fixture
def chat(app) -> TestClient:
    return TestClient(app)


def parse_sse(body: str) -> list[tuple[str, dict]]:
    """``(event, data)`` for every event in an SSE body; comment-only blocks (keep-alives) are skipped."""
    events: list[tuple[str, dict]] = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        name = None
        data: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:") :].removeprefix(" "))
        if name is not None:
            events.append((name, json.loads("\n".join(data))))
    return events


def new_session(client: TestClient, **body) -> dict:
    response = client.post("/api/chat/sessions", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def send(client: TestClient, session_id: str, text: str = "Hello", **body) -> httpx.Response:
    return client.post(f"/api/chat/sessions/{session_id}/messages", json={"text": text, **body})


def as_user(name: str) -> dict[str, str]:
    return {"Cookie": f"finaimine_ui_session={name}", "Origin": UI_ORIGIN}


# ---- sessions ----------------------------------------------------------------------------


def test_session_crud_round_trip(chat):
    created = chat.post("/api/chat/sessions", json={})
    assert created.status_code == 201
    session = ChatSessionOut.model_validate(created.json())
    assert session.title == DEFAULT_TITLE
    assert session.context is None
    assert session.message_count == 0
    assert session.created_at.endswith("+05:30") and session.updated_at.endswith("+05:30")

    listed = ChatSessionsOut.model_validate(chat.get("/api/chat/sessions").json())
    assert [s.id for s in listed.sessions] == [session.id]
    assert listed.next_cursor is None

    got = ChatSessionDetailOut.model_validate(chat.get(f"/api/chat/sessions/{session.id}").json())
    assert got.session == session
    assert got.messages == []

    renamed = chat.patch(f"/api/chat/sessions/{session.id}", json={"title": "  Reliance notes  "})
    assert renamed.status_code == 200
    assert ChatSessionOut.model_validate(renamed.json()).title == "Reliance notes"

    deleted = chat.request("DELETE", f"/api/chat/sessions/{session.id}", json={})
    assert deleted.status_code == 204 and deleted.content == b""
    missing = chat.get(f"/api/chat/sessions/{session.id}")
    assert missing.status_code == 404 and missing.json() == NO_CHAT
    assert chat.get("/api/chat/sessions").json() == {"sessions": [], "next_cursor": None}


def test_a_new_session_keeps_the_context_chip_with_the_symbol_normalised(chat):
    session = new_session(chat, context={"kind": "stock", "symbol": " reliance.ns "})
    assert session["context"] == {"kind": "stock", "symbol": "RELIANCE"}
    assert new_session(chat, context={"kind": "watchlist"})["context"] == {"kind": "watchlist"}
    assert new_session(chat, context={"kind": "funds"})["context"] == {"kind": "funds"}
    assert new_session(chat, context=None)["context"] is None


def test_rename_limits_and_unknown_fields(chat):
    sid = new_session(chat)["id"]
    path = f"/api/chat/sessions/{sid}"
    assert chat.patch(path, json={"title": "   "}).status_code == 422
    assert chat.patch(path, json={"title": "x" * 81}).status_code == 422
    assert chat.patch(path, json={"title": "x" * 80}).status_code == 200
    assert chat.patch(path, json={}).status_code == 422
    assert chat.patch(path, json={"title": "ok", "extra": 1}).status_code == 422
    assert chat.post("/api/chat/sessions", json={"context": {"kind": "bogus"}}).status_code == 422
    assert chat.post("/api/chat/sessions", json={"context": {"kind": "funds", "x": 1}}).status_code == 422
    assert chat.post("/api/chat/sessions", json={"surprise": True}).status_code == 422


def test_sessions_list_newest_first_with_a_cursor(chat):
    ids = [new_session(chat)["id"] for _ in range(3)]
    send(chat, ids[0], "Touch the oldest chat so it becomes the newest")
    first = chat.get("/api/chat/sessions", params={"limit": 2}).json()
    assert [s["id"] for s in first["sessions"]] == [ids[0], ids[2]]
    assert first["next_cursor"]
    second = chat.get("/api/chat/sessions", params={"limit": 2, "cursor": first["next_cursor"]}).json()
    assert [s["id"] for s in second["sessions"]] == [ids[1]]
    assert second["next_cursor"] is None
    for bad in ({"limit": 0}, {"limit": 101}, {"cursor": "!!not-a-cursor!!"}):
        assert chat.get("/api/chat/sessions", params=bad).status_code == 422, bad


def test_other_users_session_is_404_everywhere(tmp_path, wh_root, config_root, models):
    app = build_app(tmp_path, wh_root, config_root, models, auth="session")
    client = TestClient(app)
    alice, bob = as_user("alice"), as_user("bob")
    sid = client.post("/api/chat/sessions", json={}, headers=alice).json()["id"]
    path = f"/api/chat/sessions/{sid}"

    attempts = [
        client.get(path, headers=bob),
        client.patch(path, json={"title": "Mine now"}, headers=bob),
        client.request("DELETE", path, json={}, headers=bob),
        client.post(f"{path}/messages", json={"text": "hi"}, headers=bob),
    ]
    for response in attempts:
        assert response.status_code == 404 and response.json() == NO_CHAT
    assert client.get("/api/chat/sessions", headers=bob).json() == {"sessions": [], "next_cursor": None}

    # Nothing of Bob's attempts touched it, and a missing id answers exactly the same.
    got = client.get(path, headers=alice).json()
    assert got["session"]["title"] == DEFAULT_TITLE and got["messages"] == []
    missing = client.get("/api/chat/sessions/nope", headers=bob)
    assert (missing.status_code, missing.json()) == (404, NO_CHAT)


# ---- writes: JSON only, from an allowed Origin ---------------------------------------------


def test_writes_need_json_and_an_allowed_origin(tmp_path, wh_root, config_root, models):
    client = TestClient(build_app(tmp_path, wh_root, config_root, models, auth="session"))
    alice = {"Cookie": "finaimine_ui_session=alice"}
    sid = client.post("/api/chat/sessions", json={}, headers={**alice, "Origin": UI_ORIGIN}).json()["id"]
    writes = [
        ("POST", "/api/chat/sessions", b"{}"),
        ("PATCH", f"/api/chat/sessions/{sid}", b'{"title": "Renamed"}'),
        ("DELETE", f"/api/chat/sessions/{sid}", b"{}"),
        ("POST", f"/api/chat/sessions/{sid}/messages", b'{"text": "hi"}'),
    ]

    def attempt(method: str, path: str, body: bytes, headers: dict[str, str]) -> httpx.Response:
        request = client.build_request(method, path, content=body, headers=headers)
        request.headers.pop("content-type", None)
        for name, value in headers.items():
            request.headers[name] = value
        return client.send(request)

    for method, path, body in writes:
        no_type = attempt(method, path, body, alice)
        assert (no_type.status_code, no_type.json()) == (415, {"detail": "Send JSON."}), (method, path)
        plain = attempt(method, path, body, {**alice, "Content-Type": "text/plain"})
        assert plain.status_code == 415, (method, path)
        foreign = attempt(method, path, body, {**alice, **JSON_HEADERS, "Origin": FOREIGN_ORIGIN})
        assert (foreign.status_code, foreign.json()) == (403, {"detail": "Origin not allowed."}), (method, path)

    # None of that touched the chat; JSON from the UI origin does.
    assert client.get(f"/api/chat/sessions/{sid}", headers=alice).json()["session"]["title"] == DEFAULT_TITLE
    deleted = client.request("DELETE", f"/api/chat/sessions/{sid}", json={}, headers=as_user("alice"))
    assert deleted.status_code == 204


# ---- the streamed turn -----------------------------------------------------------------------


def test_send_streams_events_in_order(chat, models):
    models.push(
        ScriptedChatModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="call_rel")],
                ),
                AIMessage(content="RELIANCE closed at ₹2,936.25."),
            ]
        )
    )
    sid = new_session(chat)["id"]
    response = send(chat, sid, "How did RELIANCE close?")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = parse_sse(response.text)
    names = [name for name, _ in events]
    first_token = names.index("token")
    last_token = len(names) - 1 - names[::-1].index("token")
    assert [
        (name, data.get("phase") or data.get("state")) if name in ("status", "step") else name
        for name, data in events[:first_token]
    ] == [
        "accepted",
        "title",
        ("status", "thinking"),
        ("step", "running"),
        ("step", "done"),
        ("status", "thinking"),
        ("status", "writing"),
    ]
    assert set(names[first_token : last_token + 1]) == {"token"}
    assert names[last_token + 1 :] == ["done"]

    accepted, done = events[0][1], events[-1][1]
    user_message = ChatMessageOut.model_validate(accepted["user_message"])
    answer = ChatMessageOut.model_validate(done["message"])
    assert user_message.role == "user" and user_message.text == "How did RELIANCE close?"
    assert answer.role == "assistant" and answer.status == "complete"
    assert answer.id == accepted["assistant_message_id"]
    assert answer.text == "".join(data["text"] for name, data in events if name == "token")
    assert [step.tool for step in answer.steps] == ["get_stock"]
    assert answer.sources and answer.created_at.endswith("+05:30")
    assert events[names.index("title")][1] == {"title": "How did RELIANCE close?"}

    # The stream and the REST read say the same thing.
    stored = ChatSessionDetailOut.model_validate(chat.get(f"/api/chat/sessions/{sid}").json())
    assert stored.messages == [user_message, answer]
    assert stored.session.title == "How did RELIANCE close?" and stored.session.message_count == 2


def test_the_user_context_chip_travels_with_the_message(chat):
    sid = new_session(chat)["id"]
    response = send(chat, sid, "And this one?", context={"kind": "stock", "symbol": "tcs.ns"})
    assert response.status_code == 200
    accepted = parse_sse(response.text)[0][1]
    assert accepted["user_message"]["context"] == {"kind": "stock", "symbol": "TCS"}


def test_sse_response_headers(chat):
    sid = new_session(chat)["id"]
    response = send(chat, sid)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"


def test_text_limits(chat):
    sid = new_session(chat)["id"]
    for bad in ("", "   \n\t ", "x" * 4001):
        response = send(chat, sid, bad)
        assert response.status_code == 422, len(bad)
        assert response.headers["content-type"].startswith("application/json")
    assert send(chat, sid, "x" * 4000).status_code == 200
    padded = send(chat, sid, "  " + "y" * 4000 + "  ")  # the limit counts the trimmed text
    assert padded.status_code == 200
    assert parse_sse(padded.text)[0][1]["user_message"]["text"] == "y" * 4000
    assert chat.post(f"/api/chat/sessions/{sid}/messages", json={"text": "hi", "extra": 1}).status_code == 422
    assert chat.post(f"/api/chat/sessions/{sid}/messages", json={}).status_code == 422
    # Refused bodies left no claim behind: the chat still answers.
    assert send(chat, sid, "Still here?").status_code == 200


def test_unknown_stock_context_is_422(chat):
    expected = {"detail": "FinAiMine doesn't track AAPL."}
    refused = chat.post("/api/chat/sessions", json={"context": {"kind": "stock", "symbol": "aapl"}})
    assert (refused.status_code, refused.json()) == (422, expected)

    sid = new_session(chat)["id"]
    refused = send(chat, sid, "What about it?", context={"kind": "stock", "symbol": "AAPL"})
    assert (refused.status_code, refused.json()) == (422, expected)
    assert chat.get(f"/api/chat/sessions/{sid}").json()["messages"] == []
    assert send(chat, sid, "What about RELIANCE?", context={"kind": "stock", "symbol": "RELIANCE"}).status_code == 200


# ---- one run per chat, one model run at a time ---------------------------------------------------


def test_second_send_to_a_busy_chat_is_409(app, models):
    async def scenario() -> tuple[httpx.Response, httpx.Response]:
        started, release = asyncio.Event(), asyncio.Event()
        models.push(ScriptedChatModel([AIMessage(content="A slow answer.")], gate=release, started=started))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
            sid = (await client.post("/api/chat/sessions", json={})).json()["id"]
            url = f"/api/chat/sessions/{sid}/messages"
            first = asyncio.create_task(client.post(url, json={"text": "first"}))
            await asyncio.wait_for(started.wait(), 10)
            second = await client.post(url, json={"text": "second"})
            assert not first.done()  # still held open: the 409 came while the first stream was live
            release.set()
            first_response = await asyncio.wait_for(first, 10)
            third = await client.post(url, json={"text": "third"})  # the claim was released at the end
            assert third.status_code == 200
        stored = app.state.chat_store.messages("dev", sid)
        assert [m.text for m in stored if m.role == "user"] == ["first", "third"]
        return second, first_response

    second, first = asyncio.run(scenario())
    assert (second.status_code, second.json()) == (409, BUSY)
    assert "event-stream" not in second.headers["content-type"]
    assert "event: " not in second.text
    assert first.status_code == 200 and parse_sse(first.text)[-1][0] == "done"


def test_full_queue_is_429_and_frees_the_session_claim(tmp_path, wh_root, config_root, models):
    app = build_app(tmp_path, wh_root, config_root, models, CHAT_MAX_CONCURRENT_RUNS="1", CHAT_MAX_QUEUE="0")

    async def scenario() -> list[httpx.Response]:
        started, release = asyncio.Event(), asyncio.Event()
        models.push(ScriptedChatModel([AIMessage(content="Holding the only slot.")], gate=release, started=started))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
            held = (await client.post("/api/chat/sessions", json={})).json()["id"]
            other = (await client.post("/api/chat/sessions", json={})).json()["id"]
            first = asyncio.create_task(client.post(f"/api/chat/sessions/{held}/messages", json={"text": "hold"}))
            await asyncio.wait_for(started.wait(), 10)
            url = f"/api/chat/sessions/{other}/messages"
            full_once = await client.post(url, json={"text": "me too"})
            full_twice = await client.post(url, json={"text": "me too"})  # 429 again, never 409
            release.set()
            await asyncio.wait_for(first, 10)
            served = await client.post(url, json={"text": "now?"})
            return [full_once, full_twice, served]

    full_once, full_twice, served = asyncio.run(scenario())
    for full in (full_once, full_twice):
        assert (full.status_code, full.json()) == (429, FULL)
        assert "event-stream" not in full.headers["content-type"]
    assert served.status_code == 200 and parse_sse(served.text)[-1][0] == "done"


def test_a_client_that_hangs_up_stops_the_answer_and_frees_the_chat(tmp_path, wh_root, config_root, models):
    app = build_app(tmp_path, wh_root, config_root, models, CHAT_MAX_CONCURRENT_RUNS="1", CHAT_MAX_QUEUE="0")

    async def scenario() -> str:
        started, never = asyncio.Event(), asyncio.Event()
        models.push(
            ScriptedChatModel(
                [AIMessage(content="One two three four five six")],
                gate=never,
                started=started,
                hold_after_chunks=2,
            )
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
            sid = (await client.post("/api/chat/sessions", json={})).json()["id"]
            body = json.dumps({"text": "Tell me a story"}).encode()
            hang_up = asyncio.Event()
            requests = [{"type": "http.request", "body": body, "more_body": False}]

            async def receive() -> dict:
                if requests:
                    return requests.pop(0)
                await hang_up.wait()
                return {"type": "http.disconnect"}

            async def send_(message: dict) -> None:
                pass

            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": f"/api/chat/sessions/{sid}/messages",
                "raw_path": f"/api/chat/sessions/{sid}/messages".encode(),
                "query_string": b"",
                "headers": [
                    (b"host", b"testserver"),
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
                "client": ("127.0.0.1", 50000),
                "server": ("testserver", 80),
            }
            turn = asyncio.create_task(app(scope, receive, send_))
            await asyncio.wait_for(started.wait(), 10)
            await asyncio.sleep(0.2)  # let the first words reach the runner
            hang_up.set()
            await asyncio.wait_for(turn, 10)

            stored = app.state.chat_store.messages("dev", sid)
            assert [(m.role, m.status) for m in stored] == [("user", "complete"), ("assistant", "stopped")]
            assert stored[1].text.startswith("One two")
            # The chat and the only model slot are free again (a queue of 0 would answer 429 otherwise).
            again = await client.post(f"/api/chat/sessions/{sid}/messages", json={"text": "Again"})
            assert again.status_code == 200
            return parse_sse(again.text)[-1][0]

    assert asyncio.run(scenario()) == "done"


def post_scope(path: str, body: bytes) -> dict:
    """An ASGI scope for a JSON POST, with the spec version uvicorn reports (disconnects arrive via receive)."""
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }


async def assert_chat_and_slot_are_free(client: httpx.AsyncClient, session_id: str, other_id: str) -> None:
    """No garbage collection, no waiting: another chat is admitted at once (a queue of 0 answers 429 if the
    one run slot were still held) and the hung-up chat is not 409."""
    other = await client.post(f"/api/chat/sessions/{other_id}/messages", json={"text": "Is the slot free?"})
    assert other.status_code == 200, other.text
    assert parse_sse(other.text)[-1][0] == "done"
    same = await client.post(f"/api/chat/sessions/{session_id}/messages", json={"text": "Is the chat free?"})
    assert same.status_code == 200, same.text
    assert parse_sse(same.text)[-1][0] == "done"


def test_a_hang_up_right_after_the_body_frees_the_chat_and_the_slot(tmp_path, wh_root, config_root, models):
    app = build_app(tmp_path, wh_root, config_root, models, CHAT_MAX_CONCURRENT_RUNS="1", CHAT_MAX_QUEUE="0")

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
            sid = (await client.post("/api/chat/sessions", json={})).json()["id"]
            other = (await client.post("/api/chat/sessions", json={})).json()["id"]
            body = json.dumps({"text": "Tell me a story"}).encode()
            script = [{"type": "http.request", "body": body, "more_body": False}]

            async def receive() -> dict:
                return script.pop(0) if script else {"type": "http.disconnect"}  # gone before the first byte

            async def send_(message: dict) -> None:
                pass

            path = f"/api/chat/sessions/{sid}/messages"
            await asyncio.wait_for(app(post_scope(path, body), receive, send_), 10)

            stored = app.state.chat_store.messages("dev", sid)
            assert [(m.role, m.status) for m in stored] == [("user", "complete"), ("assistant", "stopped")]
            await assert_chat_and_slot_are_free(client, sid, other)

    asyncio.run(scenario())


def test_a_hang_up_while_the_response_is_backed_up_frees_the_chat_and_the_slot(
    tmp_path, wh_root, config_root, models
):
    app = build_app(tmp_path, wh_root, config_root, models, CHAT_MAX_CONCURRENT_RUNS="1", CHAT_MAX_QUEUE="0")
    words = [f"w{i}" for i in range(400)]

    async def scenario() -> None:
        stalled, held, never = asyncio.Event(), asyncio.Event(), asyncio.Event()
        # A fast burst of tokens, with the model parked after 200 pieces so the run is mid-answer.
        models.push(
            ScriptedChatModel(
                [AIMessage(content=" ".join(words))], gate=never, started=held, hold_after_chunks=200
            )
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
            sid = (await client.post("/api/chat/sessions", json={})).json()["id"]
            other = (await client.post("/api/chat/sessions", json={})).json()["id"]
            body = json.dumps({"text": "Count for me"}).encode()
            hang_up = asyncio.Event()
            script = [{"type": "http.request", "body": body, "more_body": False}]

            async def receive() -> dict:
                if script:
                    return script.pop(0)
                await hang_up.wait()
                return {"type": "http.disconnect"}

            async def send_(message: dict) -> None:
                if message["type"] == "http.response.body":
                    stalled.set()
                    await never.wait()  # a client that stopped reading: the server's send never returns

            path = f"/api/chat/sessions/{sid}/messages"
            turn = asyncio.create_task(app(post_scope(path, body), receive, send_))
            await asyncio.wait_for(stalled.wait(), 10)
            await asyncio.wait_for(held.wait(), 10)
            await asyncio.sleep(0.1)  # settle: lets the stalled send back the event pipeline up
            hang_up.set()
            try:
                await asyncio.wait_for(turn, 10)
            except BaseExceptionGroup as noise:
                # FastAPI's own teardown, when its keep-alive pump was mid-send to a client that left.
                # uvicorn logs it after the client is gone; it is not ours and must be nothing else.
                assert noise.split(anyio.BrokenResourceError)[1] is None

            stored = app.state.chat_store.messages("dev", sid)
            assert [(m.role, m.status) for m in stored] == [("user", "complete"), ("assistant", "stopped")]
            assert stored[1].text.startswith("w0 ")
            await assert_chat_and_slot_are_free(client, sid, other)

    asyncio.run(scenario())


def test_a_turn_dropped_before_the_stream_starts_is_released(tmp_path, wh_root, config_root, models):
    app = build_app(tmp_path, wh_root, config_root, models, CHAT_MAX_CONCURRENT_RUNS="1", CHAT_MAX_QUEUE="0")

    def runner_is_down() -> TurnRunner:
        raise HTTPException(503, "No runner.")

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:
            sid = (await client.post("/api/chat/sessions", json={})).json()["id"]
            other = (await client.post("/api/chat/sessions", json={})).json()["id"]
            url = f"/api/chat/sessions/{sid}/messages"
            # begin_turn has already claimed the chat and joined the queue when this later dependency refuses.
            app.dependency_overrides[get_turn_runner] = runner_is_down
            refused = await client.post(url, json={"text": "Never starts"})
            assert (refused.status_code, refused.json()) == (503, {"detail": "No runner."})
            del app.dependency_overrides[get_turn_runner]
            assert app.state.chat_store.messages("dev", sid) == []  # the runner never ran
            await assert_chat_and_slot_are_free(client, sid, other)

    asyncio.run(scenario())


def test_a_turn_that_never_started_is_released_exactly_once():
    gate = RunGate(max_concurrent=1, max_queue=0)
    assert gate.claim_session("s1")
    ticket = gate.try_join()
    assert ticket is not None
    turn = PendingTurn(
        gate=gate,
        ticket=ticket,
        request=TurnRequest("dev", "s1", "hi", None, role="admin", predictions=True),
    )
    asyncio.run(turn.finish())
    asyncio.run(turn.finish())
    assert gate.claim_session("s1") is True and gate.try_join() is not None  # both are free again


def test_finishing_a_started_turn_closes_the_runner_stream_and_leaves_the_release_to_it():
    closed: list[str] = []

    async def parked_stream():  # a runner stream suspended at a yield, as when a client hangs up
        try:
            yield ChatEvent("status", {"phase": "thinking"})
        finally:
            closed.append("closed")

    class Runner:
        def run(self, request: TurnRequest, ticket) -> object:
            return parked_stream()

    async def scenario() -> None:
        gate = RunGate(max_concurrent=1, max_queue=0)
        assert gate.claim_session("s2")
        ticket = gate.try_join()
        turn = PendingTurn(
            gate=gate,
            ticket=ticket,
            request=TurnRequest("dev", "s2", "hi", None, role="admin", predictions=True),
        )
        events = turn.start(Runner())
        assert (await events.__anext__()).name == "status"
        await turn.finish()
        await turn.finish()  # closing twice is harmless
        assert closed == ["closed"]
        # The stream stands in for the runner, which does the releasing: finish itself released nothing.
        assert gate.claim_session("s2") is False
        assert gate.try_join() is None

    asyncio.run(scenario())


# ---- status, CORS and the removed routes -------------------------------------------------------


def test_status_route_reports_unavailable_without_500(tmp_path, wh_root, config_root, models):
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Ollama is not running", request=request)

    client = TestClient(build_app(tmp_path, wh_root, config_root, models, client=ollama_client(down)))
    response = client.get("/api/chat/status")
    assert response.status_code == 200
    assert response.json() == {"provider": "ollama", "model": MODEL, "available": False, "loaded": False}
    ChatStatusOut.model_validate(response.json())


@pytest.mark.parametrize(
    ("tags", "running", "expected"),
    [
        ((MODEL,), (MODEL,), {"available": True, "loaded": True}),
        ((MODEL,), (), {"available": True, "loaded": False}),
        (("llama3:8b",), (), {"available": False, "loaded": False}),
    ],
)
def test_status_route_reads_the_models_ollama_reports(tmp_path, wh_root, config_root, models, tags, running, expected):
    client = TestClient(
        build_app(tmp_path, wh_root, config_root, models, client=ollama_client(ollama_handler(tags, running)))
    )
    assert client.get("/api/chat/status").json() == {"provider": "ollama", "model": MODEL, **expected}


def test_old_chat_routes_are_gone(chat):
    assert chat.post("/api/chat", json={"message": "hi"}).status_code in (404, 405)
    assert chat.post("/api/stocks/RELIANCE/chat", json={"message": "hi"}).status_code in (404, 405)
    with pytest.raises(WebSocketDisconnect):
        with chat.websocket_connect("/ws/chat") as ws:
            ws.send_json({"message": "hi"})
            ws.receive_json()


@pytest.mark.parametrize("method", ["PATCH", "DELETE", "POST", "PUT"])  # every method the UI may send
def test_cors_allows_patch_and_delete_from_ui_origins(chat, method):
    response = chat.options(
        "/api/chat/sessions/abc",
        headers={
            "Origin": UI_ORIGIN,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200, method
    assert response.headers["access-control-allow-origin"] == UI_ORIGIN
    allowed = {m.strip() for m in response.headers["access-control-allow-methods"].split(",")}
    assert {"GET", "PUT", "POST", "PATCH", "DELETE"} <= allowed
    assert response.headers["access-control-allow-credentials"] == "true"
    refused = chat.options(
        "/api/chat/sessions/abc",
        headers={"Origin": FOREIGN_ORIGIN, "Access-Control-Request-Method": method},
    )
    assert refused.status_code == 400


# ---- start-up: the warm-up and the shared Ollama client ----------------------------------------


def warmup_probe() -> tuple[list[str], httpx.AsyncClient]:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"models": []})

    return seen, ollama_client(handler)


def test_warm_up_runs_at_start_up_when_enabled_and_the_given_client_stays_open(tmp_path, wh_root, config_root, models):
    seen, client = warmup_probe()
    app = build_app(tmp_path, wh_root, config_root, models, client=client, CHAT_WARMUP="true")
    with TestClient(app):
        for _ in range(100):
            if seen:
                break
            time.sleep(0.02)
    assert seen == ["/api/generate"]
    assert not client.is_closed  # an injected client belongs to its owner


def test_no_warm_up_when_disabled(tmp_path, wh_root, config_root, models):
    seen, client = warmup_probe()
    app = build_app(tmp_path, wh_root, config_root, models, client=client, CHAT_WARMUP="false")
    with TestClient(app) as started:
        assert started.get("/api/health").status_code == 200
        time.sleep(0.1)
    assert seen == []


def test_the_default_client_is_made_on_first_use_and_closed_at_shutdown(tmp_path, wh_root, config_root, models):
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "dev",
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
            "CHAT_DB_PATH": str(tmp_path / "state" / "chat.db"),
            "OLLAMA_URL": "http://ollama.invalid:11434",  # never resolved: the client is never asked
            "CHAT_WARMUP": "false",
        }
    )
    app = create_app(settings, model_factory=models)
    with TestClient(app):
        client = app.state.ollama_client()
        assert app.state.ollama_client() is client
        assert not client.is_closed
    assert client.is_closed


def test_old_answers_with_predictions_are_hidden_once_predictions_are_off(tmp_path, wh_root, config_root, models):
    account = {"user": "carol", "role": "reader", "predictions": True}
    app = build_app(tmp_path, wh_root, config_root, models, auth="session")
    app.state.session_checker = SessionChecker(
        WORKSPACE, transport=httpx.MockTransport(lambda _: httpx.Response(200, json=account)), ttl_s=0
    )
    client = TestClient(app)
    carol = as_user("carol")
    sid = client.post("/api/chat/sessions", json={"context": None}, headers=carol).json()["id"]

    def ask(text: str, *replies: AIMessage) -> ScriptedChatModel:
        fake = models.push(ScriptedChatModel(list(replies)))
        resp = client.post(f"/api/chat/sessions/{sid}/messages", json={"text": text, "context": None}, headers=carol)
        assert resp.status_code == 200, resp.text
        return fake

    def answers() -> list[dict]:
        body = client.get(f"/api/chat/sessions/{sid}", headers=carol).json()
        return [m for m in body["messages"] if m["role"] == "assistant"]

    call = {"name": "get_predictions", "args": {"symbol": "RELIANCE", "horizon": "1M"}, "id": "c1"}
    ask("What is delivery?", AIMessage(content="Plain answer."))
    ask("And the 1M guess?", AIMessage(content="", tool_calls=[call]), AIMessage(content="SECRET up."))
    ask("Repeat it", AIMessage(content="SECRET again."))
    before = answers()
    assert [m["text"] for m in before] == ["Plain answer.", "SECRET up.", "SECRET again."]

    account["predictions"] = False
    fake = ask("Repeat it once more", AIMessage(content="Not available."))
    assert "SECRET" not in str(fake.calls[0].messages)
    body = client.get(f"/api/chat/sessions/{sid}", headers=carol).text
    assert "SECRET" not in body and "prediction" not in body
    hidden = [m for m in answers() if m["text"] == HIDDEN_ANSWER_TEXT]
    assert len(hidden) == 2 and all(m["steps"] == [] and m["sources"] == [] for m in hidden)
    assert [m["text"] for m in answers()][::3] == ["Plain answer.", "Not available."]

    account["predictions"] = True
    assert answers()[:3] == before


def test_viewer_chat_turn_over_http_hides_predictions_and_wiki(tmp_path, wh_root, config_root, models):
    fake = models.push(ScriptedChatModel([AIMessage(content="Estimates are not available for this account.")]))
    app = build_app(tmp_path, wh_root, config_root, models, auth="session")
    client = TestClient(app)
    viewer = as_user("viewer")
    sid = client.post(
        "/api/chat/sessions",
        json={"context": {"kind": "stock", "symbol": "RELIANCE"}},
        headers=viewer,
    ).json()["id"]
    resp = client.post(
        f"/api/chat/sessions/{sid}/messages",
        json={"text": "What is the target?", "context": {"kind": "stock", "symbol": "RELIANCE"}},
        headers=viewer,
    )
    assert resp.status_code == 200, resp.text
    events = parse_sse(resp.text)
    done = next(data for name, data in events if name == "done")["message"]
    assert all(src["table"] != "gold_predictions" for src in done["sources"])
    assert all("gold_prediction" not in (step.get("source") or "") for step in done["steps"])
    assert "search_workspace_wiki" not in fake.calls[0].tools
    assert "get_predictions" not in fake.calls[0].tools
    sys_content = fake.calls[0].messages[0].content
    assert "search_workspace_wiki" not in sys_content
    assert "not available to this account" in sys_content
    tool_msg_text = next(m.content for m in fake.calls[0].messages if getattr(m, "type", None) == "tool")
    for term in (
        "predicted_return",
        "implied_close",
        "beats_baseline",
        "baseline_return",
        "direction_accuracy",
        "gold_predictions",
        "gold_prediction_guesses",
        "gold_prediction_outcomes",
        "gold_prediction_backtests",
        "beats_always_up",
        "always_up_pct",
        '"forecasts"',
        '"model"',
    ):
        assert term not in tool_msg_text


@pytest.mark.parametrize("name", ["alice", "viewer"])
def test_us_chat_access_denied_before_context_or_writes(tmp_path, wh_root, config_root, models, name, monkeypatch):
    app = build_app(tmp_path, wh_root, config_root, models, auth="session")
    client = TestClient(app, headers=as_user(name))
    store = app.state.chat_store
    record = store.create_session(name, None, market="US")
    url = f"/api/chat/sessions/{record.id}"

    def unexpected_gate_call(*args):
        pytest.fail("Refused requests must not attempt to claim a session or join the queue")

    monkeypatch.setattr(app.state.run_gate, "claim_session", unexpected_gate_call)
    monkeypatch.setattr(app.state.run_gate, "try_join", unexpected_gate_call)
    denied = {"detail": "US stocks are not available to this account."}
    for response in (
        client.get("/api/chat/sessions", params={"market": "us"}),
        client.post("/api/chat/sessions", json={"market": "us", "context": {"kind": "funds"}}),
    ):
        assert (response.status_code, response.json()) == (403, denied)
    for response in (
        client.get(url),
        client.patch(url, json={"title": "Changed"}),
        client.request("DELETE", url, json={}),
        send(client, record.id, context={"kind": "stock", "symbol": "AAPL"}),
        send(client, "missing", context={"kind": "stock", "symbol": "AAPL"}),
    ):
        assert (response.status_code, response.json()) == (404, NO_CHAT)
    assert store.get_session(name, record.id) == record
    assert store.messages(name, record.id) == []


def test_invalid_market_is_422(chat):
    assert chat.get("/api/chat/sessions", params={"market": "gb"}).status_code == 422
    assert chat.post("/api/chat/sessions", json={"market": "gb"}).status_code == 422


@pytest.mark.parametrize("context, detail", [
    ({"kind": "funds"}, None),
    ({"kind": "stock", "symbol": "AAPL"}, "FinAiMine doesn't track AAPL."),
    ({"kind": "stock", "symbol": "RELIANCE"}, "FinAiMine doesn't track RELIANCE."),
])
def test_us_context_validation_precedes_the_claim(chat, app, context, detail):
    sid = new_session(chat, market="us")["id"]
    gate = app.state.run_gate
    assert gate.claim_session(sid)
    try:
        for response in (
            chat.post("/api/chat/sessions", json={"market": "us", "context": context}),
            send(chat, sid, context=context),
        ):
            assert response.status_code == 422
            if detail is not None:
                assert response.json() == {"detail": detail}
        assert not gate.claim_session(sid)
    finally:
        gate.release_session(sid)
    assert app.state.chat_store.messages("dev", sid) == []


def test_stored_market_reaches_runner_and_internal_flag_stays_private(chat, app, monkeypatch):
    india = new_session(chat)
    us = new_session(chat, market="us")
    assert india["market"] == "in"
    assert us["market"] == "us" and us["created_at"].endswith("+05:30")
    assert chat.get("/api/chat/sessions").json()["sessions"] == [india]
    assert chat.get("/api/chat/sessions", params={"market": "us"}).json()["sessions"] == [us]

    requests = []
    original_run = TurnRunner.run

    def capture(self, request, ticket):
        requests.append(request)
        return original_run(self, request, ticket)

    monkeypatch.setattr(TurnRunner, "run", capture)
    assert send(chat, us["id"], market="in").status_code == 422
    response = send(chat, us["id"])
    assert response.status_code == 200
    assert len(requests) == 1
    assert requests[0].market == "US" and requests[0].us_access is True
    assert TurnRequest("dev", us["id"], "Hi", None, "admin", True).us_access is False
    events = parse_sse(response.text)
    assert dict(events)["done"]["message"]["cross_country"] is False
    assert "uses_us" not in response.text

    execute_admitted = TurnRunner._execute_admitted

    async def mark_comparison(self, request, message_id, state):
        state.cross_country = True
        state.uses_us = True
        async for event in execute_admitted(self, request, message_id, state):
            yield event

    monkeypatch.setattr(TurnRunner, "_execute_admitted", mark_comparison)
    comparison = send(chat, us["id"])
    assert comparison.status_code == 200
    done = dict(parse_sse(comparison.text))["done"]["message"]
    assert done["cross_country"] is True
    assert "uses_us" not in comparison.text
    saved = app.state.chat_store.messages("dev", us["id"])[-1]
    assert saved.cross_country is True and saved.uses_us is True
    detail = chat.get(f"/api/chat/sessions/{us['id']}")
    assert detail.json()["messages"][-1] == done
    assert "uses_us" not in detail.text


def test_a_viewer_gets_a_daily_number_of_questions_and_other_roles_any_number(tmp_path, wh_root, config_root, models):
    app = build_app(tmp_path, wh_root, config_root, models, auth="session", CHAT_VIEWER_DAILY_LIMIT="2",
                    CHAT_MAX_QUEUE="0")
    client = TestClient(app)

    def ask(name: str, sid: str):
        return client.post(f"/api/chat/sessions/{sid}/messages", json={"text": "hi"}, headers=as_user(name))

    def new_chat(name: str) -> str:
        return client.post("/api/chat/sessions", json={}, headers=as_user(name)).json()["id"]

    first, second = new_chat("viewer"), new_chat("viewer")
    assert [ask("viewer", first).status_code, ask("viewer", second).status_code] == [200, 200]
    for _ in range(2):  # 429 again, never 409: the refusal gives the chat and the only place back
        refused = ask("viewer", first)
        assert refused.status_code == 429
        assert refused.json() == {"detail": "You've asked today's 2 questions. You can ask again after midnight, India time."}
    assert len(client.get(f"/api/chat/sessions/{first}", headers=as_user("viewer")).json()["messages"]) == 2

    alice = new_chat("alice")
    assert [ask("alice", alice).status_code for _ in range(3)] == [200, 200, 200]


def test_a_refused_question_does_not_count(tmp_path, wh_root, config_root, models):
    app = build_app(tmp_path, wh_root, config_root, models, auth="session", CHAT_VIEWER_DAILY_LIMIT="1",
                    CHAT_MAX_QUEUE="0")
    client = TestClient(app)
    viewer = as_user("viewer")
    sid = client.post("/api/chat/sessions", json={}, headers=viewer).json()["id"]
    url = f"/api/chat/sessions/{sid}/messages"

    held = app.state.run_gate.try_join()
    assert client.post(url, json={"text": "hi"}, headers=viewer).json() == FULL
    held.release()
    assert app.state.run_gate.claim_session(sid)
    assert client.post(url, json={"text": "hi"}, headers=viewer).json() == BUSY
    app.state.run_gate.release_session(sid)
    assert client.post(url, json={"text": "hi"}, headers=viewer).status_code == 200


def test_zero_means_no_daily_limit(tmp_path, wh_root, config_root, models):
    client = TestClient(build_app(tmp_path, wh_root, config_root, models, auth="session", CHAT_VIEWER_DAILY_LIMIT="0"))
    viewer = as_user("viewer")
    sid = client.post("/api/chat/sessions", json={}, headers=viewer).json()["id"]
    for _ in range(3):
        assert client.post(f"/api/chat/sessions/{sid}/messages", json={"text": "hi"}, headers=viewer).status_code == 200


def test_a_viewer_has_one_waiting_question_and_other_roles_any_number(tmp_path, wh_root, config_root, models):
    app = build_app(tmp_path, wh_root, config_root, models, auth="session", CHAT_MAX_CONCURRENT_RUNS="1",
                    CHAT_MAX_QUEUE="8", CHAT_VIEWER_DAILY_LIMIT="2")
    gate = app.state.run_gate

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as client:

            async def new_chat(name: str) -> str:
                return (await client.post("/api/chat/sessions", json={}, headers=as_user(name))).json()["id"]

            def ask(name: str, sid: str):
                return client.post(f"/api/chat/sessions/{sid}/messages", json={"text": "hi"}, headers=as_user(name))

            async def waiting(count: int) -> None:
                async with asyncio.timeout(10):
                    while len(gate._waiting) < count:
                        await asyncio.sleep(0.01)

            first, second = await new_chat("viewer"), await new_chat("viewer")
            readers = [await new_chat("alice"), await new_chat("alice")]
            held = gate.try_join()
            tasks = [asyncio.create_task(ask("viewer", first))]
            await waiting(1)
            for _ in range(2):  # 429 again, never 409: the refusal gives the chat back
                refused = await ask("viewer", second)
                assert refused.status_code == 429
                assert refused.json() == {"detail": "You already have a question waiting. Ask again once it's being answered."}
            assert (await ask("viewer", first)).json() == BUSY  # the same chat keeps its own message
            for number, sid in enumerate(readers, 2):
                tasks.append(asyncio.create_task(ask("alice", sid)))
                await waiting(number)
            held.release()
            async with asyncio.timeout(20):
                assert [(await task).status_code for task in tasks] == [200, 200, 200]
                assert (await ask("viewer", second)).status_code == 200  # the refusals didn't use up the day's two

    asyncio.run(asyncio.wait_for(scenario(), 30))  # without the rule the second question waits for ever
