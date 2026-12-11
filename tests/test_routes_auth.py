import re

import httpx
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.routes_chat as routes_chat
from config.settings import load_settings
from core.auth import SessionChecker
from main import create_app

UI_ORIGIN = "http://casaos.local:5173"
FOREIGN_ORIGIN = "http://evil.example"
WORKSPACE = "http://workspace.test:8090"

PATH_PARAMS = {"symbol": "RELIANCE", "ticker": "RELIANCE", "code": "120716", "key": "prefs"}
WRITE_METHODS = {"POST", "PUT", "PATCH"}


def whoami(request: httpx.Request) -> httpx.Response:
    cookie = request.headers.get("cookie", "")
    if cookie == "finaimine_session=good":
        return httpx.Response(200, json={"user": "alex", "role": "reader"})
    if cookie == "finaimine_session=boom":
        return httpx.Response(500, json={"detail": "boom"})
    return httpx.Response(401, json={"detail": "login required"})


def build_client(wh_root, config_root, tmp_path, handler) -> TestClient:
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "session",
            "WORKSPACE_URL": WORKSPACE,
            "UI_ORIGINS": UI_ORIGIN,
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
        }
    )
    checker = SessionChecker(WORKSPACE, transport=httpx.MockTransport(handler))
    return TestClient(create_app(settings, session_checker=checker))


@pytest.fixture
def session_client(wh_root, config_root, tmp_path) -> TestClient:
    return build_client(wh_root, config_root, tmp_path, whoami)


def fill_path(path: str) -> str:
    def value(match: re.Match) -> str:
        name = match.group(1)
        assert name in PATH_PARAMS, f"{path} has a path parameter {name!r} this test can't fill"
        return PATH_PARAMS[name]

    return re.sub(r"\{(\w+)(?::\w+)?\}", value, path)


def api_routes(routes) -> list[APIRoute]:
    """Every APIRoute, looking inside included routers (newer FastAPI keeps them as lazy wrappers)."""
    found = []
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is not None:
            found.extend(api_routes(inner.routes))
        elif isinstance(route, APIRoute):
            found.append(route)
    return found


def test_every_api_route_requires_sign_in(session_client):
    routes = [
        route
        for route in api_routes(session_client.app.routes)
        if route.path.startswith("/api") and route.path != "/api/health"
    ]
    paths = {route.path for route in routes}
    assert len(routes) >= 15
    assert "/api/dashboard" not in paths
    assert any(route.path.startswith("/api/me/state/") and "PUT" in route.methods for route in routes)
    assert {"/api/me", "/api/stocks", "/api/chat", "/api/stocks/{ticker}/chat"} <= paths

    session_client.cookies.set("finaimine_session", "stale")  # a cookie the workspace answers 401 for
    for route in routes:
        method = sorted(route.methods)[0]
        body = {"json": {}} if method in WRITE_METHODS else {}
        resp = session_client.request(method, fill_path(route.path), **body)
        assert resp.status_code == 401, f"{method} {route.path} answered {resp.status_code}"
        assert resp.json() == {"detail": "login required"}


def test_the_old_surface_is_gone(session_client):
    assert session_client.get("/api/dashboard").status_code == 404
    assert session_client.get("/").status_code == 404
    assert session_client.get("/api/health").json() == {"status": "healthy"}


@pytest.fixture
def stub_agent(monkeypatch):
    async def fake_execute_chat(message, ticker, snapshot):
        return f"echo: {message}"

    monkeypatch.setattr(routes_chat, "execute_chat", fake_execute_chat)


def ws_headers(cookie: str | None = None, origin: str | None = None) -> dict[str, str]:
    headers = {}
    if cookie is not None:
        headers["Cookie"] = f"finaimine_session={cookie}"
    if origin is not None:
        headers["Origin"] = origin
    return headers


def close_code(client: TestClient, headers: dict[str, str]) -> int:
    """Connect and wait for the server to hang up; the close code says why."""
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/ws/chat", headers=headers) as ws:
            ws.receive_json()
    return closed.value.code


def chat_once(client: TestClient, headers: dict[str, str]) -> dict:
    with client.websocket_connect("/ws/chat", headers=headers) as ws:
        ws.send_json({"message": "hi"})
        frame = ws.receive_json()
        while not frame["done"]:
            frame = ws.receive_json()
        return frame


def test_ws_chat_requires_sign_in(session_client, stub_agent):
    assert close_code(session_client, ws_headers()) == 1008


def test_ws_chat_bad_cookie_is_1008(session_client, stub_agent):
    assert close_code(session_client, ws_headers(cookie="bad")) == 1008


def test_ws_chat_foreign_origin_is_1008_even_with_a_good_cookie(session_client, stub_agent):
    assert close_code(session_client, ws_headers(cookie="good", origin=FOREIGN_ORIGIN)) == 1008


def test_ws_chat_good_cookie_and_ui_origin_is_accepted(session_client, stub_agent):
    frame = chat_once(session_client, ws_headers(cookie="good", origin=UI_ORIGIN))
    assert frame["full_response"] == "echo: hi"


def test_ws_chat_good_cookie_from_its_own_origin_is_accepted(session_client, stub_agent):
    frame = chat_once(session_client, ws_headers(cookie="good", origin="http://testserver"))
    assert frame["full_response"] == "echo: hi"


def test_ws_chat_without_an_origin_header_is_accepted(session_client, stub_agent):
    # Only browsers can ride a user's cookie cross-site, and they always send Origin.
    frame = chat_once(session_client, ws_headers(cookie="good"))
    assert frame["full_response"] == "echo: hi"


def test_ws_chat_workspace_down_is_1011(session_client, stub_agent):
    assert close_code(session_client, ws_headers(cookie="boom", origin=UI_ORIGIN)) == 1011


def test_ws_chat_dev_mode_is_accepted(client, stub_agent):
    frame = chat_once(client, ws_headers())
    assert frame["full_response"] == "echo: hi"


def test_ws_chat_dev_mode_still_checks_the_origin(client, stub_agent):
    assert close_code(client, ws_headers(origin=FOREIGN_ORIGIN)) == 1008
