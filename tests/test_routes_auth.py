import re

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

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


def all_routes(routes) -> list:
    """Every route with a path, looking inside included routers (newer FastAPI keeps them as lazy wrappers)."""
    found = []
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is not None:
            found.extend(all_routes(inner.routes))
        elif hasattr(route, "path"):
            found.append(route)
    return found


def normalise(path: str) -> str:
    return re.sub(r"\{(\w+):\w+\}", r"{\1}", path)


def walked_endpoints(app) -> set[tuple[str, str]]:
    """(method, path) of every HTTP endpoint the app mounts, whatever it is mounted by."""
    return {
        (method, normalise(route.path))
        for route in all_routes(app.routes)
        for method in (getattr(route, "methods", None) or ())
        if method != "HEAD"
    }


def documented_endpoints(app) -> set[tuple[str, str]]:
    """(method, path) pairs from the public OpenAPI document."""
    return {
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        for method in operations
    }


def request_endpoint(client: TestClient, method: str, path: str):
    body = {"json": {}} if method in WRITE_METHODS else {}
    return client.request(method, fill_path(path), **body)


def test_every_api_route_requires_sign_in(session_client, client):
    # `client` is the dev-mode app: only dev mode serves /openapi.json, the public list of routes.
    documented = documented_endpoints(client.app) - {("GET", "/api/health")}
    walked = walked_endpoints(session_client.app) - {("GET", "/api/health")}
    # A route hidden from the schema, or mounted with an include-time prefix, must not escape this test.
    assert walked == documented
    assert len(documented) >= 15
    assert not any(path.startswith("/api/dashboard") for _, path in documented)
    assert ("PUT", "/api/me/state/{key}") in documented

    session_client.cookies.set("finaimine_session", "stale")  # a cookie the workspace answers 401 for
    for method, path in sorted(documented):
        resp = request_endpoint(session_client, method, path)
        assert resp.status_code == 401, f"{method} {path} answered {resp.status_code}"
        assert resp.json() == {"detail": "login required"}


def test_only_the_health_check_answers_without_sign_in(session_client):
    session_client.cookies.set("finaimine_session", "stale")
    answering = set()
    for method, path in sorted(walked_endpoints(session_client.app)):
        if request_endpoint(session_client, method, path).status_code != 401:
            answering.add(path)
    assert answering == {"/api/health"}
    for path in ("/docs", "/redoc", "/openapi.json", "/"):
        assert session_client.get(path).status_code == 404, path


def test_docs_are_served_in_dev_mode_only(client, session_client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    assert session_client.get("/docs").status_code == 404


def test_the_old_surface_is_gone(session_client):
    assert session_client.get("/api/dashboard").status_code == 404
    assert session_client.get("/").status_code == 404
    assert session_client.get("/api/health").json() == {"status": "healthy"}


def ws_headers(cookie: str | None = None, origin: str | None = None) -> dict[str, str]:
    headers = {}
    if cookie is not None:
        headers["Cookie"] = f"finaimine_session={cookie}"
    if origin is not None:
        headers["Origin"] = origin
    return headers


def ws_close(client: TestClient, headers: dict[str, str]) -> tuple[int, str | None]:
    """Connect, try to chat and wait for the server to hang up; return (code, reason)."""
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/ws/chat", headers=headers) as ws:
            ws.send_json({"message": "hi"})
            ws.receive_json()
    return closed.value.code, closed.value.reason


def test_ws_chat_requires_sign_in(session_client):
    assert ws_close(session_client, ws_headers())[0] == 1008


def test_ws_chat_bad_cookie_is_1008(session_client):
    assert ws_close(session_client, ws_headers(cookie="bad"))[0] == 1008


def test_ws_chat_foreign_origin_is_1008_even_with_a_good_cookie(session_client):
    assert ws_close(session_client, ws_headers(cookie="good", origin=FOREIGN_ORIGIN))[0] == 1008


def test_ws_chat_good_cookie_and_ui_origin_closes_1013(session_client):
    assert ws_close(session_client, ws_headers(cookie="good", origin=UI_ORIGIN)) == (
        1013,
        "The assistant is being rebuilt.",
    )


def test_ws_chat_good_cookie_from_its_own_origin_closes_1013(session_client):
    assert ws_close(session_client, ws_headers(cookie="good", origin="http://testserver")) == (
        1013,
        "The assistant is being rebuilt.",
    )


def test_ws_chat_without_an_origin_header_closes_1013(session_client):
    # Only browsers can ride a user's cookie cross-site, and they always send Origin.
    assert ws_close(session_client, ws_headers(cookie="good")) == (
        1013,
        "The assistant is being rebuilt.",
    )


def test_ws_chat_workspace_down_is_1011(session_client):
    assert ws_close(session_client, ws_headers(cookie="boom", origin=UI_ORIGIN))[0] == 1011


def test_ws_chat_dev_mode_closes_1013(client):
    assert ws_close(client, ws_headers()) == (1013, "The assistant is being rebuilt.")


def test_ws_chat_dev_mode_still_checks_the_origin(client):
    assert ws_close(client, ws_headers(origin=FOREIGN_ORIGIN))[0] == 1008


# ---- every cookie-authenticated write: JSON only, from an allowed Origin ------------------

JSON_WRITES = [
    ("PUT", "/api/me/state/prefs", b'{"value": ["A"], "version": 0}'),
    ("POST", "/api/chat", b'{"message": "hi"}'),
    ("POST", "/api/stocks/RELIANCE/chat", b'{"message": "hi"}'),
]
GOOD = {"Cookie": "finaimine_session=good"}


def write(client: TestClient, method: str, path: str, body: bytes, headers: dict[str, str]) -> httpx.Response:
    request = client.build_request(method, path, content=body, headers=headers)
    request.headers.pop("content-type", None)
    for name, value in headers.items():
        request.headers[name] = value
    return client.send(request)


@pytest.mark.parametrize(("method", "path", "body"), JSON_WRITES)
def test_write_without_a_content_type_is_415(session_client, method, path, body):
    response = write(session_client, method, path, body, GOOD)
    assert response.status_code == 415 and response.json() == {"detail": "Send JSON."}


@pytest.mark.parametrize(("method", "path", "body"), JSON_WRITES)
def test_plain_text_write_is_415(session_client, method, path, body):
    response = write(session_client, method, path, body, {**GOOD, "Content-Type": "text/plain"})
    assert response.status_code == 415 and response.json() == {"detail": "Send JSON."}


@pytest.mark.parametrize(("method", "path", "body"), JSON_WRITES)
def test_write_from_a_foreign_origin_is_403(session_client, method, path, body):
    headers = {**GOOD, "Content-Type": "application/json", "Origin": FOREIGN_ORIGIN}
    response = write(session_client, method, path, body, headers)
    assert response.status_code == 403 and response.json() == {"detail": "Origin not allowed."}


@pytest.mark.parametrize(("method", "path", "body"), JSON_WRITES)
def test_sign_in_is_checked_before_the_write_rules(session_client, method, path, body):
    headers = {"Content-Type": "text/plain", "Origin": FOREIGN_ORIGIN}
    assert write(session_client, method, path, body, headers).status_code == 401


@pytest.mark.parametrize(
    ("method", "path", "body", "expected_status"),
    [
        ("PUT", "/api/me/state/prefs", b'{"value": ["A"], "version": 0}', 200),
        ("POST", "/api/chat", b'{"message": "hi"}', 503),
        ("POST", "/api/stocks/RELIANCE/chat", b'{"message": "hi"}', 503),
    ],
)
def test_json_write_from_the_ui_origin_is_served(session_client, method, path, body, expected_status):
    headers = {**GOOD, "Content-Type": "application/json", "Origin": UI_ORIGIN}
    response = write(session_client, method, path, body, headers)
    assert response.status_code == expected_status
    if expected_status == 503:
        assert response.json() == {"detail": "The assistant is being rebuilt."}
