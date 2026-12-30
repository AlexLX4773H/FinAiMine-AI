import re

import httpx
import pytest
from fastapi.testclient import TestClient

from config.settings import load_settings
from core.auth import SessionChecker
from main import create_app

UI_ORIGIN = "http://casaos.local:5173"
FOREIGN_ORIGIN = "http://evil.example"
WORKSPACE = "http://workspace.test:8090"

PATH_PARAMS = {"symbol": "RELIANCE", "ticker": "RELIANCE", "code": "120716", "key": "prefs", "session_id": "abc"}
WRITE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def whoami(request: httpx.Request) -> httpx.Response:
    cookie = request.headers.get("cookie", "")
    if cookie == "finaimine_ui_session=good":
        return httpx.Response(200, json={"user": "alex", "role": "reader"})
    if cookie == "finaimine_ui_session=boom":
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
            "CHAT_DB_PATH": str(tmp_path / "chat.db"),
            "CHAT_WARMUP": "false",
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
    headers = {"X-FinAiMine-Session-Scope": "workspace"} if path.startswith("/api/workspace/") else {}
    return client.request(method, fill_path(path), headers=headers, **body)


def test_every_api_route_requires_sign_in(session_client, client):
    # `client` is the dev-mode app: only dev mode serves /openapi.json, the public list of routes.
    documented = documented_endpoints(client.app) - {("GET", "/api/health")}
    walked = walked_endpoints(session_client.app) - {("GET", "/api/health")}
    # A route hidden from the schema, or mounted with an include-time prefix, must not escape this test.
    assert walked == documented
    assert len(documented) >= 15
    assert not any(path.startswith("/api/dashboard") for _, path in documented)
    assert ("PUT", "/api/me/state/{key}") in documented
    # Every chat route, every write included, is in the walk below.
    assert {
        ("GET", "/api/chat/status"),
        ("GET", "/api/chat/sessions"),
        ("POST", "/api/chat/sessions"),
        ("GET", "/api/chat/sessions/{session_id}"),
        ("PATCH", "/api/chat/sessions/{session_id}"),
        ("DELETE", "/api/chat/sessions/{session_id}"),
        ("POST", "/api/chat/sessions/{session_id}/messages"),
    } <= documented
    assert not any(path in ("/api/chat", "/api/stocks/{ticker}/chat") for _, path in documented)

    session_client.cookies.set("finaimine_ui_session", "stale")  # a cookie the workspace answers 401 for
    for method, path in sorted(documented):
        resp = request_endpoint(session_client, method, path)
        assert resp.status_code == 401, f"{method} {path} answered {resp.status_code}"
        assert resp.json() == {"detail": "login required"}


def test_only_the_health_check_answers_without_sign_in(session_client):
    session_client.cookies.set("finaimine_ui_session", "stale")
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


# ---- every cookie-authenticated write: JSON only, from an allowed Origin ------------------

JSON_WRITES = [
    ("PUT", "/api/me/state/prefs", b'{"value": ["A"], "version": 0}'),
    ("POST", "/api/chat/sessions", b"{}"),
    ("PATCH", "/api/chat/sessions/abc", b'{"title": "Renamed"}'),
    ("DELETE", "/api/chat/sessions/abc", b"{}"),
    ("POST", "/api/chat/sessions/abc/messages", b'{"text": "hi"}'),
]
GOOD = {"Cookie": "finaimine_ui_session=good"}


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


@pytest.mark.parametrize(("method", "path", "body"), JSON_WRITES)
def test_write_with_stale_expected_user_is_412(session_client, method, path, body):
    headers = {
        **GOOD,
        "Content-Type": "application/json",
        "Origin": UI_ORIGIN,
        "X-FinAiMine-Expected-User": "someone-else",
    }
    response = write(session_client, method, path, body, headers)
    assert response.status_code == 412 and response.json() == {"detail": "Account changed in another tab."}


@pytest.mark.parametrize(
    ("method", "path", "body", "expected_status"),
    [
        ("PUT", "/api/me/state/prefs", b'{"value": ["A"], "version": 0}', 200),
        ("POST", "/api/chat/sessions", b"{}", 201),
        ("PATCH", "/api/chat/sessions/abc", b'{"title": "Renamed"}', 404),
        ("DELETE", "/api/chat/sessions/abc", b"{}", 404),
        ("POST", "/api/chat/sessions/abc/messages", b'{"text": "hi"}', 404),
    ],
)
def test_json_write_from_the_ui_origin_is_served(session_client, method, path, body, expected_status):
    headers = {**GOOD, "Content-Type": "application/json", "Origin": UI_ORIGIN}
    response = write(session_client, method, path, body, headers)
    assert response.status_code == expected_status
    if expected_status == 404:  # past the sign-in and Origin checks, then no such chat
        assert response.json() == {"detail": "No such chat."}


def test_every_protected_route_fails_closed_when_data_is_unreachable(wh_root, config_root, tmp_path, client, monkeypatch):
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    offline_client = build_client(wh_root, config_root, tmp_path, unreachable)
    offline_client.cookies.set("finaimine_ui_session", "good")
    offline_client.cookies.set("finaimine_session", "good")
    monkeypatch.setattr(httpx, "stream", lambda method, url, **kwargs: unreachable(httpx.Request(method, url)))

    health = offline_client.get("/api/health")
    assert health.status_code == 200 and health.json() == {"status": "healthy"}

    documented = documented_endpoints(client.app) - {("GET", "/api/health")}
    assert len(documented) >= 15
    for method, path in sorted(documented):
        resp = request_endpoint(offline_client, method, path)
        assert resp.status_code == 503, f"{method} {path} answered {resp.status_code}"
        assert resp.json() == {"detail": "Can't check your sign-in right now."}


def test_proxied_chat_and_state_writes_check_preserved_browser_origin(wh_root, config_root, tmp_path):
    ui_lan_origin = "http://192.168.1.30:5173"
    ai_lan_host = "192.168.1.20:8000"
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "session",
            "WORKSPACE_URL": "http://192.168.1.10:8090",
            "UI_ORIGINS": ui_lan_origin,
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
            "CHAT_DB_PATH": str(tmp_path / "chat.db"),
            "CHAT_WARMUP": "false",
        }
    )
    checker = SessionChecker("http://192.168.1.10:8090", transport=httpx.MockTransport(whoami))
    lan_client = TestClient(create_app(settings, session_checker=checker))

    for method, path, body, expected_status in [
        ("PUT", "/api/me/state/prefs", b'{"value": ["A"], "version": 0}', 200),
        ("POST", "/api/chat/sessions", b"{}", 201),
        ("PATCH", "/api/chat/sessions/abc", b'{"title": "Renamed"}', 404),
        ("DELETE", "/api/chat/sessions/abc", b"{}", 404),
        ("POST", "/api/chat/sessions/abc/messages", b'{"text": "hi"}', 404),
    ]:
        base_headers = {**GOOD, "Content-Type": "application/json", "Host": ai_lan_host}
        allowed = write(lan_client, method, path, body, {**base_headers, "Origin": ui_lan_origin})
        assert allowed.status_code == expected_status, (method, path, allowed.text)

        denied = write(lan_client, method, path, body, {**base_headers, "Origin": FOREIGN_ORIGIN})
        assert denied.status_code == 403 and denied.json() == {"detail": "Origin not allowed."}


def test_the_browser_may_send_every_header_the_dashboard_uses(session_client):
    """The dashboard is on another origin: a header missing from this list blocks its chats and saved settings."""
    asked = "content-type,x-finaimine-session-scope,x-finaimine-expected-user,x-finaimine-expected-account"
    response = session_client.options("/api/me/state/prefs", headers={
        "Origin": UI_ORIGIN, "Access-Control-Request-Method": "PUT", "Access-Control-Request-Headers": asked,
    })
    assert response.status_code == 200
    assert set(asked.split(",")) <= {name.strip().lower() for name in response.headers["access-control-allow-headers"].split(",")}


@pytest.mark.parametrize(("reported", "sent", "status"), [("one", "one", 200), ("one", "two", 412), (None, "two", 200)])
def test_a_recreated_account_of_the_same_name_is_refused(wh_root, config_root, tmp_path, reported, sent, status):
    body = {"user": "alex", "role": "reader"} | ({"account_id": reported} if reported else {})
    client = build_client(wh_root, config_root, tmp_path, lambda _: httpx.Response(200, json=body))
    client.cookies.set("finaimine_ui_session", "good")
    headers = {"Origin": UI_ORIGIN, "X-FinAiMine-Expected-User": "alex", "X-FinAiMine-Expected-Account": sent}
    assert client.get("/api/me/state/prefs", headers=headers).status_code == status
    saved = client.put("/api/me/state/prefs", headers=headers, json={"value": ["A"], "version": 0})
    assert saved.status_code == status


def test_saved_state_is_not_read_for_another_user(session_client):
    response = session_client.get("/api/me/state/prefs", headers={**GOOD, "X-FinAiMine-Expected-User": "bob"})
    assert response.status_code == 412
