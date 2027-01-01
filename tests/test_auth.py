import hashlib

import httpx
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from api.deps import current_user
from config.settings import load_settings
from core.auth import SessionChecker, User, WorkspaceUnavailable
from main import create_app

UI_ORIGIN = "http://casaos.local:5173"
WORKSPACE = "http://workspace.test:8090"


class FakeWorkspace:
    """An httpx.MockTransport handler that counts calls and answers by cookie value."""

    def __init__(self) -> None:
        self.calls = 0
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        self.requests.append(request)
        cookie = request.headers.get("cookie", "")
        if cookie == "finaimine_ui_session=good":
            return httpx.Response(200, json={"user": "alex", "role": "reader"})
        if cookie == "finaimine_ui_session=viewer-off":
            return httpx.Response(200, json={"user": "val", "role": "viewer", "predictions": False})
        if cookie == "finaimine_ui_session=viewer-on":
            return httpx.Response(200, json={"user": "val", "role": "viewer", "predictions": True})
        if cookie == "finaimine_ui_session=viewer-old":
            return httpx.Response(200, json={"user": "val", "role": "viewer"})
        if cookie == "finaimine_ui_session=viewer-bad-pred":
            return httpx.Response(200, json={"user": "val", "role": "viewer", "predictions": "true"})
        if cookie == "finaimine_ui_session=reader-off":
            return httpx.Response(200, json={"user": "alex", "role": "reader", "predictions": False})
        if cookie == "finaimine_ui_session=reader-on":
            return httpx.Response(200, json={"user": "alex", "role": "reader", "predictions": True})
        if cookie == "finaimine_ui_session=bad":
            return httpx.Response(401, json={"detail": "login required"})
        if cookie == "finaimine_ui_session=redirect":
            return httpx.Response(302, headers={"location": "/login"})
        if cookie == "finaimine_ui_session=weird-role":
            return httpx.Response(200, json={"user": "alex", "role": "superuser"})
        if cookie == "finaimine_ui_session=list-role":
            return httpx.Response(200, json={"user": "alex", "role": ["viewer"]})
        if cookie == "finaimine_ui_session=not-an-object":
            return httpx.Response(200, json=["alex", "reader"])
        if cookie == "finaimine_ui_session=bad-json":
            return httpx.Response(200, content=b"<html>not json</html>")
        return httpx.Response(500, json={"detail": "boom"})


@pytest.fixture
def workspace() -> FakeWorkspace:
    return FakeWorkspace()


WHO = "/who"


def with_who(app: FastAPI) -> TestClient:
    """A client for ``app`` plus a route, this file's own, that answers with the signed-in user."""

    @app.get(WHO)
    def who(user: User = Depends(current_user)) -> dict:
        return {"username": user.username, "role": user.role, "predictions": user.predictions}

    return TestClient(app)


@pytest.fixture
def checker(workspace) -> SessionChecker:
    return SessionChecker(WORKSPACE, transport=workspace.transport)


@pytest.fixture
def session_client(wh_root, config_root, tmp_path, checker) -> TestClient:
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
    return with_who(create_app(settings, session_checker=checker))


def test_user_with_good_cookie(session_client):
    session_client.cookies.set("finaimine_ui_session", "good")
    resp = session_client.get(WHO)
    assert resp.status_code == 200
    assert resp.json() == {"username": "alex", "role": "reader", "predictions": True}


@pytest.mark.parametrize(
    ("cookie", "expected"),
    [
        ("viewer-off", {"username": "val", "role": "viewer", "predictions": False}),
        ("viewer-on", {"username": "val", "role": "viewer", "predictions": True}),
        ("viewer-old", {"username": "val", "role": "viewer", "predictions": False}),
        ("viewer-bad-pred", {"username": "val", "role": "viewer", "predictions": False}),
        ("reader-off", {"username": "alex", "role": "reader", "predictions": False}),
        ("reader-on", {"username": "alex", "role": "reader", "predictions": True}),
    ],
)
def test_user_carries_the_predictions_flag(session_client, cookie, expected):
    session_client.cookies.set("finaimine_ui_session", cookie)
    resp = session_client.get(WHO)
    assert resp.status_code == 200
    assert resp.json() == expected


def test_user_requires_predictions_without_fail_open_default():
    with pytest.raises(TypeError):
        User("val", "viewer")  # type: ignore[call-arg]


@pytest.mark.parametrize("role", ["viewer", "reader", "writer", "contributor", "admin"])
@pytest.mark.parametrize("bad_predictions", [None, "true", "false", 1, 0, [], {}])
def test_non_bool_predictions_falls_back_to_role(role, bad_predictions):
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"user": "u", "role": role, "predictions": bad_predictions})

    checker = SessionChecker(WORKSPACE, transport=httpx.MockTransport(handle))
    assert checker.check("tok") == User("u", role, role != "viewer")


def test_viewer_predictions_flag_is_preserved_in_cache(workspace):
    checker_user = SessionChecker(WORKSPACE, transport=workspace.transport)
    assert checker_user.check("viewer-off") == User("val", "viewer", False)
    assert checker_user.check("viewer-on") == User("val", "viewer", True)
    calls = workspace.calls
    assert checker_user.check("viewer-off") == User("val", "viewer", False)
    assert checker_user.check("viewer-on") == User("val", "viewer", True)
    assert workspace.calls == calls


def test_workspace_cookie_alone_is_rejected_and_ui_cookie_wins_when_both_present(session_client, workspace):
    session_client.cookies.set("finaimine_session", "good")
    resp = session_client.get(WHO)
    assert resp.status_code == 401
    assert workspace.calls == 0

    # Invalid UI cookie + valid workspace cookie -> 401 (no permissive fallback).
    session_client.cookies.set("finaimine_ui_session", "bad")
    assert session_client.get(WHO).status_code == 401
    assert workspace.calls == 1
    assert workspace.requests[0].headers["cookie"] == "finaimine_ui_session=bad"

    # Valid UI cookie + workspace cookie -> authenticates strictly from UI cookie.
    session_client.cookies.set("finaimine_ui_session", "good")
    ok = session_client.get(WHO)
    assert ok.status_code == 200
    assert ok.json() == {"username": "alex", "role": "reader", "predictions": True}
    assert workspace.requests[-1].headers["cookie"] == "finaimine_ui_session=good"
    assert workspace.requests[-1].headers["x-finaimine-session-scope"] == "ui"


def test_no_cookie_is_401(session_client, workspace):
    resp = session_client.get(WHO)
    assert resp.status_code == 401
    assert resp.json() == {"detail": "login required"}
    assert workspace.calls == 0


def test_bad_cookie_is_401_and_cached(session_client, workspace):
    session_client.cookies.set("finaimine_ui_session", "bad")
    assert session_client.get(WHO).status_code == 401
    assert session_client.get(WHO).status_code == 401
    assert workspace.calls == 1


def test_workspace_down_is_503_and_not_cached(session_client, workspace):
    session_client.cookies.set("finaimine_ui_session", "boom")
    for _ in range(2):
        resp = session_client.get(WHO)
        assert resp.status_code == 503
        assert resp.json() == {"detail": "Can't check your sign-in right now."}
    assert workspace.calls == 2


def test_dev_mode_is_admin(settings):
    resp = with_who(create_app(settings)).get(WHO)
    assert resp.status_code == 200
    assert resp.json() == {"username": "dev", "role": "admin", "predictions": True}


def test_cache_key_is_not_the_cookie(checker):
    assert checker.check("good") == User("alex", "reader", True)
    assert list(checker._cache) == [hashlib.sha256(b"good").hexdigest()]


def test_cookie_goes_only_in_the_cookie_header(checker, workspace):
    checker.check("good")
    request = workspace.requests[0]
    assert str(request.url) == f"{WORKSPACE}/ui/whoami"
    assert request.headers["cookie"] == "finaimine_ui_session=good"
    assert request.headers["x-finaimine-session-scope"] == "ui"


HOSTILE_COOKIE_HEADERS = [
    pytest.param(b"finaimine_ui_session=\xff", id="non-ascii-bytes"),
    pytest.param(b'finaimine_ui_session="\377"', id="quoted-octal-non-ascii"),
    pytest.param(b"finaimine_ui_session=abc\r\nX-Evil: 1", id="raw-crlf"),
    pytest.param(b'finaimine_ui_session="abc\015\012X-Evil: 1"', id="quoted-octal-crlf"),
    pytest.param(b'finaimine_ui_session="abc\073 other=1"', id="quoted-octal-semicolon"),
    pytest.param(b"finaimine_ui_session=" + b"a" * 5000, id="over-long"),
]


@pytest.mark.parametrize("header", HOSTILE_COOKIE_HEADERS)
def test_malformed_cookie_is_401_without_asking_the_workspace(session_client, workspace, header):
    resp = session_client.get(WHO, headers={"Cookie": header})
    assert resp.status_code == 401
    assert resp.json() == {"detail": "login required"}
    assert workspace.calls == 0
    assert not session_client.app.state.session_checker._cache


def test_checker_rejects_anything_but_a_session_token(checker, workspace):
    for cookie in ["a;b", "a b", "a\r\nb", "caf\u00e9", '"quoted"', "x" * 4097]:
        assert checker.check(cookie) is None
    assert workspace.calls == 0
    assert not checker._cache


def test_signed_token_shaped_cookie_is_accepted(workspace):
    token = "eyJ1c2VyIjoiYWxleCJ9.aGVsbG8.c2ln-_x=="
    checker = SessionChecker(WORKSPACE, transport=workspace.transport)
    with pytest.raises(WorkspaceUnavailable):  # fake answers 500 for unknown cookies: it was asked
        checker.check(token)
    assert workspace.calls == 1


def test_missing_or_empty_cookie_makes_no_request(checker, workspace):
    assert checker.check(None) is None
    assert checker.check("") is None
    assert workspace.calls == 0


def test_set_cookie_from_the_workspace_is_never_kept():
    def refresh(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"user": "alex", "role": "reader"},
            headers={"Set-Cookie": "finaimine_ui_session=REFRESHED; Path=/; Max-Age=604800"},
        )

    checker = SessionChecker(WORKSPACE, transport=httpx.MockTransport(refresh))
    assert checker.check("good") == User("alex", "reader", True)
    assert len(checker._client.cookies.jar) == 0


def test_empty_username_is_unavailable():
    def empty(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"user": "", "role": "reader"})

    checker = SessionChecker(WORKSPACE, transport=httpx.MockTransport(empty))
    with pytest.raises(WorkspaceUnavailable):
        checker.check("good")


def test_close_closes_the_client(checker):
    checker.close()
    assert checker._client.is_closed


def test_503_cause_is_logged_without_the_cookie(session_client, caplog):
    session_client.cookies.set("finaimine_ui_session", "boom")
    with caplog.at_level("WARNING", logger="api.deps"):
        assert session_client.get(WHO).status_code == 503
    assert "workspace answered 500" in caplog.text
    assert "boom" not in caplog.text.replace("workspace answered 500", "")


def test_valid_session_is_cached_until_ttl_expires(workspace):
    now = [0.0]
    checker = SessionChecker(WORKSPACE, transport=workspace.transport, ttl_s=30.0, clock=lambda: now[0])
    assert checker.check("good") == User("alex", "reader", True)
    now[0] = 29.0
    assert checker.check("good") == User("alex", "reader", True)
    assert workspace.calls == 1
    now[0] = 31.0
    assert checker.check("good") == User("alex", "reader", True)
    assert workspace.calls == 2


def test_unauthenticated_answer_is_cached_until_ttl_expires(workspace):
    now = [0.0]
    checker = SessionChecker(WORKSPACE, transport=workspace.transport, ttl_s=30.0, clock=lambda: now[0])
    assert checker.check("bad") is None
    now[0] = 29.0
    assert checker.check("bad") is None
    assert workspace.calls == 1
    now[0] = 31.0
    assert checker.check("bad") is None
    assert workspace.calls == 2


@pytest.mark.parametrize("cookie", ["boom", "redirect", "weird-role", "list-role", "not-an-object", "bad-json"])
def test_unexpected_answers_raise_and_are_not_cached(checker, workspace, cookie):
    for _ in range(2):
        with pytest.raises(WorkspaceUnavailable):
            checker.check(cookie)
    assert workspace.calls == 2
    assert not checker._cache


def test_transport_error_raises_workspace_unavailable():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    checker = SessionChecker(WORKSPACE, transport=httpx.MockTransport(refuse))
    with pytest.raises(WorkspaceUnavailable):
        checker.check("good")


def test_cache_is_bounded(workspace):
    checker = SessionChecker(WORKSPACE, transport=workspace.transport, max_entries=3)
    for i in range(10):
        checker._store(f"cookie-{i}", None)
    assert len(checker._cache) == 3


def test_default_cache_cap_is_4096(workspace):
    checker = SessionChecker(WORKSPACE, transport=workspace.transport)
    for i in range(4096 + 50):
        checker._store(f"cookie-{i}", None)
    assert len(checker._cache) == 4096


def test_expired_entries_are_pruned_on_insert(workspace):
    now = [0.0]
    checker = SessionChecker(WORKSPACE, transport=workspace.transport, ttl_s=30.0, clock=lambda: now[0])
    checker.check("good")
    now[0] = 100.0
    checker.check("bad")
    assert len(checker._cache) == 1


def test_oldest_entry_is_dropped_first(workspace):
    checker = SessionChecker(WORKSPACE, transport=workspace.transport, max_entries=2)
    checker.check("good")
    checker.check("bad")
    checker.check("good")  # cache hit, no change in order
    checker._store("third", None)
    assert len(checker._cache) == 2
    calls = workspace.calls
    checker.check("bad")
    assert workspace.calls == calls  # "bad" survived
    checker.check("good")
    assert workspace.calls == calls + 1  # "good", the oldest, was dropped


def test_session_mode_builds_a_checker_when_none_is_injected(wh_root, config_root, tmp_path):
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "session",
            "WORKSPACE_URL": WORKSPACE,
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
            "CHAT_DB_PATH": str(tmp_path / "chat.db"),
            "CHAT_WARMUP": "false",
        }
    )
    app = create_app(settings)
    assert isinstance(app.state.session_checker, SessionChecker)


def test_cors_allows_ui_origin_with_credentials(session_client):
    ok = session_client.options(
        WHO, headers={"Origin": UI_ORIGIN, "Access-Control-Request-Method": "GET"}
    )
    assert ok.headers["access-control-allow-origin"] == UI_ORIGIN
    assert ok.headers["access-control-allow-credentials"] == "true"

    evil = session_client.options(
        WHO, headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"}
    )
    assert "access-control-allow-origin" not in evil.headers

    session_client.cookies.set("finaimine_ui_session", "good")
    simple = session_client.get(WHO, headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in simple.headers
