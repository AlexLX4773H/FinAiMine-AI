import asyncio
import json
import sqlite3
import threading
from urllib.parse import quote

import httpx
import pytest
from fastapi.testclient import TestClient

from config.settings import load_settings
from core.auth import SessionChecker
from core.state_store import KEY_RE, StateStore, VersionConflict
from main import create_app

UI_ORIGIN = "http://casaos.local:5173"
OTHER_UI_ORIGIN = "https://ui.example.test"
WORKSPACE = "http://workspace.test:8090"
MAX_VALUE_BYTES = 256 * 1024
JSON = {"Content-Type": "application/json"}


def _whoami(request: httpx.Request) -> httpx.Response:
    cookie = request.headers.get("cookie", "")
    name = cookie.removeprefix("finaimine_ui_session=")
    if name in ("alice", "bob"):
        return httpx.Response(200, json={"user": name, "role": "reader"})
    return httpx.Response(401, json={"detail": "login required"})


@pytest.fixture
def state_path(tmp_path):
    return tmp_path / "state" / "user_state.db"


@pytest.fixture
def state_client(wh_root, config_root, state_path) -> TestClient:
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "session",
            "WORKSPACE_URL": WORKSPACE,
            "UI_ORIGINS": f"{UI_ORIGIN},{OTHER_UI_ORIGIN}",
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(state_path),
            "CHAT_DB_PATH": str(state_path.parent / "chat.db"),
            "CHAT_WARMUP": "false",
        }
    )
    checker = SessionChecker(WORKSPACE, transport=httpx.MockTransport(_whoami))
    client = TestClient(create_app(settings, session_checker=checker))
    client.cookies.set("finaimine_ui_session", "alice")
    return client


def _url(key: str) -> str:
    return f"/api/me/state/{quote(key, safe='')}"


def _put(client, key, value, version, **kwargs):
    headers = {**JSON, **kwargs.pop("headers", {})}
    return client.put(_url(key), json={"value": value, "version": version}, headers=headers, **kwargs)


def _raw_put(client, key, payload: dict, headers=None):
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return client.put(_url(key), content=body, headers={**JSON, **(headers or {})})


def _string_of_serialised_size(size: int, char: str = "a") -> str:
    """A string whose compact UTF-8 JSON form is exactly ``size`` bytes (two for the quotes)."""
    n = (size - 2) // len(char.encode("utf-8"))
    value = char * n
    assert len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) == size
    return value


# ---- the store -------------------------------------------------------------------------


def test_stale_put_on_a_second_store_raises_with_the_stored_value(state_path):
    state_path.parent.mkdir(parents=True)
    first, second = StateStore(state_path), StateStore(state_path)
    assert first.put("alice", "watchlist", ["RELIANCE"], 0) == 1
    with pytest.raises(VersionConflict) as exc:
        second.put("alice", "watchlist", ["TCS"], 0)
    assert exc.value.value == ["RELIANCE"]
    assert exc.value.version == 1
    assert second.get("alice", "watchlist") == (["RELIANCE"], 1)
    assert second.put("alice", "watchlist", ["TCS"], 1) == 2


def test_concurrent_first_puts_have_exactly_one_winner(state_path):
    state_path.parent.mkdir(parents=True)
    threads = 8
    stores = [StateStore(state_path) for _ in range(threads)]
    barrier = threading.Barrier(threads)
    outcomes: list[object] = [None] * threads

    def worker(i: int) -> None:
        barrier.wait()
        try:
            outcomes[i] = stores[i].put("alice", "watchlist", [f"T{i}"], 0)
        except VersionConflict as conflict:
            outcomes[i] = conflict
        except BaseException as exc:  # a lock timeout or the like must fail the test, not vanish in a thread
            outcomes[i] = exc

    workers = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()

    wins = [o for o in outcomes if o == 1]
    conflicts = [o for o in outcomes if isinstance(o, VersionConflict)]
    assert len(wins) == 1 and len(conflicts) == threads - 1
    winner = outcomes.index(1)
    assert stores[0].get("alice", "watchlist") == ([f"T{winner}"], 1)
    assert all(c.version == 1 and c.value == [f"T{winner}"] for c in conflicts)


def test_store_get_absent_and_stored_null(state_path):
    state_path.parent.mkdir(parents=True)
    store = StateStore(state_path)
    assert store.get("alice", "prefs") == (None, 0)
    assert store.put("alice", "prefs", None, 0) == 1
    assert store.get("alice", "prefs") == (None, 1)


def test_store_first_put_must_send_version_0(state_path):
    state_path.parent.mkdir(parents=True)
    store = StateStore(state_path)
    with pytest.raises(VersionConflict) as exc:
        store.put("alice", "prefs", {"a": 1}, 3)
    assert exc.value.value is None
    assert exc.value.version == 0


def test_key_regex():
    for good in ("watchlist", "layouts", "formulas", "prefs", "drawings:M&M", "drawings:BAJAJ-AUTO", "drawings:" + "A" * 20):
        assert KEY_RE.fullmatch(good), good
    for bad in ("", "drawings:", "drawings:a", "drawings:../x", "drawings:a/b", "drawings:" + "A" * 21, "other", "watchlist\n"):
        assert not KEY_RE.fullmatch(bad), bad


# ---- GET / PUT -------------------------------------------------------------------------


def test_get_empty_is_null_version_0(state_client):
    resp = state_client.get(_url("watchlist"))
    assert resp.status_code == 200
    assert resp.json() == {"key": "watchlist", "value": None, "version": 0}


def test_put_then_get_roundtrip(state_client):
    put = _put(state_client, "watchlist", ["RELIANCE"], 0)
    assert put.status_code == 200
    assert put.json() == {"key": "watchlist", "version": 1}
    got = state_client.get(_url("watchlist"))
    assert got.json() == {"key": "watchlist", "value": ["RELIANCE"], "version": 1}


def test_null_value_is_storable(state_client):
    assert _put(state_client, "prefs", None, 0).json() == {"key": "prefs", "version": 1}
    assert state_client.get(_url("prefs")).json() == {"key": "prefs", "value": None, "version": 1}


@pytest.mark.parametrize("key", ["drawings:M&M", "drawings:BAJAJ-AUTO"])
def test_drawings_keys_roundtrip_url_encoded(state_client, key):
    value = {"lines": [{"x": 1}]}
    assert _put(state_client, key, value, 0).json() == {"key": key, "version": 1}
    assert state_client.get(_url(key)).json() == {"key": key, "value": value, "version": 1}
    assert "%" in _url(key)


def test_stale_version_is_409_with_current(state_client):
    assert _put(state_client, "watchlist", ["A"], 0).status_code == 200
    resp = _put(state_client, "watchlist", ["B"], 0)
    assert resp.status_code == 409
    assert resp.json() == {"key": "watchlist", "value": ["A"], "version": 1}
    assert state_client.get(_url("watchlist")).json()["value"] == ["A"]


def test_users_are_isolated(state_client):
    assert _put(state_client, "watchlist", ["ALICE"], 0).status_code == 200
    state_client.cookies.set("finaimine_ui_session", "bob")
    assert state_client.get(_url("watchlist")).json() == {"key": "watchlist", "value": None, "version": 0}
    assert _put(state_client, "watchlist", ["BOB"], 0).json() == {"key": "watchlist", "version": 1}
    state_client.cookies.set("finaimine_ui_session", "alice")
    assert state_client.get(_url("watchlist")).json() == {"key": "watchlist", "value": ["ALICE"], "version": 1}


def test_both_routes_need_sign_in(state_client):
    state_client.cookies.clear()
    assert state_client.get(_url("watchlist")).status_code == 401
    assert _put(state_client, "watchlist", [], 0).status_code == 401


@pytest.mark.parametrize("key", ["drawings:../x", "drawings:a/b", "nope", "drawings:", "drawings:" + "A" * 21])
def test_bad_key_400_on_get_and_put(state_client, key):
    for resp in (state_client.get(_url(key)), _put(state_client, key, [], 0)):
        assert resp.status_code == 400
        assert resp.json() == {"detail": "Unknown state key."}


# ---- sizes and validation --------------------------------------------------------------


def test_exactly_256_kib_is_allowed_and_one_over_is_413(state_client):
    ok = _put(state_client, "layouts", _string_of_serialised_size(MAX_VALUE_BYTES), 0)
    assert ok.status_code == 200
    over = _put(state_client, "formulas", _string_of_serialised_size(MAX_VALUE_BYTES + 1), 0)
    assert over.status_code == 413
    assert over.json() == {"detail": "Saved state is too large."}
    assert state_client.get(_url("formulas")).json()["version"] == 0


def test_size_is_counted_in_utf8_bytes(state_client):
    ok = _raw_put(state_client, "layouts", {"value": _string_of_serialised_size(MAX_VALUE_BYTES, "é"), "version": 0})
    assert ok.status_code == 200
    over = _raw_put(state_client, "formulas", {"value": _string_of_serialised_size(MAX_VALUE_BYTES, "é") + "a", "version": 0})
    assert over.status_code == 413


def test_too_large_413(state_client):
    resp = _put(state_client, "watchlist", "x" * (MAX_VALUE_BYTES + 100), 0)
    assert resp.status_code == 413
    assert resp.json() == {"detail": "Saved state is too large."}


def test_content_length_over_512_kib_is_413_before_parsing(state_client):
    resp = state_client.put(_url("watchlist"), content=b"{" + b" " * (512 * 1024 + 1), headers=JSON)
    assert resp.status_code == 413


@pytest.mark.parametrize("version", [-1, "1", 1.5, True, None])
def test_version_must_be_a_non_negative_int(state_client, version):
    resp = _put(state_client, "watchlist", [1], version)
    assert resp.status_code == 422


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"value": 1}', b'{"version": 0}', b'{"value":1,"version":0,"x":1}', b'{"value": NaN, "version": 0}'])
def test_malformed_bodies_are_422(state_client, body):
    assert state_client.put(_url("watchlist"), content=body, headers=JSON).status_code == 422


# ---- CSRF guard (PUT only) -------------------------------------------------------------


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded", "application/jsonx", "text/json"])
def test_wrong_content_type_is_415(state_client, content_type):
    resp = state_client.put(
        _url("watchlist"), content=b'{"value":["A"],"version":0}', headers={"Content-Type": content_type}
    )
    assert resp.status_code == 415
    assert resp.json() == {"detail": "Send JSON."}
    assert state_client.get(_url("watchlist")).json()["version"] == 0


def test_missing_content_type_is_415(state_client):
    request = state_client.build_request("PUT", _url("watchlist"), content=b'{"value":1,"version":0}')
    request.headers.pop("content-type", None)
    assert state_client.send(request).status_code == 415


def test_json_content_type_with_parameters_is_fine(state_client):
    resp = state_client.put(
        _url("watchlist"),
        content=b'{"value":["A"],"version":0}',
        headers={"Content-Type": "Application/JSON; charset=utf-8"},
    )
    assert resp.status_code == 200


def test_foreign_origin_is_403(state_client):
    resp = _put(state_client, "watchlist", ["A"], 0, headers={"Origin": "http://evil.example"})
    assert resp.status_code == 403
    assert resp.json() == {"detail": "Origin not allowed."}
    assert state_client.get(_url("watchlist")).json()["version"] == 0


def test_null_origin_is_403(state_client):
    assert _put(state_client, "watchlist", ["A"], 0, headers={"Origin": "null"}).status_code == 403


def test_listed_origin_is_allowed(state_client):
    assert _put(state_client, "watchlist", ["A"], 0, headers={"Origin": UI_ORIGIN}).status_code == 200
    assert _put(state_client, "prefs", ["A"], 0, headers={"Origin": OTHER_UI_ORIGIN}).status_code == 200


def test_same_origin_is_allowed(state_client):
    assert _put(state_client, "watchlist", ["A"], 0, headers={"Origin": "http://testserver"}).status_code == 200


def test_no_origin_is_allowed(state_client):
    assert "origin" not in state_client.build_request("PUT", _url("watchlist")).headers
    assert _put(state_client, "watchlist", ["A"], 0).status_code == 200


def test_csrf_checks_run_before_the_body_is_read(state_client):
    huge_bad = b"x" * (512 * 1024 + 10)
    resp = state_client.put(_url("watchlist"), content=huge_bad, headers={"Content-Type": "text/plain"})
    assert resp.status_code == 415
    resp = state_client.put(_url("watchlist"), content=huge_bad, headers={**JSON, "Origin": "http://evil.example"})
    assert resp.status_code == 403


def test_get_is_not_origin_checked(state_client):
    resp = state_client.get(_url("watchlist"), headers={"Origin": "http://evil.example"})
    assert resp.status_code == 200


# ---- unbounded bodies and deep values --------------------------------------------------


def test_chunked_body_over_the_limit_is_413_without_reading_it_all(state_client):
    chunk = b"x" * (64 * 1024)
    total_chunks = 1000  # 64 MiB if it were all read
    yielded = 0

    async def body():
        nonlocal yielded
        for _ in range(total_chunks):
            yielded += 1
            yield chunk

    async def send():
        transport = httpx.ASGITransport(app=state_client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.put(
                _url("watchlist"), content=body(), headers={**JSON, "Cookie": "finaimine_ui_session=alice"}
            )

    resp = asyncio.run(send())
    assert resp.status_code == 413
    assert resp.json() == {"detail": "Saved state is too large."}
    assert yielded < 20  # 512 KiB is 8 chunks; the stream is dropped soon after


def _nested(levels: int):
    value: object = 1
    for _ in range(levels):
        value = [value]
    return value


def test_value_nested_64_levels_is_accepted_and_65_is_422(state_client):
    ok = _put(state_client, "layouts", _nested(64), 0)
    assert ok.status_code == 200
    assert state_client.get(_url("layouts")).json()["value"] == _nested(64)
    deep = _put(state_client, "formulas", _nested(65), 0)
    assert deep.status_code == 422
    assert deep.json() == {"detail": "Saved state is nested too deeply."}
    assert state_client.get(_url("formulas")).json()["version"] == 0


def test_nesting_counts_objects_and_lists_alike(state_client):
    value: object = 1
    for i in range(65):
        value = {"k": value} if i % 2 else [value]
    assert _put(state_client, "layouts", value, 0).status_code == 422


def test_absurd_nesting_is_422_not_500(state_client):
    body = b'{"value":' + b"[" * 100_000 + b"]" * 100_000 + b',"version":0}'
    resp = state_client.put(_url("watchlist"), content=body, headers=JSON)
    assert resp.status_code == 422
    assert resp.json() == {"detail": "Saved state is nested too deeply."}


def _insert_row(path, username, key, value_json, version):
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO user_state (username, key, value_json, version, updated_at) VALUES (?, ?, ?, ?, ?)",
            (username, key, value_json, version, "2026-12-11T00:00:00+00:00"),
        )


def test_get_survives_a_stored_row_nested_deeper_than_put_allows(state_client, state_path):
    _insert_row(state_path, "alice", "layouts", "[" * 200 + "]" * 200, 3)
    resp = state_client.get(_url("layouts"))
    assert resp.status_code == 200
    body = resp.json()
    assert (body["key"], body["version"]) == ("layouts", 3)
    assert list(body) == ["key", "value", "version"]
    assert body["value"] == json.loads("[" * 200 + "]" * 200)
    stale = _put(state_client, "layouts", [1], 0)
    assert stale.status_code == 409
    assert stale.json()["version"] == 3
