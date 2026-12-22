import json

import pytest
from fastapi.testclient import TestClient

from config.settings import load_settings
from main import create_app
from tests.factories import MUTUAL_FUNDS_SCHEMA, STOCK_FEATURES_SCHEMA, _write


class _NobodySignedIn:
    def check(self, cookie):
        return None


def search(client, q):
    response = client.get("/api/search", params={"q": q})
    assert response.status_code == 200
    return response.json()["results"]


def ids(results):
    return [(r["kind"], r["id"]) for r in results]


def test_symbol_prefix(client):
    results = search(client, "rel")
    assert results[0] == {
        "kind": "stock", "id": "RELIANCE", "name": "Reliance Industries", "last": 2936.25, "ret_1d_pct": 1.25,
    }  # fmt: skip
    assert ids(results) == [("stock", "RELIANCE")]


def test_name_word_prefix(client):
    assert ids(search(client, "industr")) == [("stock", "RELIANCE")]


def test_fund_by_name(client):
    results = search(client, "uti")
    assert ids(results) == [("fund", "120716")]
    assert results[0]["name"] == "UTI Nifty 50 Index Fund - Direct Growth"
    assert results[0]["last"] == 133.1
    assert results[0]["ret_1d_pct"] == 0.0


def test_index_first(client):
    results = search(client, "nifty")
    assert results[0] == {"kind": "index", "id": "nifty50", "name": "NIFTY 50", "last": 20100.0, "ret_1d_pct": 0.5}
    assert ids(results) == [("index", "nifty50"), ("fund", "120716")]  # the UTI fund's name has the word "Nifty"


def test_blank_query_empty(client):
    assert client.get("/api/search", params={"q": ""}).json() == {"results": []}


def test_missing_and_whitespace_query_empty(client):
    assert client.get("/api/search").json() == {"results": []}
    assert client.get("/api/search", params={"q": "   "}).json() == {"results": []}


@pytest.mark.parametrize("q", ["nif", "NIFTY", "nifty 50", "  Nifty  ", "niftybank"])
def test_index_matches(client, q):
    assert ("index", "nifty50") in ids(search(client, q))


@pytest.mark.parametrize("q", ["50", "5", "index"])
def test_index_does_not_match(client, q):
    assert ("index", "nifty50") not in ids(search(client, q))


def test_mid_word_fragment_does_not_match(client):
    assert search(client, "ance") == []


def test_multi_word_query_spans_words(client):
    assert ids(search(client, "tata consultancy")) == [("stock", "TCS")]
    assert ids(search(client, "Tata Cons")) == [("stock", "TCS")]


def test_disabled_stock_not_found(client):
    assert search(client, "wipro") == []


def test_stock_with_null_close_has_null_last(client):
    result = search(client, "infy")[0]
    assert result == {"kind": "stock", "id": "INFY", "name": "Infosys", "last": None, "ret_1d_pct": None}


def test_fund_found_by_code_prefix(client):
    assert ids(search(client, "1207")) == [("fund", "120716")]
    assert ids(search(client, "1")) == [("fund", "119551"), ("fund", "120716")]  # funds in /api/funds order (by name)
    assert search(client, "716") == []


def _crowded_world(tmp_path):
    wh_root, config_root = tmp_path / "wh", tmp_path / "cfg"
    count = 10
    features = [
        {"ticker": f"ZED{n:02d}.NS", "date": "2026-12-08", "close": 10.0 + n}
        for n in range(count - 1, -1, -1)
    ]  # written out of symbol order
    funds = [
        {"scheme_code": str(900 + n), "scheme_name": f"Zed Fund {n:02d}", "nav": 20.0 + n, "date": "2026-12-08"}
        for n in range(count)
    ]
    _write(wh_root, "gold_stock_features", features, STOCK_FEATURES_SCHEMA, ["ticker"])
    _write(wh_root, "silver_mutual_funds", funds, MUTUAL_FUNDS_SCHEMA)
    config_root.mkdir()
    universe = {
        "stocks": [{"ticker": f"ZED{n:02d}.NS", "enabled": True, "name": f"Zed Corp {n:02d}"} for n in range(count)],
        "indices": [{"ticker": "^NSEI", "enabled": True, "name": "Nifty 50"}],
        "mutual_funds": [{"scheme_code": str(900 + n), "enabled": True} for n in range(count)],
    }
    (config_root / "universe.json").write_text(json.dumps(universe), encoding="utf-8")
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "dev",
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state.db"),
            "CHAT_DB_PATH": str(tmp_path / "chat.db"),
            "CHAT_WARMUP": "false",
        }
    )
    return TestClient(create_app(settings))


def test_cap_of_eight_per_kind_in_list_order(tmp_path):
    results = search(_crowded_world(tmp_path), "zed")
    assert ids(results) == [("stock", f"ZED{n:02d}") for n in range(8)] + [("fund", str(900 + n)) for n in range(8)]


def test_order_is_index_then_stocks_then_funds(tmp_path):
    # "ni" matches the index (a prefix of "nifty"), no stock or fund starts a word with it here.
    assert ids(search(_crowded_world(tmp_path), "ni")) == [("index", "nifty50")]


def test_index_listed_with_nulls_without_nifty_data(tmp_path):
    client = _crowded_world(tmp_path)
    assert search(client, "nifty") == [
        {"kind": "index", "id": "nifty50", "name": "NIFTY 50", "last": None, "ret_1d_pct": None}
    ]


def test_query_over_100_chars_is_422(client):
    assert client.get("/api/search", params={"q": "a" * 100}).status_code == 200
    assert client.get("/api/search", params={"q": "a" * 101}).status_code == 422


def test_search_requires_login(wh_root, config_root, tmp_path):
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "session",
            "WORKSPACE_URL": "http://workspace.test:8090",
            "UI_ORIGINS": "http://casaos.local:5173",
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
            "CHAT_DB_PATH": str(tmp_path / "chat.db"),
            "CHAT_WARMUP": "false",
        }
    )
    response = TestClient(create_app(settings, session_checker=_NobodySignedIn())).get("/api/search", params={"q": "rel"})
    assert response.status_code == 401
    assert response.json() == {"detail": "login required"}
