import json

import pytest

from config.settings import load_settings
from tests.factories import MUTUAL_FUNDS_SCHEMA, STOCK_FEATURES_SCHEMA, _write
from tests.reads import Reads


def ids(results):
    return [(r["kind"], r["id"]) for r in results]


def test_symbol_prefix(reads):
    results = reads.search("rel")
    assert results[0] == {
        "kind": "stock", "id": "RELIANCE", "name": "Reliance Industries", "last": 2936.25, "ret_1d_pct": 1.25,
    }  # fmt: skip
    assert ids(results) == [("stock", "RELIANCE")]


def test_name_word_prefix(reads):
    assert ids(reads.search("industr")) == [("stock", "RELIANCE")]


def test_fund_by_name(reads):
    results = reads.search("uti")
    assert ids(results) == [("fund", "120716")]
    assert results[0]["name"] == "UTI Nifty 50 Index Fund - Direct Growth"
    assert results[0]["last"] == 133.1
    assert results[0]["ret_1d_pct"] == 0.0


def test_index_first(reads):
    results = reads.search("nifty")
    assert results[0] == {"kind": "index", "id": "nifty50", "name": "NIFTY 50", "last": 20100.0, "ret_1d_pct": 0.5}
    assert ids(results) == [("index", "nifty50"), ("fund", "120716")]  # the UTI fund's name has the word "Nifty"


@pytest.mark.parametrize("q", ["", None, "   "])
def test_blank_or_missing_query_finds_nothing(reads, q):
    assert reads.search(q) == []


@pytest.mark.parametrize("q", ["nif", "NIFTY", "nifty 50", "  Nifty  ", "niftybank"])
def test_index_matches(reads, q):
    assert ("index", "nifty50") in ids(reads.search(q))


@pytest.mark.parametrize("q", ["50", "5", "index"])
def test_index_does_not_match(reads, q):
    assert ("index", "nifty50") not in ids(reads.search(q))


def test_mid_word_fragment_does_not_match(reads):
    assert reads.search("ance") == []


def test_multi_word_query_spans_words(reads):
    assert ids(reads.search("tata consultancy")) == [("stock", "TCS")]
    assert ids(reads.search("Tata Cons")) == [("stock", "TCS")]


def test_disabled_stock_not_found(reads):
    assert reads.search("wipro") == []


def test_stock_with_null_close_has_null_last(reads):
    result = reads.search("infy")[0]
    assert result == {"kind": "stock", "id": "INFY", "name": "Infosys", "last": None, "ret_1d_pct": None}


def test_fund_found_by_code_prefix(reads):
    assert ids(reads.search("1207")) == [("fund", "120716")]
    assert ids(reads.search("1")) == [("fund", "119551"), ("fund", "120716")]  # funds in the fund list's order (by name)
    assert reads.search("716") == []


def _crowded_world(tmp_path) -> Reads:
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
    return Reads(settings)


def test_cap_of_eight_per_kind_in_list_order(tmp_path):
    results = _crowded_world(tmp_path).search("zed")
    assert ids(results) == [("stock", f"ZED{n:02d}") for n in range(8)] + [("fund", str(900 + n)) for n in range(8)]


def test_order_is_index_then_stocks_then_funds(tmp_path):
    # "ni" matches the index (a prefix of "nifty"), no stock or fund starts a word with it here.
    assert ids(_crowded_world(tmp_path).search("ni")) == [("index", "nifty50")]


def test_index_listed_with_nulls_without_nifty_data(tmp_path):
    assert _crowded_world(tmp_path).search("nifty") == [
        {"kind": "index", "id": "nifty50", "name": "NIFTY 50", "last": None, "ret_1d_pct": None}
    ]
