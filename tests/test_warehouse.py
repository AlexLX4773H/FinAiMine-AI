import logging
from datetime import date

import pyarrow as pa
from deltalake import write_deltalake

from core.universe import load_universe
from core.warehouse import TABLES, Warehouse
from tests.factories import STOCK_FEATURES_SCHEMA


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_missing_table_is_empty_frame(tmp_path):
    wh = Warehouse(tmp_path / "nowhere")
    df = wh.table("gold_stock_features")
    assert df.empty
    assert wh.latest_session() is None


def test_table_cached_until_version_changes(wh_root):
    clock = FakeClock()
    wh = Warehouse(wh_root, recheck_s=60.0, clock=clock)
    first = wh.table("gold_stock_features")
    rows = len(first)

    path = wh_root / TABLES["gold_stock_features"]
    extra = first[first["ticker"] == "RELIANCE.NS"].iloc[[-1]].copy()
    extra["date"] = "2026-12-10"
    write_deltalake(str(path), pa.Table.from_pandas(extra, schema=STOCK_FEATURES_SCHEMA, preserve_index=False), mode="append")

    assert len(wh.table("gold_stock_features")) == rows  # inside recheck_s: no version check
    clock.now += 61.0
    assert len(wh.table("gold_stock_features")) == rows + 1
    assert wh.latest_session() == date(2026, 12, 9)  # the appended row is not a ^NSEI row


def test_latest_session_is_last_nifty_date(wh_root):
    assert Warehouse(wh_root).latest_session() == date(2026, 12, 9)


def test_universe_lists_enabled_stocks_without_index(wh_root, config_root):
    uni = load_universe(config_root, Warehouse(wh_root))
    assert [s.symbol for s in uni.stocks] == ["HDFCBANK", "INFY", "RELIANCE", "TCS"]
    assert {s.ticker for s in uni.stocks} == {"HDFCBANK.NS", "INFY.NS", "RELIANCE.NS", "TCS.NS"}
    assert next(s for s in uni.stocks if s.symbol == "RELIANCE").name == "Reliance Industries"
    assert uni.fund_codes == ["119551", "120716"]


def test_universe_falls_back_to_warehouse_when_file_missing(wh_root, tmp_path, caplog):
    empty_store = tmp_path / "empty_store"
    empty_store.mkdir()
    with caplog.at_level(logging.WARNING):
        uni = load_universe(empty_store, Warehouse(wh_root))
    # Every ticker in the warehouse except the index; the name falls back to the symbol.
    assert [s.symbol for s in uni.stocks] == ["INFY", "RELIANCE", "TCS", "WIPRO"]
    assert all(s.name == s.symbol for s in uni.stocks)
    assert uni.fund_codes == ["100000", "119551", "120716"]
    assert "universe.json" in caplog.text


def test_universe_fallback_with_empty_warehouse(tmp_path):
    uni = load_universe(tmp_path / "no_store", Warehouse(tmp_path / "no_warehouse"))
    assert uni.stocks == []
    assert uni.fund_codes == []


def test_mutating_a_returned_frame_does_not_change_the_cache(wh_root):
    wh = Warehouse(wh_root)
    df = wh.table("gold_stock_features")
    original = df["close"].iloc[0]
    df.loc[df.index[0], "close"] = -1.0
    df["extra"] = 1
    again = wh.table("gold_stock_features")
    assert again["close"].iloc[0] == original
    assert "extra" not in again.columns
