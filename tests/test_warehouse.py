import logging

import pandas as pd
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


def _append_reliance_row(wh_root, day: str) -> None:
    path = wh_root / TABLES["gold_stock_features"]
    frame = pd.DataFrame([{"ticker": "RELIANCE.NS", "date": day, "close": 1.0}], columns=STOCK_FEATURES_SCHEMA.names)
    write_deltalake(str(path), pa.Table.from_pandas(frame, schema=STOCK_FEATURES_SCHEMA, preserve_index=False), mode="append")


def test_memo_builds_once_per_token_and_keeps_one_entry_per_name(tmp_path):
    wh = Warehouse(tmp_path)
    calls: list[str] = []

    def build(value: str):
        calls.append(value)
        return [value]

    first = wh.memo("thing", 1, lambda: build("a"))
    assert wh.memo("thing", 1, lambda: build("b")) is first  # same token: no rebuild
    assert wh.memo("thing", 2, lambda: build("c")) == ["c"]  # new token: rebuilt
    assert wh.memo("thing", 1, lambda: build("d")) == ["d"]  # the old entry was replaced, not kept
    assert calls == ["a", "c", "d"]
    assert len(wh._memos) == 1


def test_derived_rebuilds_only_when_the_table_version_moves(wh_root):
    wh = Warehouse(wh_root, recheck_s=0.0)
    calls: list[int] = []

    def rows(frame: pd.DataFrame) -> int:
        calls.append(len(frame))
        return len(frame)

    before = wh.derived(("gold_stock_features",), "rows", rows)
    assert wh.derived(("gold_stock_features",), "rows", rows) == before
    assert len(calls) == 1

    _append_reliance_row(wh_root, "2026-12-10")
    assert wh.derived(("gold_stock_features",), "rows", rows) == before + 1
    assert len(calls) == 2


def test_derived_keys_on_extra_and_gives_the_builder_a_copy(wh_root):
    wh = Warehouse(wh_root)

    def vandal(frame: pd.DataFrame) -> int:
        frame.loc[frame.index[0], "close"] = -1.0
        frame["extra"] = 1
        return len(frame)

    wh.derived(("gold_stock_features",), "vandal", vandal, extra="x")
    table = wh.table("gold_stock_features")
    assert table["close"].iloc[0] != -1.0 and "extra" not in table.columns
    calls: list[str] = []
    wh.derived(("gold_stock_features",), "vandal", lambda f: calls.append("built"), extra="y")
    assert calls == ["built"]  # a different extra is a different token


def test_no_lock_is_held_while_building(wh_root):
    """A builder may read the warehouse itself; with the (non-reentrant) lock held this would deadlock."""
    wh = Warehouse(wh_root)
    value = wh.memo("nested", 1, lambda: len(wh.table("gold_predictions")))
    assert value == 3
    assert wh.derived(("silver_news",), "nested", lambda f: len(f) + len(wh.table("gold_predictions"))) == 8
