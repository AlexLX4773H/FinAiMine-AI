"""Tests for multi-horizon forecasts (core/forecasts.py) and the get_predictions tool."""

from dataclasses import replace
from datetime import date
import json
import time

import pandas as pd
import pyarrow as pa
import pytest
from deltalake import write_deltalake

from agent.tools import MAX_TOOL_OUTPUT_CHARS, ToolContext, make_tools, step_label
from core.forecasts import (
    BACKTESTS_TABLE,
    DEFAULT_MODEL_ID,
    GUESSES_TABLE,
    HORIZONS,
    HORIZON_IDS,
    OUTCOMES_TABLE,
    PREDICTIONS_SOURCE,
    _build_snapshot,
    _target_date_for,
    forecasts_for,
    stock_forecasts_with_record,
    stock_history,
    strongest_for_horizon,
    track_record,
)
from core.state_store import StateStore
from core.universe import Universe, UniverseStock, load_universe
from core.warehouse import TABLES, Warehouse
from tests.factories import (
    PREDICTION_BACKTESTS_SCHEMA,
    PREDICTION_GUESSES_SCHEMA,
    PREDICTION_OUTCOMES_SCHEMA,
    make_config_store,
    make_warehouse,
)

TODAY = date(2026, 12, 9)


def _write_table(root, key: str, rows: list[dict], schema: pa.Schema) -> None:
    frame = pd.DataFrame(rows, columns=schema.names)
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    write_deltalake(str(root / TABLES[key]), table, mode="overwrite")


def _make_ctx(settings, wh_root, config_root, tmp_path, *, role="reader", predictions=True) -> ToolContext:
    wh = Warehouse(wh_root)
    uni = load_universe(config_root, wh)
    store = StateStore(tmp_path / "user_state.db")
    return ToolContext(
        warehouse=wh,
        universe=uni,
        settings=settings,
        state_store=store,
        username="alice",
        today=TODAY,
        role=role,
        predictions=predictions,
    )


def _call(ctx: ToolContext, name: str, args: dict | None = None) -> tuple[str, dict]:
    tool = {t.name: t for t in make_tools(ctx)}[name]
    raw = tool.invoke(args or {})
    return raw, json.loads(raw)


def _guess(
    guess_id: str,
    ticker: str,
    as_of_date: str,
    horizon: str,
    predicted_return: float,
    *,
    direction: str | None = None,
    issued_at: str | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    implied_close: float | None = 100.0,
    target_date_est: str | None = None,
    sessions: int = 1,
) -> dict:
    chosen_dir = direction if direction is not None else ("UP" if predicted_return >= 0 else "DOWN")
    return {
        "guess_id": guess_id,
        "model_id": model_id,
        "model_version": "3.0",
        "run_id": "r1",
        "ticker": ticker,
        "as_of_date": as_of_date,
        "horizon": horizon,
        "horizon_sessions": sessions,
        "issued_at": issued_at or f"{as_of_date}T18:00:00+00:00",
        "origin_close": 100.0,
        "predicted_return": predicted_return,
        "implied_close": implied_close,
        "direction": chosen_dir,
        "train_end_date": "2026-06-30",
        "target_date_est": target_date_est,
    }


def _outcome(
    guess_id: str,
    ticker: str,
    as_of_date: str,
    horizon: str,
    target_date: str,
    realized_return: float | None,
    *,
    right: bool | None,
    counted: bool,
    reason: str | None = None,
) -> dict:
    return {
        "guess_id": guess_id,
        "model_id": DEFAULT_MODEL_ID,
        "model_version": "3.0",
        "ticker": ticker,
        "as_of_date": as_of_date,
        "horizon": horizon,
        "target_date": target_date,
        "realized_return": realized_return,
        "right": right,
        "always_up_right": (realized_return > 0) if realized_return is not None else None,
        "abs_error": None,
        "counted": counted,
        "reason": reason,
        "scored_at": "2026-12-09T19:00:00+00:00",
    }


def test_all_eight_horizons_in_order_and_experimental_flags(settings, wh_root, config_root, tmp_path):
    ctx = _make_ctx(settings, wh_root, config_root, tmp_path)
    items = forecasts_for(ctx.warehouse, "RELIANCE.NS")
    assert [item["horizon"] for item in items] == list(HORIZON_IDS)
    assert [h.id for h in HORIZONS] == ["1D", "2D", "1W", "2W", "1M", "3M", "6M", "1Y"]
    assert [item["horizon"] for item in items if item.get("experimental")] == ["6M", "1Y"]
    expected_keys = {
        "horizon",
        "direction",
        "predicted_return_pct",
        "implied_close",
        "as_of_date",
        "target_date",
        "past_test",
    }
    assert all(set(item) - {"experimental"} == expected_keys for item in items)

    # Same order from get_predictions(symbol) and track_record
    _, stock_preds = _call(ctx, "get_predictions", {"symbol": "RELIANCE"})
    assert stock_preds["source"] == PREDICTIONS_SOURCE
    assert [f["horizon"] for f in stock_preds["forecasts"]] == list(HORIZON_IDS)
    assert all("live" in f for f in stock_preds["forecasts"])

    _, board = _call(ctx, "get_predictions", {})
    # Without a period there is no stock list that could be mistaken for the asked one.
    assert not {"horizon", "top_up", "top_down"} & set(board)
    assert "horizon" in board["note"]
    assert [r["horizon"] for r in board["track_record"]] == list(HORIZON_IDS)
    assert [r["horizon"] for r in board["track_record"] if r.get("experimental")] == ["6M", "1Y"]

    _, one_period = _call(ctx, "get_predictions", {"horizon": "6M"})
    assert "track_record" not in one_period
    asked = next(r for r in board["track_record"] if r["horizon"] == "6M")
    assert {k: one_period[k] for k in asked} == asked
    assert one_period["experimental"] is True
    assert one_period["summary"] == (
        f"For 6M the model guesses {asked['up_count']} stocks UP and {asked['down_count']} DOWN."
    )
    assert _call(ctx, "get_predictions", {"horizon": "2W"})[1]["experimental"] is False


def test_two_runs_same_day_newest_wins_and_non_default_model_ignored(tmp_path):
    wh_root = tmp_path / "wh"
    cfg_root = tmp_path / "cfg"
    make_config_store(cfg_root)
    guesses = [
        _guess(
            "g-old",
            "RELIANCE.NS",
            "2026-12-09",
            "1D",
            0.01,
            issued_at="2026-12-09T10:00:00+00:00",
            implied_close=101.0,
        ),
        _guess(
            "g-new",
            "RELIANCE.NS",
            "2026-12-09",
            "1D",
            -0.025,
            issued_at="2026-12-09T18:30:00+00:00",
            implied_close=97.5,
        ),
        _guess(
            "g-tie-a",
            "TCS.NS",
            "2026-12-09",
            "1D",
            0.01,
            issued_at="2026-12-09T18:00:00+00:00",
        ),
        _guess(
            "g-tie-b",
            "TCS.NS",
            "2026-12-09",
            "1D",
            -0.03,
            issued_at="2026-12-09T18:00:00+00:00",
        ),
        _guess(
            "g-other-model",
            "RELIANCE.NS",
            "2026-12-09",
            "1D",
            0.50,
            issued_at="2026-12-09T23:59:00+00:00",
            model_id="per-stock-gb",
        ),
    ]
    _write_table(wh_root, GUESSES_TABLE, guesses, PREDICTION_GUESSES_SCHEMA)
    wh = Warehouse(wh_root)

    rel = forecasts_for(wh, "RELIANCE.NS")
    assert len(rel) == 1
    assert rel[0]["direction"] == "DOWN"
    assert rel[0]["predicted_return_pct"] == -2.5
    assert rel[0]["implied_close"] == 97.5

    tcs = forecasts_for(wh, "TCS.NS")
    assert len(tcs) == 1
    assert tcs[0]["direction"] == "DOWN"
    assert tcs[0]["predicted_return_pct"] == -3.0  # guess_id tie-break: g-tie-b > g-tie-a


def test_up_down_lists_only_real_directions_and_enabled_stocks(tmp_path):
    wh_root = tmp_path / "wh"
    stocks = [UniverseStock(ticker=f"S{i}.NS", symbol=f"S{i}", name=f"Stock {i}") for i in range(1, 9)]
    uni = Universe(stocks=stocks, fund_codes=[])
    guesses = [
        _guess("s1", "S1.NS", "2026-12-09", "3M", 0.05, direction="UP"),
        _guess("s2", "S2.NS", "2026-12-09", "3M", 0.02, direction="UP"),
        _guess("s3", "S3.NS", "2026-12-09", "3M", -0.01, direction="DOWN"),
        _guess("s4", "S4.NS", "2026-12-09", "3M", -0.02, direction="DOWN"),
        _guess("s5", "S5.NS", "2026-12-09", "3M", -0.03, direction="DOWN"),
        _guess("s6", "S6.NS", "2026-12-09", "3M", -0.04, direction="DOWN"),
        _guess("s7", "S7.NS", "2026-12-09", "3M", -0.05, direction="DOWN"),
        _guess("s8", "S8.NS", "2026-12-09", "3M", -0.06, direction="DOWN"),
        # Disabled ticker should be excluded from counts and top lists
        _guess("off", "WIPRO.NS", "2026-12-09", "3M", 0.99, direction="UP"),
    ]
    _write_table(wh_root, GUESSES_TABLE, guesses, PREDICTION_GUESSES_SCHEMA)
    wh = Warehouse(wh_root)

    as_of, up_count, down_count, top_up, top_down, has_guesses = strongest_for_horizon(wh, uni, "3M")
    assert has_guesses is True
    assert as_of == "2026-12-09"
    assert up_count == 2
    assert down_count == 6
    assert [r["symbol"] for r in top_up] == ["S1", "S2"]
    assert all(r["direction"] == "UP" for r in top_up)
    assert [r["symbol"] for r in top_down] == ["S8", "S7", "S6", "S5", "S4"]
    assert all(r["direction"] == "DOWN" for r in top_down)


def test_right_wrong_waiting_and_not_counted_rules(tmp_path):
    wh_root = tmp_path / "wh"
    guesses = [
        _guess("g-wait", "RELIANCE.NS", "2026-12-09", "1D", 0.01, target_date_est=None),
        _guess("g-right", "RELIANCE.NS", "2026-12-08", "1D", 0.01, target_date_est="2026-12-09"),
        _guess("g-wrong", "RELIANCE.NS", "2026-12-07", "1D", 0.01, target_date_est="2026-12-08"),
        _guess("g-late", "RELIANCE.NS", "2026-12-06", "1D", 0.02, target_date_est="2026-12-07"),
    ]
    outcomes = [
        _outcome("g-right", "RELIANCE.NS", "2026-12-08", "1D", "2026-12-09", 0.015, right=True, counted=True),
        _outcome("g-wrong", "RELIANCE.NS", "2026-12-07", "1D", "2026-12-08", -0.02, right=False, counted=True),
        _outcome(
            "g-late",
            "RELIANCE.NS",
            "2026-12-06",
            "1D",
            "2026-12-07",
            0.03,
            right=True,
            counted=False,
            reason="late",
        ),
    ]
    _write_table(wh_root, GUESSES_TABLE, guesses, PREDICTION_GUESSES_SCHEMA)
    _write_table(wh_root, OUTCOMES_TABLE, outcomes, PREDICTION_OUTCOMES_SCHEMA)
    wh = Warehouse(wh_root)

    as_of, latest, history, live, has_guesses = stock_history(wh, "RELIANCE.NS", "1D")
    assert has_guesses is True
    assert as_of == "2026-12-09"
    assert latest is not None and latest["target_date"] == "10 Dec 2026"  # weekday fallback
    assert live == {"counted": 2, "right": 1, "right_pct": 50.0, "pending": 1}

    by_date = {item["as_of_date"]: item for item in history}
    assert by_date["9 Dec 2026"]["result"] == "waiting"
    assert by_date["9 Dec 2026"]["realized_return_pct"] is None
    assert by_date["8 Dec 2026"]["result"] == "right"
    assert by_date["8 Dec 2026"]["realized_return_pct"] == 1.5
    assert by_date["7 Dec 2026"]["result"] == "wrong"
    assert by_date["7 Dec 2026"]["realized_return_pct"] == -2.0
    assert by_date["6 Dec 2026"]["result"] == "not counted"
    assert by_date["6 Dec 2026"]["reason"] == "late"
    assert by_date["6 Dec 2026"]["realized_return_pct"] == 3.0


def test_history_is_capped_at_ten_entries(tmp_path):
    wh_root = tmp_path / "wh"
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-12-09", periods=15)]
    guesses = [_guess(f"g-{i:02d}", "RELIANCE.NS", day, "1D", 0.01) for i, day in enumerate(days)]
    _write_table(wh_root, GUESSES_TABLE, guesses, PREDICTION_GUESSES_SCHEMA)
    wh = Warehouse(wh_root)

    _, _, history, live, _ = stock_history(wh, "RELIANCE.NS", "1D")
    assert len(history) == 10
    assert history[0]["as_of_date"] == "9 Dec 2026"
    assert history[-1]["as_of_date"] == "26 Nov 2026"
    assert live["pending"] == 15


def test_missing_tables_never_raise_or_fill_with_zero(settings, tmp_path):
    wh_root = tmp_path / "empty_wh"
    cfg_root = tmp_path / "cfg"
    make_config_store(cfg_root)
    wh_root.mkdir()
    ctx = _make_ctx(settings, wh_root, cfg_root, tmp_path)

    assert forecasts_for(ctx.warehouse, "RELIANCE.NS") == []
    _, stock_data = _call(ctx, "get_predictions", {"symbol": "RELIANCE"})
    assert stock_data["forecasts"] == []
    assert stock_data["as_of"] is None
    assert "not available" in stock_data["note"].lower()

    _, board = _call(ctx, "get_predictions", {})
    assert board["as_of"] is None
    assert "not available" in board["note"].lower()
    _, one_period = _call(ctx, "get_predictions", {"horizon": "2W"})
    assert one_period["up_count"] is None and one_period["down_count"] is None
    assert one_period["top_up"] == [] and one_period["top_down"] == []
    assert "summary" not in one_period and "not available" in one_period["note"].lower()
    for row in board["track_record"]:
        assert row["up_count"] is None and row["down_count"] is None
        assert row["live"]["right_pct"] is None
        assert row["past_test"] is None


def test_missing_horizon_and_missing_outcomes_and_backtests(settings, tmp_path):
    wh_root = tmp_path / "wh"
    cfg_root = tmp_path / "cfg"
    make_config_store(cfg_root)
    _write_table(
        wh_root,
        GUESSES_TABLE,
        [_guess("only-1d", "RELIANCE.NS", "2026-12-09", "1D", 0.01)],
        PREDICTION_GUESSES_SCHEMA,
    )
    ctx = _make_ctx(settings, wh_root, cfg_root, tmp_path)

    _, all_rel = _call(ctx, "get_predictions", {"symbol": "RELIANCE"})
    assert [f["horizon"] for f in all_rel["forecasts"]] == ["1D"]
    assert "1M" in all_rel["missing_horizons"]
    assert all_rel["forecasts"][0]["live"]["right_pct"] is None
    assert all_rel["forecasts"][0]["live"]["pending"] == 1

    _, rel_1m = _call(ctx, "get_predictions", {"symbol": "RELIANCE", "horizon": "1M"})
    assert rel_1m["latest"] is None
    assert rel_1m["history"] == []
    assert rel_1m["live"]["right_pct"] is None
    assert "No 1M predictions" in rel_1m["note"]

    records = track_record(ctx.warehouse)
    rec_1d = next(r for r in records if r["horizon"] == "1D")
    assert rec_1d["past_test"] is None


def test_past_test_uses_the_latest_run_and_says_better_worse_or_the_same(tmp_path):
    wh_root = tmp_path / "wh"
    rows = [
        {
            "model_id": DEFAULT_MODEL_ID,
            "model_version": "3.0",
            "run_id": "bt-old",
            "horizon": "1M",
            "tested_from": "2023-01-01",
            "tested_to": "2025-12-31",
            "n": 100,
            "right_pct": 40.0,
            "always_up_pct": 55.0,
            "up_said": 50,
            "up_right": 20,
            "down_said": 50,
            "down_right": 20,
            "mae": 0.02,
            "baseline_mae": 0.02,
            "periods": 5,
            "created_at": "2026-01-01T00:00:00+00:00",
        },
        {
            "model_id": DEFAULT_MODEL_ID,
            "model_version": "3.0",
            "run_id": "bt-new",
            "horizon": "1M",
            "tested_from": "2024-01-01",
            "tested_to": "2026-06-30",
            "n": 200,
            "right_pct": 60.0,
            "always_up_pct": 55.0,
            "up_said": 100,
            "up_right": 60,
            "down_said": 100,
            "down_right": 60,
            "mae": 0.02,
            "baseline_mae": 0.02,
            "periods": 8,
            "created_at": "2026-06-01T00:00:00+00:00",
        },
        {
            "model_id": DEFAULT_MODEL_ID,
            "model_version": "3.0",
            "run_id": "bt-tie",
            "horizon": "3M",
            "tested_from": "2024-01-01",
            "tested_to": "2026-06-30",
            "n": 100,
            "right_pct": 55.0,
            "always_up_pct": 55.0,
            "up_said": 50,
            "up_right": 27,
            "down_said": 50,
            "down_right": 28,
            "mae": 0.02,
            "baseline_mae": 0.02,
            "periods": 5,
            "created_at": "2026-06-01T00:00:00+00:00",
        },
    ]
    rows.append(rows[0] | {"run_id": "bt-undated", "right_pct": 20.0, "created_at": None})
    _write_table(wh_root, BACKTESTS_TABLE, rows, PREDICTION_BACKTESTS_SCHEMA)
    wh = Warehouse(wh_root)

    by_h = {r["horizon"]: r["past_test"] for r in track_record(wh)}
    start, end = "In past tests on all stocks, the model was right", "always guessing up, which was right 55.00% of the time."
    assert by_h["1M"] == f"{start} 60.00% of the time. That is better than {end}"
    assert by_h["3M"] == f"{start} 55.00% of the time. That is the same as {end}"
    assert by_h["1Y"] is None


def test_unusable_dates_never_break_the_other_forecasts():
    guesses = [
        _guess("g-good", "RELIANCE.NS", "2026-12-08", "1W", 0.02, target_date_est="bad"),
        _guess("g-undated", "RELIANCE.NS", "2026-12-08", "1M", 0.02) | {"as_of_date": None},
        _guess("g-bad", "TCS.NS", "2026-12-08", "1W", 0.02) | {"as_of_date": "soon"},
    ]
    snap = _build_snapshot(pd.DataFrame(guesses), pd.DataFrame(), pd.DataFrame())
    assert snap.as_of == "2026-12-08"
    assert {t: list(by_h) for t, by_h in snap.latest_by_ticker.items()} == {"RELIANCE.NS": ["1W"]}
    entry = snap.latest_by_ticker["RELIANCE.NS"]["1W"]
    assert _target_date_for(entry, 5) == "2026-12-15"
    assert snap.horizon_live["1W"].pending == 1


def test_unknown_symbol_and_step_labels(settings, wh_root, config_root, tmp_path):
    ctx = _make_ctx(settings, wh_root, config_root, tmp_path)
    _, err = _call(ctx, "get_predictions", {"symbol": "AAPL"})
    assert err == {"error": "FinAiMine doesn't track AAPL.", "source": None, "as_of": None}

    _, err_wipro = _call(ctx, "get_predictions", {"symbol": "WIPRO", "horizon": "1M"})
    assert err_wipro == {"error": "FinAiMine doesn't track WIPRO.", "source": None, "as_of": None}

    raw_lower = _call(ctx, "get_predictions", {"symbol": "RELIANCE", "horizon": "1m"})[1]
    assert raw_lower["horizon"] == "1M" and raw_lower["latest"]["horizon"] == "1M"

    blank = _call(ctx, "get_predictions", {"symbol": "RELIANCE", "horizon": ""})[1]
    assert len(blank["forecasts"]) == 8

    assert step_label("get_predictions", {"symbol": "reliance"}) == "Reading RELIANCE predictions"
    assert step_label("get_predictions", {"symbol": "reliance", "horizon": "1m"}) == "Reading RELIANCE 1M predictions"
    assert step_label("get_predictions", {"horizon": "3m"}) == "Reading 3M predictions"
    assert step_label("get_predictions", {}) == "Reading predictions"


def test_full_get_stock_and_get_predictions_stay_under_output_cap(settings, wh_root, config_root, tmp_path):
    ctx = _make_ctx(settings, wh_root, config_root, tmp_path)
    raw_stock, stock_data = _call(ctx, "get_stock", {"symbol": "RELIANCE"})
    assert len(raw_stock) < MAX_TOOL_OUTPUT_CHARS
    assert "truncated" not in stock_data
    assert len(stock_data["forecasts"]) == 8
    assert "gold_prediction_guesses" in stock_data["source"]

    for args in (
        {"symbol": "RELIANCE"},
        {"symbol": "RELIANCE", "horizon": "1D"},
        {"horizon": "3M"},
        {},
    ):
        raw, data = _call(ctx, "get_predictions", args)
        assert len(raw) < MAX_TOOL_OUTPUT_CHARS, args
        assert "truncated" not in data, args
        assert "confidence" not in raw.lower()
        assert "probability" not in raw.lower()


def test_get_predictions_cached_call_is_fast_on_150k_guesses(tmp_path):
    wh_root = tmp_path / "perf_wh"
    n_stocks = 50
    n_horizons = len(HORIZON_IDS)
    n_days = 375  # 50 * 8 * 375 = 150,000 guesses
    tickers = [f"STK{i:02d}.NS" for i in range(n_stocks)]
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-12-09", periods=n_days)]
    total = n_stocks * n_horizons * n_days
    assert total == 150_000

    ticker_col = []
    horizon_col = []
    date_col = []
    ret_col = []
    dir_col = []
    for s_idx, t in enumerate(tickers):
        for h_idx, h in enumerate(HORIZON_IDS):
            ticker_col.extend([t] * n_days)
            horizon_col.extend([h] * n_days)
            date_col.extend(days)
            sign = 1.0 if (s_idx + h_idx) % 2 == 0 else -1.0
            ret_col.extend([sign * (0.001 + (s_idx % 25) * 0.001)] * n_days)
            dir_col.extend(["UP" if sign > 0 else "DOWN"] * n_days)

    df = pd.DataFrame(
        {
            "guess_id": [f"g{i}" for i in range(total)],
            "model_id": [DEFAULT_MODEL_ID] * total,
            "model_version": ["3.0"] * total,
            "run_id": ["r1"] * total,
            "ticker": ticker_col,
            "as_of_date": date_col,
            "horizon": horizon_col,
            "horizon_sessions": [1] * total,
            "issued_at": [f"{d}T18:00:00+00:00" for d in date_col],
            "origin_close": [100.0] * total,
            "predicted_return": ret_col,
            "implied_close": [101.0] * total,
            "direction": dir_col,
            "train_end_date": ["2025-12-31"] * total,
            "target_date_est": date_col,
        },
        columns=PREDICTION_GUESSES_SCHEMA.names,
    )
    write_deltalake(
        str(wh_root / TABLES[GUESSES_TABLE]),
        pa.Table.from_pandas(df, schema=PREDICTION_GUESSES_SCHEMA, preserve_index=False),
        mode="overwrite",
    )

    wh = Warehouse(wh_root)
    uni = Universe(stocks=[UniverseStock(t, t.removesuffix(".NS"), t) for t in tickers], fund_codes=[])

    # Warm cache (first build)
    assert len(forecasts_for(wh, "STK00.NS")) == 8

    # Cached calls must be well under 0.2s
    start = time.perf_counter()
    for _ in range(10):
        assert len(forecasts_for(wh, "STK25.NS")) == 8
        assert len(stock_forecasts_with_record(wh, "STK10.NS")[1]) == 8
        assert len(stock_history(wh, "STK10.NS", "1M")[2]) == 10
        assert len(strongest_for_horizon(wh, uni, "3M")[3]) == 5
        assert len(track_record(wh)) == 8
    elapsed_per_batch = (time.perf_counter() - start) / 10
    assert elapsed_per_batch < 0.2, f"Cached calls took {elapsed_per_batch:.4f}s per batch"
