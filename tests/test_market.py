import json

import httpx
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient

from config.settings import load_settings
from core.auth import SessionChecker
from core.market import build_market_overview
from core.stock_rows import STOCK_SOURCE, STOCK_SOURCE_NO_PREDICTIONS
from main import create_app
from tests.factories import (
    FUNDAMENTALS_SCHEMA,
    PREDICTIONS_SCHEMA,
    SENTIMENT_AGG_SCHEMA,
)
from tests.test_history import _NobodySignedIn
from tests.test_stocks import custom_world, prediction, sentiment, stock


def overview(client) -> dict:
    response = client.get("/api/market/overview")
    assert response.status_code == 200, response.text
    return response.json()


def symbols(rows: list[dict]) -> list[str]:
    return [r["symbol"] for r in rows]


def feature(ticker: str, day: str, close: float | None, **extra) -> dict:
    return {"ticker": ticker, "date": day, "close": close, **extra}


def nifty_two_sessions() -> list[dict]:
    return [feature("^NSEI", "2026-12-08", 100.0), feature("^NSEI", "2026-12-09", 101.0)]


def moves(**closes: tuple[float, float | None]) -> list[dict]:
    """Two sessions of the Nifty plus ``{SYMBOL: (prev_close, last_close)}`` for each stock."""
    rows = nifty_two_sessions()
    for symbol, (prev, last) in closes.items():
        rows += [feature(f"{symbol}.NS", "2026-12-08", prev), feature(f"{symbol}.NS", "2026-12-09", last)]
    return rows


def tickers_of(*symbols_: str) -> list[str]:
    return [f"{s}.NS" for s in symbols_]


# ---- the fixture world -----------------------------------------------------------------


def test_shape_as_of_and_source(client):
    body = overview(client)
    assert set(body) == {"as_of", "source", "nifty", "breadth", "movers", "map", "sentiment", "model"}
    assert body["as_of"] == "2026-12-09"
    assert body["source"] == STOCK_SOURCE == "gold_stock_features,gold_sentiment_agg,gold_predictions,silver_fundamentals"


def test_breadth_counts(client):
    # RELIANCE is up; TCS is flat (0.0 exactly); INFY has no close and HDFCBANK has no rows (both null).
    assert overview(client)["breadth"] == {"up": 1, "down": 0, "unchanged": 1, "missing": 2, "delivery_spikes": 1}


def test_gainers_first_is_reliance(client):
    body = overview(client)
    assert symbols(body["movers"]["gainers"]) == ["RELIANCE"]
    assert body["movers"]["losers"] == []  # TCS is 0.0, INFY and HDFCBANK are null: none of them lose
    assert body["movers"]["gainers"][0] == stock(client, "RELIANCE")  # the very same row as /api/stocks


def test_delivery_spikes_only_flagged_rows(client):
    spikes = overview(client)["movers"]["delivery_spikes"]
    assert symbols(spikes) == ["RELIANCE"]
    assert all(r["delivery_spike"] for r in spikes)


def test_most_news_and_most_covered_rank_by_last_session_count(client):
    body = overview(client)
    assert symbols(body["movers"]["most_news"]) == ["RELIANCE", "TCS"]
    assert body["sentiment"]["most_covered"] == [{"symbol": "RELIANCE", "count": 4}, {"symbol": "TCS", "count": 1}]
    assert body["sentiment"]["last_session"] == {"bullish": 3, "bearish": 1, "neutral": 1}


def test_sentiment_daily_14_len(client):
    daily = overview(client)["sentiment"]["daily_14"]
    assert len(daily) == 14
    dates = [d["date"] for d in daily]
    assert dates == sorted(dates) and dates[-1] == "2026-12-09"
    assert daily[0] == {"date": dates[0], "bullish": 2, "bearish": 1, "neutral": 1}
    assert daily[-1] == {"date": "2026-12-09", "bullish": 3, "bearish": 1, "neutral": 1}  # RELIANCE + TCS


def test_model_rows_and_top_lists(client):
    model = overview(client)["model"]
    assert model["rows_total"] == 2 and model["rows_beating"] == 2
    assert model["as_of_date"] == "2026-12-09"
    assert model["top_up"][0]["symbol"] == "RELIANCE"
    assert model["top_down"][0]["symbol"] == "TCS"
    assert model["top_up"] == [
        {"symbol": "RELIANCE", "name": "Reliance Industries", "predicted_return_pct": 0.42, "implied_close": 2948.58}
    ]
    assert model["top_down"] == [
        {"symbol": "TCS", "name": "Tata Consultancy Services", "predicted_return_pct": -0.31, "implied_close": 2948.58}
    ]
    assert model["test_direction_accuracy_pct"] == 54.1
    assert model["baseline_direction_accuracy_pct"] == 50.3


def test_model_top_lists_include_all_eligible_when_none_beat(tmp_path):
    rows = [
        prediction(ticker="RELIANCE.NS", beats_baseline=False),
        prediction(ticker="TCS.NS", predicted_return=-0.02, beats_baseline=False),
    ]
    settings, wh, uni = custom_world(
        tmp_path,
        tickers_of("RELIANCE", "TCS"),
        moves(RELIANCE=(50.0, 51.0), TCS=(50.0, 49.0)),
        gold_predictions=(rows, PREDICTIONS_SCHEMA),
    )
    model = build_market_overview(wh, uni, settings).model
    assert [t.symbol for t in model.top_up] == ["RELIANCE"]
    assert [t.symbol for t in model.top_down] == ["TCS"]
    assert model.rows_beating == 0 and model.rows_total == 2


def test_nifty_block(client):
    nifty = overview(client)["nifty"]
    assert nifty["close"] == 20100.0
    assert nifty["change"] == 100.0
    assert nifty["change_pct"] == 0.5
    assert nifty["date"] == "2026-12-09"
    bars = nifty["bars_1y"]
    dates = [b["date"] for b in bars]
    assert dates[0] >= "2025-12-09" and dates[-1] == "2026-12-09"
    assert dates == sorted(dates) and len(set(dates)) == len(dates)
    assert bars[-1] == {"date": "2026-12-09", "close": 20100.0}


def test_map_has_every_enabled_stock(client):
    entries = overview(client)["map"]
    assert symbols(entries) == ["HDFCBANK", "INFY", "RELIANCE", "TCS"]
    by_symbol = {e["symbol"]: e for e in entries}
    assert by_symbol["RELIANCE"] == {
        "symbol": "RELIANCE",
        "name": "Reliance Industries",
        "market_cap": 1.98e13,  # the latest period (FY2026), unscaled
        "ret_1d_pct": 1.25,
    }
    assert by_symbol["TCS"]["market_cap"] is None and by_symbol["TCS"]["ret_1d_pct"] == 0.0
    assert by_symbol["INFY"]["ret_1d_pct"] is None and by_symbol["HDFCBANK"]["market_cap"] is None


# ---- movers ----------------------------------------------------------------------------


def test_gainers_and_losers_filter_sort_cap_and_break_ties_by_symbol(tmp_path):
    closes = {f"G{k:02d}": (100.0, 100.0 + k) for k in range(1, 13)}
    closes |= {"GA": (100.0, 120.0), "GB": (100.0, 120.0)}  # tied for the top
    closes |= {"L1": (100.0, 99.0), "L2": (100.0, 98.0), "L3": (100.0, 98.0)}
    closes |= {"FLAT": (100.0, 100.0), "NONE": (100.0, None)}
    settings, wh, uni = custom_world(tmp_path, tickers_of(*closes), moves(**closes))
    movers = build_market_overview(wh, uni, settings).movers
    gainers = [r.symbol for r in movers.gainers]
    assert gainers == ["GA", "GB", "G12", "G11", "G10", "G09", "G08", "G07", "G06", "G05"]  # 14 gain; at most 10
    assert [r.symbol for r in movers.losers] == ["L2", "L3", "L1"]  # most negative first, tie by symbol
    assert all(r.ret_1d_pct is not None and r.ret_1d_pct > 0 for r in movers.gainers)
    assert all(r.ret_1d_pct is not None and r.ret_1d_pct < 0 for r in movers.losers)


def test_losers_are_capped_at_ten(tmp_path):
    closes = {f"L{k:02d}": (100.0, 100.0 - k) for k in range(1, 13)}
    settings, wh, uni = custom_world(tmp_path, tickers_of(*closes), moves(**closes))
    result = build_market_overview(wh, uni, settings)
    assert [r.symbol for r in result.movers.losers] == [f"L{k:02d}" for k in range(12, 2, -1)]
    assert result.breadth.down == 12 and result.movers.gainers == []


def test_delivery_spikes_sorted_by_ratio_then_symbol(tmp_path):
    ratios = {"SA": 2.0, "SB": 2.0, "SC": 3.0, "SD": 1.5, "SE": 1.49, "SF": None}
    features = nifty_two_sessions()
    for symbol, ratio in ratios.items():
        features += [
            feature(f"{symbol}.NS", "2026-12-08", 50.0),
            feature(f"{symbol}.NS", "2026-12-09", 51.0, delivery_pct=50.0, delivery_spike=ratio),
        ]
    settings, wh, uni = custom_world(tmp_path, tickers_of(*ratios), features)
    result = build_market_overview(wh, uni, settings)
    # 1.5 itself is a spike (>=); 1.49 and a missing ratio are not.
    assert [r.symbol for r in result.movers.delivery_spikes] == ["SC", "SA", "SB", "SD"]
    assert result.breadth.delivery_spikes == 4


def test_most_news_excludes_stocks_without_last_session_news_and_ties_by_symbol(tmp_path):
    def day(symbol: str, date: str, news_count: int | None) -> dict:
        return {**sentiment(date, 1, 0, 0, 0.1), "ticker": f"{symbol}.NS", "news_count": news_count}

    rows = [
        day("N1", "2026-12-09", 3),
        day("N2", "2026-12-09", 5),
        day("N3", "2026-12-09", 5),
        day("N4", "2026-12-09", 0),
        day("N5", "2026-12-09", None),
        day("N6", "2026-12-08", 9),  # only an older session: not last-session news
    ]
    names = ["N1", "N2", "N3", "N4", "N5", "N6", "N7"]
    settings, wh, uni = custom_world(
        tmp_path,
        tickers_of(*names),
        moves(**{n: (50.0, 51.0) for n in names}),
        gold_sentiment_agg=(rows, SENTIMENT_AGG_SCHEMA),
    )
    result = build_market_overview(wh, uni, settings)
    assert [r.symbol for r in result.movers.most_news] == ["N2", "N3", "N1"]
    assert [(c.symbol, c.count) for c in result.sentiment.most_covered] == [("N2", 5), ("N3", 5), ("N1", 3)]


def test_most_covered_is_capped_at_five_and_most_news_at_ten(tmp_path):
    names = [f"C{k:02d}" for k in range(1, 13)]
    rows = [
        {**sentiment("2026-12-09", 1, 0, 0, 0.1), "ticker": f"{n}.NS", "news_count": k}
        for k, n in enumerate(names, start=1)
    ]
    settings, wh, uni = custom_world(
        tmp_path,
        tickers_of(*names),
        moves(**{n: (50.0, 51.0) for n in names}),
        gold_sentiment_agg=(rows, SENTIMENT_AGG_SCHEMA),
    )
    result = build_market_overview(wh, uni, settings)
    assert [c.symbol for c in result.sentiment.most_covered] == ["C12", "C11", "C10", "C09", "C08"]
    assert [r.symbol for r in result.movers.most_news] == [f"C{k:02d}" for k in range(12, 2, -1)]


def test_a_null_count_day_is_not_covered_news(tmp_path):
    rows = [
        {**sentiment("2026-12-09", None, 1, 1, 0.1), "ticker": "X1.NS", "news_count": 9},  # a null count: no data
        {**sentiment("2026-12-09", 1, 0, 0, 0.1), "ticker": "X2.NS", "news_count": 2},
    ]
    settings, wh, uni = custom_world(
        tmp_path,
        tickers_of("X1", "X2"),
        moves(X1=(50.0, 51.0), X2=(50.0, 51.0)),
        gold_sentiment_agg=(rows, SENTIMENT_AGG_SCHEMA),
    )
    result = build_market_overview(wh, uni, settings)
    assert [(c.symbol, c.count) for c in result.sentiment.most_covered] == [("X2", 2)]
    assert [r.symbol for r in result.movers.most_news] == ["X2"]
    assert result.sentiment.last_session.model_dump() == {"bullish": 1, "bearish": 0, "neutral": 0}


def test_sentiment_table_without_a_date_column_is_empty_not_an_error(tmp_path):
    schema = pa.schema(
        [
            ("ticker", pa.string()),
            ("news_count", pa.int64()),
            ("bullish_count", pa.int64()),
            ("bearish_count", pa.int64()),
            ("neutral_count", pa.int64()),
        ]
    )
    rows = [{"ticker": "RELIANCE.NS", "news_count": 3, "bullish_count": 1, "bearish_count": 0, "neutral_count": 0}]
    settings, wh, uni = custom_world(
        tmp_path, ["RELIANCE.NS"], moves(RELIANCE=(50.0, 51.0)), gold_sentiment_agg=(rows, schema)
    )
    result = build_market_overview(wh, uni, settings)
    assert result.sentiment.daily_14 == [] and result.sentiment.most_covered == []
    assert result.sentiment.last_session.model_dump() == {"bullish": 0, "bearish": 0, "neutral": 0}
    assert result.movers.most_news == []


def test_sentiment_counts_ignore_disabled_stocks_and_incomplete_days(tmp_path):
    rows = [
        {**sentiment("2026-12-08", 1, 1, 1, 0.1), "ticker": "RELIANCE.NS"},
        {**sentiment("2026-12-09", 2, 0, 0, 0.1), "ticker": "RELIANCE.NS"},
        {**sentiment("2026-12-09", 5, 5, 5, 0.1), "ticker": "OTHER.NS"},  # not an enabled stock
        {**sentiment("2026-12-10", None, 4, 4, 0.1), "ticker": "RELIANCE.NS"},  # a null count: not a day with data
    ]
    settings, wh, uni = custom_world(
        tmp_path,
        ["RELIANCE.NS"],
        moves(RELIANCE=(50.0, 51.0)),
        gold_sentiment_agg=(rows, SENTIMENT_AGG_SCHEMA),
    )
    sentiment_block = build_market_overview(wh, uni, settings).sentiment
    assert sentiment_block.last_session.model_dump() == {"bullish": 2, "bearish": 0, "neutral": 0}
    assert [d.model_dump() for d in sentiment_block.daily_14] == [
        {"date": "2026-12-08", "bullish": 1, "bearish": 1, "neutral": 1},
        {"date": "2026-12-09", "bullish": 2, "bearish": 0, "neutral": 0},
    ]


def test_daily_14_is_the_last_14_dates_with_rows(tmp_path):
    days = [f"2026-11-{d:02d}" for d in range(1, 21)]  # 20 dates
    rows = [sentiment(d, 1, 0, 0, 0.1) for d in days]
    settings, wh, uni = custom_world(
        tmp_path,
        ["RELIANCE.NS"],
        moves(RELIANCE=(50.0, 51.0)),
        gold_sentiment_agg=(rows, SENTIMENT_AGG_SCHEMA),
    )
    block = build_market_overview(wh, uni, settings).sentiment
    assert [d.date for d in block.daily_14] == days[-14:]
    assert block.last_session.model_dump() == {"bullish": 0, "bearish": 0, "neutral": 0}  # none on 2026-12-09
    assert block.most_covered == []


def test_sentiment_dated_after_the_last_session_never_leaks(tmp_path):
    rows = [
        {**sentiment("2026-12-08", 1, 0, 0, 0.1), "news_count": 3},
        {**sentiment("2026-12-09", 2, 1, 0, 0.2), "news_count": 4},
        {**sentiment("2026-12-12", 5, 5, 5, 0.9), "news_count": 9},  # a Saturday: after the last session
    ]
    settings, wh, uni = custom_world(
        tmp_path,
        ["RELIANCE.NS"],
        moves(RELIANCE=(50.0, 51.0)),
        gold_sentiment_agg=(rows, SENTIMENT_AGG_SCHEMA),
    )
    client = TestClient(create_app(settings))
    body = overview(client)
    assert body["as_of"] == "2026-12-09"
    daily = body["sentiment"]["daily_14"]
    assert [d["date"] for d in daily] == ["2026-12-08", "2026-12-09"]
    assert daily[-1] == {"date": "2026-12-09", "bullish": 2, "bearish": 1, "neutral": 0}
    assert body["sentiment"]["last_session"] == {"bullish": 2, "bearish": 1, "neutral": 0}  # the last bar's counts
    assert body["sentiment"]["most_covered"] == [{"symbol": "RELIANCE", "count": 4}]
    detail = client.get("/api/stocks/RELIANCE").json()
    assert [d["date"] for d in detail["sentiment_daily"]] == ["2026-12-08", "2026-12-09"]
    assert detail["sentiment_daily"][-1]["avg"] == 0.2
    assert stock(client, "RELIANCE")["sentiment_7d"] == {"bullish": 3, "bearish": 1, "neutral": 0, "avg": 0.15}


# ---- the model block -------------------------------------------------------------------


def test_model_block_uses_the_one_strict_model_rule_and_beating_rows_only(tmp_path):
    def p(symbol: str, predicted: float, accuracy: float | None = None, **overrides) -> dict:
        return prediction(
            ticker=f"{symbol}.NS",
            predicted_return=predicted,
            implied_close=100.0 + predicted * 1000,
            test_direction_accuracy=accuracy,
            **overrides,
        )

    rows = [
        p("M1", 0.02, 0.50),
        p("M1", 0.99, 0.99, as_of_date="2026-12-01"),  # an older prediction: not the latest
        p("M2", 0.01, 0.60),
        p("M3", -0.03, 0.70),
        p("M4", -0.01, None),  # no accuracy: left out of the median, still a model
        p("M5", 0.09, 0.80, beats_baseline=False, as_of_date="2026-12-08"),  # included in top lists from all eligible
        p("M6", 0.05, 0.10, baseline_return=None, as_of_date="2026-12-11"),  # not eligible at all
        p("M7", 0.0, 0.55),  # beats the baseline with an estimate of exactly 0: in neither list
    ]
    names = ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"]  # M8 has no prediction
    settings, wh, uni = custom_world(
        tmp_path,
        tickers_of(*names),
        moves(**{n: (50.0, 51.0) for n in names}),
        gold_predictions=(rows, PREDICTIONS_SCHEMA),
    )
    model = build_market_overview(wh, uni, settings).model
    assert model.rows_total == 6  # M1-M5 and M7
    assert model.rows_beating == 5  # all but M5
    assert model.as_of_date == "2026-12-09"  # M6's later date does not count
    assert model.test_direction_accuracy_pct == 60.0  # median of 50, 60, 70, 80, 55 (M4's null is skipped)
    assert model.baseline_direction_accuracy_pct is None
    assert [t.symbol for t in model.top_up] == ["M5", "M1", "M2"]
    assert [t.symbol for t in model.top_down] == ["M3", "M4"]  # most negative first


def test_model_top_lists_hold_at_most_five_ties_broken_by_symbol(tmp_path):
    names = [f"T{k}" for k in range(1, 8)]
    rows = [prediction(ticker=f"{n}.NS", predicted_return=0.01) for n in names]
    rows += [prediction(ticker=f"{n}.NS", predicted_return=-0.02) for n in ("D2", "D1")]
    all_names = names + ["D1", "D2"]
    settings, wh, uni = custom_world(
        tmp_path,
        tickers_of(*all_names),
        moves(**{n: (50.0, 51.0) for n in all_names}),
        gold_predictions=(rows, PREDICTIONS_SCHEMA),
    )
    model = build_market_overview(wh, uni, settings).model
    assert [t.symbol for t in model.top_up] == ["T1", "T2", "T3", "T4", "T5"]
    assert [t.symbol for t in model.top_down] == ["D1", "D2"]
    assert model.rows_total == 9 and model.rows_beating == 9


def test_model_block_without_any_prediction_is_null_not_zero(tmp_path):
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], moves(RELIANCE=(50.0, 51.0)))
    model = build_market_overview(wh, uni, settings).model
    assert model.model_dump() == {
        "as_of_date": None,
        "rows_total": 0,
        "rows_beating": 0,
        "test_direction_accuracy_pct": None,
        "baseline_direction_accuracy_pct": None,
        "top_up": [],
        "top_down": [],
    }


# ---- nifty and map ---------------------------------------------------------------------


def test_nifty_bars_start_on_or_after_one_year_back_and_keep_a_null_close(tmp_path):
    features = [
        feature("^NSEI", "2025-12-08", 90.0),  # before the window
        feature("^NSEI", "2025-12-09", 95.0),  # exactly one year back: in
        feature("^NSEI", "2026-06-01", None),  # a session with no close: a bar with a null close
        feature("^NSEI", "2026-12-08", 100.0),
        feature("^NSEI", "2026-12-09", 101.0),
        feature("RELIANCE.NS", "2026-12-09", 51.0),
    ]
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], features)
    nifty = build_market_overview(wh, uni, settings).nifty
    assert [(b.date, b.close) for b in nifty.bars_1y] == [
        ("2025-12-09", 95.0),
        ("2026-06-01", None),
        ("2026-12-08", 100.0),
        ("2026-12-09", 101.0),
    ]
    assert (nifty.close, nifty.change, nifty.change_pct, nifty.date) == (101.0, 1.0, 1.0, "2026-12-09")


def test_nifty_with_a_null_latest_close_is_all_null(tmp_path):
    features = [feature("^NSEI", "2026-12-08", 100.0), feature("^NSEI", "2026-12-09", None)]
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], features)
    nifty = build_market_overview(wh, uni, settings).nifty
    assert (nifty.close, nifty.change, nifty.change_pct, nifty.date) == (None, None, None, None)
    assert [(b.date, b.close) for b in nifty.bars_1y] == [("2026-12-08", 100.0), ("2026-12-09", None)]


def test_without_a_nifty_there_are_no_bars_and_a_null_block(tmp_path):
    features = [feature("RELIANCE.NS", "2026-12-08", 50.0), feature("RELIANCE.NS", "2026-12-09", 51.0)]
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], features)
    result = build_market_overview(wh, uni, settings)
    assert result.as_of == "2026-12-09"
    nifty = result.nifty
    assert (nifty.close, nifty.change, nifty.change_pct, nifty.date, nifty.bars_1y) == (None, None, None, None, [])


def test_map_market_cap_comes_from_the_latest_period(tmp_path):
    def fundamentals(symbol: str, period: str, cap: float | None) -> dict:
        return {"ticker": f"{symbol}.NS", "period": period, "market_cap": cap}

    rows = [
        fundamentals("MA", "FY2026", 1.0e13),
        fundamentals("MA", "FY2027", 3.0e13),
        fundamentals("MA", "FY2025", 2.0e13),
        fundamentals("MB", "FY2026", None),
    ]
    settings, wh, uni = custom_world(
        tmp_path,
        tickers_of("MA", "MB", "MC"),
        moves(MA=(50.0, 51.0), MB=(50.0, 50.0), MC=(50.0, None)),
        silver_fundamentals=(rows, FUNDAMENTALS_SCHEMA),
    )
    entries = {e.symbol: e for e in build_market_overview(wh, uni, settings).map}
    assert entries["MA"].market_cap == 3.0e13 and entries["MA"].ret_1d_pct == 2.0
    assert entries["MB"].market_cap is None and entries["MB"].ret_1d_pct == 0.0
    assert entries["MC"].market_cap is None and entries["MC"].ret_1d_pct is None


def test_empty_warehouse_gives_nulls_and_zeros_not_an_error(tmp_path):
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], [])
    result = build_market_overview(wh, uni, settings)
    assert result.as_of is None
    assert result.nifty.close is None and result.nifty.bars_1y == []
    assert result.breadth.model_dump() == {"up": 0, "down": 0, "unchanged": 0, "missing": 1, "delivery_spikes": 0}
    assert result.movers.gainers == [] and result.movers.most_news == []
    assert [e.symbol for e in result.map] == ["RELIANCE"]
    assert result.sentiment.daily_14 == [] and result.model.as_of_date is None


def test_overview_is_one_snapshot(tmp_path):
    """as_of is the loaded snapshot's latest session, the same date the rows and the Nifty block carry."""
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], moves(RELIANCE=(50.0, 51.0)))
    result = build_market_overview(wh, uni, settings)
    assert result.as_of == result.nifty.date == result.movers.gainers[0].date == "2026-12-09"


# ---- auth ------------------------------------------------------------------------------


def test_overview_requires_login(wh_root, config_root, tmp_path):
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
    response = TestClient(create_app(settings, session_checker=_NobodySignedIn())).get("/api/market/overview")
    assert response.status_code == 401
    assert response.json() == {"detail": "login required"}


FORBIDDEN_PREDICTION_TERMS = (
    "predicted_return",
    "implied_close",
    "beats_baseline",
    "baseline_return",
    "direction_accuracy",
    "gold_predictions",
    "gold_prediction_guesses",
    "gold_prediction_outcomes",
    "gold_prediction_backtests",
    "beats_always_up",
    "always_up_pct",
    '"forecasts"',
)


def _session_client(wh_root, config_root, tmp_path) -> TestClient:
    def whoami(request: httpx.Request) -> httpx.Response:
        cookie = request.headers.get("cookie", "")
        identities = {
            "finaimine_ui_session=viewer-off": {"user": "val", "role": "viewer", "predictions": False},
            "finaimine_ui_session=viewer-on": {"user": "val", "role": "viewer", "predictions": True},
            "finaimine_ui_session=reader-off": {"user": "alex", "role": "reader", "predictions": False},
            "finaimine_ui_session=reader-on": {"user": "alex", "role": "reader", "predictions": True},
        }
        if cookie in identities:
            return httpx.Response(200, json=identities[cookie])
        return httpx.Response(401, json={"detail": "login required"})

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
    checker = SessionChecker("http://workspace.test:8090", transport=httpx.MockTransport(whoami))
    return TestClient(create_app(settings, session_checker=checker))


def _assert_no_prediction_terms(payload: dict) -> None:
    encoded = json.dumps(payload)
    for term in FORBIDDEN_PREDICTION_TERMS:
        assert term not in encoded, f"Unexpected prediction term {term!r} in response"


@pytest.mark.parametrize("cookie", ["viewer-off", "reader-off"])
def test_http_routes_hide_predictions_and_never_mutate_cached_rows(wh_root, config_root, tmp_path, cookie):
    c = _session_client(wh_root, config_root, tmp_path)

    # First hit as viewer/predictions=False (cold cache)
    c.cookies.set("finaimine_ui_session", cookie)
    ov_hidden = c.get("/api/market/overview").json()
    assert ov_hidden["model"] is None
    assert "model" in ov_hidden
    assert ov_hidden["source"] == STOCK_SOURCE_NO_PREDICTIONS
    assert "gold_predictions" not in ov_hidden["source"]
    for group in ("gainers", "losers", "delivery_spikes", "most_news"):
        assert all(row["model"] is None for row in ov_hidden["movers"][group])
    _assert_no_prediction_terms(ov_hidden)

    stocks_hidden = c.get("/api/stocks").json()
    assert stocks_hidden["source"] == STOCK_SOURCE_NO_PREDICTIONS
    assert all(row["model"] is None for row in stocks_hidden["stocks"])
    _assert_no_prediction_terms(stocks_hidden)

    detail_hidden = c.get("/api/stocks/RELIANCE").json()
    assert detail_hidden["source"] == STOCK_SOURCE_NO_PREDICTIONS
    assert "model" in detail_hidden and detail_hidden["model"] is None
    _assert_no_prediction_terms(detail_hidden)

    # Reader immediately after gets full predictions (viewer call did not poison memoised cache)
    c.cookies.set("finaimine_ui_session", "reader-on")
    ov_reader = c.get("/api/market/overview").json()
    assert ov_reader["model"] is not None and ov_reader["model"]["rows_beating"] == 2
    assert ov_reader["source"] == STOCK_SOURCE
    assert ov_reader["movers"]["gainers"][0]["model"] is not None

    stocks_reader = c.get("/api/stocks").json()
    assert stocks_reader["source"] == STOCK_SOURCE
    reliance_reader = next(r for r in stocks_reader["stocks"] if r["symbol"] == "RELIANCE")
    assert reliance_reader["model"] is not None

    detail_reader = c.get("/api/stocks/RELIANCE").json()
    assert detail_reader["source"] == STOCK_SOURCE
    assert detail_reader["model"] is not None

    # Viewer immediately after reader still sees no predictions (reader call did not leak)
    c.cookies.set("finaimine_ui_session", cookie)
    ov_hidden_again = c.get("/api/market/overview").json()
    assert ov_hidden_again["model"] is None
    assert all(row["model"] is None for row in ov_hidden_again["movers"]["gainers"])
    _assert_no_prediction_terms(ov_hidden_again)
    _assert_no_prediction_terms(c.get("/api/stocks").json())
    _assert_no_prediction_terms(c.get("/api/stocks/RELIANCE").json())

    # Other read endpoints also carry no prediction fields.
    for path in (
        "/api/stocks/RELIANCE/history",
        "/api/index/nifty50/history",
        "/api/search?q=rel",
        "/api/news",
        "/api/funds",
        "/api/funds/120716",
    ):
        resp = c.get(path)
        assert resp.status_code == 200, path
        _assert_no_prediction_terms(resp.json())


def test_viewer_with_predictions_enabled_sees_http_predictions(wh_root, config_root, tmp_path):
    c = _session_client(wh_root, config_root, tmp_path)
    c.cookies.set("finaimine_ui_session", "viewer-on")
    ov = c.get("/api/market/overview").json()
    assert ov["source"] == STOCK_SOURCE
    assert ov["model"] is not None and ov["model"]["rows_beating"] == 2
    stocks = c.get("/api/stocks").json()
    assert stocks["source"] == STOCK_SOURCE
    assert next(r for r in stocks["stocks"] if r["symbol"] == "RELIANCE")["model"] is not None
    detail = c.get("/api/stocks/RELIANCE").json()
    assert detail["source"] == STOCK_SOURCE and detail["model"] is not None
