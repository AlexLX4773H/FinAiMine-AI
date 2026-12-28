import dataclasses
import json
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pytest
from deltalake import write_deltalake
from fastapi.testclient import TestClient

from config.settings import load_settings
from core import stock_rows
from core.market import build_market_overview
from core.search import search
from core.stock_rows import build_detail, build_stock_history, build_stocks_response, load_snapshot
from core.universe import load_universe
from core.warehouse import TABLES, Warehouse
from main import create_app
from tests.factories import (
    FUNDAMENTALS_SCHEMA,
    PREDICTIONS_SCHEMA,
    SENTIMENT_AGG_SCHEMA,
    STOCK_FEATURES_SCHEMA,
    _write,
)


def stock(client, symbol: str) -> dict:
    body = client.get("/api/stocks").json()
    return next(s for s in body["stocks"] if s["symbol"] == symbol)


def test_list_shape_and_order(client):
    response = client.get("/api/stocks")
    assert response.status_code == 200
    body = response.json()
    assert [s["symbol"] for s in body["stocks"]] == ["HDFCBANK", "INFY", "RELIANCE", "TCS"]
    assert body["as_of"] == "2026-12-09"
    assert body["source"] == "gold_stock_features,gold_sentiment_agg,gold_predictions,silver_fundamentals"
    assert len(body["nifty_spark_30"]) == 30
    assert body["nifty_spark_30"][-1] == 20100.0
    assert body["nifty_spark_30"][-2] == 20000.0


def test_reliance_row_values(client):
    row = stock(client, "RELIANCE")
    assert row["ticker"] == "RELIANCE.NS"
    assert row["name"] == "Reliance Industries"
    assert row["date"] == "2026-12-09"
    assert row["close"] == 2936.25
    assert row["change"] == 36.25
    assert row["ret_1d_pct"] == 1.25
    assert row["ret_1w_pct"] == pytest.approx((2936.25 / 2400.0 - 1) * 100, abs=1e-4)
    assert row["ret_1m_pct"] == 46.8125
    assert row["ret_1y_pct"] == 83.5156  # 2936.25 / 1600 on 2025-12-09
    assert row["excess_1d_pts"] == 0.75
    assert row["excess_1m_pts"] == 46.3125  # the Nifty is up 0.5% over the month
    assert row["rsi_14"] == 64.8
    assert row["delivery_pct"] == 60.0
    assert row["delivery_spike"] is True
    assert row["delivery_avg_20_pct"] == 37.5
    assert row["sentiment_7d"] == {"bullish": 14, "bearish": 7, "neutral": 7, "avg": 0.2}
    assert row["model"] == {"predicted_return_pct": 0.42, "implied_close": 2948.58, "beats_baseline": True}
    assert row["pe"] == 24.1
    assert row["market_cap"] == 1.98e13
    assert row["volatility_20d_pct"] == 20.0
    assert row["pos_52w"] == 0.9575
    assert row["above_sma_200"] is True
    assert len(row["spark_30"]) == 30
    assert row["spark_30"][-2:] == [2900.0, 2936.25]


def test_tcs_spike_false_below_ratio(client):
    row = stock(client, "TCS")
    assert row["delivery_spike"] is False
    assert row["delivery_avg_20_pct"] == 40.0
    assert row["rsi_14"] is None
    assert row["above_sma_200"] is None
    assert row["model"] == {"predicted_return_pct": -0.31, "implied_close": 2948.58, "beats_baseline": True}
    assert row["pe"] is None
    assert row["sentiment_7d"] == {"bullish": 1, "bearish": 0, "neutral": 0, "avg": 0.6}


def test_stock_with_missing_last_close_is_null_not_previous(client):
    row = stock(client, "INFY")
    assert row["close"] is None
    assert row["date"] is None
    assert row["change"] is None
    for key in ("ret_1d_pct", "ret_1w_pct", "ret_1m_pct", "ret_1y_pct", "excess_1d_pts", "excess_1m_pts"):
        assert row[key] is None
    assert row["above_sma_200"] is None
    # the gap shows up as a gap, and earlier sessions keep their closes
    assert row["spark_30"][-1] is None
    assert row["spark_30"][:-1] == [1500.0] * 29


def test_enabled_stock_without_data_is_listed_with_nulls(client):
    row = stock(client, "HDFCBANK")
    assert row["close"] is None
    assert row["date"] is None
    assert row["spark_30"] == [None] * 30
    assert row["model"] is None
    assert row["delivery_spike"] is False
    assert row["delivery_avg_20_pct"] is None
    assert row["sentiment_7d"] == {"bullish": 0, "bearish": 0, "neutral": 0, "avg": None}
    assert row["pe"] is None
    assert row["market_cap"] is None


def test_detail_reliance(client):
    response = client.get("/api/stocks/RELIANCE")
    assert response.status_code == 200
    body = response.json()
    assert body["as_of"] == "2026-12-09"
    assert body["symbol"] == "RELIANCE"
    assert body["ticker"] == "RELIANCE.NS"
    assert body["name"] == "Reliance Industries"

    quote = body["quote"]
    assert quote["date"] == "2026-12-09"
    assert quote["close"] == 2936.25
    assert quote["prev_close"] == 2900.0
    assert quote["change"] == 36.25
    assert quote["change_pct"] == 1.25
    assert quote["excess_1d_pts"] == 0.75
    assert quote["open"] == 2936.25
    assert quote["high"] == round(2936.25 * 1.01, 2)
    assert quote["low"] == round(2936.25 * 0.99, 2)
    assert quote["volume"] == 1_000_000.0
    assert quote["delivery_pct"] == 60.0
    assert quote["delivery_avg_20_pct"] == 37.5
    assert quote["delivery_spike"] is True
    assert quote["week_52_high"] == 3000.0
    assert quote["week_52_low"] == 1500.0
    assert quote["pos_52w"] == 0.9575

    technicals = body["technicals"]
    assert technicals["rsi_14"] == 64.8
    assert technicals["sma_200"] == 2100.0
    assert technicals["sma_20"] is None
    assert technicals["volatility_20d_pct"] == 20.0

    model = body["model"]
    assert model["as_of_date"] == "2026-12-09"
    assert model["predicted_return_pct"] == 0.42
    assert model["baseline_return_pct"] == 0.05
    assert model["implied_close"] == 2948.58
    assert model["beats_baseline"] is True
    assert model["test_direction_accuracy_pct"] == 54.1
    assert model["baseline_direction_accuracy_pct"] == 50.3
    assert model["test_mae_return_pct"] == 1.12
    assert model["baseline_mae_return_pct"] == 1.25
    assert model["model_version"] == "v1"
    assert model["horizon"] == "1-session"
    assert model["train_end_date"] == "2026-06-30"

    fundamentals = body["fundamentals"]
    assert fundamentals["period"] == "FY2026"
    assert fundamentals["pe"] == 24.1
    assert fundamentals["dividend_yield_pct"] == 0.45
    assert fundamentals["profit_margin_pct"] == 9.1
    assert fundamentals["market_cap"] == 1.98e13
    assert fundamentals["pb"] is None

    days = body["sentiment_daily"]
    assert len(days) == 7
    assert days[-1] == {"date": "2026-12-09", "bullish": 2, "bearish": 1, "neutral": 1, "avg": 0.2}
    assert [d["date"] for d in days] == sorted(d["date"] for d in days)


def test_detail_of_stock_without_data_is_all_null(client):
    body = client.get("/api/stocks/HDFCBANK").json()
    assert body["quote"]["close"] is None
    assert body["quote"]["prev_close"] is None
    assert body["quote"]["delivery_spike"] is False
    assert body["model"] is None
    assert body["fundamentals"] is None
    assert body["sentiment_daily"] == []


def test_detail_with_missing_last_close_has_null_quote(client):
    quote = client.get("/api/stocks/INFY").json()["quote"]
    assert quote["close"] is None
    assert quote["change"] is None
    assert quote["change_pct"] is None
    assert quote["date"] is None


def test_detail_symbol_case_insensitive(client):
    response = client.get("/api/stocks/reliance")
    assert response.status_code == 200
    assert response.json()["symbol"] == "RELIANCE"


def test_detail_unknown_is_404(client):
    response = client.get("/api/stocks/XYZ")
    assert response.status_code == 404
    assert response.json() == {"detail": "FinAiMine doesn't track XYZ."}


def test_404_names_the_normalised_symbol(client):
    response = client.get("/api/stocks/xyz")
    assert response.json() == {"detail": "FinAiMine doesn't track XYZ."}


def test_disabled_stock_is_404(client):
    response = client.get("/api/stocks/WIPRO")
    assert response.status_code == 404
    assert response.json() == {"detail": "FinAiMine doesn't track WIPRO."}


def test_nifty_is_never_a_stock(client):
    assert client.get("/api/stocks/%5ENSEI").status_code == 404


def test_delivery_spike_ratio_comes_from_settings(settings, wh_root, config_root):
    wh = Warehouse(wh_root)
    uni = load_universe(config_root, wh)
    rows = build_stocks_response(wh, uni, settings).stocks
    assert {r.symbol: r.delivery_spike for r in rows}["TCS"] is False

    lowered = dataclasses.replace(settings, delivery_spike_ratio=1.1)
    rows = build_stocks_response(wh, uni, lowered).stocks
    assert {r.symbol: r.delivery_spike for r in rows}["TCS"] is True


def test_missing_ratio_is_false_never_none(settings, wh_root, config_root):
    wh = Warehouse(wh_root)
    uni = load_universe(config_root, wh)
    rows = build_stocks_response(wh, uni, settings).stocks
    infy = next(r for r in rows if r.symbol == "INFY")
    assert infy.delivery_spike is False
    assert infy.delivery_avg_20_pct is None


def test_build_detail_returns_none_for_unknown(settings, wh_root, config_root):
    wh = Warehouse(wh_root)
    uni = load_universe(config_root, wh)
    assert build_detail(wh, uni, settings, "XYZ") is None
    assert build_detail(wh, uni, settings, "WIPRO") is None
    detail = build_detail(wh, uni, settings, " reliance.ns ")
    assert detail is not None and detail.symbol == "RELIANCE"


def test_nifty_series_is_indexed_by_session_dates(wh_root):
    series = load_snapshot(Warehouse(wh_root)).nifty
    assert series.index[-1].isoformat() == "2026-12-09"
    assert series.iloc[-1] == 20100.0
    assert series.iloc[-2] == 20000.0


def test_calendar_is_the_union_of_dates_when_nifty_is_absent(settings, wh_root, config_root):
    rows = [
        {"ticker": "RELIANCE.NS", "date": "2026-12-07", "close": 100.0},
        {"ticker": "RELIANCE.NS", "date": "2026-12-08", "close": 110.0},
        {"ticker": "TCS.NS", "date": "2026-12-07", "close": 200.0},
        {"ticker": "TCS.NS", "date": "2026-12-08", "close": 200.0},
        {"ticker": "TCS.NS", "date": "2026-12-09", "close": 210.0},
    ]
    _write(wh_root, "gold_stock_features", rows, STOCK_FEATURES_SCHEMA, ["ticker"])
    wh = Warehouse(wh_root)
    uni = load_universe(config_root, wh)

    response = build_stocks_response(wh, uni, settings)
    stocks, nifty_spark = response.stocks, response.nifty_spark_30
    by_symbol = {r.symbol: r for r in stocks}

    assert nifty_spark == [None] * 30
    assert by_symbol["TCS"].close == 210.0
    assert by_symbol["TCS"].spark_30 == [None] * 27 + [200.0, 200.0, 210.0]
    # RELIANCE has no row on the latest session, so nothing about it is carried forward
    reliance = by_symbol["RELIANCE"]
    assert reliance.close is None and reliance.change is None and reliance.ret_1d_pct is None
    assert reliance.spark_30 == [None] * 27 + [100.0, 110.0, None]
    assert reliance.excess_1d_pts is None


def custom_world(tmp_path, tickers: list[str], features: list[dict], **tables: tuple[list[dict], object]):
    """A tiny warehouse and universe of one's own; returns (settings, warehouse, universe)."""
    wh_root, config_root = tmp_path / "wh", tmp_path / "cfg"
    _write(wh_root, "gold_stock_features", features, STOCK_FEATURES_SCHEMA, ["ticker"])
    for key, (rows, schema) in tables.items():
        _write(wh_root, key, rows, schema)
    config_root.mkdir()
    (config_root / "universe.json").write_text(
        json.dumps({"stocks": [{"ticker": t, "enabled": True, "name": t} for t in tickers]}), encoding="utf-8"
    )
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
    wh = Warehouse(wh_root)
    return settings, wh, load_universe(config_root, wh)


def two_sessions(*tickers: str) -> list[dict]:
    rows = [{"ticker": "^NSEI", "date": d, "close": c} for d, c in (("2026-12-08", 100.0), ("2026-12-09", 101.0))]
    for t in tickers:
        rows += [{"ticker": t, "date": "2026-12-08", "close": 50.0}, {"ticker": t, "date": "2026-12-09", "close": 51.0}]
    return rows


def prediction(**overrides) -> dict:
    row = {
        "ticker": "RELIANCE.NS",
        "as_of_date": "2026-12-09",
        "predicted_return": 0.01,
        "implied_close": 51.5,
        "baseline_return": 0.001,
        "model_version": "v1",
        "horizon": "1-session",
        "beats_baseline": True,
    }
    return {**row, **overrides}


@pytest.mark.parametrize("missing", ["baseline_return", "model_version", "horizon", "implied_close", "beats_baseline"])
def test_model_is_null_in_row_and_detail_when_a_required_field_is_missing(tmp_path, missing):
    settings, wh, uni = custom_world(
        tmp_path,
        ["RELIANCE.NS"],
        two_sessions("RELIANCE.NS"),
        gold_predictions=([prediction(**{missing: None})], PREDICTIONS_SCHEMA),
    )
    rows = build_stocks_response(wh, uni, settings).stocks
    detail = build_detail(wh, uni, settings, "RELIANCE")
    assert rows[0].model is None
    assert detail is not None and detail.model is None


def test_model_is_the_same_in_row_and_detail(tmp_path):
    settings, wh, uni = custom_world(
        tmp_path,
        ["RELIANCE.NS"],
        two_sessions("RELIANCE.NS"),
        gold_predictions=([prediction()], PREDICTIONS_SCHEMA),
    )
    rows = build_stocks_response(wh, uni, settings).stocks
    detail = build_detail(wh, uni, settings, "RELIANCE")
    assert rows[0].model is not None and detail is not None and detail.model is not None
    assert rows[0].model.model_dump() == {
        "predicted_return_pct": detail.model.predicted_return_pct,
        "implied_close": detail.model.implied_close,
        "beats_baseline": detail.model.beats_baseline,
    }


def test_non_canonical_date_strings_are_normalised_once(tmp_path):
    features = [
        {**r, "date": r["date"] + " 00:00:00"} for r in two_sessions("RELIANCE.NS")
    ]
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], features)
    response = build_stocks_response(wh, uni, settings)
    stocks, nifty_spark = response.stocks, response.nifty_spark_30
    row = stocks[0]
    assert row.date == "2026-12-09"
    assert row.close == 51.0
    assert row.ret_1d_pct == 2.0
    assert nifty_spark[-2:] == [100.0, 101.0]
    detail = build_detail(wh, uni, settings, "RELIANCE")
    assert detail is not None and detail.as_of == "2026-12-09" and detail.quote.close == 51.0


def test_list_as_of_comes_from_the_rows_snapshot(client):
    body = client.get("/api/stocks").json()
    assert body["as_of"] == "2026-12-09"
    assert body["stocks"][2]["date"] == body["as_of"]


def sentiment(day: str, bullish, bearish, neutral, avg) -> dict:
    return {
        "ticker": "RELIANCE.NS",
        "date": day,
        "avg_sentiment": avg,
        "news_count": 1,
        "bullish_count": bullish,
        "bearish_count": bearish,
        "neutral_count": neutral,
    }


def test_sentiment_skips_days_with_a_null_count(tmp_path):
    days = [
        sentiment("2026-12-07", 1, 0, 0, 0.5),
        sentiment("2026-12-08", None, 2, 2, 0.9),  # no bullish count: not a day with data
        sentiment("2026-12-09", 3, 1, 0, 0.1),
    ]
    settings, wh, uni = custom_world(
        tmp_path, ["RELIANCE.NS"], two_sessions("RELIANCE.NS"), gold_sentiment_agg=(days, SENTIMENT_AGG_SCHEMA)
    )
    row = build_stocks_response(wh, uni, settings).stocks[0]
    assert row.sentiment_7d.model_dump() == {"bullish": 4, "bearish": 1, "neutral": 0, "avg": 0.3}
    detail = build_detail(wh, uni, settings, "RELIANCE")
    assert detail is not None
    assert [d.date for d in detail.sentiment_daily] == ["2026-12-07", "2026-12-09"]


def test_fundamentals_use_the_latest_period_whatever_the_row_order(tmp_path):
    def fundamentals(period: str, pe: float) -> dict:
        return {"ticker": "RELIANCE.NS", "period": period, "pe_ratio": pe}

    rows = [fundamentals("FY2026", 24.1), fundamentals("FY2027", 30.0), fundamentals("FY2025", 22.0)]
    settings, wh, uni = custom_world(
        tmp_path, ["RELIANCE.NS"], two_sessions("RELIANCE.NS"), silver_fundamentals=(rows, FUNDAMENTALS_SCHEMA)
    )
    assert build_stocks_response(wh, uni, settings).stocks[0].pe == 30.0
    detail = build_detail(wh, uni, settings, "RELIANCE")
    assert detail is not None and detail.fundamentals is not None
    assert (detail.fundamentals.period, detail.fundamentals.pe) == ("FY2027", 30.0)


def test_symbols_with_ampersand_and_hyphen(tmp_path):
    tickers = ["M&M.NS", "BAJAJ-AUTO.NS"]
    settings, wh, uni = custom_world(tmp_path, tickers, two_sessions(*tickers))
    client = TestClient(create_app(settings))
    listed = [s["symbol"] for s in client.get("/api/stocks").json()["stocks"]]
    assert listed == ["BAJAJ-AUTO", "M&M"]
    assert client.get("/api/stocks/M%26M").json()["ticker"] == "M&M.NS"
    assert client.get("/api/stocks/bajaj-auto").json()["ticker"] == "BAJAJ-AUTO.NS"
    assert client.get("/api/stocks/M%26X").json() == {"detail": "FinAiMine doesn't track M&X."}


def test_prediction_dates_that_are_timestamps_come_out_as_iso_dates(tmp_path):
    schema = PREDICTIONS_SCHEMA
    for name in ("as_of_date", "train_end_date"):
        schema = schema.set(schema.get_field_index(name), pa.field(name, pa.timestamp("us")))
    row = prediction(as_of_date=pd.Timestamp("2026-12-09"), train_end_date=pd.Timestamp("2026-06-30 00:00"))
    settings, wh, uni = custom_world(
        tmp_path, ["RELIANCE.NS"], two_sessions("RELIANCE.NS"), gold_predictions=([row], schema)
    )
    detail = build_detail(wh, uni, settings, "RELIANCE")
    assert detail is not None and detail.model is not None
    assert detail.model.as_of_date == "2026-12-09"
    assert detail.model.train_end_date == "2026-06-30"
    assert build_market_overview(wh, uni, settings).model.as_of_date == "2026-12-09"


def _count_calls(monkeypatch, module, name: str) -> list[int]:
    calls: list[int] = []
    real = getattr(module, name)

    def counted(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(module, name, counted)
    return calls


def test_snapshot_and_views_are_built_once_per_table_version(monkeypatch, settings, wh_root, config_root):
    wh = Warehouse(wh_root, recheck_s=0.0)
    uni = load_universe(config_root, wh)
    snapshots = _count_calls(monkeypatch, stock_rows, "_build_snapshot")
    views = _count_calls(monkeypatch, stock_rows, "stock_views")

    first = build_stocks_response(wh, uni, settings)
    build_market_overview(wh, uni, settings)
    search(wh, uni, settings, "r")
    build_detail(wh, uni, settings, "RELIANCE")
    build_stock_history(wh, uni, settings, "RELIANCE", None, None)
    assert build_stocks_response(wh, uni, settings) == first
    assert (len(snapshots), len(views)) == (1, 1)  # every stock-backed call after the first is a cache hit

    build_stocks_response(wh, uni, dataclasses.replace(settings, delivery_spike_ratio=1.1))
    assert (len(snapshots), len(views)) == (1, 2)  # a different spike ratio: new views, same snapshot

    extra = pd.DataFrame([{"ticker": "^NSEI", "date": "2026-12-10", "close": 20200.0}], columns=STOCK_FEATURES_SCHEMA.names)
    write_deltalake(
        str(wh_root / TABLES["gold_stock_features"]),
        pa.Table.from_pandas(extra, schema=STOCK_FEATURES_SCHEMA, preserve_index=False),
        mode="append",
    )
    assert build_stocks_response(wh, uni, settings).as_of == "2026-12-10"
    assert (len(snapshots), len(views)) == (2, 3)  # the table moved: both rebuilt


@pytest.mark.parametrize("newest_first", [True, False])
def test_the_version_issued_last_wins_when_two_share_a_day(newest_first):
    rows = [
        prediction(model_version="3.0", predicted_return=-0.01, _predicted_at="2026-12-28T06:02:55+00:00"),
        prediction(model_version="v2.0-return-gb", predicted_return=0.02, _predicted_at="2026-12-27T17:03:41+00:00"),
    ]
    frame = pd.DataFrame(rows if newest_first else rows[::-1])
    model = stock_rows.model_for(SimpleNamespace(predictions={"RELIANCE.NS": frame}), "RELIANCE.NS")
    assert model.model_version == "3.0" and model.predicted_return_pct == -1.0
