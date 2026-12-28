"""Builds the fixture world every API test asserts against.

Column names and types are the real ones from FinAiMine-Data (etl/create_gold_tables.py and
create_silver_tables.py). Only columns the API reads are written; a column with no fixture
value is null, never 0. Dates are YYYY-MM-DD strings, as in the real tables.
"""

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
from deltalake import write_deltalake

from core.warehouse import TABLES

FIRST_SESSION = "2023-09-01"
LAST_SESSION = "2026-12-09"  # the latest NSE session in the fixture world
LAST_NAV_DATE = "2026-12-08"

STRING, DOUBLE, BIGINT, BOOLEAN = pa.string(), pa.float64(), pa.int64(), pa.bool_()

STOCK_FEATURES_SCHEMA = pa.schema(
    [
        ("ticker", STRING),
        ("date", STRING),
        ("open", DOUBLE),
        ("high", DOUBLE),
        ("low", DOUBLE),
        ("close", DOUBLE),
        ("volume", DOUBLE),
        ("delivery_qty", DOUBLE),
        ("delivery_pct", DOUBLE),
        ("delivery_spike", DOUBLE),
        ("sma_20", DOUBLE),
        ("sma_50", DOUBLE),
        ("sma_200", DOUBLE),
        ("macd", DOUBLE),
        ("macd_signal", DOUBLE),
        ("macd_hist", DOUBLE),
        ("rsi_14", DOUBLE),
        ("atr_14", DOUBLE),
        ("week_52_high", DOUBLE),
        ("week_52_low", DOUBLE),
        ("dist_52w", DOUBLE),
        ("volatility_20d", DOUBLE),
        ("avg_sentiment", DOUBLE),
        ("news_count", DOUBLE),
    ]
)
SENTIMENT_AGG_SCHEMA = pa.schema(
    [
        ("ticker", STRING),
        ("date", STRING),
        ("avg_sentiment", DOUBLE),
        ("news_count", BIGINT),
        ("bullish_count", BIGINT),
        ("bearish_count", BIGINT),
        ("neutral_count", BIGINT),
    ]
)
PREDICTIONS_SCHEMA = pa.schema(
    [
        ("ticker", STRING),
        ("as_of_date", STRING),
        ("current_close", DOUBLE),
        ("predicted_return", DOUBLE),
        ("implied_close", DOUBLE),
        ("baseline_return", DOUBLE),
        ("model_version", STRING),
        ("horizon", STRING),
        ("test_mae_return", DOUBLE),
        ("test_direction_accuracy", DOUBLE),
        ("baseline_mae_return", DOUBLE),
        ("baseline_direction_accuracy", DOUBLE),
        ("beats_baseline", BOOLEAN),
        ("train_end_date", STRING),
    ]
)
NEWS_SCHEMA = pa.schema(
    [
        ("ticker", STRING),
        ("headline", STRING),
        ("source", STRING),
        ("url", STRING),
        ("published_at", STRING),
        ("published_at_ist", STRING),
        ("content", STRING),
        ("sentiment_compound", DOUBLE),
        ("sentiment_label", STRING),
    ]
)
FUNDAMENTALS_SCHEMA = pa.schema(
    [
        ("ticker", STRING),
        ("period", STRING),
        ("pe_ratio", DOUBLE),
        ("market_cap", DOUBLE),
        ("dividend_yield", DOUBLE),
        ("profit_margin", DOUBLE),
    ]
)
MUTUAL_FUNDS_SCHEMA = pa.schema(
    [
        ("scheme_code", STRING),
        ("scheme_name", STRING),
        ("nav", DOUBLE),
        ("date", STRING),
    ]
)
PREDICTION_GUESSES_SCHEMA = pa.schema(
    [
        ("guess_id", STRING),
        ("model_id", STRING),
        ("model_version", STRING),
        ("run_id", STRING),
        ("ticker", STRING),
        ("as_of_date", STRING),
        ("horizon", STRING),
        ("horizon_sessions", BIGINT),
        ("issued_at", STRING),
        ("origin_close", DOUBLE),
        ("predicted_return", DOUBLE),
        ("implied_close", DOUBLE),
        ("direction", STRING),
        ("train_end_date", STRING),
        ("target_date_est", STRING),
    ]
)
PREDICTION_OUTCOMES_SCHEMA = pa.schema(
    [
        ("guess_id", STRING),
        ("model_id", STRING),
        ("model_version", STRING),
        ("ticker", STRING),
        ("as_of_date", STRING),
        ("horizon", STRING),
        ("target_date", STRING),
        ("realized_return", DOUBLE),
        ("right", BOOLEAN),
        ("always_up_right", BOOLEAN),
        ("abs_error", DOUBLE),
        ("counted", BOOLEAN),
        ("reason", STRING),
        ("scored_at", STRING),
    ]
)
PREDICTION_BACKTESTS_SCHEMA = pa.schema(
    [
        ("model_id", STRING),
        ("model_version", STRING),
        ("run_id", STRING),
        ("horizon", STRING),
        ("tested_from", STRING),
        ("tested_to", STRING),
        ("n", BIGINT),
        ("right_pct", DOUBLE),
        ("always_up_pct", DOUBLE),
        ("up_said", BIGINT),
        ("up_right", BIGINT),
        ("down_said", BIGINT),
        ("down_right", BIGINT),
        ("mae", DOUBLE),
        ("baseline_mae", DOUBLE),
        ("periods", BIGINT),
        ("created_at", STRING),
    ]
)


def _write(root: Path, key: str, rows: list[dict], schema: pa.Schema, partition_by: list[str] | None = None) -> None:
    """Write rows as a Delta table; keys a row omits become null."""
    frame = pd.DataFrame(rows, columns=schema.names)
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False)
    write_deltalake(str(root / TABLES[key]), table, partition_by=partition_by, mode="overwrite")


def _sessions() -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(FIRST_SESSION, LAST_SESSION)]


def _reliance_close(day: str) -> float:
    if day <= "2025-12-09":
        return 1600.0
    if day <= "2026-11-09":
        return 2000.0
    if day <= "2026-12-02":
        return 2400.0
    if day <= "2026-12-08":
        return 2900.0
    return 2936.25


def _stock_feature_rows() -> list[dict]:
    rows: list[dict] = []
    for day in _sessions():
        last = day == LAST_SESSION
        # ticker, close, delivery_pct, delivery_spike
        series = [
            ("^NSEI", 20100.0 if last else 20000.0, None, None),
            ("RELIANCE.NS", _reliance_close(day), 60.0 if last else 37.5, 1.6 if last else 1.0),
            ("TCS.NS", 3800.0, 48.0 if last else 40.0, 1.2 if last else 1.0),
            ("INFY.NS", None if last else 1500.0, None, None),
            ("WIPRO.NS", 500.0, None, None),
        ]
        for ticker, close, delivery_pct, delivery_spike in series:
            row = {
                "ticker": ticker,
                "date": day,
                "close": close,
                "delivery_pct": delivery_pct,
                "delivery_spike": delivery_spike,
            }
            if close is not None:
                row.update(open=close, high=close * 1.01, low=close * 0.99, volume=1_000_000.0)
            if ticker == "RELIANCE.NS" and last:
                row.update(rsi_14=64.8, sma_200=2100.0)
                row.update(week_52_high=3000.0, week_52_low=1500.0, dist_52w=0.9575, volatility_20d=0.2)
            rows.append(row)
    return rows


def _prediction_rows() -> list[dict]:
    common = dict(
        current_close=2936.25,
        implied_close=2948.58,
        test_direction_accuracy=0.541,
        baseline_direction_accuracy=0.503,
        beats_baseline=True,
        baseline_return=0.0005,
        test_mae_return=0.0112,
        baseline_mae_return=0.0125,
        model_version="v1",
        horizon="1-session",
        train_end_date="2026-06-30",
    )
    return [
        {"ticker": "RELIANCE.NS", "as_of_date": "2026-12-08", "predicted_return": 0.0042, **common},
        {"ticker": "RELIANCE.NS", "as_of_date": "2026-12-09", "predicted_return": 0.0042, **common},
        {"ticker": "TCS.NS", "as_of_date": "2026-12-09", "predicted_return": -0.0031, **common},
    ]


def _sentiment_rows() -> list[dict]:
    reliance_days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=LAST_SESSION, periods=14)]
    rows = [
        {
            "ticker": "RELIANCE.NS",
            "date": day,
            "avg_sentiment": 0.2,
            "news_count": 4,
            "bullish_count": 2,
            "bearish_count": 1,
            "neutral_count": 1,
        }
        for day in reliance_days
    ]
    rows.append(
        {
            "ticker": "TCS.NS",
            "date": LAST_SESSION,
            "avg_sentiment": 0.6,
            "news_count": 1,
            "bullish_count": 1,
            "bearish_count": 0,
            "neutral_count": 0,
        }
    )
    return rows


def _news_rows() -> list[dict]:
    body = "Reliance Industries reported strong quarterly numbers across retail and energy. "
    html_content = ("<p>" + (body * 10)[:593] + "</p>")
    assert len(html_content) == 600

    def row(ticker: str, day: str, url: str, label: str, compound: float, content: str | None) -> dict:
        return {
            "ticker": ticker,
            "headline": f"{ticker.removesuffix('.NS')} headline {day}",
            "source": "Fixture Wire",
            "url": url,
            "published_at": f"{day}T05:00:00+00:00",
            "published_at_ist": f"{day}T10:30:00+05:30",
            "content": content,
            "sentiment_compound": compound,
            "sentiment_label": label,
        }

    return [
        row("RELIANCE.NS", "2026-12-09", "https://news.example/a", "Bullish", 0.6, html_content),
        # The same article, matched to a second stock: 5 rows, 4 distinct URLs.
        row("TCS.NS", "2026-12-09", "https://news.example/a", "Bullish", 0.6, html_content),
        row("RELIANCE.NS", "2026-12-08", "https://news.example/b", "Bearish", -0.4, "Short plain text."),
        row("RELIANCE.NS", "2026-12-05", "https://news.example/c", "Neutral", 0.0, "Another short text."),
        row("RELIANCE.NS", "2026-12-03", "https://news.example/d", "Mixed", 0.05, "Mixed signals."),
    ]


def _fundamentals_rows() -> list[dict]:
    return [
        {
            "ticker": "RELIANCE.NS",
            "period": "FY2025",
            "pe_ratio": 22.0,
            "market_cap": 1.8e13,
            "dividend_yield": 0.40,
            "profit_margin": 8.5,
        },
        {
            "ticker": "RELIANCE.NS",
            "period": "FY2026",
            "pe_ratio": 24.1,
            "market_cap": 1.98e13,
            "dividend_yield": 0.45,
            "profit_margin": 9.1,
        },
    ]


def _fund_rows() -> list[dict]:
    rows: list[dict] = []
    for day in pd.bdate_range("2021-12-10", LAST_NAV_DATE):
        iso = day.strftime("%Y-%m-%d")
        nav = 100.0 if iso <= "2023-12-08" else 133.1
        rows.append(
            {"scheme_code": "120716", "scheme_name": "UTI Nifty 50 Index Fund - Direct Growth", "nav": nav, "date": iso}
        )
    for day in pd.bdate_range("2026-01-02", LAST_NAV_DATE):
        iso = day.strftime("%Y-%m-%d")
        rows.append({"scheme_code": "119551", "scheme_name": "Short History Fund - Direct Growth", "nav": 10.0, "date": iso})
        rows.append({"scheme_code": "100000", "scheme_name": "Disabled Fund - Direct Growth", "nav": 50.0, "date": iso})
    return rows


def make_news_rows(
    count: int,
    *,
    ticker: str = "RELIANCE.NS",
    day: str = LAST_SESSION,
    headline_pad: int = 14,
) -> list[dict]:
    """Generate ``count`` distinct-URL news rows inside the default 7-day window."""
    filler = " quarterly financial performance update" * headline_pad
    return [
        {
            "ticker": ticker,
            "headline": f"Fixture headline {idx:03d} covering market operations{filler}",
            "source": "Fixture Wire",
            "url": f"https://news.example/bulk/{idx}",
            "published_at": f"{day}T05:{idx % 60:02d}:00+00:00",
            "published_at_ist": f"{day}T10:{idx % 60:02d}:{idx % 60:02d}+05:30",
            "content": f"Detailed report number {idx} on {ticker} quarterly revenue and margins.",
            "sentiment_compound": 0.25,
            "sentiment_label": "Bullish",
        }
        for idx in range(count)
    ]


def _prediction_guess_rows() -> list[dict]:
    horizon_specs = [
        ("1D", 1, 0.0042, "UP", "2026-12-10"),
        ("2D", 2, 0.0065, "UP", "2026-12-11"),
        ("1W", 5, 0.011, "UP", "2026-12-16"),
        ("2W", 10, -0.008, "DOWN", "2026-12-23"),
        ("1M", 21, 0.0215, "UP", "2027-01-07"),
        ("3M", 63, -0.032, "DOWN", "2027-03-08"),
        ("6M", 126, 0.055, "UP", "2027-06-03"),
        ("1Y", 252, 0.095, "UP", "2027-11-26"),
    ]
    rows: list[dict] = []
    for hid, sessions, ret, direction, target_est in horizon_specs:
        rows.append(
            {
                "guess_id": f"rel-{LAST_SESSION}-{hid}",
                "model_id": "pooled-gb",
                "model_version": "3.0",
                "run_id": "run-2",
                "ticker": "RELIANCE.NS",
                "as_of_date": LAST_SESSION,
                "horizon": hid,
                "horizon_sessions": sessions,
                "issued_at": f"{LAST_SESSION}T18:00:00+00:00",
                "origin_close": 2936.25,
                "predicted_return": ret,
                "implied_close": round(2936.25 * (1.0 + ret), 2),
                "direction": direction,
                "train_end_date": "2026-06-30",
                "target_date_est": target_est,
            }
        )
    # Earlier scored guesses for RELIANCE (one right, one late/not counted, one wrong)
    rows.extend(
        [
            {
                "guess_id": "rel-2026-12-08-1D",
                "model_id": "pooled-gb",
                "model_version": "3.0",
                "run_id": "run-1",
                "ticker": "RELIANCE.NS",
                "as_of_date": "2026-12-08",
                "horizon": "1D",
                "horizon_sessions": 1,
                "issued_at": "2026-12-08T18:00:00+00:00",
                "origin_close": 2900.0,
                "predicted_return": 0.005,
                "implied_close": 2914.5,
                "direction": "UP",
                "train_end_date": "2026-06-30",
                "target_date_est": "2026-12-09",
            },
            {
                "guess_id": "rel-2026-12-08-1D-late",
                "model_id": "pooled-gb",
                "model_version": "3.0",
                "run_id": "run-late",
                "ticker": "RELIANCE.NS",
                "as_of_date": "2026-12-08",
                "horizon": "1D",
                "horizon_sessions": 1,
                "issued_at": "2026-12-09T05:00:00+00:00",
                "origin_close": 2900.0,
                "predicted_return": 0.009,
                "implied_close": 2926.1,
                "direction": "UP",
                "train_end_date": "2026-06-30",
                "target_date_est": "2026-12-09",
            },
            {
                "guess_id": "rel-2026-10-01-1M",
                "model_id": "pooled-gb",
                "model_version": "3.0",
                "run_id": "run-0",
                "ticker": "RELIANCE.NS",
                "as_of_date": "2026-10-01",
                "horizon": "1M",
                "horizon_sessions": 21,
                "issued_at": "2026-10-01T18:00:00+00:00",
                "origin_close": 2000.0,
                "predicted_return": -0.02,
                "implied_close": 1960.0,
                "direction": "DOWN",
                "train_end_date": "2026-06-30",
                "target_date_est": "2026-10-30",
            },
            {
                "guess_id": f"tcs-{LAST_SESSION}-1D",
                "model_id": "pooled-gb",
                "model_version": "3.0",
                "run_id": "run-2",
                "ticker": "TCS.NS",
                "as_of_date": LAST_SESSION,
                "horizon": "1D",
                "horizon_sessions": 1,
                "issued_at": f"{LAST_SESSION}T18:00:00+00:00",
                "origin_close": 3800.0,
                "predicted_return": -0.0031,
                "implied_close": 3788.22,
                "direction": "DOWN",
                "train_end_date": "2026-06-30",
                "target_date_est": "2026-12-10",
            },
            {
                "guess_id": f"tcs-{LAST_SESSION}-3M",
                "model_id": "pooled-gb",
                "model_version": "3.0",
                "run_id": "run-2",
                "ticker": "TCS.NS",
                "as_of_date": LAST_SESSION,
                "horizon": "3M",
                "horizon_sessions": 63,
                "issued_at": f"{LAST_SESSION}T18:00:00+00:00",
                "origin_close": 3800.0,
                "predicted_return": -0.045,
                "implied_close": 3629.0,
                "direction": "DOWN",
                "train_end_date": "2026-06-30",
                "target_date_est": "2027-03-08",
            },
        ]
    )
    return rows


def _prediction_outcome_rows() -> list[dict]:
    return [
        {
            "guess_id": "rel-2026-12-08-1D",
            "model_id": "pooled-gb",
            "model_version": "3.0",
            "ticker": "RELIANCE.NS",
            "as_of_date": "2026-12-08",
            "horizon": "1D",
            "target_date": "2026-12-09",
            "realized_return": 0.0125,
            "right": True,
            "always_up_right": True,
            "abs_error": 0.0075,
            "counted": True,
            "reason": None,
            "scored_at": "2026-12-09T19:00:00+00:00",
        },
        {
            "guess_id": "rel-2026-12-08-1D-late",
            "model_id": "pooled-gb",
            "model_version": "3.0",
            "ticker": "RELIANCE.NS",
            "as_of_date": "2026-12-08",
            "horizon": "1D",
            "target_date": "2026-12-09",
            "realized_return": 0.0125,
            "right": True,
            "always_up_right": True,
            "abs_error": 0.0035,
            "counted": False,
            "reason": "late",
            "scored_at": "2026-12-09T19:00:00+00:00",
        },
        {
            "guess_id": "rel-2026-10-01-1M",
            "model_id": "pooled-gb",
            "model_version": "3.0",
            "ticker": "RELIANCE.NS",
            "as_of_date": "2026-10-01",
            "horizon": "1M",
            "target_date": "2026-10-30",
            "realized_return": 0.03,
            "right": False,
            "always_up_right": True,
            "abs_error": 0.05,
            "counted": True,
            "reason": None,
            "scored_at": "2026-10-30T19:00:00+00:00",
        },
    ]


def _prediction_backtest_rows() -> list[dict]:
    specs = [
        ("1D", 54.1, 51.0),
        ("2D", 53.0, 52.0),
        ("1W", 50.0, 53.5),
        ("2W", 55.2, 54.0),
        ("1M", 58.0, 56.0),
        ("3M", 52.5, 60.0),
        ("6M", 61.0, 62.5),
        ("1Y", 68.0, 66.0),
    ]
    return [
        {
            "model_id": "pooled-gb",
            "model_version": "3.0",
            "run_id": "bt-1",
            "horizon": hid,
            "tested_from": "2024-01-01",
            "tested_to": "2026-06-30",
            "n": 500,
            "right_pct": right_pct,
            "always_up_pct": always_up_pct,
            "up_said": 260,
            "up_right": 150,
            "down_said": 240,
            "down_right": 120,
            "mae": 0.02,
            "baseline_mae": 0.022,
            "periods": 10,
            "created_at": "2026-12-01T10:00:00+00:00",
        }
        for hid, right_pct, always_up_pct in specs
    ]


def make_warehouse(root: Path) -> None:
    """Write the fixture Delta tables under ``root`` (the warehouse root)."""
    _write(root, "gold_stock_features", _stock_feature_rows(), STOCK_FEATURES_SCHEMA, ["ticker"])
    _write(root, "gold_sentiment_agg", _sentiment_rows(), SENTIMENT_AGG_SCHEMA, ["ticker"])
    _write(root, "gold_predictions", _prediction_rows(), PREDICTIONS_SCHEMA)
    _write(root, "gold_prediction_guesses", _prediction_guess_rows(), PREDICTION_GUESSES_SCHEMA)
    _write(root, "gold_prediction_outcomes", _prediction_outcome_rows(), PREDICTION_OUTCOMES_SCHEMA)
    _write(root, "gold_prediction_backtests", _prediction_backtest_rows(), PREDICTION_BACKTESTS_SCHEMA)
    _write(root, "silver_news", _news_rows(), NEWS_SCHEMA, ["ticker"])
    _write(root, "silver_fundamentals", _fundamentals_rows(), FUNDAMENTALS_SCHEMA, ["ticker"])
    _write(root, "silver_mutual_funds", _fund_rows(), MUTUAL_FUNDS_SCHEMA)


def make_config_store(root: Path) -> None:
    """Write universe.json in the shape of the real config store."""
    universe = {
        "schema_version": 1,
        "stocks": [
            {"ticker": "RELIANCE.NS", "enabled": True, "name": "Reliance Industries"},
            {"ticker": "TCS.NS", "enabled": True, "name": "Tata Consultancy Services"},
            {"ticker": "INFY.NS", "enabled": True, "name": "Infosys"},
            {"ticker": "WIPRO.NS", "enabled": False, "name": "Wipro"},
            {"ticker": "HDFCBANK.NS", "enabled": True, "name": "HDFC Bank"},
        ],
        "indices": [{"ticker": "^NSEI", "enabled": True, "name": "Nifty 50"}],
        "mutual_funds": [
            {"scheme_code": "120716", "enabled": True},
            {"scheme_code": "119551", "enabled": True},
            {"scheme_code": "100000", "enabled": False},
        ],
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "universe.json").write_text(json.dumps(universe, indent=2), encoding="utf-8")
