import dataclasses
from datetime import date

import pandas as pd
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient

from config.settings import load_settings
from core.calc import iso_dates
from core.stock_rows import _own_rows, build_nifty_history, build_stock_history, build_stocks_response, load_snapshot
from core.universe import Universe, UniverseStock, load_universe
from core.warehouse import Warehouse
from main import create_app
from tests.factories import DOUBLE, STRING, _write
from tests.test_stocks import custom_world, two_sessions

HISTORY_SOURCE = "gold_stock_features"


def history(client, symbol: str = "RELIANCE", **params) -> dict:
    response = client.get(f"/api/stocks/{symbol}/history", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_history_all_bars_oldest_first(client):
    body = history(client)
    dates = [b["date"] for b in body["bars"]]
    assert body["symbol"] == "RELIANCE"
    assert body["as_of"] == "2026-12-09"
    assert body["source"] == HISTORY_SOURCE
    assert dates == sorted(dates) and len(set(dates)) == len(dates)
    assert dates[0] == "2023-09-01" and dates[-1] == "2026-12-09"
    assert len(dates) == len(pd.bdate_range("2023-09-01", "2026-12-09"))
    assert set(body["bars"][0]) == {
        "date", "open", "high", "low", "close", "volume",
        "delivery_pct", "delivery_spike", "avg_sentiment", "news_count",
    }  # fmt: skip


def test_history_bar_values(client):
    last = history(client)["bars"][-1]
    assert last == {
        "date": "2026-12-09",
        "open": 2936.25,
        "high": 2965.61,
        "low": 2906.89,
        "close": 2936.25,
        "volume": 1_000_000.0,
        "delivery_pct": 60.0,
        "delivery_spike": True,
        "avg_sentiment": None,  # the feature table has none in the fixture: null, not 0
        "news_count": None,
    }


def test_history_from_to_inclusive(client):
    body = history(client, **{"from": "2026-12-03", "to": "2026-12-09"})
    assert [b["date"] for b in body["bars"]] == [
        "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09",
    ]  # fmt: skip
    assert body["as_of"] == "2026-12-09"  # the snapshot's, not the window's


def test_history_one_sided_bounds(client):
    assert [b["date"] for b in history(client, **{"from": "2026-12-08"})["bars"]] == ["2026-12-08", "2026-12-09"]
    assert [b["date"] for b in history(client, to="2023-09-04")["bars"]] == ["2023-09-01", "2023-09-04"]


def test_history_from_after_to_is_empty(client):
    body = history(client, **{"from": "2026-12-09", "to": "2026-12-03"})
    assert body["bars"] == []
    assert body["symbol"] == "RELIANCE" and body["as_of"] == "2026-12-09"


@pytest.mark.parametrize("params", [{"from": "yesterday"}, {"to": "2026-13-40"}, {"from": "09/12/2026"}])
def test_history_invalid_date_is_422(client, params):
    assert client.get("/api/stocks/RELIANCE/history", params=params).status_code == 422


def test_history_nulls_kept(client):
    last = history(client, "INFY")["bars"][-1]
    assert last["date"] == "2026-12-09"
    assert last["close"] is None and last["open"] is None and last["volume"] is None
    assert last["delivery_pct"] is None
    assert last["delivery_spike"] is False
    assert last["news_count"] is None and last["avg_sentiment"] is None


def test_history_reliance_spike_flag(client):
    bars = history(client)["bars"]
    assert bars[-1]["delivery_spike"] is True
    assert bars[-2]["delivery_spike"] is False  # ratio 1.0


def test_history_spike_ratio_comes_from_settings(settings, wh_root, config_root):
    wh = Warehouse(wh_root)
    uni = load_universe(config_root, wh)
    assert build_stock_history(wh, uni, settings, "TCS", None, None).bars[-1].delivery_spike is False
    lowered = dataclasses.replace(settings, delivery_spike_ratio=1.1)
    assert build_stock_history(wh, uni, lowered, "TCS", None, None).bars[-1].delivery_spike is True


def test_history_symbol_is_case_insensitive_and_normalised(client):
    assert history(client, "reliance.ns")["symbol"] == "RELIANCE"


def test_history_enabled_stock_without_rows_is_200_empty(client):
    body = history(client, "HDFCBANK")
    assert body["bars"] == []
    assert body["symbol"] == "HDFCBANK"
    assert body["as_of"] == "2026-12-09"
    assert body["source"] == HISTORY_SOURCE


def test_history_unknown_404(client):
    response = client.get("/api/stocks/XYZ/history")
    assert response.status_code == 404
    assert response.json() == {"detail": "FinAiMine doesn't track XYZ."}


def test_history_disabled_and_nifty_are_404(client):
    wipro = client.get("/api/stocks/WIPRO/history")
    assert wipro.status_code == 404 and wipro.json()["detail"] == "FinAiMine doesn't track WIPRO."
    assert client.get("/api/stocks/%5ENSEI/history").status_code == 404


def test_history_bars_are_the_stocks_own_rows_only(tmp_path):
    features = two_sessions("RELIANCE.NS") + [
        {"ticker": "^NSEI", "date": "2026-12-07", "close": 99.0},
        {"ticker": "RELIANCE.NS", "date": "2026-12-09", "close": 52.0, "news_count": 3.0, "avg_sentiment": -0.25},
    ]
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], features)
    body = build_stock_history(wh, uni, settings, "RELIANCE", None, None)
    # No row on 2026-12-07, so no bar; the duplicate 2026-12-09 row collapses to the last one.
    assert [(b.date, b.close) for b in body.bars] == [("2026-12-08", 50.0), ("2026-12-09", 52.0)]
    assert body.bars[-1].news_count == 3.0 and body.bars[-1].avg_sentiment == -0.25
    assert body.bars[0].news_count is None  # never coerced to 0


def test_history_has_no_bar_after_the_last_session(tmp_path):
    features = two_sessions("RELIANCE.NS") + [{"ticker": "RELIANCE.NS", "date": "2026-12-10", "close": 53.0}]
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], features)  # the last ^NSEI session is 2026-12-09
    body = build_stock_history(wh, uni, settings, "RELIANCE", None, None)
    assert body.as_of == "2026-12-09"
    assert [b.date for b in body.bars] == ["2026-12-08", "2026-12-09"]  # nothing dated after as_of
    assert [b.date for b in build_stock_history(wh, uni, settings, "RELIANCE", date(2026, 12, 10), None).bars] == []
    row = build_stocks_response(wh, uni, settings).stocks[0]
    assert row.date == body.bars[-1].date == "2026-12-09" and row.close == body.bars[-1].close == 51.0


def test_history_without_a_date_column_is_empty_not_an_error(tmp_path, settings):
    schema = pa.schema([("ticker", STRING), ("close", DOUBLE)])
    root = tmp_path / "no_date_warehouse"
    _write(root, "gold_stock_features", [{"ticker": "RELIANCE.NS", "close": 1.0}], schema)
    wh = Warehouse(root)
    uni = Universe(stocks=[UniverseStock(ticker="RELIANCE.NS", symbol="RELIANCE", name="Reliance")], fund_codes=[])
    body = build_stock_history(wh, uni, settings, "RELIANCE", None, None)
    assert body.bars == [] and body.as_of is None
    assert build_nifty_history(wh, None, None).bars == []
    assert _own_rows(load_snapshot(wh), "RELIANCE.NS", None, None).empty


@pytest.mark.parametrize(("symbol", "expected"), [("RELIANCE", True), ("TCS", False)])
def test_history_latest_spike_flag_is_the_stocks_row_flag(client, symbol, expected):
    row = next(s for s in client.get("/api/stocks").json()["stocks"] if s["symbol"] == symbol)
    assert history(client, symbol)["bars"][-1]["delivery_spike"] is row["delivery_spike"] is expected


def test_history_dates_are_normalised(tmp_path):
    features = [{**r, "date": r["date"] + " 00:00:00"} for r in two_sessions("RELIANCE.NS")]
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], features)
    body = build_stock_history(wh, uni, settings, "RELIANCE", None, None)
    assert body.as_of == "2026-12-09"
    assert [b.date for b in body.bars] == ["2026-12-08", "2026-12-09"]
    nifty = build_nifty_history(wh, None, None)
    assert [b.date for b in nifty.bars] == ["2026-12-08", "2026-12-09"]


def test_iso_dates_handles_mixed_formats_in_one_column():
    frame = pd.DataFrame({"date": ["2026-12-09", "2026-12-08 00:00:00", "2026-12-07T00:00:00", "garbage", None]})
    out = iso_dates(frame)["date"].tolist()
    assert out[:3] == ["2026-12-09", "2026-12-08", "2026-12-07"]
    assert pd.isna(out[3]) and pd.isna(out[4])


def test_history_keeps_rows_whose_date_format_differs(tmp_path):
    features = [
        {"ticker": "^NSEI", "date": "2026-12-09", "close": 101.0},
        {"ticker": "^NSEI", "date": "2026-12-08 00:00:00", "close": 100.0},
        {"ticker": "RELIANCE.NS", "date": "2026-12-09", "close": 51.0},
        {"ticker": "RELIANCE.NS", "date": "2026-12-08 00:00:00", "close": 50.0},
    ]
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], features)
    body = build_stock_history(wh, uni, settings, "RELIANCE", None, None)
    assert [(b.date, b.close) for b in body.bars] == [("2026-12-08", 50.0), ("2026-12-09", 51.0)]


def test_nifty_history(client):
    response = client.get("/api/index/nifty50/history")
    assert response.status_code == 200
    body = response.json()
    assert body["as_of"] == "2026-12-09"
    assert body["source"] == HISTORY_SOURCE
    assert body["bars"][-1] == {"date": "2026-12-09", "close": 20100.0}
    assert body["bars"][-2] == {"date": "2026-12-08", "close": 20000.0}
    dates = [b["date"] for b in body["bars"]]
    assert dates == sorted(dates) and dates[0] == "2023-09-01"


def test_nifty_history_from_to_inclusive(client):
    body = client.get("/api/index/nifty50/history", params={"from": "2026-12-08", "to": "2026-12-09"}).json()
    assert [b["date"] for b in body["bars"]] == ["2026-12-08", "2026-12-09"]
    reversed_window = client.get("/api/index/nifty50/history", params={"from": "2026-12-09", "to": "2026-12-08"})
    assert reversed_window.json()["bars"] == []


def test_nifty_history_invalid_date_is_422(client):
    assert client.get("/api/index/nifty50/history", params={"from": "nope"}).status_code == 422


def test_nifty_history_without_nifty_rows_is_empty_not_invented(tmp_path):
    rows = [{"ticker": "RELIANCE.NS", "date": "2026-12-08", "close": 50.0}]
    _, wh, _ = custom_world(tmp_path, ["RELIANCE.NS"], rows)
    body = build_nifty_history(wh, None, None)
    assert body.bars == [] and body.as_of == "2026-12-08"


def test_nifty_history_keeps_a_null_close(tmp_path):
    rows = two_sessions("RELIANCE.NS")
    rows[1]["close"] = None
    _, wh, _ = custom_world(tmp_path, ["RELIANCE.NS"], rows)
    body = build_nifty_history(wh, None, None)
    assert [(b.date, b.close) for b in body.bars] == [("2026-12-08", 100.0), ("2026-12-09", None)]


class _NobodySignedIn:
    def check(self, cookie):
        return None


@pytest.mark.parametrize("path", ["/api/stocks/RELIANCE/history", "/api/index/nifty50/history"])
def test_history_routes_require_login(wh_root, config_root, tmp_path, path):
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
    response = TestClient(create_app(settings, session_checker=_NobodySignedIn())).get(path)
    assert response.status_code == 401
    assert response.json() == {"detail": "login required"}
