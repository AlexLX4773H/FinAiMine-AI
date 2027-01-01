"""The US tables beside India's: separate folders, the same rules, the market's own index and clock."""

import gc
import json
import shutil
import threading
import weakref
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from deltalake import DeltaTable, write_deltalake
from fastapi.testclient import TestClient

from agent.tools import MarketData
from core import forecasts, warehouse
from core.forecasts import DEFAULT_MODEL_ID, HORIZON_IDS, load_forecast_snapshot, stock_history, track_record
from core.market import build_market_overview
from core.markets import IN, US
from core.news import query_news
from core.search import search
from core.stock_rows import build_detail, build_nifty_history, build_stock_history, build_stocks_response, load_snapshot
from core.universe import load_universe
from core.warehouse import TABLES, Warehouse
from main import create_app
from tests.factories import (
    FUNDAMENTALS_SCHEMA,
    NEWS_SCHEMA,
    PREDICTION_GUESSES_SCHEMA,
    PREDICTION_OUTCOMES_SCHEMA,
    STOCK_FEATURES_SCHEMA,
)
from tests.reads import Reads

US_LAST = "2026-12-08"
US_FEATURES = pa.schema([f for f in STOCK_FEATURES_SCHEMA if not f.name.startswith("delivery_")])
US_NEWS = pa.schema([pa.field("published_at_local", f.type) if f.name == "published_at_ist" else f for f in NEWS_SCHEMA])


def write(root, market, key: str, rows: list[dict], schema: pa.Schema, *, mode="overwrite", by_ticker=False) -> None:
    table = pa.Table.from_pandas(pd.DataFrame(rows, columns=schema.names), schema=schema, preserve_index=False)
    path = root / (market.db_prefix + TABLES[key])
    write_deltalake(str(path), table, mode=mode, partition_by=["ticker"] if by_ticker else None)


def us_article(ticker: str, url: str, when: str | None, **extra) -> dict:
    return {
        "ticker": ticker, "url": url, "published_at_local": when, "headline": f"{ticker} news", "source": "Wire",
        "content": "Text.", "sentiment_label": "Bullish", "sentiment_compound": 0.5, **extra,
    }  # fmt: skip


@pytest.fixture
def us_root(wh_root, config_root):
    """The Indian fixture world with a small US one beside it."""
    closes = {"^GSPC": (6000.0, 6060.0), "AAPL": (200.0, 210.0), "BRK-B": (400.0, 396.0)}
    rows = [
        {"ticker": ticker, "date": day, "close": close, "open": close, "rsi_14": 55.0}
        for ticker, pair in closes.items()
        for day, close in zip(("2026-12-07", US_LAST), pair)
    ]
    write(wh_root, US, "gold_stock_features", rows, US_FEATURES, by_ticker=True)
    write(wh_root, US, "silver_fundamentals", [{"ticker": "AAPL", "period": "TTM", "market_cap": 3.5e12}], FUNDAMENTALS_SCHEMA)
    write(wh_root, US, "silver_news", [us_article("AAPL", "https://n.example/1", "2026-12-08T09:30:00-05:00")], US_NEWS, by_ticker=True)
    (config_root / "us").mkdir()
    stocks = [{"ticker": "AAPL", "name": "Apple"}, {"ticker": "BRK-B", "name": "Berkshire Hathaway"},
              {"ticker": "OFF", "enabled": False}, {"ticker": "^GSPC"}]  # fmt: skip
    (config_root / "us" / "universe.json").write_text(json.dumps({"stocks": stocks}), encoding="utf-8")
    return wh_root


@pytest.fixture
def us(us_root, config_root):
    wh = Warehouse(us_root, market=US)
    return wh, load_universe(config_root, wh, market=US)


# ---- folders and universe ----------------------------------------------------------------


def test_us_stocks_use_their_own_index_and_calendar(us, settings):
    wh, uni = us
    assert [(s.ticker, s.symbol) for s in uni.stocks] == [("AAPL", "AAPL"), ("BRK-B", "BRK-B")] and uni.fund_codes == []
    body = build_stocks_response(wh, uni, settings)
    assert body.as_of == US_LAST  # India's fixture ends a day later
    apple = body.stocks[0]
    assert (apple.close, apple.ret_1d_pct, apple.excess_1d_pts) == (210.0, 5.0, 4.0)
    assert (apple.delivery_pct, apple.delivery_spike) == (None, False)
    assert build_detail(wh, uni, settings, "brk-b").quote.close == 396.0
    assert build_detail(wh, uni, settings, "AAPL").fundamentals.market_cap == 3.5e12
    assert build_detail(wh, uni, settings, "RELIANCE") is None
    assert [b.close for b in build_nifty_history(wh, None, None).bars] == [6000.0, 6060.0]
    assert len(build_stock_history(wh, uni, settings, "AAPL", None, None).bars) == 2
    assert build_market_overview(wh, uni, settings).nifty.close == 6060.0


def test_us_reads_never_open_an_indian_folder(us, us_root, settings, monkeypatch):
    opened: list[str] = []
    real = warehouse.DeltaTable

    class Recording(real):
        def __init__(self, path, *args, **kwargs):
            opened.append(str(path))
            super().__init__(path, *args, **kwargs)

    monkeypatch.setattr(warehouse, "DeltaTable", Recording)
    for layer in ("bronze", "silver", "gold"):
        shutil.rmtree(us_root / layer, ignore_errors=True)
    wh, uni = us
    build_market_overview(wh, uni, settings)
    search(wh, uni, settings, "a")
    track_record(wh)
    query_news(wh, uni, symbols=[], sentiment=None, source=None, start=None, end=None, cursor=None, limit=5, today=date(2026, 12, 9))
    assert opened and all("us_" in path for path in opened)


def test_before_the_first_us_load_everything_is_empty(wh_root, config_root, settings, caplog):
    wh = Warehouse(wh_root, market=US)
    uni = load_universe(config_root, wh, market=US)
    assert (uni.stocks, uni.fund_codes) == ([], [])
    assert build_stocks_response(wh, uni, settings).stocks == []
    assert build_market_overview(wh, uni, settings).as_of is None
    assert track_record(wh)[0]["live"]["counted"] == 0
    feed = query_news(wh, uni, symbols=[], sentiment=None, source=None, start=None, end=None, cursor=None, limit=5, today=date(2026, 12, 9))
    assert (feed.items, feed.as_of) == ([], None)
    assert not caplog.records  # a normal state, met on every question until then


def test_a_missing_us_list_falls_back_to_us_tickers_only(us_root, config_root):
    (config_root / "us" / "universe.json").unlink()
    uni = load_universe(config_root, Warehouse(us_root, market=US), market=US)
    assert [s.symbol for s in uni.stocks] == ["AAPL", "BRK-B"] and uni.fund_codes == []


def test_a_universe_and_a_warehouse_of_different_countries_are_refused(us_root, config_root):
    with pytest.raises(ValueError):
        load_universe(config_root, Warehouse(us_root, market=US))
    with pytest.raises(ValueError):
        load_universe(config_root, Warehouse(us_root), market=US)


@pytest.mark.parametrize("query", ["s&p", "S&P 500", "sp500", "sp", "gspc", "^gspc"])
def test_search_finds_the_us_index(us, settings, query):
    first = search(*us, settings, query).results[0]
    assert (first.kind, first.id, first.name, first.last) == ("index", "sp500", "S&P 500", 6060.0)


def test_each_country_only_finds_its_own_index(us, us_root, config_root, settings):
    assert search(*us, settings, "nifty").results == []
    india = Warehouse(us_root)
    assert search(india, load_universe(config_root, india), settings, "s&p").results == []


# ---- news in New York time ---------------------------------------------------------------


def feed(wh, uni, **options):
    defaults = dict(symbols=[], sentiment=None, source=None, start=date(2026, 1, 1), end=None, cursor=None, limit=10,
                    today=date(2026, 12, 9))  # fmt: skip
    return query_news(wh, uni, **(defaults | options))


def test_a_us_articles_day_is_new_yorks(us, us_root):
    wh, uni = us
    write(us_root, US, "silver_news", [
        us_article("AAPL", "https://n.example/late", "2026-12-08T23:30:00-05:00"),  # already the 9th in India and UTC
        us_article("AAPL", "https://n.example/utc", "2026-12-08T03:00:00+00:00"),  # still the 7th in New York
        us_article("AAPL", "https://n.example/fold", "2026-11-01T06:30:00.5+00:00"),  # 01:30, the hour that repeats
    ], US_NEWS, by_ticker=True)  # fmt: skip
    assert [i.url for i in feed(wh, uni, start=date(2026, 12, 8), end=date(2026, 12, 8)).items] == ["https://n.example/late"]
    body = feed(wh, uni)
    assert body.as_of == "2026-12-08"
    assert [i.published_at_ist for i in body.items] == [
        "2026-12-08T23:30:00-05:00", "2026-12-07T22:00:00-05:00", "2026-11-01T01:30:00-05:00",
    ]  # fmt: skip
    pages, cursor = [], None
    for _ in range(3):
        page = feed(wh, uni, limit=1, cursor=cursor)
        pages += [i.url for i in page.items]
        cursor = page.next_cursor
    assert pages == [i.url for i in body.items] and cursor is None


def test_us_news_falls_back_to_the_indian_time_column(us, us_root):
    wh, uni = us
    shutil.rmtree(us_root / "us_silver" / "news")  # another schema: a new table
    rows = [us_article("AAPL", "https://n.example/1", None) | {"published_at_ist": "2026-12-09T09:00:00+05:30"}]
    write(us_root, US, "silver_news", rows, NEWS_SCHEMA, by_ticker=True)
    assert feed(wh, uni).items[0].published_at_ist == "2026-12-08T22:30:00-05:00"
    wh2 = Warehouse(us_root, market=US)
    both = pa.schema([*NEWS_SCHEMA, pa.field("published_at_local", pa.string())])
    shutil.rmtree(us_root / "us_silver" / "news")
    rows.append(us_article("AAPL", "https://n.example/2", "2026-12-09T09:00:00-05:00"))
    write(us_root, US, "silver_news", rows, both, by_ticker=True)
    assert [i.url[-1] for i in feed(wh2, uni).items] == ["2", "1"]


def test_an_articles_text_comes_from_its_first_ticker_and_opens_only_that_folder(us, us_root, monkeypatch):
    wh, uni = us
    write(us_root, US, "silver_news", [
        us_article("BRK-B", "https://n.example/both", "2026-12-08T10:00:00-05:00", headline="Second"),
        us_article("AAPL", "https://n.example/both", "2026-12-08T10:00:00-05:00", headline="First"),
        us_article("AAPL", "https://n.example/both", "2026-12-08T10:00:00-05:00", headline="Repeated"),
        us_article("BRK-B", "https://n.example/own", "2026-12-07T10:00:00-05:00"),
    ], US_NEWS, by_ticker=True)  # fmt: skip
    feed(wh, uni)
    read: list = []
    real = Warehouse.rows

    def rows(self, key, columns, filters):
        read.append(filters[0])
        return real(self, key, columns, filters)

    monkeypatch.setattr(Warehouse, "rows", rows)
    item = feed(wh, uni, limit=1).items[0]
    assert (item.headline, item.symbols) == ("First", ["AAPL", "BRK-B"])
    assert read and all(folders == ("ticker", "in", ["AAPL"]) for folders in read)


# ---- reading a growing table in pieces ---------------------------------------------------


def test_a_pinned_view_keeps_its_version(us_root):
    wh = Warehouse(us_root, market=US, recheck_s=0.0)
    pinned = wh.pin(("silver_news",))
    write(us_root, US, "silver_news", [us_article("BRK-B", "https://n.example/9", None)], US_NEWS, mode="append", by_ticker=True)
    count = lambda view: sum(len(batch) for batch in view.batches("silver_news", ("ticker", "url")))
    assert (count(pinned), count(wh)) == (1, 2)
    assert len(pinned.rows("silver_news", ("url",), [("ticker", "in", ["AAPL", "BRK-B"])])) == 1
    assert pinned.versions(("silver_news",)) != wh.versions(("silver_news",))


def test_an_answer_nobody_asks_for_again_does_not_keep_the_old_history(us_root, config_root, settings):
    """The overview is cached apart from the stock rows, with and without predictions."""
    wh = Warehouse(us_root, market=US, recheck_s=0.0)
    uni = load_universe(config_root, wh, market=US)
    for predictions in (True, False):
        build_market_overview(wh, uni, settings, predictions=predictions)
    old = weakref.ref(load_snapshot(wh))
    path = str(us_root / "us_gold" / "stock_features")
    write_deltalake(path, pa.table(DeltaTable(path).to_pyarrow_dataset().head(1)), mode="append")

    build_stocks_response(wh, uni, settings)
    gc.collect()
    assert old() is None


def test_one_build_at_a_time_per_name(tmp_path):
    wh, builds, barrier = Warehouse(tmp_path), [], threading.Barrier(8)

    def ask():
        barrier.wait()
        assert wh.memo("slow", 1, lambda: builds.append(1) or "value") == "value"

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert builds == [1]


def test_a_failed_build_does_not_block_the_next(tmp_path):
    wh = Warehouse(tmp_path)
    with pytest.raises(ZeroDivisionError):
        wh.memo("thing", 1, lambda: 1 / 0)
    assert wh.memo("thing", 1, lambda: "ok") == "ok"


def _many_guesses(root) -> None:
    """Three models over 40 days in several files, with repeated runs, repeated outcomes and odd ids."""
    rng = np.random.default_rng(7)
    days = [d.date().isoformat() for d in pd.bdate_range(end="2026-12-08", periods=40)]
    guesses, outcomes = [], []
    for n, day in enumerate(days):
        for ticker in ("AAPL", "BRK-B", "aapl"):
            for horizon in ("1D", "1W", "1Y"):
                for model in (DEFAULT_MODEL_ID, "stock-gb"):
                    ret = None if rng.random() < 0.05 else float(rng.normal(0, 0.02))
                    gid = f"{ticker}-{day}-{horizon}-{model}" if n % 2 else f"{rng.integers(2**62):032x}"
                    guesses.append({"guess_id": gid, "model_id": model, "ticker": ticker, "horizon": horizon,
                                    "as_of_date": day if rng.random() > 0.02 else None, "predicted_return": ret,
                                    "issued_at": f"{day}T{rng.integers(10, 14)}:00:00+00:00",
                                    "direction": "UP" if ret is not None and ret > 0 else None})  # fmt: skip
                    for _ in range(int(rng.integers(0, 3))):  # none, one, or a later correction
                        outcomes.append({"guess_id": gid, "target_date": day, "realized_return": float(rng.normal(0, 0.02)),
                                         "right": None if rng.random() < 0.1 else bool(rng.random() > 0.5),
                                         "counted": bool(rng.random() > 0.2), "reason": "late"})  # fmt: skip
    for key, rows, schema in (("gold_prediction_guesses", guesses, PREDICTION_GUESSES_SCHEMA),
                              ("gold_prediction_outcomes", outcomes, PREDICTION_OUTCOMES_SCHEMA)):  # fmt: skip
        for start in range(0, len(rows), 200):
            write(root, US, key, rows[start : start + 200], schema, mode="append")


def test_forecasts_built_in_pieces_match_a_plain_join(tmp_path, monkeypatch):
    _many_guesses(tmp_path)
    monkeypatch.setattr(forecasts, "REDUCE_ROWS", 50)
    monkeypatch.setattr(warehouse, "BATCH_ROWS", 17)
    wh = Warehouse(tmp_path, market=US)
    snap = load_forecast_snapshot(wh)

    g = wh.table("gold_prediction_guesses").astype({"ticker": str})
    g = g[(g.model_id == DEFAULT_MODEL_ID) & g.as_of_date.notna()].assign(ticker=lambda f: f.ticker.str.upper())
    o = wh.table("gold_prediction_outcomes").drop_duplicates("guess_id", keep="last").set_index("guess_id")
    assert snap.as_of == g.as_of_date.max()
    for (ticker, horizon), rows in g.groupby(["ticker", "horizon"]):
        found = [o.loc[i] for i in rows.guess_id if i in o.index]
        done = [r for r in found if r.counted and not pd.isna(r.right)]
        live = snap.stock_horizon_live[(ticker, horizon)]
        assert (live.counted, live.right, live.pending) == (len(done), sum(bool(r.right) for r in done), len(rows) - len(found))
        newest = rows.sort_values(["as_of_date", "issued_at", "guess_id"], ascending=False).head(10)
        newest = newest[newest.predicted_return.notna()]
        kept = snap.history_by_ticker_horizon[(ticker, horizon)]
        assert [e.predicted_return for e in kept] == newest.predicted_return.tolist()
        assert [e.realized_return for e in kept] == [o.realized_return.get(i) for i in newest.guess_id]
        assert [e.scored for e in kept] == [i in o.index for i in newest.guess_id]
    assert len(stock_history(wh, "AAPL", "1W")[2]) <= 10


def test_the_whole_guess_table_is_never_loaded(tmp_path, monkeypatch):
    _many_guesses(tmp_path)
    wh = Warehouse(tmp_path, market=US)
    real = Warehouse.table
    monkeypatch.setattr(Warehouse, "table", lambda self, key: pytest.fail(key) if key != "gold_prediction_backtests" else real(self, key))
    assert set(load_forecast_snapshot(wh).horizon_live) == {"1D", "1W", "1Y"} <= set(HORIZON_IDS)


# ---- the app -----------------------------------------------------------------------------


def test_the_app_holds_both_countries(us_root, settings):
    app = create_app(settings)
    assert (app.state.warehouse.market, app.state.us_warehouse.market) == (IN, US)
    context = app.state.tool_context

    today = context("dev", "admin", True)
    assert today.warehouse is app.state.warehouse and today.other is None  # no US access: nothing about US stocks

    india = context("dev", "admin", True, us_access=True)
    assert india.warehouse is app.state.warehouse and [s.symbol for s in india.universe.stocks][0] == "HDFCBANK"
    assert isinstance(india.other, MarketData)
    assert india.other.warehouse is app.state.us_warehouse and [s.symbol for s in india.other.universe.stocks] == ["AAPL", "BRK-B"]

    american = context("dev", "admin", True, market="US", us_access=True)
    assert american.warehouse is app.state.us_warehouse and american.other.warehouse is app.state.warehouse
    assert timedelta(0) <= india.today - american.today <= timedelta(days=1)
    with pytest.raises(PermissionError):
        context("dev", "admin", True, market="US")
    assert replace(today, other=india.other).other is india.other


def test_a_us_chat_takes_a_tracked_us_stock_and_no_other(us_root, settings):
    client = TestClient(create_app(settings))
    create = lambda market, symbol: client.post(
        "/api/chat/sessions", json={"market": market, "context": {"kind": "stock", "symbol": symbol}}
    )
    for symbol in ("AAPL", "brk-b"):
        response = create("us", symbol)
        assert (response.status_code, response.json()["context"]["symbol"]) == (201, symbol.upper())
    for market, symbol in (("us", "RELIANCE"), ("us", "OFF"), ("us", "^GSPC"), ("in", "AAPL")):
        assert create(market, symbol).status_code == 422
    assert create("in", "RELIANCE").status_code == 201


def test_the_indian_stock_list_stays_indian(us_root, settings):
    body = Reads(settings).stocks()
    assert body["as_of"] == "2026-12-09" and "AAPL" not in {s["symbol"] for s in body["stocks"]}
    assert DeltaTable.is_deltatable(str(us_root / "us_gold" / "stock_features"))
