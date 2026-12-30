"""Stock rows and stock detail, built from the warehouse and nothing else.

Every per-stock series is put on the market's session calendar (the index's dates, or the union
of all dates when the index is absent) ending at the latest session of the same snapshot (the max
of those dates) before anything is calculated. A stock with no row, or a null close, on the
latest session therefore has no close, change or return: it never borrows an older value.
Numbers are rounded here, at the response boundary; ``core.calc`` stays unrounded. Missing is
``None``, never 0.

The rules are the same for every country; the warehouse says which index to use. Fields named
``nifty`` hold that index.

The snapshot is built once per set of table versions and the stock views once per snapshot,
universe and spike ratio (``Warehouse.derived`` / ``Warehouse.memo``). Both are shared between
requests: nothing here or in a caller may mutate them.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType

import numpy as np
import pandas as pd

from api.schemas import (
    CloseBar,
    Fundamentals,
    HistoryBar,
    IndexHistory,
    ModelOut,
    Quote,
    RowModel,
    Sentiment7d,
    SentimentDay,
    StockDetail,
    StockHistory,
    StockRow,
    StocksResponse,
    Technicals,
)
from config.settings import Settings
from core.calc import (
    dated,
    excess_pts,
    iso_dates,
    num,
    pct,
    prev_value,
    round_price,
    round_value,
    spark_30,
    window_return_pct,
)
from core.universe import Universe, UniverseStock, symbol_of
from core.warehouse import FeatureHistory, Warehouse

STOCK_SOURCE = "gold_stock_features,gold_sentiment_agg,gold_predictions,silver_fundamentals"
STOCK_SOURCE_NO_PREDICTIONS = "gold_stock_features,gold_sentiment_agg,silver_fundamentals"
HISTORY_SOURCE = "gold_stock_features"
SNAPSHOT_TABLES = ("gold_stock_features", "gold_sentiment_agg", "gold_predictions", "silver_fundamentals")
PREDICTION_DATES = ("as_of_date", "train_end_date")

ROW_SENTIMENT_DAYS = 7  # days of sentiment on a stock row / detail
SENTIMENT_COUNTS = ["bullish_count", "bearish_count", "neutral_count"]
SENTIMENT_DAY_COLUMNS = ["ticker", "date", "news_count", *SENTIMENT_COUNTS]

_EMPTY_ROW = pd.Series(dtype=float)


def _flag(x: object) -> bool | None:
    """A nullable boolean as a plain bool, or None when it is missing."""
    return None if x is None or pd.isna(x) else bool(x)


def _field(row: pd.Series, column: str) -> float | None:
    """A numeric cell, or None when the column is absent or the cell is null / NaN."""
    return num(row.get(column))


def _is_spike(ratio: float | None, s: Settings) -> bool:
    """The contract's delivery-spike rule; ``False`` (never None) when the ratio is missing."""
    return ratio is not None and ratio >= s.delivery_spike_ratio


def _text(x: object) -> str | None:
    return None if x is None or pd.isna(x) else str(x)


def normalise_symbol(raw: str) -> str:
    """``" reliance.ns "`` -> ``"RELIANCE"``."""
    return symbol_of(raw.strip().upper())


# ---- market calendar -------------------------------------------------------------------


def _session_dates(features: pd.DataFrame, index_ticker: str) -> pd.Series:
    """The market's session dates as ISO strings: the index's dates, else every date seen."""
    if features.empty or "date" not in features.columns:
        return pd.Series(dtype=object)
    index_dates = features.loc[features["ticker"] == index_ticker, "date"].dropna()
    return index_dates if not index_dates.empty else features["date"].dropna()


def _calendar(session_dates: pd.Series) -> pd.Index:
    """The market's sessions, ascending, as ``datetime.date``."""
    return pd.Index(sorted(date.fromisoformat(d) for d in session_dates.unique()), dtype=object)


def _on_calendar(frame: pd.DataFrame, column: str, calendar: pd.Index) -> pd.Series:
    """``column`` as a float series on exactly the calendar's dates; NaN where the stock has no value."""
    if frame.empty or column not in frame.columns:
        return pd.Series(np.nan, index=calendar, dtype=float)
    series = dated(frame, column)
    return series[~series.index.duplicated(keep="last")].reindex(calendar)


# ---- tables, loaded once per table version -------------------------------------------


def _by_ticker(frame: pd.DataFrame) -> Mapping[str, pd.DataFrame]:
    if frame.empty or "ticker" not in frame.columns:
        return MappingProxyType({})
    groups = frame.groupby("ticker", observed=True).indices
    # A partitioned history has one unbroken run per ticker: slice it as a view, copy only the rest.
    return MappingProxyType({
        ticker: frame.iloc[at[0] : at[-1] + 1] if at[-1] - at[0] + 1 == len(at) else frame.iloc[at]
        for ticker, at in groups.items()
    })


@dataclass(frozen=True, eq=False)
class Snapshot:
    """Every table read once, with dates normalised; ``as_of`` is the latest session of this same snapshot.

    Shared between requests: never mutate it or anything it holds.
    """

    as_of: str | None
    index_ticker: str
    calendar: pd.Index
    nifty: pd.Series
    has_nifty: bool
    nifty_ret_1d: float | None
    nifty_ret_1m: float | None
    latest_rows: Mapping[str, pd.Series]  # every column, of the latest session only
    features: Mapping[str, pd.DataFrame]  # the ``HISTORY`` columns of every session
    sentiment: Mapping[str, pd.DataFrame]
    predictions: Mapping[str, pd.DataFrame]
    fundamentals: Mapping[str, pd.DataFrame]
    # Stands for this snapshot in a ``memo`` token. The snapshot itself would stay in memory with an old answer.
    key: object = field(default_factory=object)


def _up_to(frame: pd.DataFrame, latest: str | None) -> pd.DataFrame:
    """The rows dated on or before ``latest`` (none at all when there is no session); undated frames pass through."""
    if frame.empty or "date" not in frame.columns:
        return frame
    return frame.iloc[0:0] if latest is None else frame[frame["date"] <= latest]


def load_snapshot(wh: Warehouse) -> Snapshot:
    """Every table read once with its dates normalised; built again only when a table's version moves."""
    index_ticker = wh.market.index_ticker
    return wh.derived(
        SNAPSHOT_TABLES, "snapshot", lambda *frames: _build_snapshot(*frames, index_ticker), feature_history=True
    )


def _build_snapshot(
    source: FeatureHistory,
    sentiment: pd.DataFrame,
    predictions: pd.DataFrame,
    fundamentals: pd.DataFrame,
    index_ticker: str,
) -> Snapshot:
    """The snapshot of these tables; ``as_of`` comes from this same snapshot."""
    features = source.rows
    raw_dates: list[object] = []
    iso = pd.Series(dtype=object)
    if not features.empty and "date" in features.columns:
        # Each distinct date is parsed once, not once per stock.
        codes, distinct = pd.factorize(features["date"])
        raw_dates = list(distinct)
        iso = iso_dates(pd.DataFrame({"date": distinct}))["date"]
        features["date"] = np.append(iso.to_numpy(dtype=object), np.nan)[codes]  # a missing date has code -1
    session_dates = _session_dates(features, index_ticker)
    latest = None if session_dates.empty else str(session_dates.max())
    calendar = _calendar(session_dates)
    latest_rows: dict[str, pd.Series] = {}
    if latest is not None:
        # Indicators are only shown for the latest session, so only its rows are read with them. A
        # ticker's last row of that session wins.
        current = source.current([raw for raw, day in zip(raw_dates, iso) if day == latest])
        latest_rows = {row["ticker"]: row for _, row in current.iterrows()}
    by_ticker = _by_ticker(features)
    nifty = _on_calendar(by_ticker.get(index_ticker, pd.DataFrame()), "close", calendar)
    return Snapshot(
        as_of=latest,
        index_ticker=index_ticker,
        calendar=calendar,
        nifty=nifty,
        has_nifty=index_ticker in by_ticker,
        nifty_ret_1d=window_return_pct(nifty, days=1),
        nifty_ret_1m=window_return_pct(nifty, months=1),
        latest_rows=MappingProxyType(latest_rows),
        features=by_ticker,
        sentiment=_by_ticker(_up_to(iso_dates(sentiment), latest)),
        predictions=_by_ticker(iso_dates(predictions, PREDICTION_DATES)),
        fundamentals=_by_ticker(fundamentals),
    )


def nifty_quote(t: Snapshot) -> tuple[float | None, float | None]:
    """The index's ``(close, change)`` on the latest session, rounded; both None when it has no close there."""
    close = num(t.nifty.iloc[-1]) if len(t.nifty) else None
    if close is None:
        return None, None
    prev = prev_value(t.nifty)
    return round_price(close), round_price(None if prev is None else close - prev)


# ---- per-stock pieces ------------------------------------------------------------------


@dataclass(frozen=True)
class _Latest:
    """What a stock looks like on the latest session."""

    row: pd.Series  # that session's feature row, empty if the stock has none
    closes: pd.Series  # closes on the market calendar
    close: float | None
    prev_close: float | None
    ret_1d: float | None
    delivery_pct: float | None
    delivery_ratio: float | None  # delivery % over its 20-session average, as the warehouse has it
    delivery_avg_20: float | None
    delivery_spike: bool
    pos_52w: float | None


def _latest(t: Snapshot, ticker: str, s: Settings) -> _Latest:
    frame = t.features.get(ticker, pd.DataFrame())
    closes = _on_calendar(frame, "close", t.calendar)
    row = t.latest_rows.get(ticker, _EMPTY_ROW)

    close = num(closes.iloc[-1]) if len(closes) else None
    delivery_pct = _field(row, "delivery_pct")
    ratio = _field(row, "delivery_spike")
    return _Latest(
        row=row,
        closes=closes,
        close=close,
        prev_close=prev_value(closes) if close is not None else None,
        ret_1d=window_return_pct(closes, days=1),
        delivery_pct=delivery_pct,
        delivery_ratio=ratio,
        delivery_avg_20=delivery_pct / ratio if delivery_pct is not None and ratio else None,
        delivery_spike=_is_spike(ratio, s),
        pos_52w=_field(row, "dist_52w"),
    )


def prev_close_date(wh: Warehouse, ticker: str, s: Settings) -> str | None:
    """The session of ``Quote.prev_close``: the last one before the latest on which the stock has a close."""
    day = _latest(load_snapshot(wh), ticker, s).closes.iloc[:-1].last_valid_index()
    return None if day is None else day.isoformat()


def _session_date(t: Snapshot, latest: _Latest) -> str | None:
    """The session a close belongs to: the latest session, and only if the stock has a close on it."""
    return t.as_of if latest.close is not None else None


def valid_sentiment_days(frame: pd.DataFrame) -> pd.DataFrame:
    """The one rule for "a day with sentiment data": it has a date and all three counts.

    One row per date (the last wins), ascending; a row with a null count is not a day with data.
    """
    if frame.empty or any(c not in frame.columns for c in ["date", *SENTIMENT_COUNTS]):
        return frame.iloc[0:0]
    valid = frame.dropna(subset=["date", *SENTIMENT_COUNTS]).drop_duplicates("date", keep="last")
    return valid.sort_values("date")


def sentiment_day_rows(t: Snapshot, tickers: list[str]) -> pd.DataFrame:
    """Every valid sentiment day of the given tickers, with ``SENTIMENT_DAY_COLUMNS`` (empty if there are none)."""
    frames = [valid_sentiment_days(t.sentiment[ticker]) for ticker in tickers if ticker in t.sentiment]
    if not frames:
        return pd.DataFrame(columns=SENTIMENT_DAY_COLUMNS)
    return pd.concat(frames).reindex(columns=SENTIMENT_DAY_COLUMNS)


def _sentiment_days(t: Snapshot, ticker: str) -> pd.DataFrame:
    """The stock's last 7 dates that have counts, ascending."""
    frame = t.sentiment.get(ticker)
    return valid_sentiment_days(frame if frame is not None else pd.DataFrame()).tail(ROW_SENTIMENT_DAYS)


def _sentiment_7d(days: pd.DataFrame) -> Sentiment7d:
    if days.empty:
        # The schema makes the counts ints, so "no data" is 0/0/0; avg None is what marks it as no data.
        return Sentiment7d(bullish=0, bearish=0, neutral=0, avg=None)
    return Sentiment7d(
        bullish=int(days["bullish_count"].sum()),
        bearish=int(days["bearish_count"].sum()),
        neutral=int(days["neutral_count"].sum()),
        avg=round_value(days["avg_sentiment"].mean()),
    )


def _latest_prediction(t: Snapshot, ticker: str) -> pd.Series | None:
    frame = t.predictions.get(ticker)
    if frame is None:
        return None
    dated_rows = frame.dropna(subset=["as_of_date"])
    if dated_rows.empty:
        return None
    # Two model versions can hold a row for the same day: the one issued last is the current one.
    order = [c for c in ("as_of_date", "_predicted_at") if c in dated_rows.columns]
    return dated_rows.sort_values(order, na_position="first").iloc[-1]


def model_for(t: Snapshot, ticker: str) -> ModelOut | None:
    """The stock's latest prediction as a model, or None when it fails the one eligibility rule."""
    return _model(_latest_prediction(t, ticker))


def _model(prediction: pd.Series | None) -> ModelOut | None:
    """The one eligibility rule for a stock's model: None unless every mandatory contract field is present."""
    if prediction is None:
        return None
    predicted = pct(prediction.get("predicted_return"))
    baseline = pct(prediction.get("baseline_return"))
    implied = _field(prediction, "implied_close")
    beats = _flag(prediction.get("beats_baseline"))
    as_of_date = _text(prediction.get("as_of_date"))
    version = _text(prediction.get("model_version"))
    horizon = _text(prediction.get("horizon"))
    required = (predicted, baseline, implied, beats, as_of_date, version, horizon)
    if any(x is None for x in required):
        return None
    return ModelOut(
        as_of_date=as_of_date,
        predicted_return_pct=round_value(predicted),
        implied_close=round_price(implied),
        baseline_return_pct=round_value(baseline),
        beats_baseline=beats,
        test_direction_accuracy_pct=round_value(pct(prediction.get("test_direction_accuracy"))),
        baseline_direction_accuracy_pct=round_value(pct(prediction.get("baseline_direction_accuracy"))),
        test_mae_return_pct=round_value(pct(prediction.get("test_mae_return"))),
        baseline_mae_return_pct=round_value(pct(prediction.get("baseline_mae_return"))),
        model_version=version,
        horizon=horizon,
        train_end_date=_text(prediction.get("train_end_date")),
    )


def _row_model(model: ModelOut | None) -> RowModel | None:
    """The list view of a model, derived from the detail's so both views always agree."""
    if model is None:
        return None
    return RowModel(
        predicted_return_pct=model.predicted_return_pct,
        implied_close=model.implied_close,
        beats_baseline=model.beats_baseline,
    )


def _latest_fundamentals(t: Snapshot, ticker: str) -> pd.Series | None:
    frame = t.fundamentals.get(ticker)
    if frame is None or frame.empty:
        return None
    return frame.sort_values("period", na_position="first").iloc[-1]


# ---- rows ------------------------------------------------------------------------------


@dataclass(frozen=True)
class StockView:
    """A stock row with what only the market overview needs beside it."""

    row: StockRow
    delivery_ratio: float | None  # the warehouse's unrounded ratio, for ranking spikes


def _view(t: Snapshot, stock: UniverseStock, s: Settings) -> StockView:
    latest = _latest(t, stock.ticker, s)
    row = latest.row
    fundamentals = _latest_fundamentals(t, stock.ticker)
    closes = latest.closes
    ret_1m = window_return_pct(closes, months=1)
    row_out = StockRow(
        symbol=stock.symbol,
        ticker=stock.ticker,
        name=stock.name,
        date=_session_date(t, latest),
        close=round_price(latest.close),
        change=round_price(None if latest.close is None or latest.prev_close is None else latest.close - latest.prev_close),
        ret_1d_pct=round_value(latest.ret_1d),
        ret_1w_pct=round_value(window_return_pct(closes, days=7)),
        ret_1m_pct=round_value(ret_1m),
        ret_1y_pct=round_value(window_return_pct(closes, months=12)),
        excess_1d_pts=round_value(excess_pts(latest.ret_1d, t.nifty_ret_1d)),
        excess_1m_pts=round_value(excess_pts(ret_1m, t.nifty_ret_1m)),
        rsi_14=round_value(_field(row, "rsi_14")),
        delivery_pct=round_value(latest.delivery_pct),
        delivery_avg_20_pct=round_value(latest.delivery_avg_20),
        delivery_spike=latest.delivery_spike,
        sentiment_7d=_sentiment_7d(_sentiment_days(t, stock.ticker)),
        model=_row_model(model_for(t, stock.ticker)),
        pe=round_value(None if fundamentals is None else _field(fundamentals, "pe_ratio")),
        market_cap=round_price(None if fundamentals is None else _field(fundamentals, "market_cap")),
        volatility_20d_pct=round_value(pct(row.get("volatility_20d"))),
        pos_52w=round_value(latest.pos_52w),
        above_sma_200=_above_sma_200(latest.close, _field(row, "sma_200")),
        spark_30=[round_price(v) for v in spark_30(closes)],
    )
    return StockView(row=row_out, delivery_ratio=latest.delivery_ratio)


def _above_sma_200(close: float | None, sma_200: float | None) -> bool | None:
    return None if close is None or sma_200 is None else close > sma_200


def stock_views(t: Snapshot, uni: Universe, s: Settings) -> tuple[StockView, ...]:
    """One view per enabled stock, sorted by symbol."""
    return tuple(_view(t, stock, s) for stock in sorted(uni.stocks, key=lambda x: x.symbol))


def views_for(wh: Warehouse, t: Snapshot, uni: Universe, s: Settings) -> tuple[StockView, ...]:
    """``stock_views``, memoised per (snapshot, universe, spike ratio). Shared: never mutate a view or its row."""
    token = (t.key, tuple(uni.stocks), s.delivery_spike_ratio)
    return wh.memo("stock_views", token, lambda: stock_views(t, uni, s))


def rows_for(wh: Warehouse, t: Snapshot, uni: Universe, s: Settings) -> tuple[list[StockRow], list[float | None]]:
    """One row per enabled stock, sorted by symbol, plus the Nifty's last 30 sessions, from ``t``."""
    return [v.row for v in views_for(wh, t, uni, s)], [round_price(v) for v in spark_30(t.nifty)]


def stock_source(predictions: bool) -> str:
    """Return the stock source list, omitting ``gold_predictions`` when predictions are hidden."""
    return STOCK_SOURCE if predictions else STOCK_SOURCE_NO_PREDICTIONS


def strip_row_model(row: StockRow) -> StockRow:
    """Return a copy of ``row`` with ``model=None`` so memoised rows are never mutated."""
    return row.model_copy(update={"model": None})


def build_stocks_response(
    wh: Warehouse, uni: Universe, s: Settings, *, predictions: bool = True
) -> StocksResponse:
    """The ``GET /api/stocks`` body; ``as_of`` comes from the same snapshot as the rows."""
    t = load_snapshot(wh)
    rows, nifty_spark_30 = rows_for(wh, t, uni, s)
    if not predictions:
        rows = [strip_row_model(r) for r in rows]
    return StocksResponse(
        as_of=t.as_of,
        source=stock_source(predictions),
        nifty_spark_30=nifty_spark_30,
        stocks=rows,
    )


# ---- detail ----------------------------------------------------------------------------


def _fundamentals_out(fundamentals: pd.Series | None) -> Fundamentals | None:
    if fundamentals is None:
        return None
    return Fundamentals(
        period=_text(fundamentals.get("period")),
        pe=round_value(_field(fundamentals, "pe_ratio")),
        pb=round_value(_field(fundamentals, "pb_ratio")),
        eps=round_value(_field(fundamentals, "eps")),
        market_cap=round_price(_field(fundamentals, "market_cap")),
        dividend_yield_pct=round_value(_field(fundamentals, "dividend_yield")),
        profit_margin_pct=round_value(_field(fundamentals, "profit_margin")),
        debt_to_equity=round_value(_field(fundamentals, "debt_to_equity")),
        revenue=round_price(_field(fundamentals, "revenue")),
        net_income=round_price(_field(fundamentals, "net_income")),
    )


def build_detail(
    wh: Warehouse, uni: Universe, s: Settings, symbol: str, *, predictions: bool = True
) -> StockDetail | None:
    """The stock's full detail, or None when the symbol is not an enabled stock."""
    wanted = normalise_symbol(symbol)
    stock = next((x for x in uni.stocks if x.symbol == wanted), None)
    if stock is None:
        return None

    t = load_snapshot(wh)
    latest = _latest(t, stock.ticker, s)
    row = latest.row
    change = None if latest.close is None or latest.prev_close is None else latest.close - latest.prev_close
    sentiment_days = _sentiment_days(t, stock.ticker)
    return StockDetail(
        as_of=t.as_of,
        source=stock_source(predictions),
        symbol=stock.symbol,
        ticker=stock.ticker,
        name=stock.name,
        quote=Quote(
            date=_session_date(t, latest),
            close=round_price(latest.close),
            change=round_price(change),
            change_pct=round_value(latest.ret_1d),
            excess_1d_pts=round_value(excess_pts(latest.ret_1d, t.nifty_ret_1d)),
            prev_close=round_price(latest.prev_close),
            open=round_price(_field(row, "open")),
            high=round_price(_field(row, "high")),
            low=round_price(_field(row, "low")),
            volume=round_price(_field(row, "volume")),
            delivery_qty=round_price(_field(row, "delivery_qty")),
            delivery_pct=round_value(latest.delivery_pct),
            delivery_avg_20_pct=round_value(latest.delivery_avg_20),
            delivery_spike=latest.delivery_spike,
            week_52_high=round_price(_field(row, "week_52_high")),
            week_52_low=round_price(_field(row, "week_52_low")),
            pos_52w=round_value(latest.pos_52w),
        ),
        technicals=Technicals(
            rsi_14=round_value(_field(row, "rsi_14")),
            macd=round_value(_field(row, "macd")),
            macd_signal=round_value(_field(row, "macd_signal")),
            macd_hist=round_value(_field(row, "macd_hist")),
            sma_20=round_price(_field(row, "sma_20")),
            sma_50=round_price(_field(row, "sma_50")),
            sma_200=round_price(_field(row, "sma_200")),
            atr_14=round_price(_field(row, "atr_14")),
            volatility_20d_pct=round_value(pct(row.get("volatility_20d"))),
        ),
        model=model_for(t, stock.ticker) if predictions else None,
        fundamentals=_fundamentals_out(_latest_fundamentals(t, stock.ticker)),
        sentiment_daily=[
            SentimentDay(
                date=str(day["date"]),
                bullish=int(day["bullish_count"]),
                bearish=int(day["bearish_count"]),
                neutral=int(day["neutral_count"]),
                avg=round_value(day["avg_sentiment"]),
            )
            for _, day in sentiment_days.iterrows()
        ],
    )


# ---- history ---------------------------------------------------------------------------


def _own_rows(t: Snapshot, ticker: str, start: date | None, end: date | None) -> pd.DataFrame:
    """The ticker's own dated rows, one per date (the last wins), oldest first, within ``start..end`` inclusive.

    No row, no bar: sessions the ticker has no row on are never filled in. Nothing after the
    snapshot's latest session (``as_of``) is returned either, so history never outruns the rows.
    """
    frame = t.features.get(ticker)
    if frame is None or "date" not in frame.columns:
        return pd.DataFrame()
    rows = frame.dropna(subset=["date"])
    rows = rows.drop_duplicates("date", keep="last").sort_values("date")
    if t.as_of is not None:
        rows = rows[rows["date"] <= t.as_of]
    if start is not None:
        rows = rows[rows["date"] >= start.isoformat()]
    if end is not None:
        rows = rows[rows["date"] <= end.isoformat()]
    return rows


def _history_bar(row: pd.Series, s: Settings) -> HistoryBar:
    return HistoryBar(
        date=str(row["date"]),
        open=round_price(_field(row, "open")),
        high=round_price(_field(row, "high")),
        low=round_price(_field(row, "low")),
        close=round_price(_field(row, "close")),
        volume=round_price(_field(row, "volume")),
        delivery_pct=round_value(_field(row, "delivery_pct")),
        delivery_spike=_is_spike(_field(row, "delivery_spike"), s),
        avg_sentiment=round_value(_field(row, "avg_sentiment")),
        news_count=_field(row, "news_count"),
    )


def build_stock_history(
    wh: Warehouse, uni: Universe, s: Settings, symbol: str, start: date | None, end: date | None
) -> StockHistory | None:
    """The stock's own daily rows (``start..end`` inclusive), or None when it is not an enabled stock.

    ``as_of`` is the latest session of the same snapshot the bars come from.
    """
    wanted = normalise_symbol(symbol)
    stock = next((x for x in uni.stocks if x.symbol == wanted), None)
    if stock is None:
        return None
    t = load_snapshot(wh)
    rows = _own_rows(t, stock.ticker, start, end)
    return StockHistory(
        as_of=t.as_of,
        source=HISTORY_SOURCE,
        symbol=stock.symbol,
        bars=[_history_bar(row, s) for _, row in rows.iterrows()],
    )


def build_nifty_history(wh: Warehouse, start: date | None, end: date | None) -> IndexHistory:
    """The index's own daily closes (``start..end`` inclusive); a null close stays null."""
    t = load_snapshot(wh)
    rows = _own_rows(t, t.index_ticker, start, end)
    return IndexHistory(
        as_of=t.as_of,
        source=HISTORY_SOURCE,
        bars=[CloseBar(date=str(row["date"]), close=round_price(_field(row, "close"))) for _, row in rows.iterrows()],
    )
