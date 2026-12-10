"""Stock rows and stock detail, built from the warehouse and nothing else.

Every per-stock series is put on the market's session calendar (the ^NSEI dates, or the union
of all dates when ^NSEI is absent) ending at the latest session of the same snapshot (the max
of those dates, the same as ``Warehouse.latest_session()``) before anything is calculated. A stock with no row, or a null close, on the latest session therefore has no close,
change or return: it never borrows an older value. Numbers are rounded here, at the response
boundary; ``core.calc`` stays unrounded. Missing is ``None``, never 0.

Pure functions over ``Warehouse``, ``Universe`` and ``Settings``: Tasks 6-9 reuse them.
"""

from dataclasses import dataclass
from datetime import date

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
from core.calc import dated, excess_pts, num, pct, round_or_none, spark, window_return_pct
from core.universe import Universe, UniverseStock, symbol_of
from core.warehouse import NIFTY_TICKER, Warehouse

STOCK_SOURCE = "gold_stock_features,gold_sentiment_agg,gold_predictions,silver_fundamentals"
HISTORY_SOURCE = "gold_stock_features"

SPARK_LENGTH = 30
ROW_SENTIMENT_DAYS = 7  # days of sentiment on a stock row / detail
SENTIMENT_COUNTS = ["bullish_count", "bearish_count", "neutral_count"]
SENTIMENT_DAY_COLUMNS = ["ticker", "date", "news_count", *SENTIMENT_COUNTS]
PRICE_DP = 2  # prices, levels, money
VALUE_DP = 4  # percents, percentage points, ratios and indicators

_EMPTY_ROW = pd.Series(dtype=float)


def round_price(x: object) -> float | None:
    return round_or_none(x, PRICE_DP)


def round_value(x: object) -> float | None:
    return round_or_none(x, VALUE_DP)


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


def _iso_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with its ``date`` column as canonical ``YYYY-MM-DD`` strings (unparseable -> null)."""
    if frame.empty or "date" not in frame.columns:
        return frame
    parsed = pd.to_datetime(frame["date"], format="ISO8601", errors="coerce")  # per element, so mixed formats survive
    return frame.assign(date=parsed.dt.strftime("%Y-%m-%d"))


def _session_dates(features: pd.DataFrame) -> pd.Series:
    """The market's session dates as ISO strings: the ^NSEI dates, else every date seen."""
    if features.empty or "date" not in features.columns:
        return pd.Series(dtype=object)
    nifty_dates = features.loc[features["ticker"] == NIFTY_TICKER, "date"].dropna()
    return nifty_dates if not nifty_dates.empty else features["date"].dropna()


def _latest_session(features: pd.DataFrame) -> str | None:
    """What ``Warehouse.latest_session`` gives, from the already-normalised table."""
    dates = _session_dates(features)
    return None if dates.empty else str(dates.max())


def _calendar(features: pd.DataFrame, latest: str | None) -> pd.Index:
    """The market's sessions up to ``latest`` (ISO), ascending, as ``datetime.date``."""
    if latest is None:
        return pd.Index([], dtype=object)
    sessions = {date.fromisoformat(d) for d in _session_dates(features) if d <= latest}
    return pd.Index(sorted(sessions), dtype=object)


def _on_calendar(frame: pd.DataFrame, column: str, calendar: pd.Index) -> pd.Series:
    """``column`` as a float series on exactly the calendar's dates; NaN where the stock has no value."""
    if frame.empty or column not in frame.columns:
        return pd.Series(np.nan, index=calendar, dtype=float)
    series = dated(frame, column)
    return series[~series.index.duplicated(keep="last")].reindex(calendar)


def _nifty_close(features: pd.DataFrame, calendar: pd.Index) -> pd.Series:
    nifty_rows = features[features["ticker"] == NIFTY_TICKER] if "ticker" in features.columns else features
    return _on_calendar(nifty_rows, "close", calendar)


def nifty_series(wh: Warehouse) -> pd.Series:
    """The Nifty 50 close on the market calendar, indexed by ``datetime.date`` (all NaN if there is no ^NSEI)."""
    features = _iso_dates(wh.table("gold_stock_features"))
    return _nifty_close(features, _calendar(features, _latest_session(features)))


def _spark_30(series: pd.Series) -> list[float | None]:
    """The last 30 sessions of a calendar series, oldest first, always 30 long (None for gaps)."""
    values = spark(series, SPARK_LENGTH)
    return [None] * (SPARK_LENGTH - len(values)) + values


def _prev_value(series: pd.Series) -> float | None:
    """The last known value before the series' last point (what the 1-day return compares with)."""
    earlier = series.iloc[:-1].dropna()
    return None if earlier.empty else num(earlier.iloc[-1])


# ---- tables, loaded once per request ---------------------------------------------------


def _by_ticker(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if frame.empty or "ticker" not in frame.columns:
        return {}
    return {ticker: group for ticker, group in frame.groupby("ticker")}


@dataclass(frozen=True)
class Snapshot:
    """Every table read once, with dates normalised; ``as_of`` is the latest session of this same snapshot."""

    as_of: str | None
    calendar: pd.Index
    nifty: pd.Series
    has_nifty: bool
    nifty_ret_1d: float | None
    nifty_ret_1m: float | None
    features: dict[str, pd.DataFrame]
    sentiment: dict[str, pd.DataFrame]
    predictions: dict[str, pd.DataFrame]
    fundamentals: dict[str, pd.DataFrame]


def _up_to(frame: pd.DataFrame, latest: str | None) -> pd.DataFrame:
    """The rows dated on or before ``latest`` (none at all when there is no session); undated frames pass through."""
    if frame.empty or "date" not in frame.columns:
        return frame
    return frame.iloc[0:0] if latest is None else frame[frame["date"] <= latest]


def load_snapshot(wh: Warehouse) -> Snapshot:
    """Read every table once and normalise its dates; ``as_of`` comes from this same snapshot.
    """
    features = _iso_dates(wh.table("gold_stock_features"))
    latest = _latest_session(features)
    calendar = _calendar(features, latest)
    nifty = _nifty_close(features, calendar)
    by_ticker = _by_ticker(features)
    return Snapshot(
        as_of=latest,
        calendar=calendar,
        nifty=nifty,
        has_nifty=NIFTY_TICKER in by_ticker,
        nifty_ret_1d=window_return_pct(nifty, days=1),
        nifty_ret_1m=window_return_pct(nifty, months=1),
        features=by_ticker,
        sentiment=_by_ticker(_up_to(_iso_dates(wh.table("gold_sentiment_agg")), latest)),
        predictions=_by_ticker(wh.table("gold_predictions")),
        fundamentals=_by_ticker(wh.table("silver_fundamentals")),
    )


def nifty_quote(t: Snapshot) -> tuple[float | None, float | None]:
    """The Nifty's ``(close, change)`` on the latest session, rounded; both None when it has no close there."""
    close = num(t.nifty.iloc[-1]) if len(t.nifty) else None
    if close is None:
        return None, None
    prev = _prev_value(t.nifty)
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
    on_day = frame[frame["date"] == t.as_of] if not frame.empty and t.as_of is not None else frame.iloc[0:0]
    row = on_day.iloc[-1] if not on_day.empty else _EMPTY_ROW

    close = num(closes.iloc[-1]) if len(closes) else None
    delivery_pct = _field(row, "delivery_pct")
    ratio = _field(row, "delivery_spike")
    return _Latest(
        row=row,
        closes=closes,
        close=close,
        prev_close=_prev_value(closes) if close is not None else None,
        ret_1d=window_return_pct(closes, days=1),
        delivery_pct=delivery_pct,
        delivery_ratio=ratio,
        delivery_avg_20=delivery_pct / ratio if delivery_pct is not None and ratio else None,
        delivery_spike=_is_spike(ratio, s),
        pos_52w=_field(row, "dist_52w"),
    )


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
    return None if dated_rows.empty else dated_rows.sort_values("as_of_date").iloc[-1]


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
        spark_30=[round_price(v) for v in _spark_30(closes)],
    )
    return StockView(row=row_out, delivery_ratio=latest.delivery_ratio)


def _above_sma_200(close: float | None, sma_200: float | None) -> bool | None:
    return None if close is None or sma_200 is None else close > sma_200


def stock_views(t: Snapshot, uni: Universe, s: Settings) -> list[StockView]:
    """One view per enabled stock, sorted by symbol."""
    return [_view(t, stock, s) for stock in sorted(uni.stocks, key=lambda x: x.symbol)]


def rows_for(t: Snapshot, uni: Universe, s: Settings) -> tuple[list[StockRow], list[float | None]]:
    """``build_rows`` over an already-loaded snapshot."""
    return [v.row for v in stock_views(t, uni, s)], [round_price(v) for v in _spark_30(t.nifty)]


def build_rows(wh: Warehouse, uni: Universe, s: Settings) -> tuple[list[StockRow], list[float | None]]:
    """One row per enabled stock, sorted by symbol, plus the Nifty's last 30 sessions."""
    return rows_for(load_snapshot(wh), uni, s)


def build_stocks_response(wh: Warehouse, uni: Universe, s: Settings) -> StocksResponse:
    """The ``GET /api/stocks`` body; ``as_of`` comes from the same snapshot as the rows."""
    t = load_snapshot(wh)
    rows, nifty_spark_30 = rows_for(t, uni, s)
    return StocksResponse(as_of=t.as_of, source=STOCK_SOURCE, nifty_spark_30=nifty_spark_30, stocks=rows)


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


def build_detail(wh: Warehouse, uni: Universe, s: Settings, symbol: str) -> StockDetail | None:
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
        source=STOCK_SOURCE,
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
        model=model_for(t, stock.ticker),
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


def _own_rows(features: pd.DataFrame, ticker: str, start: date | None, end: date | None) -> pd.DataFrame:
    """The ticker's own dated rows, one per date (the last wins), oldest first, within ``start..end`` inclusive.

    No row, no bar: sessions the ticker has no row on are never filled in. Nothing after the
    snapshot's latest session (``as_of``) is returned either, so history never outruns the rows.
    """
    if features.empty or "ticker" not in features.columns or "date" not in features.columns:
        return features.iloc[0:0]
    rows = features[features["ticker"] == ticker].dropna(subset=["date"])
    rows = rows.drop_duplicates("date", keep="last").sort_values("date")
    latest = _latest_session(features)
    if latest is not None:
        rows = rows[rows["date"] <= latest]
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
    features = _iso_dates(wh.table("gold_stock_features"))
    rows = _own_rows(features, stock.ticker, start, end)
    return StockHistory(
        as_of=_latest_session(features),
        source=HISTORY_SOURCE,
        symbol=stock.symbol,
        bars=[_history_bar(row, s) for _, row in rows.iterrows()],
    )


def build_nifty_history(wh: Warehouse, start: date | None, end: date | None) -> IndexHistory:
    """The Nifty 50's own daily closes (``start..end`` inclusive); a null close stays null."""
    features = _iso_dates(wh.table("gold_stock_features"))
    rows = _own_rows(features, NIFTY_TICKER, start, end)
    return IndexHistory(
        as_of=_latest_session(features),
        source=HISTORY_SOURCE,
        bars=[CloseBar(date=str(row["date"]), close=round_price(_field(row, "close"))) for _, row in rows.iterrows()],
    )
