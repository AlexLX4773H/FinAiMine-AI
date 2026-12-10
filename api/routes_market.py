"""GET /api/market/overview: the Markets home page in one response.

Everything comes from one warehouse snapshot (``core.stock_rows._load``), so ``as_of``, the
stock rows, the Nifty block and the sentiment counts all describe the same latest session.
"""

import statistics

import pandas as pd
from fastapi import APIRouter, Depends

from api.deps import current_user, get_settings, get_universe, get_warehouse
from api.schemas import (
    Breadth,
    CloseBar,
    CoveredSymbol,
    DayCounts,
    MapEntry,
    MarketOverview,
    Movers,
    NiftyOverview,
    OverviewModel,
    SentimentCounts,
    SentimentOverview,
    StockRow,
    TopEstimate,
)
from config.settings import Settings
from core.calc import num
from core.stock_rows import (
    STOCK_SOURCE,
    _field,
    _latest,
    _latest_prediction,
    _load,
    _model,
    _prev_value,
    _price,
    _rows,
    _Tables,
    _value,
)
from core.universe import Universe
from core.warehouse import NIFTY_TICKER, Warehouse

router = APIRouter(prefix="/api/market", dependencies=[Depends(current_user)])

MOVERS_LIMIT = 10
TOP_ESTIMATES_LIMIT = 5
MOST_COVERED_LIMIT = 5
SENTIMENT_DAYS = 14
_COUNTS = ["bullish_count", "bearish_count", "neutral_count"]


# ---- nifty -----------------------------------------------------------------------------


def _nifty_bars(t: _Tables) -> list[CloseBar]:
    """The Nifty's sessions from one year before the latest one, oldest first (a null close stays null)."""
    if t.as_of is None or NIFTY_TICKER not in t.features:
        return []
    cutoff = (pd.Timestamp(t.as_of) - pd.DateOffset(years=1)).date()
    window = t.nifty[t.nifty.index >= cutoff]
    return [CloseBar(date=day.isoformat(), close=_price(close)) for day, close in window.items()]


def _nifty(t: _Tables) -> NiftyOverview:
    close = num(t.nifty.iloc[-1]) if len(t.nifty) else None
    prev = _prev_value(t.nifty) if close is not None else None
    return NiftyOverview(
        close=_price(close),
        change=_price(None if close is None or prev is None else close - prev),
        change_pct=_value(t.nifty_ret_1d),
        date=t.as_of if close is not None else None,
        bars_1y=_nifty_bars(t),
    )


# ---- movers and breadth ----------------------------------------------------------------


def _sorted_moves(rows: list[StockRow], *, up: bool) -> list[StockRow]:
    """Rows that gained (``up``) or lost on the day, biggest move first, ties by symbol; nulls never move."""
    moved = [(r.ret_1d_pct, r) for r in rows if r.ret_1d_pct is not None]
    chosen = [(x, r) for x, r in moved if (x > 0 if up else x < 0)]
    chosen.sort(key=lambda pair: (-pair[0] if up else pair[0], pair[1].symbol))
    return [r for _, r in chosen[:MOVERS_LIMIT]]


def _breadth(rows: list[StockRow]) -> Breadth:
    up = sum(1 for r in rows if r.ret_1d_pct is not None and r.ret_1d_pct > 0)
    down = sum(1 for r in rows if r.ret_1d_pct is not None and r.ret_1d_pct < 0)
    return Breadth(
        up=up,
        down=down,
        unchanged=len(rows) - up - down,  # exactly 0, or null
        delivery_spikes=sum(1 for r in rows if r.delivery_spike),
    )


def _delivery_spikes(t: _Tables, uni: Universe, s: Settings, rows: list[StockRow]) -> list[StockRow]:
    """Spiking rows, highest delivery ratio first (the warehouse ratio, not a rounded figure), ties by symbol."""
    ratios = {st.symbol: _field(_latest(t, st.ticker, s).row, "delivery_spike") for st in uni.stocks}
    flagged: list[tuple[float, StockRow]] = []
    for r in rows:
        ratio = ratios[r.symbol]
        if r.delivery_spike and ratio is not None:
            flagged.append((ratio, r))
    flagged.sort(key=lambda pair: (-pair[0], pair[1].symbol))
    return [r for _, r in flagged[:MOVERS_LIMIT]]


# ---- news and sentiment ----------------------------------------------------------------


def _news_counts(t: _Tables, uni: Universe) -> dict[str, int]:
    """symbol -> latest-session ``news_count``; stocks with no (or zero) news that day are left out."""
    counts: dict[str, int] = {}
    if t.as_of is None:
        return counts
    for stock in uni.stocks:
        frame = t.sentiment.get(stock.ticker)
        if frame is None or "news_count" not in frame.columns:
            continue
        on_day = frame[frame["date"] == t.as_of]
        count = None if on_day.empty else num(on_day.iloc[-1]["news_count"])
        if count is not None and count > 0:
            counts[stock.symbol] = int(count)
    return counts


def _ranked_by_news(counts: dict[str, int]) -> list[tuple[str, int]]:
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def _daily_counts(t: _Tables, uni: Universe) -> pd.DataFrame:
    """Bullish / bearish / neutral summed over the enabled stocks, one row per date, ascending.

    A row with a null count is not a day with data (the same rule as a stock's own sentiment days).
    """
    frames = [t.sentiment[st.ticker] for st in uni.stocks if st.ticker in t.sentiment]
    empty = pd.DataFrame(columns=_COUNTS)
    if not frames:
        return empty
    frame = pd.concat(frames)
    if any(column not in frame.columns for column in ["date", *_COUNTS]):
        return empty
    valid = frame.dropna(subset=["date", *_COUNTS]).drop_duplicates(["ticker", "date"], keep="last")
    return valid.groupby("date")[_COUNTS].sum().sort_index()


def _sentiment(t: _Tables, uni: Universe) -> SentimentOverview:
    daily = _daily_counts(t, uni)
    # The schema makes the counts ints, so a session with no sentiment rows is 0/0/0.
    last = daily.loc[t.as_of] if t.as_of in daily.index else None

    def counts(row: pd.Series | None) -> SentimentCounts:
        if row is None:
            return SentimentCounts(bullish=0, bearish=0, neutral=0)
        return SentimentCounts(
            bullish=int(row["bullish_count"]), bearish=int(row["bearish_count"]), neutral=int(row["neutral_count"])
        )

    return SentimentOverview(
        last_session=counts(last),
        daily_14=[
            DayCounts(date=str(day), **counts(row).model_dump()) for day, row in daily.tail(SENTIMENT_DAYS).iterrows()
        ],
        most_covered=[
            CoveredSymbol(symbol=symbol, count=count)
            for symbol, count in _ranked_by_news(_news_counts(t, uni))[:MOST_COVERED_LIMIT]
        ],
    )


# ---- the model block -------------------------------------------------------------------


def _top(estimates: list[tuple[str, str, float, float]], *, up: bool) -> list[TopEstimate]:
    """``(symbol, name, predicted_return_pct, implied_close)``: positives largest first, or negatives most negative first."""
    chosen = [e for e in estimates if (e[2] > 0 if up else e[2] < 0)]
    chosen.sort(key=lambda e: (-e[2] if up else e[2], e[0]))
    return [
        TopEstimate(symbol=symbol, name=name, predicted_return_pct=predicted, implied_close=implied)
        for symbol, name, predicted, implied in chosen[:TOP_ESTIMATES_LIMIT]
    ]


def _median(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return _value(statistics.median(present)) if present else None


def _model_block(t: _Tables, uni: Universe) -> OverviewModel:
    """Every enabled stock's latest prediction that passes the one model rule (``_model``)."""
    models = [(st, _model(_latest_prediction(t, st.ticker))) for st in uni.stocks]
    eligible = [(st, m) for st, m in models if m is not None]
    beating = [(st, m) for st, m in eligible if m.beats_baseline]
    estimates = [(st.symbol, st.name, m.predicted_return_pct, m.implied_close) for st, m in beating]
    return OverviewModel(
        as_of_date=max((m.as_of_date for _, m in eligible), default=None),
        rows_total=len(eligible),
        rows_beating=len(beating),
        test_direction_accuracy_pct=_median([m.test_direction_accuracy_pct for _, m in eligible]),
        baseline_direction_accuracy_pct=_median([m.baseline_direction_accuracy_pct for _, m in eligible]),
        top_up=_top(estimates, up=True),
        top_down=_top(estimates, up=False),
    )


# ---- the response ----------------------------------------------------------------------


def build_market_overview(wh: Warehouse, uni: Universe, s: Settings) -> MarketOverview:
    t = _load(wh)
    rows, _ = _rows(t, uni, s)
    by_symbol = {r.symbol: r for r in rows}
    most_news = [by_symbol[symbol] for symbol, _ in _ranked_by_news(_news_counts(t, uni))[:MOVERS_LIMIT]]
    return MarketOverview(
        as_of=t.as_of,
        source=STOCK_SOURCE,
        nifty=_nifty(t),
        breadth=_breadth(rows),
        movers=Movers(
            gainers=_sorted_moves(rows, up=True),
            losers=_sorted_moves(rows, up=False),
            delivery_spikes=_delivery_spikes(t, uni, s, rows),
            most_news=most_news,
        ),
        map=[MapEntry(symbol=r.symbol, name=r.name, market_cap=r.market_cap, ret_1d_pct=r.ret_1d_pct) for r in rows],
        sentiment=_sentiment(t, uni),
        model=_model_block(t, uni),
    )


@router.get("/overview", response_model=MarketOverview)
def market_overview(
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
    settings: Settings = Depends(get_settings),
) -> MarketOverview:
    return build_market_overview(wh, uni, settings)
