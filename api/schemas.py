"""Pydantic models mirroring docs/superpowers/specs/2026-12-10-platform-api-contract.md.

Every field is required; "number | null" in the contract is ``float | None`` here, so a missing
value must be sent as an explicit null, never omitted and never 0.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from core.auth import Role


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


Spark = list[float | None]  # 30 closes or NAVs, oldest first, one per session
Sentiment = Literal["bullish", "bearish", "neutral"]

# ---- shared types ----------------------------------------------------------------------


class Sentiment7d(_Contract):
    bullish: int
    bearish: int
    neutral: int
    avg: float | None


class RowModel(_Contract):
    predicted_return_pct: float
    implied_close: float
    beats_baseline: bool


class StockRow(_Contract):
    symbol: str
    ticker: str
    name: str
    date: str | None
    close: float | None
    change: float | None
    ret_1d_pct: float | None
    ret_1w_pct: float | None
    ret_1m_pct: float | None
    ret_1y_pct: float | None
    excess_1d_pts: float | None
    excess_1m_pts: float | None
    rsi_14: float | None
    delivery_pct: float | None
    delivery_avg_20_pct: float | None
    delivery_spike: bool
    sentiment_7d: Sentiment7d
    model: RowModel | None
    pe: float | None
    market_cap: float | None
    volatility_20d_pct: float | None
    pos_52w: float | None
    above_sma_200: bool | None
    spark_30: Spark


class FundRow(_Contract):
    code: str
    name: str
    nav: float | None
    nav_date: str | None
    ret_1d_pct: float | None
    ret_1m_pct: float | None
    ret_6m_pct: float | None
    ret_1y_pct: float | None
    cagr_3y_pct: float | None
    spark_30: Spark


class DayCounts(_Contract):
    date: str
    bullish: int
    bearish: int
    neutral: int


class SentimentDay(DayCounts):
    avg: float | None


class TopEstimate(_Contract):
    symbol: str
    name: str
    predicted_return_pct: float
    implied_close: float


class CoveredSymbol(_Contract):
    symbol: str
    count: int


class CloseBar(_Contract):
    date: str
    close: float | None


# ---- GET /api/me -----------------------------------------------------------------------


class Me(_Contract):
    username: str
    role: Role
    predictions: bool


# ---- GET /api/market/overview ----------------------------------------------------------


class NiftyOverview(_Contract):
    close: float | None
    change: float | None
    change_pct: float | None
    date: str | None
    bars_1y: list[CloseBar]


class Breadth(_Contract):
    up: int
    down: int
    unchanged: int
    missing: int
    delivery_spikes: int


class Movers(_Contract):
    gainers: list[StockRow]
    losers: list[StockRow]
    delivery_spikes: list[StockRow]
    most_news: list[StockRow]


class MapEntry(_Contract):
    symbol: str
    name: str
    market_cap: float | None
    ret_1d_pct: float | None


class SentimentCounts(_Contract):
    bullish: int
    bearish: int
    neutral: int


class SentimentOverview(_Contract):
    last_session: SentimentCounts
    daily_14: list[DayCounts]
    most_covered: list[CoveredSymbol]


class OverviewModel(_Contract):
    as_of_date: str | None
    rows_total: int
    rows_beating: int
    test_direction_accuracy_pct: float | None
    baseline_direction_accuracy_pct: float | None
    top_up: list[TopEstimate]
    top_down: list[TopEstimate]


class MarketOverview(_Contract):
    as_of: str | None
    source: str
    nifty: NiftyOverview
    breadth: Breadth
    movers: Movers
    map: list[MapEntry]
    sentiment: SentimentOverview
    model: OverviewModel | None


# ---- GET /api/stocks -------------------------------------------------------------------


class StocksResponse(_Contract):
    as_of: str | None
    source: str
    nifty_spark_30: Spark
    stocks: list[StockRow]


# ---- GET /api/stocks/{symbol} ----------------------------------------------------------


class Quote(_Contract):
    date: str | None
    close: float | None
    change: float | None
    change_pct: float | None
    excess_1d_pts: float | None
    prev_close: float | None
    open: float | None
    high: float | None
    low: float | None
    volume: float | None
    delivery_qty: float | None
    delivery_pct: float | None
    delivery_avg_20_pct: float | None
    delivery_spike: bool
    week_52_high: float | None
    week_52_low: float | None
    pos_52w: float | None


class Technicals(_Contract):
    rsi_14: float | None
    macd: float | None
    macd_signal: float | None
    macd_hist: float | None
    sma_20: float | None
    sma_50: float | None
    sma_200: float | None
    atr_14: float | None
    volatility_20d_pct: float | None


class ModelOut(_Contract):
    as_of_date: str
    predicted_return_pct: float
    implied_close: float
    baseline_return_pct: float
    beats_baseline: bool
    test_direction_accuracy_pct: float | None
    baseline_direction_accuracy_pct: float | None
    test_mae_return_pct: float | None
    baseline_mae_return_pct: float | None
    model_version: str
    horizon: str
    train_end_date: str | None


class Fundamentals(_Contract):
    period: str | None
    pe: float | None
    pb: float | None
    eps: float | None
    market_cap: float | None
    dividend_yield_pct: float | None
    profit_margin_pct: float | None
    debt_to_equity: float | None
    revenue: float | None
    net_income: float | None


class StockDetail(_Contract):
    as_of: str | None
    source: str
    symbol: str
    ticker: str
    name: str
    quote: Quote
    technicals: Technicals
    model: ModelOut | None
    fundamentals: Fundamentals | None
    sentiment_daily: list[SentimentDay]  # last 7 dates with data, oldest first


# ---- GET /api/stocks/{symbol}/history, GET /api/index/nifty50/history ------------------


class HistoryBar(_Contract):
    date: str
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: float | None
    delivery_pct: float | None
    delivery_spike: bool
    avg_sentiment: float | None
    news_count: float | None


class StockHistory(_Contract):
    as_of: str | None
    source: str
    symbol: str
    bars: list[HistoryBar]


class IndexHistory(_Contract):
    as_of: str | None
    source: str
    bars: list[CloseBar]


# ---- funds -----------------------------------------------------------------------------


class FundsResponse(_Contract):
    as_of: str | None
    source: str
    funds: list[FundRow]


class FundReturns(_Contract):
    ret_1m_pct: float | None
    ret_3m_pct: float | None
    ret_6m_pct: float | None
    ret_1y_pct: float | None
    cagr_3y_pct: float | None
    cagr_5y_pct: float | None
    since_start_pct: float | None


class FundDetail(_Contract):
    as_of: str | None
    source: str
    fund: FundRow
    returns: FundReturns
    history_start: str | None
    history_points: int


class NavPoint(_Contract):
    date: str
    nav: float | None


class FundNav(_Contract):
    as_of: str | None
    source: str
    code: str
    points: list[NavPoint]


# ---- news ------------------------------------------------------------------------------


class NewsItem(_Contract):
    id: str  # sha1 of the article URL
    published_at_ist: str
    source: str
    headline: str
    url: str
    snippet: str
    symbols: list[str]
    sentiment_label: Sentiment | None
    sentiment_compound: float | None


class NewsSummary(_Contract):
    total: int
    bullish: int
    bearish: int
    neutral: int
    daily_14: list[DayCounts]
    most_covered: list[CoveredSymbol]
    sources: list[str]


class NewsResponse(_Contract):
    as_of: str | None
    source: str
    items: list[NewsItem]
    next_cursor: str | None
    summary: NewsSummary


# ---- search ----------------------------------------------------------------------------


class SearchResult(_Contract):
    kind: Literal["stock", "fund", "index"]
    id: str
    name: str
    last: float | None
    ret_1d_pct: float | None


class SearchResponse(_Contract):
    results: list[SearchResult]


# ---- saved UI state --------------------------------------------------------------------


class StateOut(_Contract):
    key: str
    value: Any | None
    version: int


class StatePutIn(_Contract):
    value: Any
    version: int


class StatePutOut(_Contract):
    key: str
    version: int
