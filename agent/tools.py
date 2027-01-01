"""Warehouse-backed LangChain tools for the FinAiMine Assistant."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import functools
import inspect
import json
from typing import Annotated, Any, Literal, get_args
from urllib.parse import quote

import httpx
from langchain_core.tools import BaseTool, tool
import pandas as pd
from pydantic import BeforeValidator

from agent.countries import (
    COUNTRY_NAMES,
    MAX_TOOL_OUTPUT_CHARS,
    MarketData,
    Result,
    describe,
    dumps,
    index_of,
    points_text,
    serialise,
    source_names,
)
from api.schemas import ModelOut, NewsItem, NewsResponse, SearchResult, Sentiment, StockRow, StocksResponse
from config.settings import Settings
from core.auth import Role, SESSION_SCOPE_HEADER, UI_SESSION_COOKIE, WorkspaceUnavailable
from core.calc import round_or_none
from core.forecasts import (
    GUESSES_TABLE,
    HORIZON_BY_ID,
    HorizonId,
    PREDICTIONS_SOURCE,
    SHOWN_DP,
    forecasts_for,
    no_change_count,
    stock_forecasts_with_record,
    stock_history,
    strongest_for_horizon,
    track_record,
)
from core.funds import FUNDS_SOURCE, build_fund_detail, build_funds_response
from core.market import build_market_overview
from core.markets import IN, MARKETS, US, Market
from core.news import query_news
from core.search import search
from core.state_store import StateStore
from core.stock_rows import (
    HISTORY_SOURCE,
    build_detail,
    build_nifty_history,
    build_stock_history,
    build_stocks_response,
    load_snapshot,
    normalise_symbol,
    prev_close_date,
)
from core.universe import Universe, UniverseStock
from core.warehouse import Warehouse
from core.wiki import AccessDenied, WIKI_SOURCE, excerpt_payload, needs_country_label, search_wiki

MAX_HISTORY_POINTS = 24
MAX_COMPARE_SYMBOLS = 6
MAX_SCREEN_LIMIT = 10
MAX_NEWS_LIMIT = 10
MAX_NEWS_DAYS = 30
MAX_ALSO_FOUND = 3
WATCHLIST_UNAVAILABLE = "The saved watchlist is temporarily unavailable."

Period = Literal["1m", "3m", "6m", "ytd", "1y", "3y", "5y", "10y"]
SortField = Literal[
    "ret_1d_pct",
    "ret_1w_pct",
    "ret_1m_pct",
    "ret_1y_pct",
    "excess_1d_pts",
    "excess_1m_pts",
    "rsi_14",
    "delivery_pct",
    "volatility_20d_pct",
    "pos_52w",
    "pe",
    "market_cap",
    "close",
]
# Delivery is an Indian figure: the US has none to sort by.
UsSortField = Literal[tuple(name for name in get_args(SortField) if name != "delivery_pct")]
SortOrder = Literal["desc", "asc"]

_PERIOD_LABELS: dict[str, str] = {
    "1m": "1 month",
    "3m": "3 months",
    "6m": "6 months",
    "ytd": "year to date",
    "1y": "1 year",
    "3y": "3 years",
    "5y": "5 years",
    "10y": "10 years",
}
_PERIOD_MONTHS: dict[str, int] = {
    "1m": 1,
    "3m": 3,
    "6m": 6,
    "1y": 12,
    "3y": 36,
    "5y": 60,
    "10y": 120,
}


_GET_STOCK_DESC = (
    "Get quote, returns, technicals, delivery, 7-day sentiment, model estimate, and fundamentals "
    "for an NSE stock symbol (e.g. RELIANCE). Prices are in rupees; null means FinAiMine has no value."
)
_GET_STOCK_DESC_NO_PREDICTIONS = (
    "Get quote, returns, technicals, delivery, 7-day sentiment, and fundamentals "
    "for an NSE stock symbol (e.g. RELIANCE). Prices are in rupees; null means FinAiMine has no value."
)
_COMPARE_PERIOD_DESC = (
    "Always pass period when a time span is named (3 months is 3m, this year is ytd). "
    "Without period, returns cover only 1 day, 1 week, 1 month and 1 year. "
    "Prices are in rupees; null means FinAiMine has no value."
)
_COMPARE_STOCKS_DESC = (
    "Compare 2 to 6 NSE stock symbols side-by-side on returns, technicals, delivery, sentiment, "
    "model estimate, and P/E. " + _COMPARE_PERIOD_DESC
)
_COMPARE_STOCKS_DESC_NO_PREDICTIONS = (
    "Compare 2 to 6 NSE stock symbols side-by-side on returns, technicals, delivery, sentiment, "
    "and P/E. " + _COMPARE_PERIOD_DESC
)
_MARKET_OVERVIEW_DESC = (
    "Get the latest NIFTY 50 level, market breadth, top gainers, losers, delivery spikes, most covered "
    "stocks, sentiment, and model summary. Breadth counts missing one-day returns separately from unchanged "
    "stocks. Prices are in rupees; null means FinAiMine has no value."
)
_MARKET_OVERVIEW_DESC_NO_PREDICTIONS = (
    "Get the latest NIFTY 50 level, market breadth, top gainers, losers, delivery spikes, most covered "
    "stocks, and sentiment. Breadth counts missing one-day returns separately from unchanged "
    "stocks. Prices are in rupees; null means FinAiMine has no value."
)
_GET_PREDICTIONS_DESC = (
    "Get model guesses for 1D, 2D, 1W, 2W, 1M, 3M, 6M, and 1Y (6M and 1Y are experimental). "
    "Use for which stocks will rise or fall, a stock's outlook, past guesses, or how often the model is right. "
    "Always pass horizon when a period is named: next session is 1D, 2 weeks is 2W, 3 months is 3M. "
    "Omit symbol for the strongest up and down stocks of that horizon; pass symbol for one stock "
    "(with horizon: its recent guesses). With neither, it gives the track record of every period. past_test and right_pct are past records, not the chance of this guess. "
    "Prices are in rupees; null means FinAiMine has no value."
)


_FIND_SECURITIES_DESC = (
    "Search tracked NSE stocks, mutual funds, and NIFTY 50 by symbol, code, or name prefix. "
    "Prices are in rupees; null means FinAiMine has no value."
)
_PRICE_HISTORY_DESC = (
    "Get return, high/low, drawdown, NIFTY 50 comparison, and up to 24 sampled points for an NSE symbol or 'nifty50' "
    "over period (1m, 3m, 6m, ytd, 1y, 3y, 5y, 10y). Prices are in rupees; null means FinAiMine has no value."
)
_SCREEN_STOCKS_DESC = (
    "Screen and rank tracked Nifty 50 stocks by sort_by and order ('desc' or 'asc'), up to 10 rows, excluding nulls; "
    "optional filters: delivery_spike, rsi_min, rsi_max, above_sma_200. Prices are in rupees; null means FinAiMine has no value."
)
_GET_NEWS_DESC = (
    "Get recent news articles and sentiment counts, optionally filtered by NSE symbols, sentiment ('bullish', 'bearish', "
    "or 'neutral'), days (1 to 30, default 7), and limit (1 to 10, default 10). Prices are in rupees; null means FinAiMine has no value."
)
_GET_MY_WATCHLIST_DESC = (
    "Get the signed-in user's saved watchlist stocks and mutual funds with their tracked names. "
    "Prices are in rupees; null means FinAiMine has no value."
)
_OWN_RETURNS_NOTE = "Each return is in the stock's own currency."


@dataclass(frozen=True)
class ToolContext:
    """Per-turn read-only dependencies bound into each tool closure.

    ``warehouse``, ``universe`` and ``today`` belong to the country of the screen. ``other`` is the other
    country's data, or None when this account may not see it.
    """

    warehouse: Warehouse
    universe: Universe
    settings: Settings
    state_store: StateStore
    username: str
    today: date  # in the screen country's zone, for "ytd" and news windows
    role: Role
    predictions: bool
    session_cookie: str | None = field(default=None, repr=False)
    other: MarketData | None = None

    @property
    def screen(self) -> MarketData:
        return MarketData(self.warehouse, self.universe, self.today)


def _not_tracked(label: str) -> str:
    return dumps({"error": f"FinAiMine doesn't track {label}.", "source": None, "as_of": None})


INDEX_LABELS = {"IN": "NIFTY 50", "US": "S&P 500"}
INDEX_SYMBOLS = {"IN": "nifty50", "US": "sp500"}


def _clean_symbol_label(raw: object) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    index = index_of(text)
    if index is not None:
        return INDEX_LABELS[index]
    return normalise_symbol(text)


def result_provenance(tool_output: str) -> tuple[str | None, str | None]:
    """Return ``(source, as_of)`` parsed from a tool's JSON output, or ``(None, None)``."""
    try:
        parsed = json.loads(tool_output)
    except (TypeError, ValueError):
        return None, None
    if not isinstance(parsed, dict):
        return None, None
    source = parsed.get("source")
    as_of = parsed.get("as_of")
    clean_source = source if isinstance(source, str) and source.strip() else None
    clean_as_of = as_of if isinstance(as_of, str) and as_of.strip() else None
    return clean_source, clean_as_of


def step_label(tool_name: str, args: dict, screen: Market = IN) -> str:
    """Return the plain-language step label shown in the UI for a tool call made on ``screen``."""
    safe_args = args if isinstance(args, dict) else {}
    named = _lower_text(safe_args.get("country"))
    market = next((m for m in MARKETS.values() if COUNTRY_NAMES[m.id].lower() == named), screen)
    # Only the other country is named: the user knows which screen they are on.
    away = f"{COUNTRY_NAMES[market.id]} " if market != screen else ""
    if tool_name == "find_securities":
        query = " ".join(str(safe_args.get("query") or "").split())
        if not query:
            return "Looking up securities"
        if len(query) > 40:
            query = query[:39].rstrip() + "…"
        return f'Looking up "{query}"'

    if tool_name == "get_stock":
        sym = _clean_symbol_label(safe_args.get("symbol"))
        return f"Reading {sym}" if sym else "Reading stock"

    if tool_name == "get_price_history":
        sym = _clean_symbol_label(safe_args.get("symbol"))
        period_raw = str(safe_args.get("period") or "").strip().lower()
        period_text = _PERIOD_LABELS.get(period_raw, period_raw)
        if sym and period_text:
            return f"Reading {sym} prices, {period_text}"
        if sym:
            return f"Reading {sym} prices"
        return "Reading price history"

    if tool_name == "compare_stocks":
        raw_syms = safe_args.get("symbols")
        label = "Comparing stocks"
        if isinstance(raw_syms, list):
            syms = [sym for s in raw_syms if (sym := _clean_symbol_label(s))]
            if syms:
                label = f"Comparing {', '.join(syms)}"
        period = _normalise_period(safe_args.get("period"))
        period_text = _PERIOD_LABELS.get(period) if isinstance(period, str) else None
        return f"{label}, {period_text}" if period_text else label

    if tool_name == "screen_stocks":
        return f"Screening the {market.index_name}"

    if tool_name == "get_market_overview":
        return f"Reading the {away}market overview"

    if tool_name == "get_predictions":
        sym = _clean_symbol_label(safe_args.get("symbol"))
        horizon_raw = str(safe_args.get("horizon") or "").strip().upper()
        horizon = horizon_raw if horizon_raw in HORIZON_BY_ID else ""
        if sym and horizon:
            return f"Reading {sym} {horizon} predictions"
        if sym:
            return f"Reading {sym} predictions"
        if horizon:
            return f"Reading {away}{horizon} predictions"
        return f"Reading {away}predictions"

    if tool_name == "search_workspace_wiki":
        return "Searching the FinAiMine Wiki"

    if tool_name == "get_news":
        raw_syms = safe_args.get("symbols")
        if isinstance(raw_syms, list):
            syms = [label for s in raw_syms if (label := _clean_symbol_label(s))]
            if syms:
                return f"Reading news for {', '.join(syms)}"
        return f"Reading {away}market news"

    if tool_name == "get_funds":
        raw_codes = safe_args.get("codes")
        if isinstance(raw_codes, list):
            codes = [str(c).strip() for c in raw_codes if str(c).strip()]
            if codes:
                return f"Reading funds ({', '.join(codes)})"
        return "Reading funds"

    if tool_name == "get_my_watchlist":
        return "Reading your watchlist"

    return f"Running {tool_name}"


def _shown_estimate(model: ModelOut | None) -> ModelOut | None:
    """The estimate with its percents as get_predictions gives them: the model took 0.0296 for a fraction and said 2.96%."""
    if model is None:
        return None
    percents = (name for name in ModelOut.model_fields if name.endswith("_pct"))
    return model.model_copy(update={name: round_or_none(getattr(model, name), SHOWN_DP) for name in percents})


def _brief_model(result: Result, data: MarketData, model: ModelOut | None) -> dict[str, Any] | None:
    """Return a compact model estimate together with its baseline and beats_baseline flag."""
    if model is None:
        return None
    return {
        "predicted_return_pct": model.predicted_return_pct,
        "implied_close": result.price(data, model.implied_close, model.as_of_date),
        "baseline_return_pct": model.baseline_return_pct,
        "beats_baseline": model.beats_baseline,
    }


def _without_delivery(data: MarketData, fields: dict[str, Any]) -> dict[str, Any]:
    """The fields without the delivery ones for a US stock, which never has them."""
    if data.market == IN:
        return fields
    return {key: value for key, value in fields.items() if not key.startswith("delivery_")}


def _row_summary(
    result: Result, data: MarketData, row: StockRow, model: ModelOut | None, as_of: str | None, *,
    include_predictions: bool, period_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "symbol": row.symbol,
        "name": result.stock_name(data, row.name),
        "date": row.date,
        "close": result.price(data, row.close, row.date),
    }
    if period_fields is None:
        period_fields = {
            "change": result.change(data, row.change, row.date),
            "ret_1d_pct": row.ret_1d_pct,
            "ret_1w_pct": row.ret_1w_pct,
            "ret_1m_pct": row.ret_1m_pct,
            "ret_1y_pct": row.ret_1y_pct,
            "excess_1d_pts": row.excess_1d_pts,
            "excess_1m_pts": row.excess_1m_pts,
        }
    summary.update({
        **period_fields,
        "rsi_14": row.rsi_14,
        "delivery_pct": row.delivery_pct,
        "delivery_avg_20_pct": row.delivery_avg_20_pct,
        "delivery_spike": row.delivery_spike,
        "sentiment_7d": row.sentiment_7d.model_dump(),
    })
    if include_predictions:
        summary["model"] = _brief_model(result, data, model)
    summary.update(
        {
            "pe": row.pe,
            "market_cap": result.large(data, row.market_cap, as_of),
            "volatility_20d_pct": row.volatility_20d_pct,
            "pos_52w": row.pos_52w,
            "above_sma_200": row.above_sma_200,
        }
    )
    return _without_delivery(data, summary)


def _compact_mover(result: Result, data: MarketData, row: StockRow) -> dict[str, Any]:
    return _without_delivery(
        data,
        {
            "symbol": row.symbol,
            "name": result.stock_name(data, row.name),
            "close": result.price(data, row.close, row.date),
            "change": result.change(data, row.change, row.date),
            "ret_1d_pct": row.ret_1d_pct,
            "delivery_pct": row.delivery_pct,
            "delivery_spike": row.delivery_spike,
        },
    )


def _news_item(data: MarketData, item: NewsItem) -> dict[str, Any]:
    return {
        "published_at_ist" if data.market == IN else "published_at": item.published_at_ist,
        "source": item.source,
        "headline": item.headline,
        "snippet": item.snippet,
        "symbols": item.symbols,
        "sentiment_label": item.sentiment_label,
        "sentiment_compound": item.sentiment_compound,
        "url": item.url,
    }


def _shared_day(days: Sequence[str | None]) -> str | None:
    """The latest day that every country's data reaches."""
    return min((day for day in days if day is not None), default=None)


def _cutoff_for(anchor: date, period: str) -> date:
    if period == "ytd":
        return date(anchor.year, 1, 1)
    return (pd.Timestamp(anchor) - pd.DateOffset(months=_PERIOD_MONTHS[period])).date()


def _window_bars_and_return(
    bars: Sequence[Any], as_of: str | None, cutoff: date
) -> tuple[list[Any], bool, str | None, str | None, float | None, float | None, float | None]:
    """Slice ``bars`` from the last non-null close on or before ``cutoff`` to the end."""
    if not bars:
        return [], False, None, None, None, None, None

    start_idx: int | None = None
    for idx in range(len(bars) - 1, -1, -1):
        bar = bars[idx]
        if date.fromisoformat(bar.date) <= cutoff and bar.close is not None:
            start_idx = idx
            break

    has_full_window = start_idx is not None
    window = list(bars[start_idx:]) if start_idx is not None else list(bars)
    from_date = window[0].date
    to_date = window[-1].date
    start_close = window[0].close
    end_close = window[-1].close if (as_of is None or window[-1].date == as_of) else None

    raw_return: float | None = None
    if has_full_window and start_close is not None and start_close > 0 and end_close is not None:
        raw_return = (end_close / start_close - 1.0) * 100.0
    return window, has_full_window, from_date, to_date, start_close, end_close, raw_return


def _period_history(
    data: MarketData, bars: Sequence[Any], as_of: str | None, period: Period, index_bars: Sequence[Any] | None,
) -> tuple[list[Any], float | None, float | None, dict[str, Any], str | None]:
    anchor_day = as_of or (bars[-1].date if bars else None)
    anchor = date.fromisoformat(anchor_day) if anchor_day is not None else data.today
    cutoff = _cutoff_for(anchor, period)
    window, has_full, from_date, to_date, start_close, end_close, raw_ret = _window_bars_and_return(bars, as_of, cutoff)
    raw_index_ret = raw_ret
    if index_bars is not None:
        *_, raw_index_ret = _window_bars_and_return(index_bars, as_of, cutoff)
    index_return = round_or_none(raw_index_ret, 2)
    against = (
        {"nifty_return_pct": index_return}
        if data.market == IN
        else {"index": data.market.index_name, "index_return_pct": index_return}
    )
    fields = {
        "from": from_date,
        "to": to_date,
        "return_pct": round_or_none(raw_ret, 2),
        **against,
        "excess_pts": round_or_none(raw_ret - raw_index_ret, 2)
        if raw_ret is not None and raw_index_ret is not None else None,
    }
    note = f"History starts {from_date}, which does not cover the full {period} window." if window and not has_full else None
    return window, start_close, end_close, fields, note


def _max_drawdown_pct(bars: Sequence[Any]) -> float | None:
    """Largest percentage fall from a running high to a later low across valid closes."""
    valid = [bar.close for bar in bars if bar.close is not None and bar.close > 0]
    if len(valid) < 2:
        return None
    peak = valid[0]
    worst = 0.0
    for close in valid:
        if close > peak:
            peak = close
        dd = (close / peak - 1.0) * 100.0
        if dd < worst:
            worst = dd
    return round_or_none(worst, 2)


def _sample_points(bars: Sequence[Any], limit: int = MAX_HISTORY_POINTS) -> list[dict[str, Any]]:
    """Sample at most ``limit`` evenly spaced ``{date, close}`` points, always including first and last."""
    n = len(bars)
    if n <= limit:
        return [{"date": bar.date, "close": bar.close} for bar in bars]
    indices = [round(i * (n - 1) / (limit - 1)) for i in range(limit)]
    return [{"date": bars[i].date, "close": bars[i].close} for i in indices]


def _change_points(bars: Sequence[Any]) -> list[dict[str, Any]]:
    """The sampled points as the % change since the first close: a path without an amount in either currency."""
    first = next((bar.close for bar in bars if bar.close), None)
    return [
        {
            "date": point["date"],
            "change_pct": None if first is None or point["close"] is None else round_or_none((point["close"] / first - 1.0) * 100.0, 2),
        }
        for point in _sample_points(bars)
    ]


def _resolve_watchlist_items(raw: Any, ctx: ToolContext) -> tuple[list[dict[str, Any]], bool]:
    """Parse ``raw`` watchlist state into ``{kind, id, name}`` items and whether funds were resolved."""
    if not isinstance(raw, dict):
        return [], False
    entries = raw.get("items")
    if not isinstance(entries, list):
        return [], False

    stock_names = {st.symbol: st.name for st in ctx.universe.stocks}
    parsed: list[tuple[str, str]] = []
    has_funds = False
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("kind")
        raw_id = entry.get("id")
        if kind not in ("stock", "fund") or not isinstance(raw_id, str) or not raw_id.strip():
            continue
        if kind == "fund" and ctx.warehouse.market == US:
            continue
        if kind == "fund":
            has_funds = True
        parsed.append((kind, raw_id.strip()))

    fund_names: dict[str, str] = {}
    if has_funds:
        funds_resp = build_funds_response(ctx.warehouse, ctx.universe)
        fund_names = {f.code: f.name for f in funds_resp.funds}

    items: list[dict[str, Any]] = []
    for kind, raw_id in parsed:
        if kind == "stock":
            sym = normalise_symbol(raw_id)
            items.append({"kind": "stock", "id": sym, "name": stock_names.get(sym)})
        else:
            items.append({"kind": "fund", "id": raw_id, "name": fund_names.get(raw_id)})
    return items, has_funds


def _offer(
    fn: Callable[..., str], description: str, *, without: Sequence[str] = (), types: Mapping[str, Any] | None = None
) -> BaseTool:
    """``fn`` as a LangChain tool. The model never sees the ``without`` arguments: they keep their defaults.

    ``types`` narrows what an argument accepts.
    """

    @functools.wraps(fn)
    def call(**arguments: Any) -> str:
        return fn(**arguments)

    signature = inspect.signature(fn)
    shown = [
        p.replace(annotation=(types or {}).get(p.name, p.annotation))
        for p in signature.parameters.values()
        if p.name not in without
    ]
    call.__name__ = fn.__name__.lstrip("_")
    call.__doc__ = description
    call.__signature__ = signature.replace(parameters=shown)
    call.__annotations__ = {p.name: p.annotation for p in shown} | {"return": str}
    return tool(call)


def _upper_text(value: object) -> object:
    """``1m`` as ``1M``: the price history tool takes lower-case periods, so the model may mix them up."""
    return value.strip().upper() or None if isinstance(value, str) else value


def _lower_text(value: object) -> object:
    return value.strip().lower() or None if isinstance(value, str) else value


def _normalise_period(value: object) -> object:
    if not isinstance(value, str):
        return value
    text = " ".join(value.lower().split())
    return next((period for period, label in _PERIOD_LABELS.items() if label == text), text)


Country = Annotated[Literal["india", "us"] | None, BeforeValidator(_lower_text)]


def make_tools(ctx: ToolContext) -> list[BaseTool]:
    """Build the warehouse-backed tools bound to ``ctx`` in design order."""
    screen = ctx.screen
    american = screen.market == US
    # Only an account that may read both countries is offered the choice.
    choice = ctx.other is not None
    no_choice = () if choice else ("country",)

    def begin() -> Result:
        return Result(screen, ctx.other)

    def stocks_of(data: MarketData) -> StocksResponse:
        return build_stocks_response(data.warehouse, data.universe, ctx.settings, predictions=ctx.predictions)

    def model_of(data: MarketData, symbol: str) -> ModelOut | None:
        if not ctx.predictions:
            return None
        detail = build_detail(data.warehouse, data.universe, ctx.settings, symbol)
        return _shown_estimate(detail.model) if detail is not None else None

    def _find_securities(query: str) -> str:
        result = begin()
        hits: list[tuple[MarketData, list[SearchResult]]] = []
        for data in result.countries:
            items = search(data.warehouse, data.universe, ctx.settings, query).results
            # Funds have no place on the US screen.
            hits.append((data, [item for item in items if not (american and item.kind == "fund")]))
        own = hits[0][1]
        away = [(data, item) for data, items in hits[1:] for item in items]
        one = (screen, own[0]) if len(own) == 1 else away[0] if len(away) == 1 and not own else None
        if one is not None and one[1].kind == "stock":
            # Given only a name and a price, the model fills in market cap and the like from memory.
            data, item = one
            others = [
                f"{other.id} ({other.name}), on the {result.name(where)} screen"
                for where, other in away
                if other.id != item.id
            ]
            found = result.find(item.id, result.name(data).lower())
            if found is not None:
                for where, _ in away if others else ():
                    result.mention(where)
                return _stock_text(result, *found, also_found=others[:MAX_ALSO_FOUND])

        sources: list[str] = []
        days: list[str | None] = []
        results: list[dict[str, Any]] = []
        filled = [(data, items) for data, items in hits if items]
        for data, items in filled or hits[:1]:
            snap_day = load_snapshot(data.warehouse).as_of
            kinds = {item.kind for item in items}
            has_stocks = bool(kinds & {"stock", "index"})
            has_funds = "fund" in kinds
            of_country: list[str | None] = []
            if has_stocks or not has_funds:
                sources.append(source_names(data.market, "gold_stock_features"))
                of_country.append(snap_day)
            if has_funds or not (has_stocks or american):
                sources.append(FUNDS_SOURCE)
                of_country.append(build_funds_response(data.warehouse, data.universe).as_of)
            days.append(max((day for day in of_country if day is not None), default=None))
            for item in items:
                row = item.model_dump()
                if item.kind == "stock":
                    row["last"] = result.price(data, item.last, snap_day)
                elif item.kind == "index":
                    row["last"] = points_text(item.last)
                    if american or result.is_foreign(data):
                        row["unit"] = "points"
                if result.is_foreign(data):
                    row["screen"] = result.name(data)
                results.append(row)

        payload: dict[str, Any] = {
            "source": ",".join(sources),
            "as_of": _shared_day(days),
            "query": query.strip(),
            "results": results,
        }
        if results:
            lookups = "get_stock" if american else "get_stock or get_funds"
            payload["note"] = f"This only identifies securities. Before stating any other figure, call {lookups}."
        return result.text(payload, [(payload, "results")], found=[data for data, _ in filled], subject=None)

    def _get_stock(symbol: str) -> str:
        result = begin()
        found = result.find(symbol)
        return _not_tracked(normalise_symbol(symbol)) if found is None else _stock_text(result, *found)

    def _stock_text(
        result: Result, data: MarketData, stock: UniverseStock, *, also_found: Sequence[str] = ()
    ) -> str:
        detail = build_detail(
            data.warehouse, data.universe, ctx.settings, stock.symbol, predictions=ctx.predictions
        )
        if detail is None:
            return _not_tracked(stock.symbol)
        row = next((r for r in stocks_of(data).stocks if r.symbol == detail.symbol), None)
        quote_day = detail.quote.date or detail.as_of
        # The close before is an amount of its own day, and is converted with that day's rate.
        prev_day = prev_close_date(data.warehouse, stock.ticker, ctx.settings) if result.is_foreign(data) else None

        def price(amount: float | None) -> float | str | None:
            return result.price(data, amount, quote_day)

        payload: dict[str, Any] = {
            "source": source_names(data.market, detail.source),
            "as_of": detail.as_of,
            "symbol": detail.symbol,
            "ticker": detail.ticker,
            "name": result.stock_name(data, detail.name),
            "date": detail.quote.date,
            "close": price(detail.quote.close),
            "change": result.change(data, detail.quote.change, quote_day),
            "ret_1d_pct": detail.quote.change_pct,
            "ret_1w_pct": row.ret_1w_pct if row is not None else None,
            "ret_1m_pct": row.ret_1m_pct if row is not None else None,
            "ret_1y_pct": row.ret_1y_pct if row is not None else None,
            "excess_1d_pts": detail.quote.excess_1d_pts,
            "excess_1m_pts": row.excess_1m_pts if row is not None else None,
            "prev_close": result.price(data, detail.quote.prev_close, prev_day),
            "open": price(detail.quote.open),
            "high": price(detail.quote.high),
            "low": price(detail.quote.low),
            "volume": detail.quote.volume,
            "delivery_qty": detail.quote.delivery_qty,
            "delivery_pct": detail.quote.delivery_pct,
            "delivery_avg_20_pct": detail.quote.delivery_avg_20_pct,
            "delivery_spike": detail.quote.delivery_spike,
            "week_52_high": price(detail.quote.week_52_high),
            "week_52_low": price(detail.quote.week_52_low),
            "pos_52w": detail.quote.pos_52w,
            "rsi_14": detail.technicals.rsi_14,
            "macd": price(detail.technicals.macd),
            "macd_signal": price(detail.technicals.macd_signal),
            "macd_hist": price(detail.technicals.macd_hist),
            "sma_20": price(detail.technicals.sma_20),
            "sma_50": price(detail.technicals.sma_50),
            "sma_200": price(detail.technicals.sma_200),
            "atr_14": price(detail.technicals.atr_14),
            "above_sma_200": row.above_sma_200 if row is not None else None,
            "volatility_20d_pct": row.volatility_20d_pct if row is not None else None,
            "sentiment_7d": row.sentiment_7d.model_dump() if row is not None else None,
        }
        if ctx.predictions:
            model = _shown_estimate(detail.model)
            payload["model"] = None
            if model is not None:
                payload["model"] = model.model_dump() | {
                    "implied_close": result.price(data, model.implied_close, model.as_of_date)
                }
            forecasts = forecasts_for(data.warehouse, detail.ticker, functools.partial(result.price, data))
            payload["forecasts"] = forecasts
            if forecasts:
                payload["source"] = source_names(data.market, f"{detail.source},{GUESSES_TABLE}")
        fundamentals = detail.fundamentals.model_dump() if detail.fundamentals is not None else None
        if fundamentals is not None:
            fundamentals["eps"] = result.price(data, fundamentals["eps"], detail.as_of)
            for key in ("market_cap", "revenue", "net_income"):
                fundamentals[key] = result.large(data, fundamentals[key], detail.as_of)
        payload["fundamentals"] = fundamentals
        if also_found:
            payload["also_found"] = list(also_found)
        payload = _without_delivery(data, payload)
        trim = [(payload, "forecasts")] if ctx.predictions else ()
        return result.text(payload, trim, found=[data], subject="This stock is")

    def _get_price_history(symbol: str, period: Period = "6m") -> str:
        result = begin()
        index = next((data for data in result.countries if data.market.id == index_of(symbol)), None)
        if index is not None:
            data = index
            index_hist = build_nifty_history(data.warehouse, None, None)
            canonical_symbol = INDEX_SYMBOLS[data.market.id]
            source, as_of = index_hist.source, index_hist.as_of
            bars: Sequence[Any] = index_hist.bars
        else:
            located = result.find(symbol)
            stock_hist = None
            if located is not None:
                data, stock = located
                stock_hist = build_stock_history(
                    data.warehouse, data.universe, ctx.settings, stock.symbol, None, None
                )
            if stock_hist is None:
                return _not_tracked(normalise_symbol(symbol))
            canonical_symbol = stock_hist.symbol
            source, as_of = stock_hist.source, stock_hist.as_of
            bars = stock_hist.bars
            index_hist = build_nifty_history(data.warehouse, None, None)

        window, start_close, end_close, period_fields, history_note = _period_history(
            data, bars, as_of, period, index_hist.bars if index is None else None,
        )

        def close_on(close: float | None, day: str | None) -> float | str | None:
            return points_text(close) if index is not None else result.price(data, close, day)

        valid = [(bar.date, bar.close) for bar in window if bar.close is not None]
        if valid:
            high_date, high_close = max(valid, key=lambda pair: pair[1])
            low_date, low_close = min(valid, key=lambda pair: pair[1])
            high = {"close": close_on(high_close, high_date), "date": high_date}
            low = {"close": close_on(low_close, low_date), "date": low_date}
        else:
            high = None
            low = None

        converted = index is None and result.is_foreign(data)
        points = _change_points(window) if converted else _sample_points(window)
        if index is not None:
            points = [{**point, "close": points_text(point["close"])} for point in points]
        payload: dict[str, Any] = {
            "source": source_names(data.market, source),
            "as_of": as_of,
            "symbol": canonical_symbol,
            "period": period,
            "from": period_fields["from"],
            "to": period_fields["to"],
            "start_close": close_on(start_close, period_fields["from"]),
            "end_close": close_on(end_close, period_fields["to"]),
            "return_pct": period_fields["return_pct"],
            "high": high,
            "low": low,
            "max_drawdown_pct": _max_drawdown_pct(window),
            **period_fields,
            "points": points,
        }
        if index is not None and (american or result.is_foreign(data)):
            payload["unit"] = "points"
        notes: list[str] = []
        if history_note:
            notes.append(history_note)
        if converted:
            notes.append("The points are the % change since the start. They and the returns are in the stock's own currency.")
        if notes:
            payload["note"] = " ".join(notes)
        return result.text(
            payload,
            [(payload, "points")],
            found=[data],
            subject="This stock is" if index is None else "This index is",
            money=index is None,
        )

    def _compare_stocks(
        symbols: list[str], period: Annotated[Period | None, BeforeValidator(_normalise_period)] = None,
    ) -> str:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in symbols:
            norm = normalise_symbol(raw)
            if norm and norm not in seen:
                seen.add(norm)
                cleaned.append(norm)

        if len(cleaned) < 2:
            kind = "US" if american else "NSE"
            return dumps({"error": f"Provide 2 to 6 {kind} symbols to compare.", "source": None, "as_of": None})

        truncated = len(cleaned) > MAX_COMPARE_SYMBOLS
        if truncated:
            cleaned = cleaned[:MAX_COMPARE_SYMBOLS]

        result = begin()
        located: dict[tuple[str, str], MarketData] = {}
        not_tracked: list[str] = []
        for sym in cleaned:
            hit = result.find(sym)
            if hit is None:
                not_tracked.append(sym)
            else:
                located[(hit[0].market.id, hit[1].symbol)] = hit[0]
        responses = {data.market.id: stocks_of(data) for data in located.values()}
        found: list[dict[str, Any]] = []
        indexes = {data.market.id: build_nifty_history(data.warehouse, None, None)
                   for data in result.countries if period is not None and data.market.id in responses}
        for (market, sym), data in located.items():
            response = responses[market]
            row = next(r for r in response.stocks if r.symbol == sym)
            model = model_of(data, sym)
            period_fields = None
            if period is not None:
                history = build_stock_history(data.warehouse, data.universe, ctx.settings, sym, None, None)
                bars = history.bars if history is not None else []
                _, _, _, period_fields, note = _period_history(
                    data, bars, history.as_of if history is not None else response.as_of, period, indexes[market].bars,
                )
                if note:
                    period_fields["note"] = f"{sym}: {note}"
                elif not bars:
                    period_fields["note"] = f"No price history for {sym}."
            found.append(
                _row_summary(result, data, row, model, response.as_of,
                             include_predictions=ctx.predictions, period_fields=period_fields)
            )

        if not found:
            return _not_tracked(", ".join(not_tracked))

        used = [data for data in result.countries if data.market.id in responses]
        payload: dict[str, Any] = {
            "source": ",".join(source_names(data.market, responses[data.market.id].source) for data in used),
            "as_of": _shared_day([response.as_of for response in responses.values()]),
        }
        if period is not None:
            history_sources = [source_names(data.market, HISTORY_SOURCE) for data in used]
            payload["source"] = ",".join(dict.fromkeys([*payload["source"].split(","), *history_sources]))
            payload["period"] = period
            for row in found:
                if row.get("model"):  # the guess is for the next session, not for the period asked about
                    row["model"] = {"horizon": "1D", **row["model"]}
        payload["stocks"] = found
        if not_tracked:
            payload["not_tracked"] = not_tracked
        if truncated:
            payload["truncated"] = True
        if len(used) > 1:
            payload["note"] = _OWN_RETURNS_NOTE
        away = [sym for (_, sym), data in located.items() if result.is_foreign(data)]
        subject = f"{', '.join(away)} {'is' if len(away) == 1 else 'are'}"
        return result.text(payload, [(payload, "stocks")], found=used, subject=subject)

    def _screen_stocks(
        sort_by: SortField = "ret_1d_pct",
        order: SortOrder = "desc",
        limit: int = MAX_SCREEN_LIMIT,
        delivery_spike: bool | None = None,
        rsi_min: float | None = None,
        rsi_max: float | None = None,
        above_sma_200: bool | None = None,
        country: Country = None,
    ) -> str:
        result = begin()
        data = result.chosen(country)
        stocks_resp = stocks_of(data)
        candidates: list[StockRow] = []
        for row in stocks_resp.stocks:
            if delivery_spike is not None and row.delivery_spike is not delivery_spike:
                continue
            if rsi_min is not None and (row.rsi_14 is None or row.rsi_14 < rsi_min):
                continue
            if rsi_max is not None and (row.rsi_14 is None or row.rsi_14 > rsi_max):
                continue
            if above_sma_200 is not None and row.above_sma_200 is not above_sma_200:
                continue
            candidates.append(row)

        present = [row for row in candidates if getattr(row, sort_by) is not None]
        excluded_missing = len(candidates) - len(present)
        present.sort(
            key=lambda row: (
                -float(getattr(row, sort_by)) if order == "desc" else float(getattr(row, sort_by)),
                row.symbol,
            )
        )
        effective_limit = max(1, min(limit, MAX_SCREEN_LIMIT))
        payload: dict[str, Any] = {
            "source": source_names(data.market, stocks_resp.source),
            "as_of": stocks_resp.as_of,
            "sort_by": sort_by,
            "order": order,
            "matched": len(present),
            "excluded_missing": excluded_missing,
            "stocks": [
                _row_summary(
                    result, data, row, model_of(data, row.symbol), stocks_resp.as_of, include_predictions=ctx.predictions
                )
                for row in present[:effective_limit]
            ],
        }
        return result.text(payload, [(payload, "stocks")], found=[data])

    def _get_market_overview(country: Country = None) -> str:
        result = begin()
        data = result.chosen(country)
        ov = build_market_overview(
            data.warehouse, data.universe, ctx.settings, predictions=ctx.predictions
        )

        def _top_estimate(item: Any) -> dict[str, Any] | None:
            model = model_of(data, item.symbol)
            if model is None:
                return None
            return {
                "symbol": item.symbol,
                "name": result.stock_name(data, item.name),
                "predicted_return_pct": model.predicted_return_pct,
                "implied_close": result.price(data, item.implied_close, model.as_of_date),
                "baseline_return_pct": model.baseline_return_pct,
                "beats_baseline": model.beats_baseline,
            }

        movers = {
            "gainers": ov.movers.gainers,
            "losers": ov.movers.losers,
            "delivery_spikes": ov.movers.delivery_spikes,
            "most_news": ov.movers.most_news,
        }
        movers_out = _without_delivery(
            data, {name: [_compact_mover(result, data, r) for r in rows] for name, rows in movers.items()}
        )
        level: dict[str, Any] = {
            "close": points_text(ov.nifty.close),
            "change": points_text(ov.nifty.change),
            "change_pct": ov.nifty.change_pct,
            "date": ov.nifty.date,
        }
        if american or result.is_foreign(data):
            level["unit"] = "points"
        payload: dict[str, Any] = {
            "source": source_names(data.market, ov.source),
            "as_of": ov.as_of,
            **({"nifty": level} if data.market == IN else {"index": {"name": data.market.index_name, **level}}),
            "breadth": _without_delivery(data, ov.breadth.model_dump()),
            "movers": movers_out,
            "sentiment": {
                "last_session": ov.sentiment.last_session.model_dump(),
                "most_covered": [c.model_dump() for c in ov.sentiment.most_covered],
            },
        }
        if ctx.predictions and ov.model is not None:
            payload["model"] = {
                "as_of_date": ov.model.as_of_date,
                "rows_total": ov.model.rows_total,
                "rows_beating": ov.model.rows_beating,
                "test_direction_accuracy_pct": ov.model.test_direction_accuracy_pct,
                "baseline_direction_accuracy_pct": ov.model.baseline_direction_accuracy_pct,
                "top_up": [est for e in ov.model.top_up if (est := _top_estimate(e)) is not None],
                "top_down": [est for e in ov.model.top_down if (est := _top_estimate(e)) is not None],
            }
        return result.text(payload, [(movers_out, name) for name in movers_out], found=[data])

    def _get_news(
        symbols: list[str] | None = None,
        sentiment: Sentiment | None = None,
        days: int = 7,
        limit: int = MAX_NEWS_LIMIT,
        country: Country = None,
    ) -> str:
        result = begin()
        wanted: dict[str, tuple[MarketData, list[str]]] = {}
        not_tracked: list[str] = []
        for raw in symbols or ():
            norm = normalise_symbol(raw)
            if not norm:
                continue
            hit = result.find(norm, country)
            if hit is not None:
                _, tracked_syms = wanted.setdefault(hit[0].market.id, (hit[0], []))
                if hit[1].symbol not in tracked_syms:
                    tracked_syms.append(hit[1].symbol)
            elif norm not in not_tracked:
                not_tracked.append(norm)
        if not_tracked and not wanted:
            return _not_tracked(", ".join(not_tracked))

        effective_days = max(1, min(days, MAX_NEWS_DAYS))
        effective_limit = max(1, min(limit, MAX_NEWS_LIMIT))
        feeds: list[tuple[MarketData, NewsResponse]] = []
        for data, tracked_syms in wanted.values() or [(result.chosen(country), [])]:
            feed = query_news(
                data.warehouse,
                data.universe,
                symbols=tracked_syms,
                sentiment=sentiment,
                source=None,
                start=data.today - timedelta(days=effective_days - 1),
                end=data.today,
                cursor=None,
                limit=effective_limit,
                today=data.today,
            )
            feeds.append((data, feed))
        articles = [(data, item) for data, feed in feeds for item in feed.items]
        if len(feeds) > 1:  # newest first, whichever clock an article is on
            articles.sort(key=lambda pair: datetime.fromisoformat(pair[1].published_at_ist), reverse=True)
        items = [_news_item(data, item) for data, item in articles[:effective_limit]]
        summaries = [feed.summary for _, feed in feeds]
        total = sum(summary.total for summary in summaries)
        payload: dict[str, Any] = {
            "source": ",".join(source_names(data.market, feed.source) for data, feed in feeds),
            "as_of": _shared_day([feed.as_of for _, feed in feeds]),
            "days": effective_days,
            "total": total,
            "sentiment_counts": {
                label: sum(getattr(summary, label) for summary in summaries)
                for label in ("bullish", "bearish", "neutral")
            },
            "most_covered": [c.model_dump() for summary in summaries for c in summary.most_covered],
            "items": items,
        }
        if not_tracked:
            payload["not_tracked"] = not_tracked
        if total > len(items):
            payload["truncated"] = True
        away = [sym for data, syms in wanted.values() if result.is_foreign(data) for sym in syms]
        subject = f"{', '.join(away)} {'is' if len(away) == 1 else 'are'}" if away else "These stocks are"
        return result.text(
            payload, [(payload, "items")], found=[data for data, _ in feeds], subject=subject, money=False
        )

    @tool
    def get_funds(codes: list[str] | None = None) -> str:
        """Get NAVs and trailing returns (1D, 1M, 3M, 6M, 1Y, 3Y/5Y CAGR, since start) for tracked Indian mutual funds; pass AMFI scheme codes or omit for all tracked funds. Prices are in rupees; null means FinAiMine has no value."""
        clean_codes: list[str] = []
        if codes:
            seen: set[str] = set()
            for raw in codes:
                code = str(raw).strip()
                if code and code not in seen:
                    seen.add(code)
                    clean_codes.append(code)
        target_codes = (
            clean_codes
            if clean_codes
            else [f.code for f in build_funds_response(ctx.warehouse, ctx.universe).funds]
        )

        funds_out: list[dict[str, Any]] = []
        not_tracked: list[str] = []
        as_of_dates: list[str] = []
        for code in target_codes:
            detail = build_fund_detail(ctx.warehouse, ctx.universe, code)
            if detail is None:
                not_tracked.append(code)
                continue
            if detail.as_of is not None:
                as_of_dates.append(detail.as_of)
            funds_out.append(
                {
                    "code": detail.fund.code,
                    "name": detail.fund.name,
                    "nav": detail.fund.nav,
                    "nav_date": detail.fund.nav_date,
                    "ret_1d_pct": detail.fund.ret_1d_pct,
                    "returns": detail.returns.model_dump(),
                    "history_start": detail.history_start,
                    "history_points": detail.history_points,
                }
            )

        if clean_codes and not funds_out:
            return _not_tracked(", ".join(not_tracked))

        payload: dict[str, Any] = {
            "source": FUNDS_SOURCE,
            "as_of": max(as_of_dates, default=None),
            "funds": funds_out,
        }
        if not_tracked:
            payload["not_tracked"] = not_tracked
        return begin().text(payload, [(payload, "funds")], found=[screen])

    def _get_my_watchlist() -> str:
        key = "us:watchlist" if american else "watchlist"
        if ctx.settings.auth_mode == "session":
            if not ctx.session_cookie:
                return dumps({"error": WATCHLIST_UNAVAILABLE})
            # Data owns dashboard preferences. Forward only the UI session cookie to its configured origin.
            try:
                response = httpx.get(
                    f"{ctx.settings.workspace_url}/api/me/state/{quote(key, safe='')}",
                    cookies={UI_SESSION_COOKIE: ctx.session_cookie},
                    headers={SESSION_SCOPE_HEADER: "ui"},
                    timeout=4.0,
                    follow_redirects=False,
                    trust_env=False,
                )
                if response.status_code != 200:
                    return dumps({"error": WATCHLIST_UNAVAILABLE})
                raw = response.json()["value"]
            except (httpx.HTTPError, ValueError, TypeError, KeyError):
                return dumps({"error": WATCHLIST_UNAVAILABLE})
        else:
            raw, _ = ctx.state_store.get(ctx.username, key)
        items, has_funds = _resolve_watchlist_items(raw, ctx)
        if has_funds:
            funds_resp = build_funds_response(ctx.warehouse, ctx.universe)
            source = f"user_state,{FUNDS_SOURCE}"
            as_of = funds_resp.as_of
        else:
            source = "user_state"
            as_of = None

        payload: dict[str, Any] = {
            "source": source,
            "as_of": as_of,
            "items": items,
        }
        if not items:
            payload["note"] = "No watchlist saved yet."
        # India's list is only names. A US one says which US stocks the account follows.
        found = [screen] if american and items else []
        return begin().text(payload, [(payload, "items")], found=found, money=False)

    def _get_predictions(
        symbol: str | None = None,
        horizon: Annotated[HorizonId | None, BeforeValidator(_upper_text)] = None,
        country: Country = None,
    ) -> str:
        result = begin()
        raw_sym = symbol.strip() if isinstance(symbol, str) else ""
        if raw_sym:
            hit = result.find(raw_sym, country)
            if hit is None:
                return _not_tracked(normalise_symbol(raw_sym))
            data, stock = hit
            source = source_names(data.market, PREDICTIONS_SOURCE)
            write = functools.partial(result.price, data)
            if horizon is None:
                as_of, items, missing, has_guesses = stock_forecasts_with_record(data.warehouse, stock.ticker, write)
                payload: dict[str, Any] = {
                    "source": source,
                    "as_of": as_of,
                    "symbol": stock.symbol,
                    "name": result.stock_name(data, stock.name),
                    "forecasts": items,
                }
                if missing and has_guesses:
                    payload["missing_horizons"] = missing
                if not has_guesses:
                    payload["note"] = "Multi-horizon predictions are not available yet."
                elif not items:
                    payload["note"] = f"No predictions are available for {stock.symbol} yet."
                return result.text(payload, [(payload, "forecasts")], found=[data], subject="This stock is")

            as_of, latest, history, live, has_guesses = stock_history(data.warehouse, stock.ticker, horizon, write)
            spec = HORIZON_BY_ID[horizon]
            payload = {
                "source": source,
                "as_of": as_of,
                "symbol": stock.symbol,
                "name": result.stock_name(data, stock.name),
                "horizon": spec.id,
                "latest": latest,
                "live": live,
                "history": history,
            }
            if not has_guesses:
                payload["note"] = "Multi-horizon predictions are not available yet."
            elif latest is None:
                payload["note"] = f"No {spec.id} predictions are available for {stock.symbol} yet."
            return result.text(payload, [(payload, "history")], found=[data], subject="This stock is")

        data = result.chosen(country)
        source = source_names(data.market, PREDICTIONS_SOURCE)
        records = track_record(data.warehouse)
        if horizon is None:
            # No stock lists here: given one period's list, the model passes it off as another's.
            as_ofs: list[str] = []
            for record in records:
                day, ups, downs, _, _, has_guesses = strongest_for_horizon(
                    data.warehouse, data.universe, record["horizon"]
                )
                record.update({"up_count": ups, "down_count": downs})
                if flat := no_change_count(data.warehouse, data.universe, record["horizon"]):
                    record["no_change_count"] = flat
                if day is not None:
                    as_ofs.append(day)
            payload = {
                "source": source,
                "as_of": max(as_ofs, default=None),
                "track_record": records,
                "note": "To name stocks, call again with a horizon."
                if has_guesses
                else "Multi-horizon predictions are not available yet.",
            }
            return result.text(payload, [(payload, "track_record")], found=[data], money=False)

        as_of, up_count, down_count, top_up, top_down, has_guesses = strongest_for_horizon(
            data.warehouse, data.universe, horizon, functools.partial(result.price, data)
        )
        payload = {
            "source": source,
            "as_of": as_of,
            "horizon": horizon,
            "experimental": HORIZON_BY_ID[horizon].experimental,
            "summary": f"For {horizon} the model guesses {up_count} stocks UP and {down_count} DOWN.",
            "up_count": up_count,
            "down_count": down_count,
            "top_up": top_up,
            "top_down": top_down,
        }
        if flat := no_change_count(data.warehouse, data.universe, horizon):
            payload["summary"] += f" For {flat} it sees no difference from their usual move: neither up nor down."
            payload["no_change_count"] = flat
        payload.update(next(r for r in records if r["horizon"] == horizon))
        if not has_guesses:
            del payload["summary"]
            payload["note"] = "Multi-horizon predictions are not available yet."
        return result.text(payload, [(payload, "top_up"), (payload, "top_down")], found=[data])

    def offer(fn: Callable[..., str], text: str, **options: Any) -> BaseTool:
        """The tool in the screen's words. One with a ``country`` argument has it explained."""
        chooses = choice and "country" in inspect.signature(fn).parameters
        return _offer(fn, describe(text, screen.market, choice=chooses), **options)

    with_estimates = ctx.predictions
    tools: list[BaseTool] = [
        offer(_find_securities, _FIND_SECURITIES_DESC),
        offer(_get_stock, _GET_STOCK_DESC if with_estimates else _GET_STOCK_DESC_NO_PREDICTIONS),
        offer(_get_price_history, _PRICE_HISTORY_DESC),
        offer(_compare_stocks, _COMPARE_STOCKS_DESC if with_estimates else _COMPARE_STOCKS_DESC_NO_PREDICTIONS),
        offer(
            _screen_stocks,
            _SCREEN_STOCKS_DESC,
            without=(*no_choice, "delivery_spike") if american else no_choice,
            types={"sort_by": UsSortField} if american else None,
        ),
        offer(
            _get_market_overview,
            _MARKET_OVERVIEW_DESC if with_estimates else _MARKET_OVERVIEW_DESC_NO_PREDICTIONS,
            without=no_choice,
        ),
    ]
    if with_estimates:
        tools.append(offer(_get_predictions, _GET_PREDICTIONS_DESC, without=no_choice))
    tools.append(offer(_get_news, _GET_NEWS_DESC, without=no_choice))
    if not american:
        tools.append(get_funds)
    tools.append(offer(_get_my_watchlist, _GET_MY_WATCHLIST_DESC))
    if ctx.role != "viewer":

        @tool
        def search_workspace_wiki(query: str) -> str:
            """Look up FinAiMine project documentation: data sources, tables and columns, lineage, jobs, schedules, pipelines, notebooks, and workspace workflows. Use specific names or keywords. Returns wiki entry titles, links and excerpts."""
            try:
                excerpts = search_wiki(
                    ctx.settings.workspace_url,
                    "ui",
                    ctx.session_cookie,
                    query,
                    us_access=choice,
                    prefer=screen.market.id,
                )
            except (AccessDenied, WorkspaceUnavailable):
                return dumps(
                    {"source": WIKI_SOURCE, "as_of": None, "error": "The wiki is temporarily unavailable."}
                )
            uses_us = choice and needs_country_label(excerpts)
            payload: dict[str, Any] = {
                "source": WIKI_SOURCE,
                "as_of": None,
                "entries": [excerpt_payload(entry, label_country=uses_us) for entry in excerpts],
            }
            if uses_us:
                payload["uses_us"] = True
            return serialise(payload, [(payload, "entries")])

        tools.append(search_workspace_wiki)

    return tools


__all__ = [
    "MAX_TOOL_OUTPUT_CHARS",
    "ToolContext",
    "make_tools",
    "result_provenance",
    "step_label",
]
