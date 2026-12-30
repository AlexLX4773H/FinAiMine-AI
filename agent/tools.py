"""Warehouse-backed LangChain tools for the FinAiMine Assistant."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
import json
from typing import Annotated, Any, Literal

import httpx
from langchain_core.tools import BaseTool, tool
import pandas as pd
from pydantic import BeforeValidator

from api.schemas import ModelOut, StockRow
from config.settings import Settings
from core.auth import Role, SESSION_SCOPE_HEADER, UI_SESSION_COOKIE, WorkspaceUnavailable
from core.calc import round_or_none, rupees_text
from core.forecasts import (
    GUESSES_TABLE,
    HORIZON_BY_ID,
    HorizonId,
    PREDICTIONS_SOURCE,
    forecasts_for,
    stock_forecasts_with_record,
    stock_history,
    strongest_for_horizon,
    track_record,
)
from core.funds import FUNDS_SOURCE, build_fund_detail, build_funds_response
from core.market import build_market_overview
from core.news import query_news
from core.search import search
from core.state_store import StateStore
from core.stock_rows import (
    STOCK_SOURCE,
    build_detail,
    build_nifty_history,
    build_stock_history,
    build_stocks_response,
    load_snapshot,
    normalise_symbol,
)
from core.universe import Universe
from core.warehouse import Warehouse
from core.wiki import AccessDenied, WIKI_SOURCE, search_wiki

MAX_TOOL_OUTPUT_CHARS = 6000
MAX_HISTORY_POINTS = 24
MAX_COMPARE_SYMBOLS = 6
MAX_SCREEN_LIMIT = 10
MAX_NEWS_LIMIT = 10
MAX_NEWS_DAYS = 30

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
SortOrder = Literal["desc", "asc"]
SentimentFilter = Literal["bullish", "bearish", "neutral"]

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
_COMPARE_STOCKS_DESC = (
    "Compare 2 to 6 NSE stock symbols side-by-side on returns, technicals, delivery, sentiment, "
    "model estimate, and P/E. Prices are in rupees; null means FinAiMine has no value."
)
_COMPARE_STOCKS_DESC_NO_PREDICTIONS = (
    "Compare 2 to 6 NSE stock symbols side-by-side on returns, technicals, delivery, sentiment, "
    "and P/E. Prices are in rupees; null means FinAiMine has no value."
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


@dataclass(frozen=True)
class MarketData:
    """One country's tables and tracked stocks; ``warehouse.market`` says which country."""

    warehouse: Warehouse
    universe: Universe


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


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def _serialise(payload: dict[str, Any], list_targets: Sequence[tuple[dict[str, Any], str]] = ()) -> str:
    """Serialise ``payload`` to JSON, trimming list targets to stay within ``MAX_TOOL_OUTPUT_CHARS``."""
    encoded = _dumps(payload)
    if len(encoded) <= MAX_TOOL_OUTPUT_CHARS:
        return encoded
    if list_targets:
        payload["truncated"] = True
        while len(_dumps(payload)) > MAX_TOOL_OUTPUT_CHARS:
            non_empty = [
                (container, key)
                for container, key in list_targets
                if isinstance(container.get(key), list) and container[key]
            ]
            if not non_empty:
                break
            container, key = max(non_empty, key=lambda pair: len(pair[0][pair[1]]))
            container[key].pop()
        encoded = _dumps(payload)
    return encoded


def _not_tracked(label: str) -> str:
    return _dumps({"error": f"FinAiMine doesn't track {label}.", "source": None, "as_of": None})


def _is_nifty_name(raw: str) -> bool:
    return raw.strip().lower() in ("nifty50", "nifty 50", "^nsei")


def _clean_symbol_label(raw: object) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    if _is_nifty_name(text):
        return "NIFTY 50"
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


def step_label(tool_name: str, args: dict) -> str:
    """Return the plain-language step label shown in the UI for a tool call."""
    safe_args = args if isinstance(args, dict) else {}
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
        if isinstance(raw_syms, list):
            syms = [label for s in raw_syms if (label := _clean_symbol_label(s))]
            if syms:
                return f"Comparing {', '.join(syms)}"
        return "Comparing stocks"

    if tool_name == "screen_stocks":
        return "Screening the Nifty 50"

    if tool_name == "get_market_overview":
        return "Reading the market overview"

    if tool_name == "get_predictions":
        sym = _clean_symbol_label(safe_args.get("symbol"))
        horizon_raw = str(safe_args.get("horizon") or "").strip().upper()
        horizon = horizon_raw if horizon_raw in HORIZON_BY_ID else ""
        if sym and horizon:
            return f"Reading {sym} {horizon} predictions"
        if sym:
            return f"Reading {sym} predictions"
        if horizon:
            return f"Reading {horizon} predictions"
        return "Reading predictions"

    if tool_name == "search_workspace_wiki":
        return "Searching the FinAiMine Wiki"

    if tool_name == "get_news":
        raw_syms = safe_args.get("symbols")
        if isinstance(raw_syms, list):
            syms = [label for s in raw_syms if (label := _clean_symbol_label(s))]
            if syms:
                return f"Reading news for {', '.join(syms)}"
        return "Reading market news"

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


def _brief_model(model: ModelOut | None) -> dict[str, Any] | None:
    """Return a compact model estimate together with its baseline and beats_baseline flag."""
    if model is None:
        return None
    return {
        "predicted_return_pct": model.predicted_return_pct,
        "implied_close": model.implied_close,
        "baseline_return_pct": model.baseline_return_pct,
        "beats_baseline": model.beats_baseline,
    }


def _row_summary(row: StockRow, model: ModelOut | None, *, include_predictions: bool) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "symbol": row.symbol,
        "name": row.name,
        "date": row.date,
        "close": row.close,
        "change": row.change,
        "ret_1d_pct": row.ret_1d_pct,
        "ret_1w_pct": row.ret_1w_pct,
        "ret_1m_pct": row.ret_1m_pct,
        "ret_1y_pct": row.ret_1y_pct,
        "excess_1d_pts": row.excess_1d_pts,
        "excess_1m_pts": row.excess_1m_pts,
        "rsi_14": row.rsi_14,
        "delivery_pct": row.delivery_pct,
        "delivery_avg_20_pct": row.delivery_avg_20_pct,
        "delivery_spike": row.delivery_spike,
        "sentiment_7d": row.sentiment_7d.model_dump(),
    }
    if include_predictions:
        summary["model"] = _brief_model(model)
    summary.update(
        {
            "pe": row.pe,
            "market_cap": rupees_text(row.market_cap),
            "volatility_20d_pct": row.volatility_20d_pct,
            "pos_52w": row.pos_52w,
            "above_sma_200": row.above_sma_200,
        }
    )
    return summary


def _compact_mover(row: StockRow) -> dict[str, Any]:
    return {
        "symbol": row.symbol,
        "name": row.name,
        "close": row.close,
        "change": row.change,
        "ret_1d_pct": row.ret_1d_pct,
        "delivery_pct": row.delivery_pct,
        "delivery_spike": row.delivery_spike,
    }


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


def _tool_with_doc(fn: Callable[..., str], description: str) -> BaseTool:
    """Wrap ``fn`` as a LangChain tool with ``description`` set on both the tool and its schema."""
    fn.__doc__ = description
    return tool(fn)


def _upper_text(value: object) -> object:
    """``1m`` as ``1M``: the price history tool takes lower-case periods, so the model may mix them up."""
    return value.strip().upper() or None if isinstance(value, str) else value


def make_tools(ctx: ToolContext) -> list[BaseTool]:
    """Build the nine warehouse-backed tools bound to ``ctx`` in design order."""

    @tool
    def find_securities(query: str) -> str:
        """Search tracked NSE stocks, mutual funds, and NIFTY 50 by symbol, code, or name prefix. Prices are in rupees; null means FinAiMine has no value."""
        resp = search(ctx.warehouse, ctx.universe, ctx.settings, query)
        if len(resp.results) == 1 and resp.results[0].kind == "stock":
            # Given only a name and a price, the model fills in market cap and the like from memory.
            return _get_stock(resp.results[0].id)
        snap = load_snapshot(ctx.warehouse)
        funds_resp = build_funds_response(ctx.warehouse, ctx.universe)

        kinds = {item.kind for item in resp.results}
        has_stocks = bool(kinds & {"stock", "index"})
        has_funds = "fund" in kinds
        if has_stocks and not has_funds:
            source = "gold_stock_features"
            as_of = snap.as_of
        elif has_funds and not has_stocks:
            source = FUNDS_SOURCE
            as_of = funds_resp.as_of
        else:
            source = f"gold_stock_features,{FUNDS_SOURCE}"
            dates = [d for d in (snap.as_of, funds_resp.as_of) if d is not None]
            as_of = max(dates, default=None)

        payload: dict[str, Any] = {
            "source": source,
            "as_of": as_of,
            "query": query.strip(),
            "results": [item.model_dump() for item in resp.results],
        }
        if resp.results:
            payload["note"] = "This only identifies securities. Before stating any other figure, call get_stock or get_funds."
        return _serialise(payload, [(payload, "results")])

    def _get_stock(symbol: str) -> str:
        detail = build_detail(
            ctx.warehouse, ctx.universe, ctx.settings, symbol, predictions=ctx.predictions
        )
        if detail is None:
            return _not_tracked(normalise_symbol(symbol))

        stocks_resp = build_stocks_response(
            ctx.warehouse, ctx.universe, ctx.settings, predictions=ctx.predictions
        )
        row = next((r for r in stocks_resp.stocks if r.symbol == detail.symbol), None)

        payload: dict[str, Any] = {
            "source": detail.source,
            "as_of": detail.as_of,
            "symbol": detail.symbol,
            "ticker": detail.ticker,
            "name": detail.name,
            "date": detail.quote.date,
            "close": detail.quote.close,
            "change": detail.quote.change,
            "ret_1d_pct": detail.quote.change_pct,
            "ret_1w_pct": row.ret_1w_pct if row is not None else None,
            "ret_1m_pct": row.ret_1m_pct if row is not None else None,
            "ret_1y_pct": row.ret_1y_pct if row is not None else None,
            "excess_1d_pts": detail.quote.excess_1d_pts,
            "excess_1m_pts": row.excess_1m_pts if row is not None else None,
            "prev_close": detail.quote.prev_close,
            "open": detail.quote.open,
            "high": detail.quote.high,
            "low": detail.quote.low,
            "volume": detail.quote.volume,
            "delivery_qty": detail.quote.delivery_qty,
            "delivery_pct": detail.quote.delivery_pct,
            "delivery_avg_20_pct": detail.quote.delivery_avg_20_pct,
            "delivery_spike": detail.quote.delivery_spike,
            "week_52_high": detail.quote.week_52_high,
            "week_52_low": detail.quote.week_52_low,
            "pos_52w": detail.quote.pos_52w,
            "rsi_14": detail.technicals.rsi_14,
            "macd": detail.technicals.macd,
            "macd_signal": detail.technicals.macd_signal,
            "macd_hist": detail.technicals.macd_hist,
            "sma_20": detail.technicals.sma_20,
            "sma_50": detail.technicals.sma_50,
            "sma_200": detail.technicals.sma_200,
            "atr_14": detail.technicals.atr_14,
            "above_sma_200": row.above_sma_200 if row is not None else None,
            "volatility_20d_pct": row.volatility_20d_pct if row is not None else None,
            "sentiment_7d": row.sentiment_7d.model_dump() if row is not None else None,
        }
        if ctx.predictions:
            payload["model"] = detail.model.model_dump() if detail.model is not None else None
            forecasts = forecasts_for(ctx.warehouse, detail.ticker)
            payload["forecasts"] = forecasts
            if forecasts:
                payload["source"] = f"{detail.source},{GUESSES_TABLE}"
        fundamentals = detail.fundamentals.model_dump() if detail.fundamentals is not None else None
        if fundamentals is not None:
            fundamentals.update({key: rupees_text(fundamentals[key]) for key in ("market_cap", "revenue", "net_income")})
        payload["fundamentals"] = fundamentals
        return _serialise(payload, [(payload, "forecasts")] if ctx.predictions else ())

    _get_stock.__name__ = "get_stock"
    get_stock = _tool_with_doc(
        _get_stock, _GET_STOCK_DESC if ctx.predictions else _GET_STOCK_DESC_NO_PREDICTIONS
    )

    @tool
    def get_price_history(symbol: str, period: Period = "6m") -> str:
        """Get return, high/low, drawdown, NIFTY 50 comparison, and up to 24 sampled points for an NSE symbol or 'nifty50' over period (1m, 3m, 6m, ytd, 1y, 3y, 5y, 10y). Prices are in rupees; null means FinAiMine has no value."""
        is_nifty = _is_nifty_name(symbol)
        if is_nifty:
            nifty_hist = build_nifty_history(ctx.warehouse, None, None)
            canonical_symbol = "nifty50"
            source = nifty_hist.source
            as_of = nifty_hist.as_of
            bars: Sequence[Any] = nifty_hist.bars
        else:
            stock_hist = build_stock_history(ctx.warehouse, ctx.universe, ctx.settings, symbol, None, None)
            if stock_hist is None:
                return _not_tracked(normalise_symbol(symbol))
            canonical_symbol = stock_hist.symbol
            source = stock_hist.source
            as_of = stock_hist.as_of
            bars = stock_hist.bars
            nifty_hist = build_nifty_history(ctx.warehouse, None, None)

        anchor = date.fromisoformat(as_of) if as_of is not None else (
            date.fromisoformat(bars[-1].date) if bars else ctx.today
        )
        cutoff = _cutoff_for(anchor, period)

        window, has_full, from_date, to_date, start_close, end_close, raw_ret = _window_bars_and_return(
            bars, as_of, cutoff
        )
        return_pct = round_or_none(raw_ret, 2)

        if is_nifty:
            nifty_return_pct = return_pct
            excess_pts = 0.0 if return_pct is not None else None
        else:
            _, _, _, _, _, _, raw_nifty_ret = _window_bars_and_return(nifty_hist.bars, as_of, cutoff)
            nifty_return_pct = round_or_none(raw_nifty_ret, 2)
            excess_pts = (
                round_or_none(raw_ret - raw_nifty_ret, 2)
                if raw_ret is not None and raw_nifty_ret is not None
                else None
            )

        valid = [(bar.date, bar.close) for bar in window if bar.close is not None]
        if valid:
            high_date, high_close = max(valid, key=lambda pair: pair[1])
            low_date, low_close = min(valid, key=lambda pair: pair[1])
            high = {"close": high_close, "date": high_date}
            low = {"close": low_close, "date": low_date}
        else:
            high = None
            low = None

        payload: dict[str, Any] = {
            "source": source,
            "as_of": as_of,
            "symbol": canonical_symbol,
            "period": period,
            "from": from_date,
            "to": to_date,
            "start_close": start_close,
            "end_close": end_close,
            "return_pct": return_pct,
            "high": high,
            "low": low,
            "max_drawdown_pct": _max_drawdown_pct(window),
            "nifty_return_pct": nifty_return_pct,
            "excess_pts": excess_pts,
            "points": _sample_points(window),
        }
        if window and not has_full:
            payload["note"] = f"History starts {from_date}, which does not cover the full {period} window."
        return _serialise(payload, [(payload, "points")])

    def _compare_stocks(symbols: list[str]) -> str:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in symbols:
            norm = normalise_symbol(raw)
            if norm and norm not in seen:
                seen.add(norm)
                cleaned.append(norm)

        if len(cleaned) < 2:
            return _dumps({"error": "Provide 2 to 6 NSE symbols to compare.", "source": None, "as_of": None})

        truncated = len(cleaned) > MAX_COMPARE_SYMBOLS
        if truncated:
            cleaned = cleaned[:MAX_COMPARE_SYMBOLS]

        stocks_resp = build_stocks_response(
            ctx.warehouse, ctx.universe, ctx.settings, predictions=ctx.predictions
        )
        by_symbol = {row.symbol: row for row in stocks_resp.stocks}
        found: list[dict[str, Any]] = []
        not_tracked: list[str] = []
        for sym in cleaned:
            row = by_symbol.get(sym)
            if row is None:
                not_tracked.append(sym)
                continue
            model = None
            if ctx.predictions:
                detail = build_detail(ctx.warehouse, ctx.universe, ctx.settings, sym)
                model = detail.model if detail is not None else None
            found.append(_row_summary(row, model, include_predictions=ctx.predictions))

        if not found:
            return _not_tracked(", ".join(not_tracked))

        payload: dict[str, Any] = {
            "source": stocks_resp.source,
            "as_of": stocks_resp.as_of,
            "stocks": found,
        }
        if not_tracked:
            payload["not_tracked"] = not_tracked
        if truncated:
            payload["truncated"] = True
        return _serialise(payload, [(payload, "stocks")])

    _compare_stocks.__name__ = "compare_stocks"
    compare_stocks = _tool_with_doc(
        _compare_stocks, _COMPARE_STOCKS_DESC if ctx.predictions else _COMPARE_STOCKS_DESC_NO_PREDICTIONS
    )

    @tool
    def screen_stocks(
        sort_by: SortField = "ret_1d_pct",
        order: SortOrder = "desc",
        limit: int = MAX_SCREEN_LIMIT,
        delivery_spike: bool | None = None,
        rsi_min: float | None = None,
        rsi_max: float | None = None,
        above_sma_200: bool | None = None,
    ) -> str:
        """Screen and rank tracked Nifty 50 stocks by sort_by and order ('desc' or 'asc'), up to 10 rows, excluding nulls; optional filters: delivery_spike, rsi_min, rsi_max, above_sma_200. Prices are in rupees; null means FinAiMine has no value."""
        stocks_resp = build_stocks_response(
            ctx.warehouse, ctx.universe, ctx.settings, predictions=ctx.predictions
        )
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
        selected = present[:effective_limit]

        rows_out: list[dict[str, Any]] = []
        for row in selected:
            model = None
            if ctx.predictions:
                detail = build_detail(ctx.warehouse, ctx.universe, ctx.settings, row.symbol)
                model = detail.model if detail is not None else None
            rows_out.append(_row_summary(row, model, include_predictions=ctx.predictions))

        payload: dict[str, Any] = {
            "source": stocks_resp.source,
            "as_of": stocks_resp.as_of,
            "sort_by": sort_by,
            "order": order,
            "matched": len(present),
            "excluded_missing": excluded_missing,
            "stocks": rows_out,
        }
        return _serialise(payload, [(payload, "stocks")])

    def _get_market_overview() -> str:
        ov = build_market_overview(
            ctx.warehouse, ctx.universe, ctx.settings, predictions=ctx.predictions
        )

        def _top_estimate(item: Any) -> dict[str, Any] | None:
            detail = build_detail(ctx.warehouse, ctx.universe, ctx.settings, item.symbol)
            if detail is None or detail.model is None:
                return None
            return {
                "symbol": item.symbol,
                "name": item.name,
                "predicted_return_pct": item.predicted_return_pct,
                "implied_close": item.implied_close,
                "baseline_return_pct": detail.model.baseline_return_pct,
                "beats_baseline": detail.model.beats_baseline,
            }

        movers_out: dict[str, Any] = {
            "gainers": [_compact_mover(r) for r in ov.movers.gainers],
            "losers": [_compact_mover(r) for r in ov.movers.losers],
            "delivery_spikes": [_compact_mover(r) for r in ov.movers.delivery_spikes],
            "most_news": [_compact_mover(r) for r in ov.movers.most_news],
        }
        payload: dict[str, Any] = {
            "source": ov.source,
            "as_of": ov.as_of,
            "nifty": {
                "close": ov.nifty.close,
                "change": ov.nifty.change,
                "change_pct": ov.nifty.change_pct,
                "date": ov.nifty.date,
            },
            "breadth": ov.breadth.model_dump(),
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
        return _serialise(
            payload,
            [
                (movers_out, "gainers"),
                (movers_out, "losers"),
                (movers_out, "delivery_spikes"),
                (movers_out, "most_news"),
            ],
        )

    _get_market_overview.__name__ = "get_market_overview"
    get_market_overview = _tool_with_doc(
        _get_market_overview,
        _MARKET_OVERVIEW_DESC if ctx.predictions else _MARKET_OVERVIEW_DESC_NO_PREDICTIONS,
    )

    @tool
    def get_news(
        symbols: list[str] | None = None,
        sentiment: SentimentFilter | None = None,
        days: int = 7,
        limit: int = MAX_NEWS_LIMIT,
    ) -> str:
        """Get recent news articles and sentiment counts, optionally filtered by NSE symbols, sentiment ('bullish', 'bearish', or 'neutral'), days (1 to 30, default 7), and limit (1 to 10, default 10). Prices are in rupees; null means FinAiMine has no value."""
        tracked_set = {st.symbol for st in ctx.universe.stocks}
        tracked_syms: list[str] = []
        not_tracked: list[str] = []
        if symbols:
            for raw in symbols:
                norm = normalise_symbol(raw)
                if not norm:
                    continue
                if norm in tracked_set:
                    if norm not in tracked_syms:
                        tracked_syms.append(norm)
                elif norm not in not_tracked:
                    not_tracked.append(norm)
            if not_tracked and not tracked_syms:
                return _not_tracked(", ".join(not_tracked))

        effective_days = max(1, min(days, MAX_NEWS_DAYS))
        effective_limit = max(1, min(limit, MAX_NEWS_LIMIT))
        end_date = ctx.today
        start_date = ctx.today - timedelta(days=effective_days - 1)

        resp = query_news(
            ctx.warehouse,
            ctx.universe,
            symbols=tracked_syms,
            sentiment=sentiment,
            source=None,
            start=start_date,
            end=end_date,
            cursor=None,
            limit=effective_limit,
            today=ctx.today,
        )
        items = [
            {
                "published_at_ist": item.published_at_ist,
                "source": item.source,
                "headline": item.headline,
                "snippet": item.snippet,
                "symbols": item.symbols,
                "sentiment_label": item.sentiment_label,
                "sentiment_compound": item.sentiment_compound,
                "url": item.url,
            }
            for item in resp.items
        ]
        payload: dict[str, Any] = {
            "source": resp.source,
            "as_of": resp.as_of,
            "days": effective_days,
            "total": resp.summary.total,
            "sentiment_counts": {
                "bullish": resp.summary.bullish,
                "bearish": resp.summary.bearish,
                "neutral": resp.summary.neutral,
            },
            "most_covered": [c.model_dump() for c in resp.summary.most_covered],
            "items": items,
        }
        if not_tracked:
            payload["not_tracked"] = not_tracked
        if resp.summary.total > len(items):
            payload["truncated"] = True
        return _serialise(payload, [(payload, "items")])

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
        return _serialise(payload, [(payload, "funds")])

    @tool
    def get_my_watchlist() -> str:
        """Get the signed-in user's saved watchlist stocks and mutual funds with their tracked names. Prices are in rupees; null means FinAiMine has no value."""
        if ctx.settings.auth_mode == "session":
            if not ctx.session_cookie:
                return _dumps({"error": "The saved watchlist is temporarily unavailable."})
            # Data owns dashboard preferences. Forward only the UI session cookie to its configured origin.
            try:
                response = httpx.get(
                    f"{ctx.settings.workspace_url}/api/me/state/watchlist",
                    cookies={UI_SESSION_COOKIE: ctx.session_cookie},
                    headers={SESSION_SCOPE_HEADER: "ui"},
                    timeout=4.0,
                    follow_redirects=False,
                    trust_env=False,
                )
                if response.status_code != 200:
                    return _dumps({"error": "The saved watchlist is temporarily unavailable."})
                raw = response.json()["value"]
            except (httpx.HTTPError, ValueError, TypeError, KeyError):
                return _dumps({"error": "The saved watchlist is temporarily unavailable."})
        else:
            raw, _ = ctx.state_store.get(ctx.username, "watchlist")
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
        return _serialise(payload, [(payload, "items")])

    tools: list[BaseTool] = [
        find_securities,
        get_stock,
        get_price_history,
        compare_stocks,
        screen_stocks,
        get_market_overview,
    ]
    if ctx.predictions:

        def _get_predictions(
            symbol: str | None = None,
            horizon: Annotated[HorizonId | None, BeforeValidator(_upper_text)] = None,
        ) -> str:
            raw_sym = symbol.strip() if isinstance(symbol, str) else ""
            if raw_sym:
                wanted = normalise_symbol(raw_sym)
                stock = next((st for st in ctx.universe.stocks if st.symbol == wanted), None)
                if stock is None:
                    return _not_tracked(wanted)
                if horizon is None:
                    as_of, items, missing, has_guesses = stock_forecasts_with_record(
                        ctx.warehouse, stock.ticker
                    )
                    payload: dict[str, Any] = {
                        "source": PREDICTIONS_SOURCE,
                        "as_of": as_of,
                        "symbol": stock.symbol,
                        "name": stock.name,
                        "forecasts": items,
                    }
                    if missing and has_guesses:
                        payload["missing_horizons"] = missing
                    if not has_guesses:
                        payload["note"] = "Multi-horizon predictions are not available yet."
                    elif not items:
                        payload["note"] = f"No predictions are available for {stock.symbol} yet."
                    return _serialise(payload, [(payload, "forecasts")])

                as_of, latest, history, live, has_guesses = stock_history(
                    ctx.warehouse, stock.ticker, horizon
                )
                spec = HORIZON_BY_ID[horizon]
                payload = {
                    "source": PREDICTIONS_SOURCE,
                    "as_of": as_of,
                    "symbol": stock.symbol,
                    "name": stock.name,
                    "horizon": spec.id,
                    "latest": latest,
                    "live": live,
                    "history": history,
                }
                if not has_guesses:
                    payload["note"] = "Multi-horizon predictions are not available yet."
                elif latest is None:
                    payload["note"] = f"No {spec.id} predictions are available for {stock.symbol} yet."
                return _serialise(payload, [(payload, "history")])

            records = track_record(ctx.warehouse)
            if horizon is None:
                # No stock lists here: given one period's list, the model passes it off as another's.
                as_ofs: list[str] = []
                for record in records:
                    day, ups, downs, _, _, has_guesses = strongest_for_horizon(
                        ctx.warehouse, ctx.universe, record["horizon"]
                    )
                    record.update({"up_count": ups, "down_count": downs})
                    if day is not None:
                        as_ofs.append(day)
                payload = {
                    "source": PREDICTIONS_SOURCE,
                    "as_of": max(as_ofs, default=None),
                    "track_record": records,
                    "note": "To name stocks, call again with a horizon."
                    if has_guesses
                    else "Multi-horizon predictions are not available yet.",
                }
                return _serialise(payload, [(payload, "track_record")])

            as_of, up_count, down_count, top_up, top_down, has_guesses = strongest_for_horizon(
                ctx.warehouse, ctx.universe, horizon
            )
            payload = {
                "source": PREDICTIONS_SOURCE,
                "as_of": as_of,
                "horizon": horizon,
                "experimental": HORIZON_BY_ID[horizon].experimental,
                "summary": f"For {horizon} the model guesses {up_count} stocks UP and {down_count} DOWN.",
                "up_count": up_count,
                "down_count": down_count,
                "top_up": top_up,
                "top_down": top_down,
            }
            payload.update(next(r for r in records if r["horizon"] == horizon))
            if not has_guesses:
                del payload["summary"]
                payload["note"] = "Multi-horizon predictions are not available yet."
            return _serialise(payload, [(payload, "top_up"), (payload, "top_down")])

        _get_predictions.__name__ = "get_predictions"
        tools.append(_tool_with_doc(_get_predictions, _GET_PREDICTIONS_DESC))

    tools.extend(
        [
            get_news,
            get_funds,
            get_my_watchlist,
        ]
    )
    if ctx.role != "viewer":

        @tool
        def search_workspace_wiki(query: str) -> str:
            """Look up FinAiMine project documentation: data sources, tables and columns, lineage, jobs, schedules, pipelines, notebooks, and workspace workflows. Use specific names or keywords. Returns wiki entry titles, links and excerpts."""
            try:
                excerpts = search_wiki(ctx.settings.workspace_url, "ui", ctx.session_cookie, query)
            except (AccessDenied, WorkspaceUnavailable):
                return _dumps(
                    {"source": WIKI_SOURCE, "as_of": None, "error": "The wiki is temporarily unavailable."}
                )
            payload = {
                "source": WIKI_SOURCE,
                "as_of": None,
                "entries": [entry.model_dump() for entry in excerpts],
            }
            return _serialise(payload, [(payload, "entries")])

        tools.append(search_workspace_wiki)

    return tools


__all__ = [
    "MAX_TOOL_OUTPUT_CHARS",
    "STOCK_SOURCE",
    "ToolContext",
    "make_tools",
    "result_provenance",
    "step_label",
]
