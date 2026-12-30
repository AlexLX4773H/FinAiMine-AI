"""The set of stocks and mutual funds the platform tracks."""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from core.markets import IN, Market
from core.warehouse import Warehouse

logger = logging.getLogger(__name__)

UNIVERSE_FILE = "universe.json"
_EXCHANGE_SUFFIX = re.compile(r"\.(NS|BO)$")


@dataclass(frozen=True)
class UniverseStock:
    ticker: str
    symbol: str
    name: str


@dataclass(frozen=True)
class Universe:
    stocks: list[UniverseStock]
    fund_codes: list[str]


def symbol_of(ticker: str) -> str:
    """RELIANCE.NS -> RELIANCE. US tickers have no suffix and stay as they are."""
    return _EXCHANGE_SUFFIX.sub("", ticker)


def _stock(ticker: str, name: str | None = None) -> UniverseStock:
    symbol = symbol_of(ticker)
    return UniverseStock(ticker=ticker, symbol=symbol, name=name or symbol)


def load_universe(config_store: Path, wh: Warehouse, market: Market = IN) -> Universe:
    """The country's enabled stocks and funds from its universe.json, or whatever its warehouse holds without one.

    ``wh`` must be the same country's. Before the first US load neither exists and the universe is empty.
    """
    if wh.market != market:
        raise ValueError(f"a {wh.market.id} warehouse can't stand in for the {market.id} universe")
    path = Path(config_store) / market.config_subdir / UNIVERSE_FILE
    if not path.is_file():
        found = _from_warehouse(wh)
        if found.stocks or market == IN:
            logger.warning("%s not found; falling back to every ticker and fund in the warehouse", path)
        return found

    data = json.loads(path.read_text(encoding="utf-8"))
    stocks = [
        _stock(item["ticker"], item.get("name"))
        for item in data.get("stocks", [])
        if item.get("enabled", True) and not item["ticker"].startswith("^")
    ]
    fund_codes = [
        str(item["scheme_code"]) for item in data.get("mutual_funds", []) if item.get("enabled", True)
    ]
    return Universe(stocks=sorted(stocks, key=lambda s: s.symbol), fund_codes=sorted(fund_codes))


def _distinct(wh: Warehouse, key: str, column: str) -> list[str]:
    """The column's distinct values, read in pieces: this runs on every question while the file is missing."""
    tables = wh.pin((key,))

    def build() -> list[str]:
        if column not in tables.columns(key):
            return []
        return sorted({str(v) for batch in tables.batches(key, (column,)) for v in batch[column].dropna().unique()})

    return wh.memo((key, column), tables.versions((key,)), build)


def _from_warehouse(wh: Warehouse) -> Universe:
    stocks = [_stock(t) for t in _distinct(wh, "gold_stock_features", "ticker") if not t.startswith("^")]
    return Universe(
        stocks=sorted(stocks, key=lambda s: s.symbol),
        fund_codes=_distinct(wh, "silver_mutual_funds", "scheme_code"),
    )
