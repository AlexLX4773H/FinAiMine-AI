"""The set of stocks and mutual funds the platform tracks."""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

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
    """RELIANCE.NS -> RELIANCE."""
    return _EXCHANGE_SUFFIX.sub("", ticker)


def _stock(ticker: str, name: str | None = None) -> UniverseStock:
    symbol = symbol_of(ticker)
    return UniverseStock(ticker=ticker, symbol=symbol, name=name or symbol)


def load_universe(config_store: Path, wh: Warehouse) -> Universe:
    """Enabled stocks and funds from universe.json, or whatever the warehouse holds if it is missing."""
    path = Path(config_store) / UNIVERSE_FILE
    if not path.is_file():
        logger.warning("%s not found; falling back to every ticker and fund in the warehouse", path)
        return _from_warehouse(wh)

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


def _from_warehouse(wh: Warehouse) -> Universe:
    features = wh.table("gold_stock_features")
    tickers = features["ticker"].dropna().unique() if "ticker" in features.columns else []
    funds = wh.table("silver_mutual_funds")
    codes = funds["scheme_code"].dropna().unique() if "scheme_code" in funds.columns else []
    stocks = [_stock(t) for t in tickers if not t.startswith("^")]
    return Universe(
        stocks=sorted(stocks, key=lambda s: s.symbol),
        fund_codes=sorted(str(c) for c in codes),
    )
