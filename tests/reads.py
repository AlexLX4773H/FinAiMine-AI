"""The core builders' answers as plain JSON, read from one warehouse the way the chat's tools read them."""

from datetime import date
from typing import Any

from pydantic import BaseModel

from config.settings import Settings
from core.funds import build_fund_detail, build_funds_response
from core.market import build_market_overview
from core.search import search
from core.stock_rows import build_detail, build_nifty_history, build_stock_history, build_stocks_response
from core.universe import load_universe
from core.warehouse import Warehouse


def _json(answer: BaseModel | None) -> Any:
    return None if answer is None else answer.model_dump(mode="json")


class Reads:
    """A stock or fund that isn't tracked reads as None."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.wh = Warehouse(settings.warehouse_path)
        self.uni = load_universe(settings.config_store_path, self.wh)

    def overview(self, *, predictions: bool = True) -> dict:
        return _json(build_market_overview(self.wh, self.uni, self.settings, predictions=predictions))

    def stocks(self, *, predictions: bool = True) -> dict:
        return _json(build_stocks_response(self.wh, self.uni, self.settings, predictions=predictions))

    def stock(self, symbol: str, *, predictions: bool = True) -> Any:
        return _json(build_detail(self.wh, self.uni, self.settings, symbol, predictions=predictions))

    def history(self, symbol: str, start: date | None = None, end: date | None = None) -> Any:
        return _json(build_stock_history(self.wh, self.uni, self.settings, symbol, start, end))

    def nifty(self, start: date | None = None, end: date | None = None) -> dict:
        return _json(build_nifty_history(self.wh, start, end))

    def funds(self) -> dict:
        return _json(build_funds_response(self.wh, self.uni))

    def fund(self, code: str) -> Any:
        return _json(build_fund_detail(self.wh, self.uni, code))

    def search(self, q: str | None) -> list[dict]:
        return _json(search(self.wh, self.uni, self.settings, q))["results"]
