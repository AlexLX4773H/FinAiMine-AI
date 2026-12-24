"""GET /api/stocks, GET /api/stocks/{symbol} and GET /api/stocks/{symbol}/history."""

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import current_user, get_settings, get_universe, get_warehouse
from api.schemas import StockDetail, StockHistory, StocksResponse
from config.settings import Settings
from core.auth import User
from core.stock_rows import build_detail, build_stock_history, build_stocks_response, normalise_symbol
from core.universe import Universe
from core.warehouse import Warehouse

router = APIRouter(prefix="/api/stocks", dependencies=[Depends(current_user)])


@router.get("", response_model=StocksResponse)
def list_stocks(
    user: User = Depends(current_user),
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
    settings: Settings = Depends(get_settings),
) -> StocksResponse:
    return build_stocks_response(wh, uni, settings, predictions=user.predictions)


@router.get("/{symbol}", response_model=StockDetail)
def stock_detail(
    symbol: str,
    user: User = Depends(current_user),
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
    settings: Settings = Depends(get_settings),
) -> StockDetail:
    detail = build_detail(wh, uni, settings, symbol, predictions=user.predictions)
    if detail is None:
        raise HTTPException(404, f"FinAiMine doesn't track {normalise_symbol(symbol)}.")
    return detail


@router.get("/{symbol}/history", response_model=StockHistory)
def stock_history(
    symbol: str,
    start: date | None = Query(None, alias="from"),
    end: date | None = Query(None, alias="to"),
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
    settings: Settings = Depends(get_settings),
) -> StockHistory:
    history = build_stock_history(wh, uni, settings, symbol, start, end)
    if history is None:
        raise HTTPException(404, f"FinAiMine doesn't track {normalise_symbol(symbol)}.")
    return history
