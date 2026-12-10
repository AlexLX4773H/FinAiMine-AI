"""GET /api/stocks and GET /api/stocks/{symbol}."""

from fastapi import APIRouter, Depends, HTTPException

from api.deps import current_user, get_settings, get_universe, get_warehouse
from api.schemas import StockDetail, StocksResponse
from config.settings import Settings
from core.stock_rows import STOCK_SOURCE, as_of_iso, build_detail, build_rows, normalise_symbol
from core.universe import Universe
from core.warehouse import Warehouse

router = APIRouter(prefix="/api/stocks", dependencies=[Depends(current_user)])


@router.get("", response_model=StocksResponse)
def list_stocks(
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
    settings: Settings = Depends(get_settings),
) -> StocksResponse:
    rows, nifty_spark_30 = build_rows(wh, uni, settings)
    return StocksResponse(as_of=as_of_iso(wh), source=STOCK_SOURCE, nifty_spark_30=nifty_spark_30, stocks=rows)


@router.get("/{symbol}", response_model=StockDetail)
def stock_detail(
    symbol: str,
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
    settings: Settings = Depends(get_settings),
) -> StockDetail:
    detail = build_detail(wh, uni, settings, symbol)
    if detail is None:
        raise HTTPException(404, f"FinAiMine doesn't track {normalise_symbol(symbol)}.")
    return detail
