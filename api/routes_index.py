"""GET /api/index/nifty50/history."""

from datetime import date

from fastapi import APIRouter, Depends, Query

from api.deps import current_user, get_warehouse
from api.schemas import IndexHistory
from core.stock_rows import build_nifty_history
from core.warehouse import Warehouse

router = APIRouter(prefix="/api/index", dependencies=[Depends(current_user)])


@router.get("/nifty50/history", response_model=IndexHistory)
def nifty_history(
    start: date | None = Query(None, alias="from"),
    end: date | None = Query(None, alias="to"),
    wh: Warehouse = Depends(get_warehouse),
) -> IndexHistory:
    return build_nifty_history(wh, start, end)
