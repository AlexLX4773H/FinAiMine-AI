"""GET /api/funds, GET /api/funds/{code} and GET /api/funds/{code}/nav."""

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import current_user, get_universe, get_warehouse
from api.schemas import FundDetail, FundNav, FundsResponse
from core.funds import build_fund_detail, build_fund_nav, build_funds_response
from core.universe import Universe
from core.warehouse import Warehouse

router = APIRouter(prefix="/api/funds", dependencies=[Depends(current_user)])


def _not_tracked(code: str) -> HTTPException:
    return HTTPException(404, f"FinAiMine doesn't track {code}.")


@router.get("", response_model=FundsResponse)
def list_funds(
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
) -> FundsResponse:
    return build_funds_response(wh, uni)


@router.get("/{code}", response_model=FundDetail)
def fund_detail(
    code: str,
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
) -> FundDetail:
    detail = build_fund_detail(wh, uni, code)
    if detail is None:
        raise _not_tracked(code)
    return detail


@router.get("/{code}/nav", response_model=FundNav)
def fund_nav(
    code: str,
    start: date | None = Query(None, alias="from"),
    end: date | None = Query(None, alias="to"),
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
) -> FundNav:
    nav = build_fund_nav(wh, uni, code, start, end)
    if nav is None:
        raise _not_tracked(code)
    return nav
