"""GET /api/market/overview."""

from fastapi import APIRouter, Depends

from api.deps import current_user, get_settings, get_universe, get_warehouse
from api.schemas import MarketOverview
from config.settings import Settings
from core.auth import User
from core.market import build_market_overview
from core.universe import Universe
from core.warehouse import Warehouse

router = APIRouter(prefix="/api/market", dependencies=[Depends(current_user)])


@router.get("/overview", response_model=MarketOverview)
def market_overview(
    user: User = Depends(current_user),
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
    settings: Settings = Depends(get_settings),
) -> MarketOverview:
    return build_market_overview(wh, uni, settings, predictions=user.predictions)
