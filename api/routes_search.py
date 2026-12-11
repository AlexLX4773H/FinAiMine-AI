"""GET /api/search."""

from fastapi import APIRouter, Depends, Query

from api.deps import current_user, get_settings, get_universe, get_warehouse
from api.schemas import SearchResponse
from config.settings import Settings
from core.search import search
from core.universe import Universe
from core.warehouse import Warehouse

router = APIRouter(prefix="/api/search", dependencies=[Depends(current_user)])


@router.get("", response_model=SearchResponse)
def search_all(
    q: str | None = Query(None, max_length=100),
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
    s: Settings = Depends(get_settings),
) -> SearchResponse:
    return search(wh, uni, s, q)
