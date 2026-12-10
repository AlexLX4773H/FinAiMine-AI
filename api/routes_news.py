"""GET /api/news."""

from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from api.deps import current_user, get_universe, get_warehouse, today_ist
from api.schemas import NewsResponse, Sentiment
from core.news import BadCursor, query_news
from core.universe import Universe
from core.warehouse import Warehouse

router = APIRouter(prefix="/api/news", dependencies=[Depends(current_user)])


@router.get("", response_model=NewsResponse)
def news(
    symbols: str | None = None,
    sentiment: Sentiment | Literal[""] | None = None,
    source: str | None = None,
    start: date | None = Query(None, alias="from"),
    end: date | None = Query(None, alias="to"),
    cursor: str | None = None,
    limit: int = Query(30, ge=1, le=100),
    wh: Warehouse = Depends(get_warehouse),
    uni: Universe = Depends(get_universe),
    today: date = Depends(today_ist),
) -> NewsResponse:
    try:
        return query_news(
            wh, uni,
            symbols=(symbols or "").split(","), sentiment=sentiment, source=source,
            start=start, end=end, cursor=cursor, limit=limit, today=today,
        )  # fmt: skip
    except BadCursor:
        raise HTTPException(400, "Bad cursor.") from None
