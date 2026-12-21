"""Temporary 503 / 1013 stub for the legacy chat endpoints while the assistant is rebuilt."""

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, WebSocket, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from api.deps import current_user, origin_allowed, require_json_write

REBUILDING_DETAIL = "The assistant is being rebuilt."
router = APIRouter(tags=["Chat"])
# Sign-in, then the CSRF check, both before the body is parsed into a ChatRequest. The websocket
# route below can't take these dependencies; it checks the same things itself.
http_auth = [Depends(current_user), Depends(require_json_write)]


class ChatRequest(BaseModel):
    message: str
    ticker_context: Optional[str] = None
    stock_snapshot: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    response: str
    ticker_context: Optional[str] = None
    timestamp: str


@router.post("/api/chat", response_model=ChatResponse, dependencies=http_auth)
async def chat_endpoint(req: ChatRequest):
    """Temporary stub returning 503 while the assistant is rebuilt."""
    raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, REBUILDING_DETAIL)


@router.post("/api/stocks/{ticker}/chat", response_model=ChatResponse, dependencies=http_auth)
async def stock_chat_endpoint(ticker: str, req: ChatRequest):
    """Temporary stub returning 503 while the assistant is rebuilt."""
    raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, REBUILDING_DETAIL)


async def _refusal(websocket: WebSocket) -> int | None:
    """The close code that turns this handshake away, or None when the caller may chat.

    Websockets aren't covered by CORS, so the Origin is checked as well as the session cookie.
    """
    if not origin_allowed(websocket):
        return status.WS_1008_POLICY_VIOLATION
    try:
        await run_in_threadpool(current_user, websocket)
    except HTTPException as exc:
        if exc.status_code == 503:
            return status.WS_1011_INTERNAL_ERROR
        return status.WS_1008_POLICY_VIOLATION
    return None


@router.websocket("/ws/chat")
async def chat_websocket(websocket: WebSocket):
    """Temporary stub closing with 1013 after auth/Origin checks while the assistant is rebuilt."""
    # Accepted first so a browser sees the close code instead of a bare failed handshake.
    await websocket.accept()
    refusal = await _refusal(websocket)
    if refusal is not None:
        await websocket.close(code=refusal)
        return
    await websocket.close(code=1013, reason=REBUILDING_DETAIL)
