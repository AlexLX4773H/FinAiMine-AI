"""
FinAiMine-AI — Chat API Endpoints & Streaming WebSocket
- POST /api/chat
- POST /api/stocks/{ticker}/chat
- WebSocket /ws/chat
"""

import asyncio
import datetime
import logging
from typing import Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from agent.agent import execute_chat
from api.deps import current_user, origin_allowed, require_json_write

logger = logging.getLogger(__name__)
CHAT_ERROR = "Something went wrong. Try again."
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
    """
    Global chat endpoint communicating with the LangChain agent.
    """
    ans = await execute_chat(req.message, req.ticker_context, req.stock_snapshot)
    return ChatResponse(
        response=ans,
        ticker_context=req.ticker_context,
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )


@router.post("/api/stocks/{ticker}/chat", response_model=ChatResponse, dependencies=http_auth)
async def stock_chat_endpoint(ticker: str, req: ChatRequest):
    """
    Per-stock contextual chat pre-injected with the stock's current snapshot.
    """
    ans = await execute_chat(req.message, ticker.upper(), req.stock_snapshot)
    return ChatResponse(
        response=ans,
        ticker_context=ticker.upper(),
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )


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
    """
    Real-time WebSocket streaming chat. Needs a signed-in user and an allowed Origin.
    Receives JSON messages: {"message": "...", "ticker_context": "..."}
    Streams back response chunks and a final {"done": true}.
    Closes with 1008 when not signed in or the Origin is not allowed, 1011 when sign-in can't be checked.
    """
    # Accepted first so a browser sees the close code instead of a bare failed handshake.
    await websocket.accept()
    refusal = await _refusal(websocket)
    if refusal is not None:
        await websocket.close(code=refusal)
        return
    try:
        while True:
            data = await websocket.receive_json()
            message = data.get("message", "")
            ticker = data.get("ticker_context")
            snapshot = data.get("stock_snapshot")

            if not message:
                await websocket.send_json({"error": "Empty message"})
                continue

            # The sign-in is re-checked per message (the workspace answer is cached for 30 s), so a
            # session that ends mid-conversation stops being served.
            refusal = await _refusal(websocket)
            if refusal is not None:
                await websocket.close(code=refusal)
                return

            # Generate response
            response = await execute_chat(message, ticker, snapshot)

            # Stream chunks for natural typing effect
            chunk_size = 20
            words = response.split(" ")
            current_chunk = []
            for word in words:
                current_chunk.append(word)
                if len(current_chunk) >= 5:
                    await websocket.send_json({
                        "chunk": " " + " ".join(current_chunk),
                        "done": False,
                    })
                    current_chunk = []
                    await asyncio.sleep(0.04)

            if current_chunk:
                await websocket.send_json({
                    "chunk": " " + " ".join(current_chunk),
                    "done": False,
                })

            await websocket.send_json({
                "done": True,
                "full_response": response,
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            })

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception:
        logger.exception("WebSocket chat failed")
        try:
            await websocket.send_json({"error": CHAT_ERROR, "done": True})
        except Exception:
            pass
