"""The chat routes of design §7: sessions, model status, and one streamed turn per message.

Every body that leaves here is built by ``core.chat_wire`` (or by the runner, which uses the same
functions), so the stream and the REST routes can't drift apart.
"""

from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import asdict, dataclass
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.sse import EventSourceResponse, ServerSentEvent

from agent.gate import RunGate, Ticket
from agent.llm import model_status
from agent.runner import TurnRequest, TurnRunner
from api.chat_schemas import (
    ChatContextIn,
    ChatSessionDetailOut,
    ChatSessionOut,
    ChatSessionsOut,
    ChatStatusOut,
    CreateSessionIn,
    RenameSessionIn,
    SendMessageIn,
    StockContext,
)
from api.deps import (
    current_user,
    get_chat_store,
    get_ollama_client,
    get_run_gate,
    get_settings,
    get_turn_runner,
    get_universe,
    require_json_write,
)
from config.settings import Settings
from core.auth import User
from core.chat_store import BadCursor, ChatStore, SessionRecord
from core.chat_wire import message_wire, session_wire
from core.universe import Universe

NO_SUCH_CHAT = "No such chat."
CHAT_BUSY = "This chat is already answering."
ASSISTANT_BUSY = "The assistant is busy. Try again in a minute."
BAD_CURSOR = "Bad cursor."
DEFAULT_PAGE_SIZE = 30
MAX_PAGE_SIZE = 100

router = APIRouter(prefix="/api/chat", tags=["Chat"])
# Sign-in first, then the CSRF check, both before the body is parsed.
signed_in = [Depends(current_user)]
json_write = [Depends(current_user), Depends(require_json_write)]

CurrentUser = Annotated[User, Depends(current_user)]
Store = Annotated[ChatStore, Depends(get_chat_store)]
UniverseDep = Annotated[Universe, Depends(get_universe)]


def _checked_context(context: ChatContextIn | None, universe: Universe) -> dict | None:
    """The context as a dict for storage, or 422 when it names a stock the platform doesn't track."""
    if context is None:
        return None
    if isinstance(context, StockContext) and context.symbol not in {stock.symbol for stock in universe.stocks}:
        raise HTTPException(422, f"FinAiMine doesn't track {context.symbol}.")
    return context.model_dump()


def _own_session(store: ChatStore, username: str, session_id: str) -> SessionRecord:
    """The caller's session. Someone else's is indistinguishable from a missing one."""
    record = store.get_session(username, session_id)
    if record is None:
        raise HTTPException(404, NO_SUCH_CHAT)
    return record


# ---- status and sessions ---------------------------------------------------------------


@router.get("/status", response_model=ChatStatusOut, dependencies=signed_in)
async def chat_status(
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[httpx.AsyncClient, Depends(get_ollama_client)],
) -> dict:
    """Whether Ollama has the model and has it loaded. Never fails: an unreachable Ollama is ``false``."""
    return asdict(await model_status(settings, client))


@router.get("/sessions", response_model=ChatSessionsOut, dependencies=signed_in)
def list_sessions(
    user: CurrentUser,
    store: Store,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
) -> dict:
    try:
        records, next_cursor = store.list_sessions(user.username, limit, cursor)
    except BadCursor:
        raise HTTPException(422, BAD_CURSOR) from None
    return {"sessions": [session_wire(record) for record in records], "next_cursor": next_cursor}


@router.post("/sessions", status_code=201, response_model=ChatSessionOut, dependencies=json_write)
def create_session(body: CreateSessionIn, user: CurrentUser, store: Store, universe: UniverseDep) -> dict:
    context = _checked_context(body.context, universe)
    return session_wire(store.create_session(user.username, context))


@router.get(
    "/sessions/{session_id}",
    response_model=ChatSessionDetailOut,
    dependencies=signed_in,
    responses={404: {"description": NO_SUCH_CHAT}},
)
def get_session(session_id: str, user: CurrentUser, store: Store) -> dict:
    record = _own_session(store, user.username, session_id)
    messages = store.messages(user.username, session_id)
    return {"session": session_wire(record), "messages": [message_wire(message) for message in messages]}


@router.patch(
    "/sessions/{session_id}",
    response_model=ChatSessionOut,
    dependencies=json_write,
    responses={404: {"description": NO_SUCH_CHAT}},
)
def rename_session(session_id: str, body: RenameSessionIn, user: CurrentUser, store: Store) -> dict:
    record = store.rename_session(user.username, session_id, body.title)
    if record is None:
        raise HTTPException(404, NO_SUCH_CHAT)
    return session_wire(record)


@router.delete(
    "/sessions/{session_id}",
    status_code=204,
    response_class=Response,
    dependencies=json_write,
    responses={404: {"description": NO_SUCH_CHAT}},
)
def delete_session(session_id: str, user: CurrentUser, store: Store) -> Response:
    if not store.delete_session(user.username, session_id):
        raise HTTPException(404, NO_SUCH_CHAT)
    return Response(status_code=204)


# ---- the streamed turn -----------------------------------------------------------------


@dataclass
class PendingTurn:
    """A turn that passed every check and holds the chat's claim and a place in the run queue.

    ``TurnRunner.run`` releases both when it finishes, is cancelled or fails, so once the endpoint
    marks the turn ``started`` the runner is the only owner. ``abandon`` is the backstop for a turn
    that never got that far (the response was dropped before its first step); it does nothing
    otherwise, so the claim can't be released twice.
    """

    gate: RunGate
    ticket: Ticket
    request: TurnRequest
    started: bool = False

    def abandon(self) -> None:
        if self.started:
            return
        self.ticket.release()
        self.gate.release_session(self.request.session_id)


async def begin_turn(
    session_id: str,
    body: SendMessageIn,
    user: CurrentUser,
    store: Store,
    gate: Annotated[RunGate, Depends(get_run_gate)],
    universe: UniverseDep,
) -> AsyncIterator[PendingTurn]:
    """Every pre-stream check, in order, so a refusal is a plain JSON error and no stream byte was sent.

    Sign-in, the JSON/Origin rule and the body are checked before this runs (route dependencies and
    FastAPI's own body validation). Then: the stock context (422), ownership (404), the chat's
    claim (409) and a place in the run queue (429, giving the claim back).
    """
    context = _checked_context(body.context, universe)
    if await run_in_threadpool(store.get_session, user.username, session_id) is None:
        raise HTTPException(404, NO_SUCH_CHAT)
    if not gate.claim_session(session_id):
        raise HTTPException(409, CHAT_BUSY)
    ticket = gate.try_join()
    if ticket is None:
        gate.release_session(session_id)
        raise HTTPException(429, ASSISTANT_BUSY)
    turn = PendingTurn(
        gate=gate,
        ticket=ticket,
        request=TurnRequest(username=user.username, session_id=session_id, text=body.text, context=context),
    )
    try:
        yield turn
    finally:
        turn.abandon()


@router.post(
    "/sessions/{session_id}/messages",
    response_class=EventSourceResponse,
    dependencies=json_write,
    responses={
        404: {"description": NO_SUCH_CHAT},
        409: {"description": CHAT_BUSY},
        429: {"description": ASSISTANT_BUSY},
    },
)
async def send_message(
    # scope="request": the dependency ends after the stream does, never before it starts.
    turn: Annotated[PendingTurn, Depends(begin_turn, scope="request")],
    runner: Annotated[TurnRunner, Depends(get_turn_runner)],
) -> AsyncIterator[ServerSentEvent]:
    """Answer one question as ``text/event-stream``. FastAPI adds the headers and the keep-alives.

    A client that hangs up cancels this generator; the runner stores the partial answer as
    ``stopped`` and releases the chat and the queue place itself.
    """
    turn.started = True
    async with aclosing(runner.run(turn.request, turn.ticket)) as events:
        async for event in events:
            yield ServerSentEvent(event=event.name, data=event.data)
