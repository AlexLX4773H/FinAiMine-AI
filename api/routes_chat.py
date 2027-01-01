"""The chat routes of design §7: sessions, model status, and one streamed turn per message.

Every body that leaves here is built by ``core.chat_wire`` (or by the runner, which uses the same
functions), so the stream and the REST routes can't drift apart.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import asdict, dataclass
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.sse import EventSourceResponse, ServerSentEvent

from agent.gate import RunGate, Ticket
from agent.llm import model_status
from agent.runner import ChatEvent, TurnRequest, TurnRunner
from agent.suggestions import choose, generate, topic_for
from api.chat_schemas import (
    ChatContextIn,
    ChatSessionDetailOut,
    ChatSessionOut,
    ChatSessionsOut,
    ChatStatusOut,
    CreateSessionIn,
    FundsContext,
    RenameSessionIn,
    SendMessageIn,
    StockContext,
    SuggestionsOut,
)
from api.deps import (
    current_user,
    get_chat_store,
    get_ollama_client,
    get_run_gate,
    get_settings,
    get_turn_runner,
    get_universe_of,
    require_json_write,
)
from config.settings import Settings
from core.auth import UI_SESSION_COOKIE, User, WorkspaceUnavailable
from core.chat_store import BadCursor, ChatStore, SessionRecord
from core.chat_visibility import prediction_answer_ids, without_predictions, without_us
from core.chat_wire import message_wire, session_wire
from core.markets import MarketId
from core.messages import ALREADY_WAITING, ASSISTANT_BUSY, DAILY_LIMIT_REACHED, US_ACCESS_DENIED
from core.universe import Universe

logger = logging.getLogger(__name__)

CLOSE_TIMEOUT_S = 5.0  # closing a finished or parked stream takes microseconds; this only bounds a stuck one
NO_SUCH_CHAT = "No such chat."
CHAT_BUSY = "This chat is already answering."
BAD_CURSOR = "Bad cursor."
DEFAULT_PAGE_SIZE = 30
MAX_PAGE_SIZE = 100

router = APIRouter(prefix="/api/chat", tags=["Chat"])
# Sign-in first, then the CSRF check, both before the body is parsed.
signed_in = [Depends(current_user)]
json_write = [Depends(current_user), Depends(require_json_write)]

CurrentUser = Annotated[User, Depends(current_user)]
Store = Annotated[ChatStore, Depends(get_chat_store)]
UniverseOf = Annotated[Callable[[MarketId], Universe], Depends(get_universe_of)]


def _requested_market(market: Literal["in", "us"], user: User) -> MarketId:
    if market == "in":
        return "IN"
    if not user.us_access:
        raise HTTPException(403, US_ACCESS_DENIED)
    return "US"


def _checked_context(
    context: ChatContextIn | None, market: MarketId, universe_of: Callable[[MarketId], Universe]
) -> dict | None:
    """Validate the context against the chat's market and its stock universe."""
    if context is None:
        return None
    if isinstance(context, FundsContext) and market == "US":
        raise HTTPException(422, "Funds context is unavailable in US chats.")
    if isinstance(context, StockContext) and not any(
        stock.symbol == context.symbol for stock in universe_of(market).stocks
    ):
        raise HTTPException(422, f"FinAiMine doesn't track {context.symbol}.")
    return context.model_dump()


def _own_session(store: ChatStore, user: User, session_id: str) -> SessionRecord:
    """Return a session only if the caller owns it and can access its market."""
    record = store.get_session(user.username, session_id)
    if record is None or (record.market == "US" and not user.us_access):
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
    market: Literal["in", "us"] = "in",
) -> dict:
    market_id = _requested_market(market, user)
    try:
        records, next_cursor = store.list_sessions(user.username, limit, cursor, market=market_id)
    except BadCursor:
        raise HTTPException(422, BAD_CURSOR) from None
    return {"sessions": [session_wire(record) for record in records], "next_cursor": next_cursor}


@router.post("/sessions", status_code=201, response_model=ChatSessionOut, dependencies=json_write)
def create_session(body: CreateSessionIn, user: CurrentUser, store: Store, universe_of: UniverseOf) -> dict:
    market = _requested_market(body.market, user)
    context = _checked_context(body.context, market, universe_of)
    return session_wire(store.create_session(user.username, context, market=market))


@router.get(
    "/sessions/{session_id}",
    response_model=ChatSessionDetailOut,
    dependencies=signed_in,
    responses={404: {"description": NO_SUCH_CHAT}},
)
def get_session(session_id: str, user: CurrentUser, store: Store) -> dict:
    record = _own_session(store, user, session_id)
    messages = store.messages(user.username, session_id)
    if not user.predictions:
        messages = without_predictions(messages)
    if not user.us_access:
        messages = without_us(messages)
    return {"session": session_wire(record), "messages": [message_wire(message) for message in messages]}


@router.patch(
    "/sessions/{session_id}",
    response_model=ChatSessionOut,
    dependencies=json_write,
    responses={404: {"description": NO_SUCH_CHAT}},
)
def rename_session(session_id: str, body: RenameSessionIn, user: CurrentUser, store: Store) -> dict:
    _own_session(store, user, session_id)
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
    _own_session(store, user, session_id)
    if not store.delete_session(user.username, session_id):
        raise HTTPException(404, NO_SUCH_CHAT)
    return Response(status_code=204)


@router.post(
    "/sessions/{session_id}/messages/{message_id}/suggestions",
    response_model=SuggestionsOut,
    dependencies=json_write,
)
async def suggest_questions(
    request: Request,
    session_id: str,
    message_id: str,
    user: CurrentUser,
    store: Store,
    universe_of: UniverseOf,
    settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[httpx.AsyncClient, Depends(get_ollama_client)],
    gate: Annotated[RunGate, Depends(get_run_gate)],
) -> dict:
    session = await run_in_threadpool(_own_session, store, user, session_id)

    async def suggest() -> list[str]:
        messages = await asyncio.to_thread(store.messages, user.username, session_id)
        if len(messages) < 2:
            return []
        question, answer = messages[-2:]
        if (answer.id != message_id or question.role != "user" or answer.role != "assistant"
                or answer.status != "complete" or not answer.text.strip()):
            return []
        if (answer.uses_us and not user.us_access
                or not user.predictions and answer.id in prediction_answer_ids(messages)):
            return []
        if answer.suggestions:
            return answer.suggestions if user.predictions else without_predictions(messages)[-1].suggestions
        topic = await asyncio.to_thread(topic_for, session.market, user, question, answer, universe_of)
        raw = await generate(client, settings, topic, question.text, answer.text)
        questions = choose(topic, raw, [m.text for m in messages if m.role == "user"])
        if settings.auth_mode == "session":
            try:
                checked = await asyncio.to_thread(
                    request.app.state.session_checker.check, request.cookies.get(UI_SESSION_COOKIE), fresh=True
                )
            except WorkspaceUnavailable:
                return []
            if checked != user:
                return []
        if questions and await asyncio.to_thread(
            store.save_suggestions, user.username, session_id, message_id, questions
        ):
            return questions
        return []

    return {"suggestions": await gate.suggest_if_idle(suggest)}


# ---- the streamed turn -----------------------------------------------------------------


@dataclass
class PendingTurn:
    """A turn that passed every check and holds the chat's claim and a place in the run queue.

    ``TurnRunner.run`` releases both in its ``finally``, so the runner is the one owner of a turn
    that started. FastAPI does not always finish the endpoint's generator when a client hangs up
    (the producer task can be cancelled while it is blocked sending, leaving the generator
    suspended at a ``yield`` until garbage collection), so the endpoint hands the runner's event
    stream to this object and ``finish``, which ``begin_turn`` calls when the request ends, closes
    it. Closing runs the runner's ``finally`` (stores ``stopped``, releases the claim and the ticket)
    and does nothing if the run already ended. A turn whose stream never began is released here instead.
    """

    gate: RunGate
    ticket: Ticket
    request: TurnRequest
    events: AsyncGenerator[ChatEvent, None] | None = None

    def start(self, runner: TurnRunner) -> AsyncGenerator[ChatEvent, None]:
        """Create the runner's event stream. The caller iterates it at once, with no ``await`` in between,
        so the runner's ``try`` is entered before anything can cancel this request."""
        self.events = runner.run(self.request, self.ticket)
        return self.events

    def _release(self) -> None:
        self.ticket.release()
        self.gate.release_session(self.request.session_id)

    async def finish(self) -> None:
        """End the turn: close the runner's stream, or release a turn that never started."""
        if self.events is None:
            self._release()
            return
        try:
            await asyncio.wait_for(self.events.aclose(), CLOSE_TIMEOUT_S)
        except Exception:
            # Closing is synchronous work in the runner, so this is a stream that is still running or
            # stuck. A leaked claim would lock the chat and the model slot until restart; release
            # both (idempotent for the ticket) rather than risk that.
            logger.exception("Could not close the turn for session %s; releasing it", self.request.session_id)
            self._release()


async def begin_turn(
    request: Request,
    session_id: str,
    body: SendMessageIn,
    user: CurrentUser,
    store: Store,
    gate: Annotated[RunGate, Depends(get_run_gate)],
    universe_of: UniverseOf,
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[PendingTurn]:
    """Every pre-stream check, in order, so a refusal is a plain JSON error and no stream byte was sent.

    Sign-in, the JSON/Origin rule and the body are checked before this runs (route dependencies and
    FastAPI's own body validation). Then come ownership and market access (404), context (422),
    the chat's claim (409), a place in the run queue (429, giving the claim back; a Viewer
    may hold one waiting place), and last a Viewer's daily number of questions (429, giving both back),
    so a question refused earlier doesn't count.
    """
    record = await run_in_threadpool(_own_session, store, user, session_id)
    context = await run_in_threadpool(_checked_context, body.context, record.market, universe_of)
    if not gate.claim_session(session_id):
        raise HTTPException(409, CHAT_BUSY)
    # No await between the two calls, so questions sent together can't both take a place.
    already_waiting = user.role == "viewer" and gate.is_waiting(user.username)
    ticket = None if already_waiting else gate.try_join(user.username)
    if ticket is None:
        gate.release_session(session_id)
        raise HTTPException(429, ALREADY_WAITING if already_waiting else ASSISTANT_BUSY)
    turn = PendingTurn(
        gate=gate,
        ticket=ticket,
        request=TurnRequest(
            username=user.username,
            session_id=session_id,
            text=body.text,
            context=context,
            role=user.role,
            predictions=user.predictions,
            session_cookie=request.cookies.get(UI_SESSION_COOKIE),
            market=record.market,
            us_access=user.us_access,
        ),
    )
    limit = settings.chat_viewer_daily_limit if user.role == "viewer" else 0
    try:
        if limit and not await run_in_threadpool(store.take_question, user.username, limit):
            raise HTTPException(429, DAILY_LIMIT_REACHED.format(limit=limit))
        yield turn
    finally:
        await turn.finish()


@router.post(
    "/sessions/{session_id}/messages",
    response_class=EventSourceResponse,
    dependencies=json_write,
    responses={
        404: {"description": NO_SUCH_CHAT},
        409: {"description": CHAT_BUSY},
        429: {"description": f"{ASSISTANT_BUSY} Or: {ALREADY_WAITING} Or: {DAILY_LIMIT_REACHED}"},
    },
)
async def send_message(
    # scope="request": the dependency ends after the stream does, never before it starts.
    turn: Annotated[PendingTurn, Depends(begin_turn, scope="request")],
    runner: Annotated[TurnRunner, Depends(get_turn_runner)],
) -> AsyncIterator[ServerSentEvent]:
    """Answer one question as ``text/event-stream``. FastAPI adds the headers and the keep-alives.

    A client that hangs up ends the request; the runner stores the partial answer as ``stopped`` and
    releases the chat and the queue place (see ``PendingTurn``).
    """
    # Closed by ``begin_turn`` when the request ends, whether this generator finished or was left behind.
    async for event in turn.start(runner):
        yield ServerSentEvent(event=event.name, data=event.data)
