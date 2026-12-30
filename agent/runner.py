"""Turn runner: queue wait, model execution, stream mapping, timeouts, stop, and persistence."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field, replace
import logging
import time
from typing import Any, Literal
from uuid import uuid4

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.tool import tool_call
from langchain_core.tools import BaseTool
import ollama

from agent.countries import BOTH, COUNTRY_NAMES, result_country, result_uses_us
from agent.gate import RunGate, Ticket
from agent.graph import MAX_TOOL_ROUNDS, ThinkFilter, build_graph, visible_text
from agent.llm import ModelStatus
from agent.prices import SENTENCE_END, figures_of, may_become_price, states_unknown_price
from agent.tools import ToolContext, make_tools, result_provenance, step_label
from config.settings import Settings
from core.auth import Role, User, WorkspaceUnavailable
from core.chat_store import ChatStore, MessageRecord
from core.chat_visibility import message_has_source, message_used_tool, prediction_answer_ids
from core.chat_wire import message_wire
from core.markets import MARKETS, US, MarketId
from core.stock_rows import normalise_symbol
from core.wiki import WIKI_SOURCE
from prompts import system_prompt

logger = logging.getLogger(__name__)

HISTORY_LIMIT = 10
HISTORY_TEXT_CHARS = 2000
TITLE_LIMIT = 60
# Added to a follow-up question for the model only (never stored or shown). Found live: with earlier
# answers in the history the model often wrote a made-up table for "And TCS?" without calling a tool.
FOLLOW_UP_REMINDER = (
    "(Answer from fresh tool calls made in this turn only; never copy any number from earlier replies "
    "or write a Steps: line.)"
)

MODEL_UNAVAILABLE_MESSAGE = (
    "The assistant's model isn't running, so this answer couldn't start. Try again when it's back."
)
TIMEOUT_MESSAGE = "The answer took too long and was stopped."
INTERNAL_MESSAGE = "Something went wrong. Try again."
ACCESS_CHANGED_MESSAGE = "Your sign-in or access changed while this question waited. Reload the page and ask again."
SIGN_IN_UNCHECKED_MESSAGE = "Can't check your sign-in right now."


class AccessChanged(Exception):
    """The account signed out, or lost access to this chat's country, while its question was queued."""


@dataclass(frozen=True)
class ChatEvent:
    """Typed stream event emitted by ``TurnRunner.run``."""

    name: Literal["accepted", "status", "step", "reasoning", "token", "rewrite", "title", "done", "error"]
    data: dict


@dataclass(frozen=True)
class TurnRequest:
    """Inputs for one user question inside a chat session."""

    username: str
    session_id: str
    text: str
    context: dict | None
    role: Role
    predictions: bool
    session_cookie: str | None = field(default=None, repr=False)
    market: MarketId = "IN"
    us_access: bool = False


ToolObserver = Callable[[str, dict, str], None]


@dataclass
class _TurnState:
    market: MarketId = "IN"
    question: str = ""
    tokens: list[str] = field(default_factory=list)
    held: str = ""  # text not shown yet: it may turn out to be a price no lookup returned
    reasoning: str = ""  # the unfinished sentence of the model's reasoning
    known: set[float] = field(default_factory=set)  # the figures this turn's lookups returned
    steps: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    seen_sources: set[tuple[str, str | None]] = field(default_factory=set)
    pending_calls: dict[str, tuple[str, dict[str, Any], int]] = field(default_factory=dict)
    rounds_after_human: int = 0
    round_token_start: int = 0
    writing_emitted: bool = False
    think_filter: ThinkFilter = field(default_factory=ThinkFilter)
    cross_country: bool = False
    uses_us: bool = False
    last_msg_id: str | None = None
    producer: asyncio.Task[None] | None = None

    def note_country(self, tool_output: str) -> None:
        """Remember whether a successful result held the other country's data, and whether it held US data."""
        if result_uses_us(tool_output):
            self.uses_us = True
        country = result_country(tool_output)
        if country is None:
            return
        self.cross_country |= country != COUNTRY_NAMES[self.market]
        self.uses_us |= country in (BOTH, COUNTRY_NAMES[US.id])


def make_title(text: str) -> str:
    """Collapse whitespace and cut at a word boundary to 60 characters plus ``…``."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= TITLE_LIMIT:
        return collapsed
    cut = collapsed.rfind(" ", 0, TITLE_LIMIT + 1)
    return (collapsed[:cut] if cut > 0 else collapsed[:TITLE_LIMIT]) + "…"


def _step_dict(
    *,
    step_id: str,
    tool: str,
    label: str,
    state: Literal["running", "done", "failed"],
    source: str | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    return {
        "id": step_id,
        "tool": tool,
        "label": label,
        "state": state,
        "source": source,
        "as_of": as_of,
    }


def _record_sources(
    sources: list[dict[str, Any]],
    seen: set[tuple[str, str | None]],
    source: str | None,
    as_of: str | None,
) -> None:
    if not source:
        return
    for part in source.split(","):
        table = part.strip()
        if not table:
            continue
        key = (table, as_of)
        if key not in seen:
            seen.add(key)
            sources.append({"table": table, "as_of": as_of})


def _stock_context_symbol(context: dict | None) -> str | None:
    if not isinstance(context, dict) or context.get("kind") != "stock":
        return None
    raw = context.get("symbol")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return normalise_symbol(raw)


_WIKI_SOURCES = frozenset({WIKI_SOURCE})


def _message_has_wiki(msg: MessageRecord) -> bool:
    return message_has_source(msg, _WIKI_SOURCES) or message_used_tool(msg, "search_workspace_wiki")


def _build_history(
    store: ChatStore,
    username: str,
    session_id: str,
    exclude_message_id: str,
    *,
    role: Role,
    predictions: bool,
    us_access: bool = False,
) -> list[BaseMessage]:
    """The newest messages this account may still see. An answer that used US data is marked ``uses_us``."""
    saved = store.messages(username, session_id)
    hidden = set() if predictions else prediction_answer_ids(saved)
    if role == "viewer":
        hidden |= {m.id for m in saved if m.role == "assistant" and _message_has_wiki(m)}
    if not us_access:
        hidden |= {m.id for m in saved if m.role == "assistant" and m.uses_us}
    prior = [m for m in saved if m.id != exclude_message_id and m.id not in hidden][-HISTORY_LIMIT:]
    messages: list[BaseMessage] = []
    for msg in prior:
        body = msg.text[:HISTORY_TEXT_CHARS]
        if msg.role == "user":
            messages.append(HumanMessage(content=body))
            continue
        labels = [step["label"] for step in msg.steps if isinstance(step, dict) and step.get("label")]
        if labels:
            steps_line = f"Steps: {'; '.join(labels)}"
            content = f"{body}\n{steps_line}" if body else steps_line
        else:
            content = body
        messages.append(AIMessage(content=content, additional_kwargs={"uses_us": True} if msg.uses_us else {}))
    return messages


def _finalize_unfinished_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**s, "state": "failed"} if s.get("state") == "running" else dict(s) for s in steps]


def _is_tool_call_chunk(mode: str, data: Any) -> bool:
    if mode != "messages":
        return False
    msg, meta = data
    return (
        meta.get("langgraph_node") == "agent"
        and isinstance(msg, AIMessage)
        and bool(getattr(msg, "tool_call_chunks", None))
    )


def _error_for(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, (httpx.ConnectError, ollama.ResponseError, ConnectionError)):
        return "model_unavailable", MODEL_UNAVAILABLE_MESSAGE
    if isinstance(exc, TimeoutError):
        return "timeout", TIMEOUT_MESSAGE
    if isinstance(exc, AccessChanged):
        return "internal", ACCESS_CHANGED_MESSAGE
    if isinstance(exc, WorkspaceUnavailable):
        return "internal", SIGN_IN_UNCHECKED_MESSAGE
    return "internal", INTERNAL_MESSAGE


class TurnRunner:
    """Orchestrates one queued, time-bounded, cancellable assistant turn."""

    def __init__(
        self,
        *,
        store: ChatStore,
        gate: RunGate,
        settings: Settings,
        model_factory: Callable[[], BaseChatModel],
        tool_context: Callable[..., ToolContext],
        status_probe: Callable[[], Awaitable[ModelStatus]],
        clock: Callable[[], float] = time.monotonic,
        tool_observer: ToolObserver | None = None,
        account: Callable[[str | None], User | None] | None = None,
    ) -> None:
        self._store = store
        self._gate = gate
        self._settings = settings
        self._model_factory = model_factory
        self._tool_context = tool_context
        self._status_probe = status_probe
        self._clock = clock
        self._tool_observer = tool_observer
        self._account = account  # the signed-in user of a session cookie, or None; not given in dev mode

    async def run(self, req: TurnRequest, ticket: Ticket) -> AsyncIterator[ChatEvent]:
        """Execute one turn, yielding wire-ready ``ChatEvent``s and releasing claim/ticket on exit."""
        assistant_id = uuid4().hex
        accepted_at = self._clock()
        accepted_emitted = False
        saved_assistant = False
        state = _TurnState(market=req.market, question=req.text)

        try:
            user_msg = self._store.add_message(
                req.username,
                req.session_id,
                role="user",
                text=req.text,
                status="complete",
                context=req.context,
            )
            title = make_title(req.text)
            title_updated = bool(title) and self._store.set_title_if_default(
                req.username, req.session_id, title
            )
            accepted_at = self._clock()
            accepted_emitted = True
            yield ChatEvent(
                "accepted",
                {"user_message": message_wire(user_msg), "assistant_message_id": assistant_id},
            )
            if title_updated:
                yield ChatEvent("title", {"title": title})

            async for ahead in ticket.wait():
                yield ChatEvent("status", {"phase": "queued", "ahead": ahead})

            req = await self._with_current_access(req)
            async for event in self._execute_admitted(req, user_msg.id, state):
                yield event

            assistant_msg = self._save_assistant(
                req,
                assistant_id=assistant_id,
                text="".join(state.tokens),
                status="complete",
                steps=state.steps,
                sources=state.sources,
                cross_country=state.cross_country,
                uses_us=state.uses_us,
                accepted_at=accepted_at,
            )
            saved_assistant = True

            yield ChatEvent("done", {"message": message_wire(assistant_msg)})

        except (asyncio.CancelledError, GeneratorExit):
            if state.producer is not None:
                state.producer.cancel()
            if accepted_emitted and not saved_assistant:
                try:
                    self._keep_checked_text(state)
                    self._save_assistant(
                        req,
                        assistant_id=assistant_id,
                        text="".join(state.tokens),
                        status="stopped",
                        steps=_finalize_unfinished_steps(state.steps),
                        sources=state.sources,
                        cross_country=state.cross_country,
                        uses_us=state.uses_us,
                        accepted_at=accepted_at,
                    )
                except Exception:
                    logger.exception("Failed to save stopped partial message for session %s", req.session_id)
            raise

        except Exception as exc:
            code, err_message = _error_for(exc)
            if err_message == INTERNAL_MESSAGE:
                logger.exception("Turn failed for session %s", req.session_id)
            partial_wire: dict[str, Any] | None = None
            if accepted_emitted and not saved_assistant:
                try:
                    self._keep_checked_text(state)
                    failed_msg = self._save_assistant(
                        req,
                        assistant_id=assistant_id,
                        text="".join(state.tokens),
                        status="failed",
                        steps=_finalize_unfinished_steps(state.steps),
                        sources=state.sources,
                        cross_country=state.cross_country,
                        uses_us=state.uses_us,
                        accepted_at=accepted_at,
                    )
                    partial_wire = message_wire(failed_msg)
                except Exception:
                    logger.exception("Failed to save failed partial message for session %s", req.session_id)
                    partial_wire = None
            yield ChatEvent("error", {"code": code, "message": err_message, "partial": partial_wire})

        finally:
            ticket.release()
            self._gate.release_session(req.session_id)

    async def _with_current_access(self, req: TurnRequest) -> TurnRequest:
        """The turn with what the account may see now: it can have changed while the turn waited in the queue."""
        if self._account is None:
            return req
        user = await asyncio.to_thread(self._account, req.session_cookie)
        if user is None or user.username != req.username or (req.market == US.id and not user.us_access):
            raise AccessChanged
        return replace(req, role=user.role, predictions=user.predictions, us_access=user.us_access)

    def _overall_left_s(self, admitted_at: float) -> float:
        return self._settings.chat_run_timeout_s - (self._clock() - admitted_at)

    def _raise_if_overall_expired(self, admitted_at: float) -> None:
        if self._overall_left_s(admitted_at) <= 0:
            raise TimeoutError

    async def _await_budget(
        self,
        awaitable: Awaitable[Any],
        *,
        admitted_at: float,
        idle_remaining: list[float],
    ) -> Any:
        overall_left = self._overall_left_s(admitted_at)
        budget = min(idle_remaining[0], overall_left)
        if budget <= 0:
            if asyncio.iscoroutine(awaitable):
                awaitable.close()
            raise TimeoutError
        loop = asyncio.get_running_loop()
        started = loop.time()
        result = await asyncio.wait_for(awaitable, timeout=budget)
        idle_remaining[0] = max(0.0, idle_remaining[0] - (loop.time() - started))
        return result

    async def _receive_stream_item(
        self,
        queue: asyncio.Queue[tuple[str, Any]],
        *,
        admitted_at: float,
        idle_remaining: list[float],
    ) -> tuple[str, Any]:
        self._raise_if_overall_expired(admitted_at)
        if not queue.empty():
            return queue.get_nowait()
        return await self._await_budget(
            queue.get(),
            admitted_at=admitted_at,
            idle_remaining=idle_remaining,
        )

    async def _pump_graph_stream(
        self,
        graph: Any,
        messages: list[BaseMessage],
        queue: asyncio.Queue[tuple[str, Any]],
    ) -> None:
        try:
            async for item in graph.astream(
                {"messages": messages},
                stream_mode=["messages", "updates"],
            ):
                await queue.put(("chunk", item))
            await queue.put(("end", None))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await queue.put(("error", exc))

    async def _cancel_producer_and_wait(self, producer: asyncio.Task[None] | None) -> None:
        if producer is None:
            return
        if not producer.done():
            producer.cancel()
        try:
            await producer
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
        except Exception:
            logger.exception("Graph producer failed while stopping")

    async def _execute_admitted(
        self, req: TurnRequest, user_msg_id: str, state: _TurnState
    ) -> AsyncIterator[ChatEvent]:
        idle_remaining = [self._settings.chat_idle_timeout_s]
        admitted_at = self._clock()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        producer: asyncio.Task[None] | None = None

        def reset_idle() -> None:
            idle_remaining[0] = self._settings.chat_idle_timeout_s

        try:
            status = await self._await_budget(
                self._status_probe(),
                admitted_at=admitted_at,
                idle_remaining=idle_remaining,
            )
            reset_idle()

            ctx = self._tool_context(
                req.username, req.role, req.predictions, market=req.market, us_access=req.us_access
            )
            if req.session_cookie and ctx.settings.auth_mode == "session":
                ctx = replace(ctx, session_cookie=req.session_cookie)
            tools = make_tools(ctx)
            history = _build_history(
                self._store,
                req.username,
                req.session_id,
                user_msg_id,
                role=req.role,
                predictions=req.predictions,
                us_access=req.us_access,
            )
            # Set before anything of this answer can be saved: the model may repeat what it reads here.
            state.uses_us |= any(message.additional_kwargs.get("uses_us") for message in history)
            messages: list[BaseMessage] = [
                SystemMessage(
                    content=system_prompt(
                        req.context,
                        ctx.universe,
                        ctx.today,
                        role=req.role,
                        predictions=req.predictions,
                        market=MARKETS[req.market],
                        us_access=req.us_access,
                    )
                ),
                *history,
                HumanMessage(content=f"{req.text}\n\n{FOLLOW_UP_REMINDER}" if history else req.text),
            ]

            prefetch_symbol = _stock_context_symbol(req.context)
            if prefetch_symbol is not None:
                async for event in self._run_prefetch(
                    prefetch_symbol,
                    tools,
                    messages,
                    state,
                    admitted_at=admitted_at,
                    idle_remaining=idle_remaining,
                ):
                    yield event
                reset_idle()

            graph = build_graph(self._model_factory(), tools)
            if status.loaded:
                yield ChatEvent("status", {"phase": "thinking"})
                awaiting_first_item = False
            else:
                yield ChatEvent("status", {"phase": "loading_model"})
                awaiting_first_item = True

            producer = asyncio.create_task(self._pump_graph_stream(graph, messages, queue))
            state.producer = producer

            while True:
                kind, payload = await self._receive_stream_item(
                    queue,
                    admitted_at=admitted_at,
                    idle_remaining=idle_remaining,
                )
                if kind == "end":
                    break
                if kind == "error":
                    raise payload
                if kind != "chunk":
                    continue
                mode, data = payload
                if mode == "messages":
                    events, active = self._handle_message_chunk(data, state)
                elif mode == "updates":
                    events, active = self._handle_updates(data, state)
                else:
                    continue
                if awaiting_first_item:
                    if any(ev.name == "token" for ev in events):
                        awaiting_first_item = False
                    elif events or _is_tool_call_chunk(mode, data):
                        awaiting_first_item = False
                        yield ChatEvent("status", {"phase": "thinking"})
                if active:
                    reset_idle()
                for event in events:
                    yield event

            await producer
            for event in self._flush_tokens(state):
                yield event
        except TimeoutError:
            await self._cancel_producer_and_wait(producer)
            raise
        except (asyncio.CancelledError, GeneratorExit):
            if producer is not None:
                producer.cancel()
            raise
        except Exception:
            await self._cancel_producer_and_wait(producer)
            raise
        finally:
            if producer is not None and not producer.done():
                producer.cancel()

    async def _run_prefetch(
        self,
        symbol: str,
        tools: list[BaseTool],
        messages: list[BaseMessage],
        state: _TurnState,
        *,
        admitted_at: float,
        idle_remaining: list[float],
    ) -> AsyncIterator[ChatEvent]:
        prefetch_id = uuid4().hex
        prefetch_args = {"symbol": symbol}
        label = step_label("get_stock", prefetch_args, MARKETS[state.market])
        running_step = _step_dict(step_id=prefetch_id, tool="get_stock", label=label, state="running")
        state.steps.append(dict(running_step))
        yield ChatEvent("step", dict(running_step))

        get_stock_tool = next(t for t in tools if t.name == "get_stock")
        raw_output = await self._await_budget(
            asyncio.to_thread(get_stock_tool.invoke, prefetch_args),
            admitted_at=admitted_at,
            idle_remaining=idle_remaining,
        )
        if self._tool_observer is not None:
            self._tool_observer("get_stock", dict(prefetch_args), raw_output)

        state.note_country(raw_output)
        state.known |= figures_of("get_stock", raw_output)
        source, as_of = result_provenance(raw_output)
        done_step = _step_dict(
            step_id=prefetch_id,
            tool="get_stock",
            label=label,
            state="done",
            source=source,
            as_of=as_of,
        )
        state.steps[-1] = dict(done_step)
        _record_sources(state.sources, state.seen_sources, source, as_of)
        yield ChatEvent("step", dict(done_step))

        messages.append(
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args=prefetch_args, id=prefetch_id)],
            )
        )
        messages.append(
            ToolMessage(
                content=raw_output,
                name="get_stock",
                tool_call_id=prefetch_id,
                status="success",
            )
        )
        state.rounds_after_human += 1

    def _show_or_hold(self, text: str, state: _TurnState) -> list[ChatEvent]:
        """Stream ``text``, but keep back what may be a price until it is checked against this turn's lookups."""
        state.held += text
        written = self._round_text(state)
        if states_unknown_price(written, state.question, state.known):
            return []
        if not may_become_price(written):
            return self._release_held(state)
        ends = [match.end() for match in SENTENCE_END.finditer(state.held)]
        if not ends:
            return []
        finished, state.held = state.held[: ends[-1]], state.held[ends[-1] :]
        return self._emit_token_text(finished, state)

    @staticmethod
    def _round_text(state: _TurnState) -> str:
        return "".join(state.tokens[state.round_token_start :]) + state.held

    def _keep_checked_text(self, state: _TurnState) -> None:
        """A turn that ends early keeps the held text up to the first price no lookup returned."""
        cuts = [match.end() for match in SENTENCE_END.finditer(state.held)]
        while states_unknown_price(self._round_text(state), state.question, state.known):
            if not state.held:
                return
            state.held = state.held[: max((cut for cut in cuts if cut < len(state.held)), default=0)]
        self._release_held(state)

    def _release_held(self, state: _TurnState) -> list[ChatEvent]:
        text, state.held = state.held, ""
        return self._emit_token_text(text, state)

    def _drop_made_up_price(self, state: _TurnState) -> list[ChatEvent]:
        """Forget this round's text if it states a price no lookup returned; the graph asks the model again."""
        if states_unknown_price(self._round_text(state), state.question, state.known):
            return self._take_back_round(state)
        return []

    @staticmethod
    def _take_back_round(state: _TurnState) -> list[ChatEvent]:
        """Forget this round's text. What the reader already saw of it is replaced by what is left."""
        state.held = ""
        if len(state.tokens) == state.round_token_start:
            return []
        del state.tokens[state.round_token_start :]
        return [ChatEvent("rewrite", {"text": "".join(state.tokens)})]

    def _emit_token_text(self, text: str, state: _TurnState) -> list[ChatEvent]:
        if not text:
            return []
        events: list[ChatEvent] = []
        if not state.writing_emitted:
            state.writing_emitted = True
            events.append(ChatEvent("status", {"phase": "writing"}))
        if len(state.tokens) == state.round_token_start:
            # Text written before a tool call ("Let me check that.") and the answer after it are one
            # message; without a break they run together ("that.RELIANCE closed...").
            previous = state.tokens[-1] if state.tokens else ""
            if previous and not previous[-1].isspace() and not text[0].isspace():
                text = f"\n\n{text}"
        state.tokens.append(text)
        events.append(ChatEvent("token", {"text": text}))
        return events

    def _flush_tokens(self, state: _TurnState) -> list[ChatEvent]:
        events: list[ChatEvent] = []
        if self._settings.ollama_think:
            events.extend(self._checked_reasoning("", state, finished=True))
        else:
            state.held += state.think_filter.flush()
        events.extend(self._drop_made_up_price(state))
        return events + self._release_held(state)

    def _checked_reasoning(self, text: str, state: _TurnState, *, finished: bool = False) -> list[ChatEvent]:
        """Stream the finished sentences of the model's reasoning, without those that make up a price."""
        state.reasoning += text
        ends = [0, *(match.end() for match in SENTENCE_END.finditer(state.reasoning))]
        if finished:
            ends.append(len(state.reasoning))
        sentences = [state.reasoning[start:end] for start, end in zip(ends, ends[1:])]
        state.reasoning = state.reasoning[ends[-1] :]
        shown = "".join(s for s in sentences if not states_unknown_price(s, state.question, state.known))
        return [ChatEvent("reasoning", {"text": shown})] if shown else []

    def _handle_message_chunk(
        self, data: tuple[Any, dict[str, Any]], state: _TurnState
    ) -> tuple[list[ChatEvent], bool]:
        msg, meta = data
        if meta.get("langgraph_node") != "agent" or not isinstance(msg, AIMessage):
            return [], False

        events: list[ChatEvent] = []
        active = False

        # A retry inside the agent node starts a new LLM run id; flush so an unclosed <think>
        # from the discarded attempt cannot swallow the retry's visible text.
        msg_id = msg.id
        if msg_id and state.last_msg_id is not None and msg_id != state.last_msg_id:
            events.extend(self._flush_tokens(state))
        if msg_id:
            state.last_msg_id = msg_id

        reasoning = msg.additional_kwargs.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            active = True
            if self._settings.ollama_think:
                events.extend(self._checked_reasoning(reasoning, state))

        content = msg.content if isinstance(msg.content, str) else ""
        if content:
            active = True
            if self._settings.ollama_think:
                events.extend(self._checked_reasoning("", state, finished=True))
                piece = content
            else:
                piece, orphan_close = state.think_filter.feed(content)
                if orphan_close:
                    events.extend(self._take_back_round(state))
            events.extend(self._show_or_hold(piece, state))

        if getattr(msg, "tool_call_chunks", None):
            active = True

        return events, active

    def _handle_updates(
        self, data: dict[str, Any], state: _TurnState
    ) -> tuple[list[ChatEvent], bool]:
        events: list[ChatEvent] = []
        active = False
        for node_name, node_update in data.items():
            if not isinstance(node_update, dict):
                continue
            node_msgs = node_update.get("messages") or []
            if node_name == "agent":
                events.extend(self._handle_agent_update(node_msgs, state))
            elif node_name == "tools":
                tool_events, has_results = self._handle_tools_update(node_msgs, state)
                events.extend(tool_events)
                active = active or has_results
        return events, active

    def _handle_agent_update(
        self, node_msgs: list[Any], state: _TurnState
    ) -> list[ChatEvent]:
        events = self._flush_tokens(state)
        state.last_msg_id = None
        for ai_msg in node_msgs:
            if not isinstance(ai_msg, AIMessage):
                continue
            if not ai_msg.tool_calls:
                # Fallback answers returned directly by the graph node are not streamed as chunks.
                if not "".join(state.tokens[state.round_token_start :]).strip():
                    content = ai_msg.content if isinstance(ai_msg.content, str) else ""
                    text = content if self._settings.ollama_think else visible_text(content)
                    if text.strip():
                        events.extend(self._emit_token_text(text, state))
                continue
            state.rounds_after_human += 1
            if state.rounds_after_human > MAX_TOOL_ROUNDS:
                continue
            for tc in ai_msg.tool_calls:
                tc_id = tc.get("id") or uuid4().hex
                tc_name = tc.get("name", "")
                tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                step = _step_dict(
                    step_id=tc_id,
                    tool=tc_name,
                    label=step_label(tc_name, tc_args, MARKETS[state.market]),
                    state="running",
                )
                idx = len(state.steps)
                state.steps.append(dict(step))
                state.pending_calls[tc_id] = (tc_name, dict(tc_args), idx)
                events.append(ChatEvent("step", dict(step)))
        return events

    def _handle_tools_update(
        self, node_msgs: list[Any], state: _TurnState
    ) -> tuple[list[ChatEvent], bool]:
        events: list[ChatEvent] = []
        has_results = False
        for tool_msg in node_msgs:
            if not isinstance(tool_msg, ToolMessage):
                continue
            has_results = True
            tc_id = tool_msg.tool_call_id
            raw_out = tool_msg.content if isinstance(tool_msg.content, str) else str(tool_msg.content)
            call_info = state.pending_calls.pop(tc_id, None)
            if call_info is not None:
                tc_name, tc_args, step_idx = call_info
            else:
                tc_name = tool_msg.name or ""
                tc_args = {}
                step_idx = -1

            if self._tool_observer is not None:
                self._tool_observer(tc_name, dict(tc_args), raw_out)

            is_err = getattr(tool_msg, "status", None) == "error"
            if is_err:
                step_state: Literal["done", "failed"] = "failed"
                source, as_of = None, None
            else:
                step_state = "done"
                state.note_country(raw_out)
                state.known |= figures_of(tc_name, raw_out)
                source, as_of = result_provenance(raw_out)
                _record_sources(state.sources, state.seen_sources, source, as_of)

            label = (
                state.steps[step_idx]["label"]
                if step_idx >= 0
                else step_label(tc_name, tc_args, MARKETS[state.market])
            )
            done_step = _step_dict(
                step_id=tc_id,
                tool=tc_name,
                label=label,
                state=step_state,
                source=source,
                as_of=as_of,
            )
            if step_idx >= 0:
                state.steps[step_idx] = dict(done_step)
            else:
                state.steps.append(dict(done_step))
            events.append(ChatEvent("step", dict(done_step)))

        if has_results:
            state.round_token_start = len(state.tokens)
            state.writing_emitted = False
            events.append(ChatEvent("status", {"phase": "thinking"}))
        return events, has_results

    def _save_assistant(
        self,
        req: TurnRequest,
        *,
        assistant_id: str,
        text: str,
        status: Literal["complete", "stopped", "failed"],
        steps: list[dict[str, Any]],
        sources: list[dict[str, Any]],
        accepted_at: float,
        cross_country: bool,
        uses_us: bool,
    ) -> MessageRecord:
        elapsed_ms = max(0, round((self._clock() - accepted_at) * 1000))
        return self._store.add_message(
            req.username,
            req.session_id,
            role="assistant",
            text=text,
            status=status,
            steps=steps,
            sources=sources,
            elapsed_ms=elapsed_ms,
            message_id=assistant_id,
            predictions=req.predictions,
            cross_country=cross_country,
            uses_us=uses_us,
        )
