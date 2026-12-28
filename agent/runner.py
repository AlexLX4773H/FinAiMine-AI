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

from agent.gate import RunGate, Ticket
from agent.graph import MAX_TOOL_ROUNDS, build_graph
from agent.llm import ModelStatus
from agent.tools import ToolContext, make_tools, result_provenance, step_label
from config.settings import Settings
from core.auth import Role
from core.chat_store import ChatStore, MessageRecord
from core.chat_wire import message_wire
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

_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"


@dataclass(frozen=True)
class ChatEvent:
    """Typed stream event emitted by ``TurnRunner.run``."""

    name: Literal["accepted", "status", "step", "reasoning", "token", "title", "done", "error"]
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


ToolObserver = Callable[[str, dict, str], None]


@dataclass
class _TurnState:
    tokens: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    seen_sources: set[tuple[str, str | None]] = field(default_factory=set)
    pending_calls: dict[str, tuple[str, dict[str, Any], int]] = field(default_factory=dict)
    rounds_after_human: int = 0
    round_token_start: int = 0
    writing_emitted: bool = False
    think_filter: "_ThinkFilter" = field(default_factory=lambda: _ThinkFilter())
    producer: asyncio.Task[None] | None = None


class _ThinkFilter:
    """Stateful filter stripping ``<think>...</think>`` spans, including tags split across chunks."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> tuple[str, bool]:
        """Consume ``chunk`` and return ``(visible_text, orphan_close)``.

        When ``</think>`` arrives while not inside a think span (e.g. Qwen3 opened ``<think>``
        inside the prompt), any text gathered earlier in this call is discarded and ``orphan_close``
        is ``True`` so the caller can drop earlier text from the same model round.
        """
        self._buf += chunk
        out: list[str] = []
        orphan_close = False
        while self._buf:
            if not self._in_think:
                open_idx = self._buf.find(_OPEN_THINK)
                close_idx = self._buf.find(_CLOSE_THINK)
                if close_idx != -1 and (open_idx == -1 or close_idx < open_idx):
                    out.clear()
                    orphan_close = True
                    self._buf = self._buf[close_idx + len(_CLOSE_THINK) :]
                    continue
                if open_idx != -1:
                    if open_idx > 0:
                        out.append(self._buf[:open_idx])
                    self._buf = self._buf[open_idx + len(_OPEN_THINK) :]
                    self._in_think = True
                    continue
                tail_idx = self._buf.rfind("<")
                if tail_idx != -1:
                    tail = self._buf[tail_idx:]
                    if _OPEN_THINK.startswith(tail) or _CLOSE_THINK.startswith(tail):
                        if tail_idx > 0:
                            out.append(self._buf[:tail_idx])
                        self._buf = tail
                        break
                out.append(self._buf)
                self._buf = ""
                break

            idx = self._buf.find(_CLOSE_THINK)
            if idx != -1:
                self._buf = self._buf[idx + len(_CLOSE_THINK) :]
                self._in_think = False
                continue
            tail_idx = self._buf.rfind("<")
            if tail_idx != -1 and _CLOSE_THINK.startswith(self._buf[tail_idx:]):
                self._buf = self._buf[tail_idx:]
                break
            self._buf = ""
            break
        return "".join(out), orphan_close

    def flush(self) -> str:
        """Flush buffered text at a round/stream boundary, discarding any unclosed ``<think>``."""
        if self._in_think:
            self._buf = ""
            self._in_think = False
            return ""
        text = self._buf
        self._buf = ""
        return text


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


def _message_has_source(msg: MessageRecord, table: str) -> bool:
    for ref in msg.sources:
        if isinstance(ref, dict) and ref.get("table") == table:
            return True
    for step in msg.steps:
        if not isinstance(step, dict):
            continue
        src = step.get("source")
        if isinstance(src, str) and table in {part.strip() for part in src.split(",")}:
            return True
    return False


def _message_has_wiki(msg: MessageRecord) -> bool:
    if _message_has_source(msg, WIKI_SOURCE):
        return True
    return any(isinstance(step, dict) and step.get("tool") == "search_workspace_wiki" for step in msg.steps)


_PREDICTION_HISTORY_TABLES = (
    "gold_predictions",
    "gold_prediction_guesses",
    "gold_prediction_outcomes",
    "gold_prediction_backtests",
)


def _hidden_from_history(msg: MessageRecord, *, role: Role, predictions: bool) -> bool:
    if msg.role != "assistant":
        return False
    if not predictions and (
        any(_message_has_source(msg, table) for table in _PREDICTION_HISTORY_TABLES)
        or any(isinstance(step, dict) and step.get("tool") == "get_predictions" for step in msg.steps)
    ):
        return True
    if role == "viewer" and _message_has_wiki(msg):
        return True
    return False


def _build_history(
    store: ChatStore,
    username: str,
    session_id: str,
    exclude_message_id: str,
    *,
    role: Role,
    predictions: bool,
) -> list[BaseMessage]:
    prior = [
        m
        for m in store.messages(username, session_id)
        if m.id != exclude_message_id and not _hidden_from_history(m, role=role, predictions=predictions)
    ][-HISTORY_LIMIT:]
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
        messages.append(AIMessage(content=content))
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
        tool_context: Callable[[str, Role, bool], ToolContext],
        status_probe: Callable[[], Awaitable[ModelStatus]],
        clock: Callable[[], float] = time.monotonic,
        tool_observer: ToolObserver | None = None,
    ) -> None:
        self._store = store
        self._gate = gate
        self._settings = settings
        self._model_factory = model_factory
        self._tool_context = tool_context
        self._status_probe = status_probe
        self._clock = clock
        self._tool_observer = tool_observer

    async def run(self, req: TurnRequest, ticket: Ticket) -> AsyncIterator[ChatEvent]:
        """Execute one turn, yielding wire-ready ``ChatEvent``s and releasing claim/ticket on exit."""
        assistant_id = uuid4().hex
        accepted_at = self._clock()
        accepted_emitted = False
        saved_assistant = False
        state = _TurnState()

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

            async for event in self._execute_admitted(req, user_msg.id, state):
                yield event

            assistant_msg = self._save_assistant(
                req,
                assistant_id=assistant_id,
                text="".join(state.tokens),
                status="complete",
                steps=state.steps,
                sources=state.sources,
                accepted_at=accepted_at,
            )
            saved_assistant = True

            yield ChatEvent("done", {"message": message_wire(assistant_msg)})

        except (asyncio.CancelledError, GeneratorExit):
            if state.producer is not None:
                state.producer.cancel()
            if accepted_emitted and not saved_assistant:
                try:
                    self._save_assistant(
                        req,
                        assistant_id=assistant_id,
                        text="".join(state.tokens),
                        status="stopped",
                        steps=_finalize_unfinished_steps(state.steps),
                        sources=state.sources,
                        accepted_at=accepted_at,
                    )
                except Exception:
                    logger.exception("Failed to save stopped partial message for session %s", req.session_id)
            raise

        except Exception as exc:
            code, err_message = _error_for(exc)
            if code == "internal":
                logger.exception("Turn failed for session %s", req.session_id)
            partial_wire: dict[str, Any] | None = None
            if accepted_emitted and not saved_assistant:
                try:
                    failed_msg = self._save_assistant(
                        req,
                        assistant_id=assistant_id,
                        text="".join(state.tokens),
                        status="failed",
                        steps=_finalize_unfinished_steps(state.steps),
                        sources=state.sources,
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

            ctx = self._tool_context(req.username, req.role, req.predictions)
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
            )
            messages: list[BaseMessage] = [
                SystemMessage(
                    content=system_prompt(
                        req.context,
                        ctx.universe,
                        ctx.today,
                        role=req.role,
                        predictions=req.predictions,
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
        label = step_label("get_stock", prefetch_args)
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
        if self._settings.ollama_think:
            return []
        return self._emit_token_text(state.think_filter.flush(), state)

    def _handle_message_chunk(
        self, data: tuple[Any, dict[str, Any]], state: _TurnState
    ) -> tuple[list[ChatEvent], bool]:
        msg, meta = data
        if meta.get("langgraph_node") != "agent" or not isinstance(msg, AIMessage):
            return [], False

        events: list[ChatEvent] = []
        active = False

        reasoning = msg.additional_kwargs.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            active = True
            if self._settings.ollama_think:
                events.append(ChatEvent("reasoning", {"text": reasoning}))

        content = msg.content if isinstance(msg.content, str) else ""
        if content:
            active = True
            if self._settings.ollama_think:
                piece = content
            else:
                piece, orphan_close = state.think_filter.feed(content)
                if orphan_close:
                    del state.tokens[state.round_token_start :]
            events.extend(self._emit_token_text(piece, state))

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
        for ai_msg in node_msgs:
            if not isinstance(ai_msg, AIMessage) or not ai_msg.tool_calls:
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
                    label=step_label(tc_name, tc_args),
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
                source, as_of = result_provenance(raw_out)
                _record_sources(state.sources, state.seen_sources, source, as_of)

            label = state.steps[step_idx]["label"] if step_idx >= 0 else step_label(tc_name, tc_args)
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
        )
