"""LangGraph agent graph with a capped tool-calling loop."""

from collections.abc import Sequence
import logging
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
import ollama

from agent.prices import Figures, figures_of, states_unknown_figure

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 4
RECURSION_LIMIT = 2 * MAX_TOOL_ROUNDS + 4
MAX_RETRIES = 2

_MALFORMED_TOOL_CALL_ERROR = "expected element type <function> but have <parameter>"
_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"

RETRY_TOOL_INSTRUCTION = (
    "Your previous reply could not be used. If this question needs FinAiMine data, call one tool "
    "with valid formatting now (for a named company, look it up with find_securities first). "
    "If it is a general question that needs no data, answer it plainly now."
)
RETRY_NEXT_TOOL_INSTRUCTION = (
    "Your last tool call was not valid. Call the next tool you need with valid formatting now, "
    "using the symbol or code already found."
)
RETRY_ANSWER_INSTRUCTION = (
    "Your previous reply was blank. Answer the user's question plainly now using only what you "
    "already have, without calling a tool."
)
RETRY_FIGURE_INSTRUCTION = (
    "Your previous reply gave a price or a percentage that none of the lookups above returned. Answer again using only "
    "their figures, or look the stock up now. A `change` is an amount of money or points, never a percentage: the "
    "percentages are in the fields that end in _pct. If a lookup found nothing, say so and give no figure."
)
_ISO_DATE = re.compile(r"(?<![\w/.-])(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?![\w/-])")
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
FALLBACK_ANSWER = (
    "I couldn't work that one out. Try asking again with the stock's name or symbol."
)

class ThinkFilter:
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


def visible_text(text: str) -> str:
    """Return ``text`` with ``<think>...</think>`` spans and orphan ``</think>`` prefixes removed."""
    flt = ThinkFilter()
    shown, _orphan = flt.feed(text)
    return shown + flt.flush()


def _messages_since_last_human(messages: Sequence[BaseMessage]) -> Sequence[BaseMessage]:
    """Return messages emitted after the most recent human message."""
    last_human = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human = idx
    return messages[last_human + 1 :]


def _tool_rounds_since_last_human(messages: Sequence[BaseMessage]) -> int:
    """Count AI messages that requested tools since the most recent human message."""
    return sum(
        1
        for msg in _messages_since_last_human(messages)
        if isinstance(msg, AIMessage) and bool(msg.tool_calls)
    )


def _has_tool_results_since_last_human(messages: Sequence[BaseMessage]) -> bool:
    """Return True if any tool result arrived since the most recent human message."""
    return any(isinstance(msg, ToolMessage) for msg in _messages_since_last_human(messages))


def _is_made_up_figure(messages: Sequence[BaseMessage], reply: BaseMessage) -> bool:
    """Return True for an answer that states a price or percentage which no lookup of this turn returned."""
    if not isinstance(reply, AIMessage) or reply.tool_calls:
        return False
    question = next((str(msg.content) for msg in reversed(messages) if isinstance(msg, HumanMessage)), "")
    known = Figures()
    for msg in _messages_since_last_human(messages):
        if isinstance(msg, ToolMessage) and msg.status != "error":
            known |= figures_of(msg.name, str(msg.content))
    return states_unknown_figure(visible_text(reply.content if isinstance(reply.content, str) else ""), question, known)


def _retry_instruction(
    messages: Sequence[BaseMessage], *, tools_bound: bool, malformed_call: bool, made_up: bool
) -> str:
    """Pick the transient corrective instruction matching the current turn state."""
    if tools_bound and not _has_tool_results_since_last_human(messages):
        return RETRY_TOOL_INSTRUCTION
    if tools_bound and malformed_call:
        # It wanted more data: told to answer now, it would make the missing figures up.
        return RETRY_NEXT_TOOL_INSTRUCTION
    if made_up:
        return RETRY_FIGURE_INSTRUCTION
    return RETRY_ANSWER_INSTRUCTION


def _is_malformed_tool_call_error(exc: BaseException) -> bool:
    """Return True only for Ollama's qwen malformed XML tool-call parse error."""
    if not isinstance(exc, ollama.ResponseError):
        return False
    return _MALFORMED_TOOL_CALL_ERROR in (exc.error or str(exc))


def _is_unusable_reply(msg: BaseMessage) -> bool:
    """Return True for an AIMessage with no tool calls and no visible text."""
    if not isinstance(msg, AIMessage) or msg.tool_calls:
        return False
    content = msg.content if isinstance(msg.content, str) else ""
    return not visible_text(content).strip()


def with_written_dates(text: str) -> str:
    """``text`` with ``2027-01-01`` as ``1 Jan 2027``, the way an answer writes it. Times and links stay."""
    return _ISO_DATE.sub(lambda match: f"{int(match[3])} {_MONTHS[int(match[2]) - 1]} {match[1]}", text)


def _as_read_by_model(message: BaseMessage) -> BaseMessage:
    """A lookup's result with its dates as an answer writes them: the model copies dates, but rewrites them badly."""
    if isinstance(message, ToolMessage) and isinstance(message.content, str):
        return message.model_copy(update={"content": with_written_dates(message.content)})
    return message


def _attempt_messages(
    base_messages: list[BaseMessage],
    *,
    attempt: int,
    tools_bound: bool,
    malformed_call: bool,
    made_up: bool,
) -> list[BaseMessage]:
    """Return the prompt list for ``attempt`` without mutating ``base_messages``."""
    messages = [_as_read_by_model(message) for message in base_messages]
    if attempt == 0:
        return messages
    # Keep only one corrective instruction on retries so failed attempts never stack up.
    instruction = _retry_instruction(
        base_messages, tools_bound=tools_bound, malformed_call=malformed_call, made_up=made_up
    )
    return [*messages, HumanMessage(content=instruction)]


def _handle_retry_reason(reason: str, attempt: int) -> None:
    """Log each retry and the final fallback transition."""
    if attempt < MAX_RETRIES:
        logger.warning("Model reply unusable (%s); retrying (%d/%d)", reason, attempt + 1, MAX_RETRIES)
    else:
        logger.warning("Model reply still unusable (%s) after %d retries; using fallback", reason, MAX_RETRIES)


def _route_after_agent(state: MessagesState) -> Literal["tools", "__end__"]:
    """Route via ``tools_condition`` unless ``MAX_TOOL_ROUNDS`` has already been exceeded."""
    if _tool_rounds_since_last_human(state["messages"]) > MAX_TOOL_ROUNDS:
        return "__end__"
    return tools_condition(state)


def build_graph(model: BaseChatModel, tools: list[BaseTool]) -> CompiledStateGraph:
    """Build the assistant ``StateGraph`` over ``model`` and ``tools`` capped at ``MAX_TOOL_ROUNDS``."""
    bound_model = model.bind_tools(tools) if tools else model

    def _select_model(state: MessagesState) -> tuple[Any, bool]:
        tools_bound = bool(tools) and _tool_rounds_since_last_human(state["messages"]) < MAX_TOOL_ROUNDS
        return (bound_model if tools_bound else model), tools_bound

    def _call_model_sync(state: MessagesState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
        runnable, tools_bound = _select_model(state)
        base_messages = list(state["messages"])
        malformed_call = made_up = False
        for attempt in range(MAX_RETRIES + 1):
            call_messages = _attempt_messages(
                base_messages,
                attempt=attempt,
                tools_bound=tools_bound,
                malformed_call=malformed_call,
                made_up=made_up,
            )
            try:
                response = runnable.invoke(call_messages, config=config)
            except ollama.ResponseError as exc:
                if not _is_malformed_tool_call_error(exc):
                    raise
                malformed_call, made_up = True, False
                _handle_retry_reason("malformed tool call", attempt)
                continue
            made_up = bool(tools) and _is_made_up_figure(base_messages, response)
            if not made_up and not _is_unusable_reply(response):
                return {"messages": [response]}
            malformed_call = False
            _handle_retry_reason("figure no lookup returned" if made_up else "blank reply", attempt)
        return {"messages": [AIMessage(content=FALLBACK_ANSWER)]}

    async def _call_model_async(state: MessagesState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
        runnable, tools_bound = _select_model(state)
        base_messages = list(state["messages"])
        malformed_call = made_up = False
        for attempt in range(MAX_RETRIES + 1):
            call_messages = _attempt_messages(
                base_messages,
                attempt=attempt,
                tools_bound=tools_bound,
                malformed_call=malformed_call,
                made_up=made_up,
            )
            try:
                response = await runnable.ainvoke(call_messages, config=config)
            except ollama.ResponseError as exc:
                if not _is_malformed_tool_call_error(exc):
                    raise
                malformed_call, made_up = True, False
                _handle_retry_reason("malformed tool call", attempt)
                continue
            made_up = bool(tools) and _is_made_up_figure(base_messages, response)
            if not made_up and not _is_unusable_reply(response):
                return {"messages": [response]}
            malformed_call = False
            _handle_retry_reason("figure no lookup returned" if made_up else "blank reply", attempt)
        return {"messages": [AIMessage(content=FALLBACK_ANSWER)]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", RunnableLambda(_call_model_sync, afunc=_call_model_async))
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", _route_after_agent)
    graph.add_edge("tools", "agent")
    return graph.compile().with_config({"recursion_limit": RECURSION_LIMIT})
