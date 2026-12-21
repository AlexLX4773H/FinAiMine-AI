"""Test doubles for chat models and LangGraph streaming."""

import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
import json
import re
import time
from typing import Any, NamedTuple

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel, generate_from_stream
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import PrivateAttr

_WORD_RE = re.compile(r"\S+\s*|\s+")


class RecordedCall(NamedTuple):
    """One model invocation captured by ``ScriptedChatModel``."""

    messages: list[BaseMessage]
    tools: list[str]


class _ScriptState:
    def __init__(self, responses: Sequence[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[RecordedCall] = []
        self.index = 0


def _tool_name(tool: Any) -> str:
    if isinstance(tool, BaseTool):
        return tool.name
    if isinstance(tool, dict):
        fn = tool.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return fn["name"]
        if isinstance(tool.get("name"), str):
            return tool["name"]
    return convert_to_openai_tool(tool)["function"]["name"]


class ScriptedChatModel(BaseChatModel):
    """Replays a list of AIMessages (content and/or tool_calls), streaming content word by word.

    ``bind_tools`` returns a bound view that shares the script and the call log. Every call is recorded
    with its input message list and the tool names bound for it (empty for an unbound call), so tests
    can assert what the model saw and whether it could call tools.
    """

    _state: _ScriptState = PrivateAttr()
    _bound_tools: tuple[str, ...] = PrivateAttr(default=())
    _chunk_delay_s: float = PrivateAttr(default=0.0)

    def __init__(
        self,
        responses: Sequence[Any] = (),
        *,
        chunk_delay_s: float = 0.0,
        _state: _ScriptState | None = None,
        _bound_tools: tuple[str, ...] = (),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._state = _state if _state is not None else _ScriptState(responses)
        self._bound_tools = tuple(_bound_tools)
        self._chunk_delay_s = chunk_delay_s

    @property
    def calls(self) -> list[RecordedCall]:
        """All recorded model calls shared across the root model and its bound views."""
        return self._state.calls

    @property
    def _llm_type(self) -> str:
        return "scripted-chat"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        names = tuple(_tool_name(tool) for tool in tools)
        return type(self)(
            chunk_delay_s=self._chunk_delay_s,
            _state=self._state,
            _bound_tools=names,
        )

    def _record_call(self, messages: Sequence[BaseMessage]) -> RecordedCall:
        return RecordedCall(list(messages), list(self._bound_tools))

    def _next_step(self, messages: list[BaseMessage]) -> Any:
        self._state.calls.append(self._record_call(messages))
        if self._state.index >= len(self._state.responses):
            raise IndexError("ScriptedChatModel ran out of scripted responses")
        step = self._state.responses[self._state.index]
        self._state.index += 1
        return step

    def _chunks_for(self, msg: AIMessage, call_num: int) -> list[ChatGenerationChunk]:
        chunks: list[ChatGenerationChunk] = []
        reasoning = msg.additional_kwargs.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            for part in _WORD_RE.findall(reasoning):
                chunks.append(
                    ChatGenerationChunk(
                        message=AIMessageChunk(
                            content="",
                            additional_kwargs={"reasoning_content": part},
                            id=msg.id,
                        )
                    )
                )

        content = msg.content if isinstance(msg.content, str) else ""
        for part in _WORD_RE.findall(content):
            chunks.append(ChatGenerationChunk(message=AIMessageChunk(content=part, id=msg.id)))

        if msg.tool_calls:
            tc_chunks = [
                tool_call_chunk(
                    name=tc["name"],
                    args=json.dumps(tc["args"]),
                    id=tc.get("id") or f"call_{call_num}_{idx}",
                    index=idx,
                )
                for idx, tc in enumerate(msg.tool_calls)
            ]
            chunks.append(
                ChatGenerationChunk(
                    message=AIMessageChunk(content="", tool_call_chunks=tc_chunks, id=msg.id)
                )
            )

        if not chunks:
            chunks.append(ChatGenerationChunk(message=AIMessageChunk(content="", id=msg.id)))
        return chunks

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        step = self._next_step(messages)
        if isinstance(step, BaseException):
            raise step
        call_num = len(self._state.calls)
        for chunk in self._chunks_for(step, call_num):
            if self._chunk_delay_s > 0:
                time.sleep(self._chunk_delay_s)
            yield chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        step = self._next_step(messages)
        if isinstance(step, BaseException):
            raise step
        call_num = len(self._state.calls)
        for chunk in self._chunks_for(step, call_num):
            await asyncio.sleep(self._chunk_delay_s)
            yield chunk

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return generate_from_stream(self._stream(messages, stop=stop, **kwargs))

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        chunks = [chunk async for chunk in self._astream(messages, stop=stop, **kwargs)]
        return generate_from_stream(iter(chunks))
