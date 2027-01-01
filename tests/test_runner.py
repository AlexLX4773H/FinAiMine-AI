import asyncio
from collections.abc import Callable
from contextlib import aclosing
from dataclasses import replace
from datetime import date
import gc
import json
import logging
import time

import httpx
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.tool import tool_call
from langchain_core.outputs import ChatGenerationChunk
import ollama
import pytest

from agent.gate import RunGate
from agent.graph import FALLBACK_ANSWER, RETRY_ANSWER_INSTRUCTION, RETRY_TOOL_INSTRUCTION
from agent.llm import ModelStatus
from agent.runner import FOLLOW_UP_REMINDER, ChatEvent, TurnRequest, TurnRunner, _build_history, make_title
from agent.tools import ToolContext
from core.auth import Role
from core.chat_store import ChatStore
from core.state_store import StateStore
from core.universe import load_universe
from core.warehouse import Warehouse
from tests.fakes import ScriptedChatModel, ScriptedStep

TODAY = date(2026, 12, 9)


def _make_clock(start: float = 100.0):
    current = start

    def now() -> float:
        return current

    def advance(seconds: float) -> float:
        nonlocal current
        current += seconds
        return current

    return now, advance


def _make_runner(
    tmp_path,
    settings,
    wh_root,
    config_root,
    model_factory: Callable[[], ScriptedChatModel],
    *,
    loaded: bool = True,
    available: bool = True,
    clock: Callable[[], float] | None = None,
    tool_observer=None,
    gate: RunGate | None = None,
):
    store = ChatStore(tmp_path / "chat.db")
    state_store = StateStore(tmp_path / "user_state.db")
    wh = Warehouse(wh_root)
    uni = load_universe(config_root, wh)
    run_gate = gate or RunGate(
        max_concurrent=settings.chat_max_concurrent_runs,
        max_queue=settings.chat_max_queue,
    )

    def build_ctx(username: str, role: Role, predictions: bool, *, market="IN", us_access=False) -> ToolContext:
        return ToolContext(
            warehouse=wh,
            universe=uni,
            settings=settings,
            state_store=state_store,
            username=username,
            today=TODAY,
            role=role,
            predictions=predictions,
        )

    async def probe() -> ModelStatus:
        return ModelStatus(
            provider=settings.llm_provider,
            model=settings.ollama_model,
            available=available,
            loaded=loaded,
        )

    runner = TurnRunner(
        store=store,
        gate=run_gate,
        settings=settings,
        model_factory=model_factory,
        tool_context=build_ctx,
        status_probe=probe,
        clock=clock if clock is not None else _make_clock()[0],
        tool_observer=tool_observer,
    )
    return runner, store, run_gate


async def _collect_turn(
    runner: TurnRunner,
    gate: RunGate,
    username: str,
    session_id: str,
    text: str,
    context: dict | None = None,
    *,
    role: Role = "reader",
    predictions: bool = True,
) -> list[ChatEvent]:
    assert gate.claim_session(session_id) is True
    ticket = gate.try_join()
    assert ticket is not None
    req = TurnRequest(
        username=username,
        session_id=session_id,
        text=text,
        context=context,
        role=role,
        predictions=predictions,
    )
    return [ev async for ev in runner.run(req, ticket)]


def _assert_ends_with_single_done_or_error(events: list[ChatEvent]) -> None:
    terminal = [ev for ev in events if ev.name in ("done", "error")]
    assert len(terminal) == 1
    assert events[-1].name in ("done", "error")


def _assert_gate_clear(gate: RunGate, session_id: str) -> None:
    assert session_id not in gate._sessions
    assert gate._active == set()
    assert list(gate._waiting) == []
    assert gate.claim_session(session_id) is True
    gate.release_session(session_id)
    ticket = gate.try_join()
    assert ticket is not None
    ticket.release()


def test_event_order_for_a_tool_answer(tmp_path, settings, wh_root, config_root):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="call_rel")],
            ),
            AIMessage(content="RELIANCE closed at ₹2,936.25."),
        ]
    )
    clock, advance = _make_clock()
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake, clock=clock)
    sess = store.create_session("alice", None)

    async def run() -> list[ChatEvent]:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None
        out: list[ChatEvent] = []
        async for ev in runner.run(
            TurnRequest("alice", sess.id, "How did RELIANCE close?", None, role="reader", predictions=True),
            ticket,
        ):
            if ev.name == "accepted":
                advance(1.25)
            out.append(ev)
        return out

    events = asyncio.run(run())
    _assert_ends_with_single_done_or_error(events)

    summary = [
        (ev.name, ev.data.get("phase") or ev.data.get("state"))
        if ev.name in ("status", "step")
        else ev.name
        for ev in events
    ]
    first_token = summary.index("token")
    last_token = len(summary) - 1 - summary[::-1].index("token")
    assert summary[:first_token] == [
        "accepted",
        "title",
        ("status", "thinking"),
        ("step", "running"),
        ("step", "done"),
        ("status", "thinking"),
        ("status", "writing"),
    ]
    assert all(item == "token" for item in summary[first_token : last_token + 1])
    assert summary[last_token + 1 :] == ["done"]

    step_running = next(ev.data for ev in events if ev.name == "step" and ev.data["state"] == "running")
    step_done = next(ev.data for ev in events if ev.name == "step" and ev.data["state"] == "done")
    assert step_running == {
        "id": "call_rel",
        "tool": "get_stock",
        "label": "Reading RELIANCE",
        "state": "running",
        "source": None,
        "as_of": None,
    }
    assert step_done["id"] == "call_rel"
    assert step_done["state"] == "done"
    assert step_done["source"] == (
        "gold_stock_features,gold_sentiment_agg,gold_predictions,"
        "silver_fundamentals,gold_prediction_guesses"
    )
    assert step_done["as_of"] == "2026-12-09"

    done_msg = events[-1].data["message"]
    assert done_msg["elapsed_ms"] == 1250
    assert done_msg["created_at"].endswith("+05:30")
    assert events[0].data["user_message"]["created_at"].endswith("+05:30")
    assert events[0].data["assistant_message_id"] == done_msg["id"]


def test_stored_text_equals_streamed_tokens(tmp_path, settings, wh_root, config_root):
    fake = ScriptedChatModel([AIMessage(content="First line.\n\nSecond line with ₹1,234.50.")])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Say hello"))
    _assert_ends_with_single_done_or_error(events)

    token_text = "".join(ev.data["text"] for ev in events if ev.name == "token")
    stored = store.messages("alice", sess.id)
    assert len(stored) == 2
    assert stored[1].role == "assistant"
    assert stored[1].status == "complete"
    assert stored[1].text == token_text == "First line.\n\nSecond line with ₹1,234.50."
    assert events[-1].data["message"]["text"] == token_text


def test_text_before_a_tool_call_is_separated_from_the_answer_that_follows(tmp_path, settings, wh_root, config_root):
    """Found live: "...let me check whether AAPL is tracked here." and the answer ran together as "here.AAPL"."""
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="Let me check that.",
                tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="c1")],
            ),
            AIMessage(content="RELIANCE closed at a tracked price."),
        ]
    )
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Check RELIANCE"))
    _assert_ends_with_single_done_or_error(events)

    expected = "Let me check that.\n\nRELIANCE closed at a tracked price."
    assert "".join(ev.data["text"] for ev in events if ev.name == "token") == expected
    assert store.messages("alice", sess.id)[1].text == expected
    assert events[-1].data["message"]["text"] == expected


def test_sources_are_deduplicated_in_first_seen_order(tmp_path, settings, wh_root, config_root):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="c1")],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    tool_call(name="get_price_history", args={"symbol": "RELIANCE", "period": "1y"}, id="c2"),
                    tool_call(name="get_news", args={"symbols": ["RELIANCE"]}, id="c3"),
                    tool_call(name="get_stock", args={"symbol": "AAPL"}, id="c4"),  # untracked -> source None
                    tool_call(name="missing_tool", args={}, id="c5"),  # failed step -> ignored
                ],
            ),
            AIMessage(content="Summary complete."),
        ]
    )
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Full check"))
    _assert_ends_with_single_done_or_error(events)

    expected_sources = [
        {"table": "gold_stock_features", "as_of": "2026-12-09"},
        {"table": "gold_sentiment_agg", "as_of": "2026-12-09"},
        {"table": "gold_predictions", "as_of": "2026-12-09"},
        {"table": "silver_fundamentals", "as_of": "2026-12-09"},
        {"table": "gold_prediction_guesses", "as_of": "2026-12-09"},
        {"table": "silver_news", "as_of": "2026-12-09"},
    ]
    done_msg = events[-1].data["message"]
    assert done_msg["sources"] == expected_sources
    stored = store.messages("alice", sess.id)[1]
    assert stored.sources == expected_sources

    step_states = {s["id"]: s["state"] for s in stored.steps}
    assert step_states == {"c1": "done", "c2": "done", "c3": "done", "c4": "done", "c5": "failed"}


def test_loading_model_status_when_not_loaded(tmp_path, settings, wh_root, config_root):
    fake = ScriptedChatModel([AIMessage(content="Loaded now.")])
    runner, store, gate = _make_runner(
        tmp_path, settings, wh_root, config_root, lambda: fake, loaded=False, available=True
    )
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Ping"))
    _assert_ends_with_single_done_or_error(events)

    phases = [ev.data["phase"] for ev in events if ev.name == "status"]
    assert phases == ["loading_model", "writing"]


def test_cold_model_skips_thinking_when_first_item_is_a_token(tmp_path, settings, wh_root, config_root):
    chunk_gate = asyncio.Event()
    model_called = asyncio.Event()
    fake = ScriptedChatModel(
        [AIMessage(content="Loaded now.")],
        gate=chunk_gate,
        started=model_called,
    )
    runner, store, gate = _make_runner(
        tmp_path, settings, wh_root, config_root, lambda: fake, loaded=False, available=True
    )
    sess = store.create_session("alice", None)

    async def scenario() -> list[ChatEvent]:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None
        seen: list[ChatEvent] = []

        async def consume() -> None:
            async for ev in runner.run(
                TurnRequest("alice", sess.id, "Ping", None, role="reader", predictions=True), ticket
            ):
                seen.append(ev)

        task = asyncio.create_task(consume())
        await asyncio.wait_for(model_called.wait(), 5)
        await asyncio.sleep(0.02)

        assert [ev.data["phase"] for ev in seen if ev.name == "status"] == ["loading_model"]
        assert not any(ev.name == "token" for ev in seen)

        chunk_gate.set()
        await asyncio.wait_for(task, 5)
        return seen

    events = asyncio.run(scenario())
    _assert_ends_with_single_done_or_error(events)
    summary = [
        (ev.name, ev.data.get("phase")) if ev.name == "status" else ev.name
        for ev in events
    ]
    loading_idx = summary.index(("status", "loading_model"))
    writing_idx = summary.index(("status", "writing"))
    first_token_idx = summary.index("token")
    assert loading_idx < writing_idx < first_token_idx
    assert [ev.data["phase"] for ev in events if ev.name == "status"] == [
        "loading_model",
        "writing",
    ]


def test_cold_model_with_prefetch_keeps_loading_row_open_until_first_chunk(
    tmp_path, settings, wh_root, config_root
):
    chunk_gate = asyncio.Event()
    model_called = asyncio.Event()
    fake = ScriptedChatModel(
        [AIMessage(content="RELIANCE is at ₹2,936.25.")],
        gate=chunk_gate,
        started=model_called,
    )
    runner, store, gate = _make_runner(
        tmp_path, settings, wh_root, config_root, lambda: fake, loaded=False, available=True
    )
    ctx = {"kind": "stock", "symbol": "RELIANCE"}
    sess = store.create_session("alice", ctx)

    async def scenario() -> list[ChatEvent]:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None
        seen: list[ChatEvent] = []

        async def consume() -> None:
            async for ev in runner.run(
                TurnRequest("alice", sess.id, "How is it?", ctx, role="reader", predictions=True), ticket
            ):
                seen.append(ev)

        task = asyncio.create_task(consume())
        await asyncio.wait_for(model_called.wait(), 5)
        await asyncio.sleep(0.02)

        assert [ev.data["state"] for ev in seen if ev.name == "step"] == ["running", "done"]
        assert [ev.data["phase"] for ev in seen if ev.name == "status"] == ["loading_model"]
        assert seen[-1].name == "status" and seen[-1].data["phase"] == "loading_model"

        chunk_gate.set()
        await asyncio.wait_for(task, 5)
        return seen

    events = asyncio.run(scenario())
    _assert_ends_with_single_done_or_error(events)
    assert [ev.data["phase"] for ev in events if ev.name == "status"] == [
        "loading_model",
        "writing",
    ]
    prefetch_done_idx = next(i for i, ev in enumerate(events) if ev.name == "step" and ev.data["state"] == "done")
    loading_idx = next(i for i, ev in enumerate(events) if ev.name == "status" and ev.data["phase"] == "loading_model")
    writing_idx = next(i for i, ev in enumerate(events) if ev.name == "status" and ev.data["phase"] == "writing")
    first_token_idx = next(i for i, ev in enumerate(events) if ev.name == "token")
    assert prefetch_done_idx < loading_idx < writing_idx < first_token_idx
    assert any(isinstance(m, ToolMessage) and m.name == "get_stock" for m in fake.calls[0].messages)


def test_cold_model_skips_thinking_after_suppressed_think_span_before_token(
    tmp_path, settings, wh_root, config_root
):
    fake = _chunked_model(
        [AIMessage(content="")],
        {1: ["<think>plan</think>", "Loaded now."]},
    )
    runner, store, gate = _make_runner(
        tmp_path, settings, wh_root, config_root, lambda: fake, loaded=False, available=True
    )
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Ping"))
    _assert_ends_with_single_done_or_error(events)
    assert [ev.data["phase"] for ev in events if ev.name == "status"] == ["loading_model", "writing"]
    assert events[-1].data["message"]["text"] == "Loaded now."


def test_cold_model_tool_call_delays_thinking_until_first_chunk(tmp_path, settings, wh_root, config_root):
    chunk_gate = asyncio.Event()
    model_called = asyncio.Event()
    fake = ScriptedChatModel(
        [
            ScriptedStep(
                message=AIMessage(
                    content="",
                    tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="c1")],
                ),
                gate=chunk_gate,
                started=model_called,
            ),
            AIMessage(content="Checked."),
        ]
    )
    runner, store, gate = _make_runner(
        tmp_path, settings, wh_root, config_root, lambda: fake, loaded=False, available=True
    )
    sess = store.create_session("alice", None)

    async def scenario() -> list[ChatEvent]:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None
        seen: list[ChatEvent] = []

        async def consume() -> None:
            async for ev in runner.run(
                TurnRequest("alice", sess.id, "Check RELIANCE", None, role="reader", predictions=True), ticket
            ):
                seen.append(ev)

        task = asyncio.create_task(consume())
        await asyncio.wait_for(model_called.wait(), 5)
        await asyncio.sleep(0.02)
        assert [ev.data["phase"] for ev in seen if ev.name == "status"] == ["loading_model"]

        chunk_gate.set()
        await asyncio.wait_for(task, 5)
        return seen

    events = asyncio.run(scenario())
    _assert_ends_with_single_done_or_error(events)
    assert [ev.data["phase"] for ev in events if ev.name == "status"] == [
        "loading_model",
        "thinking",
        "thinking",
        "writing",
    ]
    loading_idx = next(i for i, ev in enumerate(events) if ev.name == "status" and ev.data["phase"] == "loading_model")
    thinking_idx = next(i for i, ev in enumerate(events) if ev.name == "status" and ev.data["phase"] == "thinking")
    first_step_idx = next(i for i, ev in enumerate(events) if ev.name == "step")
    assert loading_idx < thinking_idx < first_step_idx


def test_stock_context_is_prefetched_as_a_step_and_seen_by_the_model(tmp_path, settings, wh_root, config_root):
    fake = ScriptedChatModel([AIMessage(content="RELIANCE is at ₹2,936.25.")])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    ctx = {"kind": "stock", "symbol": "reliance.ns"}
    sess = store.create_session("alice", ctx)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "How is it?", context=ctx))
    _assert_ends_with_single_done_or_error(events)

    # First step events come from the server prefetch before status(thinking).
    step_events = [ev for ev in events if ev.name == "step"]
    assert len(step_events) == 2
    assert step_events[0].data["state"] == "running"
    assert step_events[1].data["state"] == "done"
    assert step_events[0].data["id"] == step_events[1].data["id"]
    assert len(step_events[0].data["id"]) == 32
    assert step_events[1].data["tool"] == "get_stock"
    assert step_events[1].data["label"] == "Reading RELIANCE"
    assert step_events[1].data["as_of"] == "2026-12-09"

    first_thinking_idx = next(i for i, ev in enumerate(events) if ev.name == "status" and ev.data["phase"] == "thinking")
    second_step_idx = next(i for i, ev in enumerate(events) if ev.name == "step" and ev.data["state"] == "done")
    assert second_step_idx < first_thinking_idx

    # Model's first call already contains the matching AIMessage(tool_calls) + get_stock ToolMessage.
    recorded_msgs = fake.calls[0].messages
    tool_msgs = [m for m in recorded_msgs if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].name == "get_stock"
    assert tool_msgs[0].tool_call_id == step_events[0].data["id"]
    payload = json.loads(tool_msgs[0].content)
    assert payload["symbol"] == "RELIANCE"
    assert payload["close"] == 2936.25

    ai_prefetch = [m for m in recorded_msgs if isinstance(m, AIMessage) and m.tool_calls]
    assert len(ai_prefetch) == 1
    assert ai_prefetch[0].tool_calls[0]["id"] == step_events[0].data["id"]


def test_history_is_last_10_messages_cut_to_2000_with_steps_lines(tmp_path, settings, wh_root, config_root):
    fake = ScriptedChatModel([AIMessage(content="Follow-up answer.")])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    # Seed 12 prior messages (6 turns); only the last 10 should reach the model.
    long_text = "X" * 2500
    for idx in range(6):
        store.add_message("alice", sess.id, role="user", text=f"user-{idx}-{long_text}")
        steps = (
            [
                {
                    "id": f"s_{idx}",
                    "tool": "get_stock",
                    "label": "Reading RELIANCE",
                    "state": "done",
                    "source": "gold_stock_features",
                    "as_of": "2026-12-09",
                }
            ]
            if idx == 5
            else []
        )
        store.add_message("alice", sess.id, role="assistant", text=f"assistant-{idx}-{long_text}", steps=steps)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Latest question?"))
    _assert_ends_with_single_done_or_error(events)

    sent = fake.calls[0].messages
    # System + 10 prior messages + current HumanMessage = 12 messages
    assert len(sent) == 12
    history = sent[1:-1]
    assert len(history) == 10
    assert isinstance(history[0], HumanMessage)
    assert history[0].content.startswith("user-1-")
    assert len(history[0].content) == 2000

    last_hist_assistant = history[-1]
    assert isinstance(last_hist_assistant, AIMessage)
    assert last_hist_assistant.content.startswith("assistant-5-")
    assert last_hist_assistant.content.endswith("\nSteps: Reading RELIANCE")
    body_before_steps, steps_line = last_hist_assistant.content.rsplit("\n", 1)
    assert len(body_before_steps) == 2000
    assert steps_line == "Steps: Reading RELIANCE"

    assert isinstance(sent[-1], HumanMessage)
    assert sent[-1].content == f"Latest question?\n\n{FOLLOW_UP_REMINDER}"
    assert "never copy any number from earlier replies" in FOLLOW_UP_REMINDER
    # The reminder is for the model only: what is stored (and replayed next turn) is what the user typed.
    assert store.messages("alice", sess.id)[-2].text == "Latest question?"


def test_the_first_question_of_a_chat_carries_no_follow_up_reminder(tmp_path, settings, wh_root, config_root):
    """Found live: after a RELIANCE answer, "And TCS?" got a made-up TCS table and no tool call about half
    the time; a short reminder on follow-ups, and a closing rule in the system prompt, made the model look
    the data up in 20 of 20 samples (9 of 20 without)."""
    fake = ScriptedChatModel([AIMessage(content="Hello.")])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Say hello"))
    _assert_ends_with_single_done_or_error(events)

    sent = fake.calls[0].messages
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage]
    assert sent[-1].content == "Say hello"


def test_think_tags_never_reach_tokens_or_the_store(tmp_path, settings, wh_root, config_root):
    # ScriptedChatModel splits on whitespace, so a subclass returns the tags cut across chunks.
    class _SplitThinkFake(ScriptedChatModel):
        def _chunks_for(self, msg, call_num):
            return [
                ChatGenerationChunk(message=AIMessageChunk(content="<thi", additional_kwargs={"reasoning_content": "secret"})),
                ChatGenerationChunk(message=AIMessageChunk(content="nk>plan</th")),
                ChatGenerationChunk(message=AIMessageChunk(content="ink>Answer")),
                ChatGenerationChunk(message=AIMessageChunk(content="")),
            ]

    split_fake = _SplitThinkFake([AIMessage(content="")])
    assert settings.ollama_think is False
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: split_fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Question?"))
    _assert_ends_with_single_done_or_error(events)

    assert not any(ev.name == "reasoning" for ev in events)
    tokens = [ev.data["text"] for ev in events if ev.name == "token"]
    assert "".join(tokens) == "Answer"
    assert store.messages("alice", sess.id)[1].text == "Answer"


def _chunked_model(
    responses: list[object],
    chunks_by_call: dict[int, list[str]],
    **kwargs,
) -> ScriptedChatModel:
    class _ChunkedModel(ScriptedChatModel):
        def _chunks_for(self, msg, call_num):
            parts = chunks_by_call.get(call_num)
            if parts is None:
                return super()._chunks_for(msg, call_num)
            return [ChatGenerationChunk(message=AIMessageChunk(content=p, id=msg.id)) for p in parts]

    return _ChunkedModel(responses, **kwargs)


def test_orphan_close_think_drops_earlier_reasoning_and_matches_normal_whitespace(
    tmp_path, settings, wh_root, config_root
):
    orphan_fake = _chunked_model(
        [AIMessage(content="")],
        {1: ["Reasoning line one.\n", "More reasoning</th", "ink>\n\nThe answer."]},
    )
    normal_fake = _chunked_model(
        [AIMessage(content="")],
        {1: ["<think>Reasoning line one.\n", "More reasoning</th", "ink>\n\nThe answer."]},
    )

    runner1, store1, gate1 = _make_runner(tmp_path / "orphan", settings, wh_root, config_root, lambda: orphan_fake)
    sess1 = store1.create_session("alice", None)
    events1 = asyncio.run(_collect_turn(runner1, gate1, "alice", sess1.id, "Question?"))
    _assert_ends_with_single_done_or_error(events1)

    runner2, store2, gate2 = _make_runner(tmp_path / "normal", settings, wh_root, config_root, lambda: normal_fake)
    sess2 = store2.create_session("alice", None)
    events2 = asyncio.run(_collect_turn(runner2, gate2, "alice", sess2.id, "Question?"))
    _assert_ends_with_single_done_or_error(events2)

    expected = "\n\nThe answer."
    assert store1.messages("alice", sess1.id)[1].text == expected
    assert events1[-1].name == "done"
    assert events1[-1].data["message"]["text"] == expected
    assert store2.messages("alice", sess2.id)[1].text == expected


def test_orphan_close_think_in_second_round_keeps_first_round_text(
    tmp_path, settings, wh_root, config_root
):
    for idx, round_two_tail in enumerate(("ink>\n\nRELIANCE closed at ₹2,936.25.", "ink>RELIANCE closed at ₹2,936.25.")):
        fake = _chunked_model(
            [
                AIMessage(
                    content="Let me check RELIANCE.",
                    tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id=f"c_{idx}")],
                ),
                AIMessage(content=""),
            ],
            {2: ["Round two reasoning.\n", "More</th", round_two_tail]},
        )
        runner, store, gate = _make_runner(tmp_path / f"r_{idx}", settings, wh_root, config_root, lambda f=fake: f)
        sess = store.create_session("alice", None)

        events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Check RELIANCE"))
        _assert_ends_with_single_done_or_error(events)

        expected = "Let me check RELIANCE.\n\nRELIANCE closed at ₹2,936.25."
        assert store.messages("alice", sess.id)[1].text == expected
        assert events[-1].name == "done"
        assert events[-1].data["message"]["text"] == expected
        assert [ev for ev in events if ev.name == "status" and ev.data["phase"] == "writing"] != []
        assert sum(1 for ev in events if ev.name == "status" and ev.data["phase"] == "writing") == 2


def test_normal_think_span_still_works_with_orphan_close_support(
    tmp_path, settings, wh_root, config_root
):
    fake = _chunked_model(
        [AIMessage(content="")],
        {1: ["Before ", "<thi", "nk>hidden</th", "ink>", "\n\nAfter."]},
    )
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Question?"))
    _assert_ends_with_single_done_or_error(events)

    assert not any(ev.name == "reasoning" for ev in events)
    assert "".join(ev.data["text"] for ev in events if ev.name == "token") == "Before \n\nAfter."
    assert store.messages("alice", sess.id)[1].text == "Before \n\nAfter."
    assert events[-1].data["message"]["text"] == "Before \n\nAfter."


def test_stopped_and_failed_turns_after_orphan_close_save_only_post_close_text(
    tmp_path, settings, wh_root, config_root
):
    chunks = ["Reasoning before</th", "ink>\n\nPost-close ", "part one ", "never sent"]
    hold = asyncio.Event()
    held_after_three = asyncio.Event()
    stop_fake = _chunked_model(
        [ScriptedStep(message=AIMessage(content=""), gate=hold, started=held_after_three, hold_after_chunks=3)],
        {1: chunks},
    )
    runner_stop, store_stop, gate_stop = _make_runner(
        tmp_path / "stop", settings, wh_root, config_root, lambda: stop_fake
    )
    sess_stop = store_stop.create_session("alice", None)

    async def stop_scenario() -> None:
        assert gate_stop.claim_session(sess_stop.id) is True
        ticket = gate_stop.try_join()
        assert ticket is not None
        seen_tokens: list[str] = []

        async def consume() -> None:
            async for ev in runner_stop.run(
                TurnRequest("alice", sess_stop.id, "Stop me", None, role="reader", predictions=True), ticket
            ):
                if ev.name == "token":
                    seen_tokens.append(ev.data["text"])

        task = asyncio.create_task(consume())
        await asyncio.wait_for(held_after_three.wait(), 5)
        while "part one " not in seen_tokens:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(stop_scenario())
    stopped_msgs = store_stop.messages("alice", sess_stop.id)
    assert stopped_msgs[1].status == "stopped"
    assert stopped_msgs[1].text == "\n\nPost-close part one "

    fail_fake = _chunked_model(
        [ScriptedStep(message=AIMessage(content=""), error=RuntimeError("boom"), error_after_chunks=3)],
        {1: chunks},
    )
    runner_fail, store_fail, gate_fail = _make_runner(
        tmp_path / "fail", settings, wh_root, config_root, lambda: fail_fake
    )
    sess_fail = store_fail.create_session("alice", None)
    fail_events = asyncio.run(_collect_turn(runner_fail, gate_fail, "alice", sess_fail.id, "Fail me"))
    _assert_ends_with_single_done_or_error(fail_events)
    assert fail_events[-1].name == "error"
    assert fail_events[-1].data["partial"]["status"] == "failed"
    assert fail_events[-1].data["partial"]["text"] == "\n\nPost-close part one "
    assert store_fail.messages("alice", sess_fail.id)[1].text == "\n\nPost-close part one "


def test_reasoning_events_only_when_ollama_think_is_true(tmp_path, settings, wh_root, config_root):
    think_settings = replace(settings, ollama_think=True)
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="Final answer.",
                additional_kwargs={"reasoning_content": "Step one thinking."},
            )
        ]
    )
    runner, store, gate = _make_runner(tmp_path, think_settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Think about it"))
    _assert_ends_with_single_done_or_error(events)

    reasoning = "".join(ev.data["text"] for ev in events if ev.name == "reasoning")
    tokens = "".join(ev.data["text"] for ev in events if ev.name == "token")
    assert reasoning == "Step one thinking."
    assert tokens == "Final answer."


def test_idle_timeout_fires_without_progress_but_not_while_tokens_flow(tmp_path, settings, wh_root, config_root):
    idle_settings = replace(settings, chat_idle_timeout_s=0.3, chat_run_timeout_s=5.0)

    # 1. Streaming a token every 0.1 s for ~2.0 s completes despite idle=0.3 s.
    slow_ok_fake = ScriptedChatModel(
        [AIMessage(content=" ".join(f"t{i}" for i in range(20)))],
        chunk_delay_s=0.1,
    )
    runner1, store1, gate1 = _make_runner(
        tmp_path / "ok", idle_settings, wh_root, config_root, lambda: slow_ok_fake
    )
    sess1 = store1.create_session("alice", None)
    events1 = asyncio.run(_collect_turn(runner1, gate1, "alice", sess1.id, "Slow stream"))
    _assert_ends_with_single_done_or_error(events1)
    assert events1[-1].name == "done"
    assert len([ev for ev in events1 if ev.name == "token"]) == 20

    # 2. Silent for 1.0 s triggers idle timeout after 0.3 s.
    silent_fake = ScriptedChatModel([AIMessage(content="Never arrives")], chunk_delay_s=1.0)
    runner2, store2, gate2 = _make_runner(
        tmp_path / "silent", idle_settings, wh_root, config_root, lambda: silent_fake
    )
    sess2 = store2.create_session("alice", None)
    events2 = asyncio.run(_collect_turn(runner2, gate2, "alice", sess2.id, "Silent turn"))
    _assert_ends_with_single_done_or_error(events2)
    assert events2[-1].name == "error"
    assert events2[-1].data["code"] == "timeout"
    assert events2[-1].data["message"] == "The answer took too long and was stopped."
    assert events2[-1].data["partial"]["status"] == "failed"
    assert events2[-1].data["partial"]["text"] == ""
    _assert_gate_clear(gate1, sess1.id)
    _assert_gate_clear(gate2, sess2.id)


def test_tool_observer_sees_every_tool_result(tmp_path, settings, wh_root, config_root):
    observed: list[tuple[str, dict, str]] = []
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_market_overview", args={}, id="ov_1")],
            ),
            AIMessage(content="Market overview checked."),
        ]
    )
    runner, store, gate = _make_runner(
        tmp_path,
        settings,
        wh_root,
        config_root,
        lambda: fake,
        tool_observer=lambda name, args, out: observed.append((name, args, out)),
    )
    ctx = {"kind": "stock", "symbol": "RELIANCE"}
    sess = store.create_session("alice", ctx)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Market & RELIANCE", context=ctx))
    _assert_ends_with_single_done_or_error(events)

    assert [name for name, _, _ in observed] == ["get_stock", "get_market_overview"]
    assert observed[0][1] == {"symbol": "RELIANCE"}
    assert json.loads(observed[0][2])["close"] == 2936.25
    assert observed[1][1] == {}
    assert "nifty" in json.loads(observed[1][2])


def test_title_only_on_the_first_message(tmp_path, settings, wh_root, config_root):
    calls = 0

    def factory():
        nonlocal calls
        calls += 1
        return ScriptedChatModel([AIMessage(content=f"Answer {calls}.")])

    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, factory)
    sess = store.create_session("alice", None)
    long_q = "How   did Reliance Industries perform   against Nifty 50 over the past twelve months in detail?"

    events1 = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, long_q))
    _assert_ends_with_single_done_or_error(events1)
    title_events1 = [ev for ev in events1 if ev.name == "title"]
    assert len(title_events1) == 1
    expected_title = make_title(long_q)
    assert len(expected_title) <= 61
    assert expected_title.endswith("…")
    assert "  " not in expected_title
    assert title_events1[0].data == {"title": expected_title}
    assert store.get_session("alice", sess.id).title == expected_title

    events2 = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Second question"))
    _assert_ends_with_single_done_or_error(events2)
    assert [ev for ev in events2 if ev.name == "title"] == []
    assert store.get_session("alice", sess.id).title == expected_title


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: httpx.ConnectError("connection refused", request=httpx.Request("POST", "http://ollama.local")),
        lambda: ollama.ResponseError("model not found", status_code=404),
        lambda: ConnectionRefusedError("refused"),
    ],
)
def test_model_unreachable_ends_with_model_unavailable_and_keeps_the_chat_usable(
    tmp_path, settings, wh_root, config_root, exc_factory
):
    bad_fake = ScriptedChatModel(
        [
            ScriptedStep(
                message=AIMessage(content="Partial before"),
                error=exc_factory(),
                error_after_chunks=1,
            )
        ]
    )
    good_fake = ScriptedChatModel([AIMessage(content="Recovered answer.")])
    models = iter([bad_fake, good_fake])

    runner, store, gate = _make_runner(
        tmp_path, settings, wh_root, config_root, lambda: next(models), available=False, loaded=False
    )
    sess = store.create_session("alice", None)

    events1 = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "First try"))
    _assert_ends_with_single_done_or_error(events1)
    assert [ev.name for ev in events1[:2]] == ["accepted", "title"]
    assert events1[1].data == {"title": "First try"}
    err = events1[-1]
    assert err.name == "error"
    assert err.data["code"] == "model_unavailable"
    assert (
        err.data["message"]
        == "The assistant's model isn't running, so this answer couldn't start. Try again when it's back."
    )
    assert err.data["partial"]["status"] == "failed"
    assert err.data["partial"]["text"] == "Partial "

    stored_after_err = store.messages("alice", sess.id)
    assert [m.role for m in stored_after_err] == ["user", "assistant"]
    assert stored_after_err[0].text == "First try"
    assert stored_after_err[1].status == "failed"
    assert stored_after_err[1].text == "Partial "
    assert store.get_session("alice", sess.id).title == "First try"

    # Session lock and queue slot are free, so a second turn succeeds without retitling.
    events2 = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Second try"))
    _assert_ends_with_single_done_or_error(events2)
    assert [ev for ev in events2 if ev.name == "title"] == []
    assert store.get_session("alice", sess.id).title == "First try"
    assert events2[-1].name == "done"
    assert events2[-1].data["message"]["text"] == "Recovered answer."
    assert len(store.messages("alice", sess.id)) == 4


def test_title_set_and_emitted_for_stopped_and_errored_first_turns_without_retitling(
    tmp_path, settings, wh_root, config_root
):
    gate_event = asyncio.Event()
    two_sent = asyncio.Event()
    stop_fake = ScriptedChatModel(
        [AIMessage(content="one two three four")],
        gate=gate_event,
        started=two_sent,
        hold_after_chunks=2,
    )
    follow_fake = ScriptedChatModel([AIMessage(content="Second answer.")])
    models = iter([stop_fake, follow_fake])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: next(models))

    # 1. Stopped first turn sets and emits title right after accepted; second turn does not retitle.
    sess_stopped = store.create_session("alice", None)
    q1 = "How did RELIANCE perform this year?"

    async def stop_scenario() -> list[ChatEvent]:
        assert gate.claim_session(sess_stopped.id) is True
        ticket = gate.try_join()
        assert ticket is not None
        seen: list[ChatEvent] = []

        async def consume() -> None:
            async for ev in runner.run(
                TurnRequest("alice", sess_stopped.id, q1, None, role="reader", predictions=True), ticket
            ):
                seen.append(ev)

        task = asyncio.create_task(consume())
        await asyncio.wait_for(two_sent.wait(), 5)
        while sum(1 for ev in seen if ev.name == "token") < 2:
            await asyncio.sleep(0)
        assert [ev.name for ev in seen[:2]] == ["accepted", "title"]
        assert seen[1].data == {"title": q1}
        assert store.get_session("alice", sess_stopped.id).title == q1

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return seen

    asyncio.run(stop_scenario())
    assert store.get_session("alice", sess_stopped.id).title == q1
    assert store.messages("alice", sess_stopped.id)[1].status == "stopped"

    events_follow = asyncio.run(_collect_turn(runner, gate, "alice", sess_stopped.id, "Which Nifty stocks gained?"))
    _assert_ends_with_single_done_or_error(events_follow)
    assert [ev for ev in events_follow if ev.name == "title"] == []
    assert store.get_session("alice", sess_stopped.id).title == q1

    # 2. Errored first turn sets and emits title right after accepted; second turn does not retitle.
    err_fake = ScriptedChatModel([RuntimeError("boom")])
    ok_fake = ScriptedChatModel([AIMessage(content="Recovered.")])
    err_models = iter([err_fake, ok_fake])
    err_runner, err_store, err_gate = _make_runner(
        tmp_path / "err", settings, wh_root, config_root, lambda: next(err_models)
    )
    sess_errored = err_store.create_session("alice", None)
    q_err = "Why did TCS fall?"

    err_events = asyncio.run(_collect_turn(err_runner, err_gate, "alice", sess_errored.id, q_err))
    _assert_ends_with_single_done_or_error(err_events)
    assert [ev.name for ev in err_events[:2]] == ["accepted", "title"]
    assert err_events[1].data == {"title": q_err}
    assert err_events[-1].name == "error"
    assert err_store.get_session("alice", sess_errored.id).title == q_err

    ok_events = asyncio.run(_collect_turn(err_runner, err_gate, "alice", sess_errored.id, "And INFY?"))
    _assert_ends_with_single_done_or_error(ok_events)
    assert [ev for ev in ok_events if ev.name == "title"] == []
    assert err_store.get_session("alice", sess_errored.id).title == q_err


def test_overall_timeout_stores_partial_as_failed(tmp_path, settings, wh_root, config_root):
    run_settings = replace(settings, chat_run_timeout_s=0.5, chat_idle_timeout_s=2.0)
    infinite_fake = ScriptedChatModel(
        [AIMessage(content=" ".join(f"w{i}" for i in range(60)))],
        chunk_delay_s=0.1,
    )
    runner, store, gate = _make_runner(
        tmp_path, run_settings, wh_root, config_root, lambda: infinite_fake, clock=time.monotonic
    )
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Stream forever"))
    _assert_ends_with_single_done_or_error(events)

    err = events[-1]
    assert err.name == "error"
    assert err.data["code"] == "timeout"
    assert err.data["message"] == "The answer took too long and was stopped."
    streamed = "".join(ev.data["text"] for ev in events if ev.name == "token")
    assert streamed != ""
    assert err.data["partial"]["status"] == "failed"
    assert err.data["partial"]["text"] == streamed

    stored = store.messages("alice", sess.id)
    assert stored[1].status == "failed"
    assert stored[1].text == streamed
    _assert_gate_clear(gate, sess.id)


def test_consumer_cancel_stores_stopped_partial_and_releases_everything(tmp_path, settings, wh_root, config_root):
    gate_event = asyncio.Event()
    three_sent = asyncio.Event()
    fake1 = ScriptedChatModel(
        [AIMessage(content="one two three four five")],
        gate=gate_event,
        started=three_sent,
        hold_after_chunks=3,
    )
    fake2 = ScriptedChatModel([AIMessage(content="Fresh turn.")])
    models = iter([fake1, fake2])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: next(models))
    sess = store.create_session("alice", None)

    async def scenario() -> None:
        assert gate.claim_session(sess.id) is True
        ticket1 = gate.try_join()
        assert ticket1 is not None
        seen_tokens: list[str] = []

        async def consume() -> None:
            req = TurnRequest("alice", sess.id, "Cancel me", None, role="reader", predictions=True)
            async for ev in runner.run(req, ticket1):
                if ev.name == "token":
                    seen_tokens.append(ev.data["text"])

        task = asyncio.create_task(consume())
        await three_sent.wait()
        # Allow the consumer task to receive the 3rd yielded token and enter the 4th chunk wait.
        while len(seen_tokens) < 3:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert seen_tokens == ["one ", "two ", "three "]
        msgs = store.messages("alice", sess.id)
        assert len(msgs) == 2
        assert msgs[1].role == "assistant"
        assert msgs[1].status == "stopped"
        assert msgs[1].text == "one two three "

        # Session claim and gate slot are both immediately free.
        assert gate.claim_session(sess.id) is True
        ticket2 = gate.try_join()
        assert ticket2 is not None
        assert [a async for a in ticket2.wait()] == []
        events2 = [
            ev
            async for ev in runner.run(
                TurnRequest("alice", sess.id, "After cancel", None, role="reader", predictions=True), ticket2
            )
        ]
        _assert_ends_with_single_done_or_error(events2)
        assert events2[-1].name == "done"
        _assert_gate_clear(gate, sess.id)

    asyncio.run(scenario())


def test_last_event_is_exactly_one_done_or_error(tmp_path, settings, wh_root, config_root, caplog):
    req = httpx.Request("POST", "http://ollama.local")
    scenarios = [
        ("direct", settings, [AIMessage(content="Direct answer.")], "done", None),
        (
            "tool",
            settings,
            [
                AIMessage(content="", tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="t1")]),
                AIMessage(content="With tool."),
            ],
            "done",
            None,
        ),
        ("unavailable", settings, [httpx.ConnectError("down", request=req)], "error", "model_unavailable"),
        ("timeout", replace(settings, chat_idle_timeout_s=0.1, chat_run_timeout_s=2.0), None, "error", "timeout"),
        ("internal", settings, [RuntimeError("unexpected failure")], "error", "internal"),
    ]

    with caplog.at_level(logging.ERROR):
        for idx, (label, cfg, responses, expected_event, expected_code) in enumerate(scenarios):
            fake = (
                ScriptedChatModel([AIMessage(content="slow")], chunk_delay_s=0.4)
                if responses is None
                else ScriptedChatModel(responses)
            )
            runner, store, gate = _make_runner(tmp_path / f"sc_{idx}", cfg, wh_root, config_root, lambda f=fake: f)
            sess = store.create_session("alice", None)
            events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, f"Scenario {label}"))
            _assert_ends_with_single_done_or_error(events)
            assert events[-1].name == expected_event, label
            if expected_code is not None:
                assert events[-1].data["code"] == expected_code, label
                assert events[-1].data["partial"]["status"] == "failed", label
                if expected_code == "internal":
                    assert events[-1].data["message"] == "Something went wrong. Try again."

    assert any(rec.exc_info is not None for rec in caplog.records)


def test_queued_status_emits_dropping_ahead_and_make_title_rules(tmp_path, settings, wh_root, config_root):
    assert make_title("   hello   world  ") == "hello world"
    assert make_title("a" * 65) == ("a" * 60) + "…"
    assert make_title("word " * 15) == ("word " * 12).rstrip() + "…"

    gate1 = asyncio.Event()
    started1 = asyncio.Event()
    gate2 = asyncio.Event()
    started2 = asyncio.Event()
    fake1 = ScriptedChatModel([AIMessage(content="First done.")], gate=gate1, started=started1)
    fake2 = ScriptedChatModel([AIMessage(content="Second done.")], gate=gate2, started=started2)
    fake3 = ScriptedChatModel([AIMessage(content="Third done.")])
    models = iter([fake1, fake2, fake3])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: next(models))
    sess1 = store.create_session("alice", None)
    sess2 = store.create_session("alice", None)
    sess3 = store.create_session("alice", None)

    async def scenario() -> None:
        q2 = asyncio.Event()
        q3_two = asyncio.Event()
        q3_one = asyncio.Event()

        async def drive(sess_id: str, text: str, ticket, on_event=None) -> list[ChatEvent]:
            out: list[ChatEvent] = []
            async for ev in runner.run(
                TurnRequest("alice", sess_id, text, None, role="reader", predictions=True), ticket
            ):
                out.append(ev)
                if on_event is not None:
                    on_event(ev)
            return out

        assert gate.claim_session(sess1.id) is True
        t1 = gate.try_join()
        assert t1 is not None
        task1 = asyncio.create_task(drive(sess1.id, "First", t1))
        await started1.wait()

        assert gate.claim_session(sess2.id) is True
        t2 = gate.try_join()
        assert t2 is not None
        task2 = asyncio.create_task(
            drive(
                sess2.id,
                "Second",
                t2,
                lambda ev: q2.set() if ev.name == "status" and ev.data.get("phase") == "queued" else None,
            )
        )
        await q2.wait()

        assert gate.claim_session(sess3.id) is True
        t3 = gate.try_join()
        assert t3 is not None

        def on_t3(ev: ChatEvent) -> None:
            if ev.name == "status" and ev.data.get("phase") == "queued":
                if ev.data.get("ahead") == 2:
                    q3_two.set()
                elif ev.data.get("ahead") == 1:
                    q3_one.set()

        task3 = asyncio.create_task(drive(sess3.id, "Third", t3, on_t3))
        await q3_two.wait()

        gate1.set()
        ev1 = await task1
        await started2.wait()
        await q3_one.wait()
        gate2.set()
        ev2, ev3 = await asyncio.gather(task2, task3)

        _assert_ends_with_single_done_or_error(ev1)
        _assert_ends_with_single_done_or_error(ev2)
        _assert_ends_with_single_done_or_error(ev3)

        queued2 = [ev.data for ev in ev2 if ev.name == "status" and ev.data["phase"] == "queued"]
        queued3 = [ev.data for ev in ev3 if ev.name == "status" and ev.data["phase"] == "queued"]
        assert queued2 == [{"phase": "queued", "ahead": 1}]
        assert queued3 == [{"phase": "queued", "ahead": 2}, {"phase": "queued", "ahead": 1}]

    asyncio.run(scenario())


def test_generator_exit_on_aclose_stores_stopped_partial_and_releases_everything(
    tmp_path, settings, wh_root, config_root
):
    fake = ScriptedChatModel([AIMessage(content="alpha beta gamma delta")])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    async def scenario() -> None:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None
        seen_tokens: list[str] = []
        async with aclosing(
            runner.run(TurnRequest("alice", sess.id, "Close early", None, role="reader", predictions=True), ticket)
        ) as stream:
            async for ev in stream:
                if ev.name == "token":
                    seen_tokens.append(ev.data["text"])
                    if len(seen_tokens) == 2:
                        break

        assert seen_tokens == ["alpha ", "beta "]
        msgs = store.messages("alice", sess.id)
        assert len(msgs) == 2
        assert msgs[1].status == "stopped"
        assert msgs[1].text == "alpha beta "
        assert gate.claim_session(sess.id) is True
        gate.release_session(sess.id)
        next_ticket = gate.try_join()
        assert next_ticket is not None
        assert [a async for a in next_ticket.wait()] == []
        next_ticket.release()
        _assert_gate_clear(gate, sess.id)

    asyncio.run(scenario())


def test_error_when_partial_store_fails_sends_null_partial(tmp_path, settings, wh_root, config_root):
    gate_event = asyncio.Event()
    started = asyncio.Event()
    fake = ScriptedChatModel(
        [ScriptedStep(message=AIMessage(content="part"), error=RuntimeError("boom"), gate=gate_event, started=started)]
    )
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    async def scenario() -> None:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None

        async def drive() -> list[ChatEvent]:
            return [
                ev
                async for ev in runner.run(
                    TurnRequest("alice", sess.id, "Delete mid-run", None, role="reader", predictions=True), ticket
                )
            ]

        task = asyncio.create_task(drive())
        await started.wait()
        store.delete_session("alice", sess.id)
        gate_event.set()
        events = await task

        _assert_ends_with_single_done_or_error(events)
        assert events[-1].name == "error"
        assert events[-1].data["code"] == "internal"
        assert events[-1].data["partial"] is None
        assert gate.claim_session(sess.id) is True
        gate.release_session(sess.id)

    asyncio.run(scenario())


def test_think_filter_handles_literal_less_than_multiple_blocks_and_unclosed_think(
    tmp_path, settings, wh_root, config_root
):
    class _ChunkedThinkFake(ScriptedChatModel):
        def _chunks_for(self, msg, call_num):
            parts = [
                "5 <",
                " 10 and <think>h1</think>mid",
                "<thi",
                "nk>h2</think>end<think>unclosed",
            ]
            return [ChatGenerationChunk(message=AIMessageChunk(content=p)) for p in parts]

    fake = _ChunkedThinkFake([AIMessage(content="")])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Compare numbers"))
    _assert_ends_with_single_done_or_error(events)
    tokens = "".join(ev.data["text"] for ev in events if ev.name == "token")
    assert tokens == "5 < 10 and midend"
    assert store.messages("alice", sess.id)[1].text == "5 < 10 and midend"


def test_bad_tool_call_ends_step_failed_and_untracked_tool_ends_done(
    tmp_path, settings, wh_root, config_root
):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    tool_call(name="does_not_exist", args={"symbol": "RELIANCE"}, id="bad_1"),
                    tool_call(name="get_stock", args={"symbol": "AAPL"}, id="untracked_1"),
                ],
            ),
            AIMessage(content="FinAiMine doesn't track AAPL."),
        ]
    )
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Check AAPL"))
    _assert_ends_with_single_done_or_error(events)

    done_steps = [ev.data for ev in events if ev.name == "step" and ev.data["state"] != "running"]
    assert done_steps == [
        {
            "id": "bad_1",
            "tool": "does_not_exist",
            "label": "Running does_not_exist",
            "state": "failed",
            "source": None,
            "as_of": None,
        },
        {
            "id": "untracked_1",
            "tool": "get_stock",
            "label": "Reading AAPL",
            "state": "done",
            "source": None,
            "as_of": None,
        },
    ]
    assert events[-1].data["message"]["steps"] == done_steps
    assert events[-1].data["message"]["sources"] == []


def test_slow_consumer_after_token_completes_when_model_already_finished(
    tmp_path, settings, wh_root, config_root
):
    idle_settings = replace(settings, chat_idle_timeout_s=0.3, chat_run_timeout_s=5.0)
    fake = ScriptedChatModel([AIMessage(content="alpha beta gamma")])
    runner, store, gate = _make_runner(tmp_path, idle_settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    async def scenario() -> list[ChatEvent]:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None
        events: list[ChatEvent] = []
        paused = False
        async for ev in runner.run(
            TurnRequest("alice", sess.id, "Slow reader", None, role="reader", predictions=True), ticket
        ):
            events.append(ev)
            if ev.name == "token" and not paused:
                paused = True
                await asyncio.sleep(0.5)
        return events

    events = asyncio.run(scenario())
    _assert_ends_with_single_done_or_error(events)
    assert events[-1].name == "done"
    stored = store.messages("alice", sess.id)
    assert stored[1].status == "complete"
    assert stored[1].text == "".join(ev.data["text"] for ev in events if ev.name == "token")
    _assert_gate_clear(gate, sess.id)


def test_silent_model_idle_timeout_stores_failed_partial_and_clears_gate(
    tmp_path, settings, wh_root, config_root
):
    idle_settings = replace(settings, chat_idle_timeout_s=0.3, chat_run_timeout_s=5.0)
    hold = asyncio.Event()
    fake = ScriptedChatModel([AIMessage(content="Never arrives")], gate=hold)
    runner, store, gate = _make_runner(tmp_path, idle_settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Silent model"))
    _assert_ends_with_single_done_or_error(events)
    assert events[-1].name == "error"
    assert events[-1].data["code"] == "timeout"
    assert events[-1].data["message"] == "The answer took too long and was stopped."
    assert events[-1].data["partial"]["status"] == "failed"
    stored = store.messages("alice", sess.id)
    assert stored[1].status == "failed"
    _assert_gate_clear(gate, sess.id)


def test_overall_timeout_while_consumer_paused_ends_timeout_and_clears_gate(
    tmp_path, settings, wh_root, config_root, caplog
):
    run_settings = replace(settings, chat_run_timeout_s=0.3, chat_idle_timeout_s=2.0)
    fake = ScriptedChatModel([AIMessage(content="one two three four")])
    runner, store, gate = _make_runner(
        tmp_path, run_settings, wh_root, config_root, lambda: fake, clock=time.monotonic
    )
    sess = store.create_session("alice", None)

    async def scenario() -> list[ChatEvent]:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None
        events: list[ChatEvent] = []
        paused = False
        async for ev in runner.run(
            TurnRequest("alice", sess.id, "Pause past overall", None, role="reader", predictions=True), ticket
        ):
            events.append(ev)
            if ev.name == "token" and not paused:
                paused = True
                await asyncio.sleep(0.5)
        return events

    with caplog.at_level(logging.ERROR, logger="asyncio"):
        events = asyncio.run(scenario())
        gc.collect()

    _assert_ends_with_single_done_or_error(events)
    assert events[-1].name == "error"
    assert events[-1].data["code"] == "timeout"
    assert events[-1].data["message"] == "The answer took too long and was stopped."
    assert events[-1].data["partial"]["status"] == "failed"
    stored = store.messages("alice", sess.id)
    assert stored[1].status == "failed"
    _assert_gate_clear(gate, sess.id)
    destroyed = [
        rec.getMessage()
        for rec in caplog.records
        if "Task was destroyed but it is pending" in rec.getMessage()
    ]
    assert destroyed == []


def test_late_disconnect_after_done_does_not_duplicate_save_or_log_error(
    tmp_path, settings, wh_root, config_root, caplog
):
    fake = ScriptedChatModel([AIMessage(content="Complete answer.")])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    async def scenario() -> list[str]:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None
        seen: list[str] = []
        async with aclosing(
            runner.run(
                TurnRequest("alice", sess.id, "How did RELIANCE close?", None, role="reader", predictions=True),
                ticket,
            )
        ) as stream:
            async for ev in stream:
                seen.append(ev.name)
                if ev.name == "done":
                    break
        return seen

    with caplog.at_level(logging.ERROR):
        seen = asyncio.run(scenario())

    assert "done" in seen
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    msgs = store.messages("alice", sess.id)
    assert [(m.role, m.status) for m in msgs] == [("user", "complete"), ("assistant", "complete")]
    assert msgs[1].text == "Complete answer."
    assert store.get_session("alice", sess.id).title == "How did RELIANCE close?"
    _assert_gate_clear(gate, sess.id)


def test_early_disconnect_right_after_title_stores_stopped_and_keeps_title(
    tmp_path, settings, wh_root, config_root, caplog
):
    fake = ScriptedChatModel([AIMessage(content="Complete answer.")])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    async def scenario() -> list[str]:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None
        seen: list[str] = []
        async with aclosing(
            runner.run(
                TurnRequest("alice", sess.id, "How did RELIANCE close?", None, role="reader", predictions=True),
                ticket,
            )
        ) as stream:
            async for ev in stream:
                seen.append(ev.name)
                if ev.name == "title":
                    break
        return seen

    with caplog.at_level(logging.ERROR):
        seen = asyncio.run(scenario())

    assert seen == ["accepted", "title"]
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    msgs = store.messages("alice", sess.id)
    assert [(m.role, m.status) for m in msgs] == [("user", "complete"), ("assistant", "stopped")]
    assert store.get_session("alice", sess.id).title == "How did RELIANCE close?"
    _assert_gate_clear(gate, sess.id)


FORBIDDEN_PREDICTION_TERMS = (
    "predicted_return",
    "implied_close",
    "beats_baseline",
    "baseline_return",
    "direction_accuracy",
    "gold_predictions",
    "gold_prediction_guesses",
    "gold_prediction_outcomes",
    "gold_prediction_backtests",
    "beats_always_up",
    "always_up_pct",
    '"forecasts"',
)


def test_turn_request_requires_role_and_predictions():
    with pytest.raises(TypeError):
        TurnRequest("alice", "s1", "hi", None)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        TurnRequest("alice", "s1", "hi", None, role="viewer")  # type: ignore[call-arg]


def test_viewer_prefetch_and_tool_turn_hide_predictions_and_wiki(tmp_path, settings, wh_root, config_root):
    observed: list[tuple[str, dict, str]] = []
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_market_overview", args={}, id="ov_v")],
            ),
            AIMessage(content="Estimates are not available for this account."),
        ]
    )
    runner, store, gate = _make_runner(
        tmp_path,
        settings,
        wh_root,
        config_root,
        lambda: fake,
        tool_observer=lambda name, args, out: observed.append((name, args, out)),
    )
    ctx = {"kind": "stock", "symbol": "RELIANCE"}
    sess = store.create_session("val", ctx)

    events = asyncio.run(
        _collect_turn(
            runner,
            gate,
            "val",
            sess.id,
            "What is the forecast?",
            context=ctx,
            role="viewer",
            predictions=False,
        )
    )
    _assert_ends_with_single_done_or_error(events)

    # Bound tools omit wiki; system prompt omits wiki and model estimate rule.
    assert "search_workspace_wiki" not in fake.calls[0].tools
    sys_msg = fake.calls[0].messages[0].content
    assert "search_workspace_wiki" not in sys_msg
    assert "not available to this account" in sys_msg

    # Prefetch ToolMessage, observer outputs, step events, and stored sources all omit prediction data.
    prefetch_msgs = [m for m in fake.calls[0].messages if isinstance(m, ToolMessage)]
    assert len(prefetch_msgs) == 1
    assert "model" not in json.loads(prefetch_msgs[0].content)
    for term in FORBIDDEN_PREDICTION_TERMS:
        assert term not in prefetch_msgs[0].content

    assert [name for name, _, _ in observed] == ["get_stock", "get_market_overview"]
    for name, _, out in observed:
        assert "model" not in json.loads(out), name
        for term in FORBIDDEN_PREDICTION_TERMS:
            assert term not in out, (name, term)

    done_msg = events[-1].data["message"]
    assert all("gold_predictions" not in (s.get("source") or "") for s in done_msg["steps"])
    assert all(src["table"] != "gold_predictions" for src in done_msg["sources"])
    stored = store.messages("val", sess.id)[1]
    assert all("gold_predictions" not in (s.get("source") or "") for s in stored.steps)
    assert all(src["table"] != "gold_predictions" for src in stored.sources)


def test_build_history_filters_predictions_and_wiki_by_role_and_flag(tmp_path, settings, wh_root, config_root):
    store = ChatStore(tmp_path / "chat.db")
    sess = store.create_session("alex", None)

    store.add_message("alex", sess.id, role="user", text="q-plain")
    store.add_message(
        "alex",
        sess.id,
        role="assistant",
        text="a-plain",
        steps=[{"id": "1", "tool": "get_price_history", "label": "Reading RELIANCE prices", "state": "done",
                "source": "gold_stock_features", "as_of": "2026-12-09"}],
        sources=[{"table": "gold_stock_features", "as_of": "2026-12-09"}],
    )
    store.add_message("alex", sess.id, role="user", text="q-pred")
    store.add_message(
        "alex",
        sess.id,
        role="assistant",
        text="a-pred-secret",
        steps=[{"id": "2", "tool": "get_stock", "label": "Reading RELIANCE", "state": "done",
                "source": "gold_stock_features,gold_predictions", "as_of": "2026-12-09"}],
        sources=[
            {"table": "gold_stock_features", "as_of": "2026-12-09"},
            {"table": "gold_predictions", "as_of": "2026-12-09"},
        ],
    )
    store.add_message("alex", sess.id, role="user", text="q-wiki")
    store.add_message(
        "alex",
        sess.id,
        role="assistant",
        text="a-wiki-secret",
        predictions=False,
        steps=[{"id": "3", "tool": "search_workspace_wiki", "label": "Searching the FinAiMine Wiki", "state": "done",
                "source": "FinAiMine Wiki", "as_of": None}],
        sources=[{"table": "FinAiMine Wiki", "as_of": None}],
    )
    store.add_message("alex", sess.id, role="user", text="q-pred-step-only")
    store.add_message(
        "alex",
        sess.id,
        role="assistant",
        text="a-pred-step-only-secret",
        steps=[{"id": "4", "tool": "get_stock", "label": "Reading TCS", "state": "done",
                "source": "gold_stock_features,gold_predictions", "as_of": "2026-12-09"}],
        sources=[],
    )
    store.add_message("alex", sess.id, role="user", text="q-wiki-step-only")
    store.add_message(
        "alex",
        sess.id,
        role="assistant",
        text="a-wiki-step-only-secret",
        predictions=False,
        steps=[{"id": "5", "tool": "search_workspace_wiki", "label": "Searching the FinAiMine Wiki", "state": "done",
                "source": None, "as_of": None}],
        sources=[],
    )
    current = store.add_message("alex", sess.id, role="user", text="follow-up")

    viewer_off = [m.content for m in _build_history(store, "alex", sess.id, current.id, role="viewer", predictions=False)]
    joined_viewer_off = "\n".join(viewer_off)
    assert "a-plain" in joined_viewer_off
    assert "a-pred-secret" not in joined_viewer_off
    assert "a-pred-step-only-secret" not in joined_viewer_off
    assert "a-wiki-secret" not in joined_viewer_off
    assert "a-wiki-step-only-secret" not in joined_viewer_off

    viewer_on = [m.content for m in _build_history(store, "alex", sess.id, current.id, role="viewer", predictions=True)]
    joined_viewer_on = "\n".join(viewer_on)
    assert "a-plain" in joined_viewer_on
    assert "a-pred-secret" in joined_viewer_on
    assert "a-pred-step-only-secret" in joined_viewer_on
    assert "a-wiki-secret" not in joined_viewer_on
    assert "a-wiki-step-only-secret" not in joined_viewer_on

    reader_off = [m.content for m in _build_history(store, "alex", sess.id, current.id, role="reader", predictions=False)]
    joined_reader_off = "\n".join(reader_off)
    assert "a-plain" in joined_reader_off
    assert "a-pred-secret" not in joined_reader_off
    assert "a-pred-step-only-secret" not in joined_reader_off
    assert "a-wiki-secret" in joined_reader_off
    assert "a-wiki-step-only-secret" in joined_reader_off

    reader_on = [m.content for m in _build_history(store, "alex", sess.id, current.id, role="reader", predictions=True)]
    joined_reader_on = "\n".join(reader_on)
    assert "a-plain" in joined_reader_on
    assert "a-pred-secret" in joined_reader_on
    assert "a-pred-step-only-secret" in joined_reader_on
    assert "a-wiki-secret" in joined_reader_on
    assert "a-wiki-step-only-secret" in joined_reader_on


def test_build_history_filters_multi_horizon_prediction_turns(tmp_path):
    store = ChatStore(tmp_path / "chat.db")
    sess = store.create_session("alex", None)
    store.add_message("alex", sess.id, role="user", text="q-plain")
    store.add_message(
        "alex",
        sess.id,
        role="assistant",
        text="a-plain",
        steps=[{"id": "1", "tool": "get_price_history", "label": "Reading RELIANCE prices", "state": "done",
                "source": "gold_stock_features", "as_of": "2026-12-09"}],
        sources=[{"table": "gold_stock_features", "as_of": "2026-12-09"}],
    )
    store.add_message("alex", sess.id, role="user", text="q-multi-src")
    store.add_message(
        "alex",
        sess.id,
        role="assistant",
        text="a-multi-src-secret",
        steps=[{"id": "2", "tool": "get_stock", "label": "Reading RELIANCE", "state": "done",
                "source": "gold_stock_features,gold_prediction_guesses", "as_of": "2026-12-09"}],
        sources=[{"table": "gold_prediction_guesses", "as_of": "2026-12-09"}],
    )
    store.add_message("alex", sess.id, role="user", text="q-multi-step")
    store.add_message(
        "alex",
        sess.id,
        role="assistant",
        text="a-multi-step-secret",
        steps=[{"id": "3", "tool": "get_predictions", "label": "Reading RELIANCE 1M predictions", "state": "done",
                "source": None, "as_of": None}],
        sources=[],
    )
    current = store.add_message("alex", sess.id, role="user", text="follow-up")

    off = "\n".join(m.content for m in _build_history(store, "alex", sess.id, current.id, role="reader", predictions=False))
    assert "a-plain" in off
    assert "a-multi-src-secret" not in off
    assert "a-multi-step-secret" not in off

    on = "\n".join(m.content for m in _build_history(store, "alex", sess.id, current.id, role="reader", predictions=True))
    assert "a-plain" in on
    assert "a-multi-src-secret" in on
    assert "a-multi-step-secret" in on


def test_malformed_tool_call_error_retries_and_streams_tool_step_without_leaking_instruction(
    tmp_path, settings, wh_root, config_root
):
    malformed = ollama.ResponseError(
        '{"error":"expected element type <function> but have <parameter>"}',
        status_code=500,
    )
    turn1_fake = ScriptedChatModel(
        [
            malformed,
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="retry_tc")],
            ),
            AIMessage(content="RELIANCE closed at ₹2,936.25."),
        ]
    )
    turn2_fake = ScriptedChatModel([AIMessage(content="Second turn answer.")])
    models = iter([turn1_fake, turn2_fake])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: next(models))
    sess = store.create_session("alice", None)

    events1 = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "How big is Reliance?"))
    _assert_ends_with_single_done_or_error(events1)
    assert events1[-1].name == "done"
    token_text = "".join(ev.data["text"] for ev in events1 if ev.name == "token")
    assert token_text == "RELIANCE closed at ₹2,936.25."
    assert RETRY_TOOL_INSTRUCTION not in token_text
    assert [ev.data["state"] for ev in events1 if ev.name == "step"] == ["running", "done"]
    assert all(ev.data["id"] == "retry_tc" for ev in events1 if ev.name == "step")

    stored_after_1 = store.messages("alice", sess.id)
    assert [m.role for m in stored_after_1] == ["user", "assistant"]
    assert stored_after_1[1].status == "complete"
    assert stored_after_1[1].text == "RELIANCE closed at ₹2,936.25."
    assert all(RETRY_TOOL_INSTRUCTION not in m.text for m in stored_after_1)

    events2 = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Follow-up?"))
    _assert_ends_with_single_done_or_error(events2)
    assert events2[-1].name == "done"
    assert all(RETRY_TOOL_INSTRUCTION not in str(m.content) for m in turn2_fake.calls[0].messages)


def test_blank_then_success_and_unclosed_think_retry_stream_cleanly(
    tmp_path, settings, wh_root, config_root
):
    fake = ScriptedChatModel(
        [
            AIMessage(content=""),
            AIMessage(content="<think>unclosed plan"),
            AIMessage(content="Recovered cleanly."),
        ]
    )
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Explain delivery %"))
    _assert_ends_with_single_done_or_error(events)
    assert events[-1].name == "done"
    token_text = "".join(ev.data["text"] for ev in events if ev.name == "token")
    assert token_text == "Recovered cleanly."
    assert store.messages("alice", sess.id)[1].text == "Recovered cleanly."
    assert len(fake.calls) == 3


def test_blank_three_times_streams_and_saves_fallback_sentence(
    tmp_path, settings, wh_root, config_root
):
    fake = ScriptedChatModel(
        [
            AIMessage(content=""),
            AIMessage(content="<think>still thinking</think>"),
            AIMessage(content=""),
        ]
    )
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "How big is Infosys?"))
    _assert_ends_with_single_done_or_error(events)
    assert events[-1].name == "done"
    token_text = "".join(ev.data["text"] for ev in events if ev.name == "token")
    assert token_text == FALLBACK_ANSWER
    stored = store.messages("alice", sess.id)[1]
    assert stored.status == "complete"
    assert stored.text == FALLBACK_ANSWER
    assert events[-1].data["message"]["text"] == FALLBACK_ANSWER
    assert len(fake.calls) == 3
    assert RETRY_TOOL_INSTRUCTION not in token_text


def test_blank_after_tool_result_retries_and_fallback_keeps_completed_steps(
    tmp_path, settings, wh_root, config_root
):
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="c_rel")],
            ),
            AIMessage(content=""),
            AIMessage(content=""),
            AIMessage(content=""),
        ]
    )
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Check RELIANCE"))
    _assert_ends_with_single_done_or_error(events)
    assert events[-1].name == "done"
    assert "".join(ev.data["text"] for ev in events if ev.name == "token") == FALLBACK_ANSWER
    stored = store.messages("alice", sess.id)[1]
    assert stored.status == "complete"
    assert stored.text == FALLBACK_ANSWER
    assert len(stored.steps) == 1
    assert stored.steps[0]["state"] == "done"
    assert fake.calls[2].messages[-1].content == RETRY_ANSWER_INSTRUCTION
    assert fake.calls[3].messages[-1].content == RETRY_ANSWER_INSTRUCTION


def test_other_ollama_errors_are_not_retried(tmp_path, settings, wh_root, config_root):
    fake = ScriptedChatModel(
        [
            ollama.ResponseError("model not found", status_code=404),
            AIMessage(content="Should not run"),
        ]
    )
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Ping"))
    _assert_ends_with_single_done_or_error(events)
    assert events[-1].name == "error"
    assert events[-1].data["code"] == "model_unavailable"
    assert len(fake.calls) == 1


def test_cancel_during_retry_stops_cleanly(tmp_path, settings, wh_root, config_root):
    malformed = ollama.ResponseError(
        '{"error":"expected element type <function> but have <parameter>"}',
        status_code=500,
    )
    hold = asyncio.Event()
    retry_started = asyncio.Event()
    fake = ScriptedChatModel(
        [
            malformed,
            ScriptedStep(
                message=AIMessage(content="Never delivered"),
                gate=hold,
                started=retry_started,
            ),
        ]
    )
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    async def scenario() -> None:
        assert gate.claim_session(sess.id) is True
        ticket = gate.try_join()
        assert ticket is not None

        async def consume() -> None:
            async for _ev in runner.run(
                TurnRequest("alice", sess.id, "Cancel retry", None, role="reader", predictions=True),
                ticket,
            ):
                pass

        task = asyncio.create_task(consume())
        await asyncio.wait_for(retry_started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    stored = store.messages("alice", sess.id)
    assert stored[1].status == "stopped"
    assert len(fake.calls) == 2
    _assert_gate_clear(gate, sess.id)


def test_idle_timeout_fires_during_retry(tmp_path, settings, wh_root, config_root):
    idle_settings = replace(settings, chat_idle_timeout_s=0.3, chat_run_timeout_s=5.0)
    malformed = ollama.ResponseError(
        '{"error":"expected element type <function> but have <parameter>"}',
        status_code=500,
    )
    hold = asyncio.Event()
    fake = ScriptedChatModel([malformed, ScriptedStep(message=AIMessage(content="Late"), gate=hold)])
    runner, store, gate = _make_runner(tmp_path, idle_settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)

    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Stall retry"))
    _assert_ends_with_single_done_or_error(events)
    assert events[-1].name == "error"
    assert events[-1].data["code"] == "timeout"
    assert len(fake.calls) == 2
    _assert_gate_clear(gate, sess.id)


def test_a_made_up_price_is_never_shown_or_saved(tmp_path, settings, wh_root, config_root):
    fake = ScriptedChatModel([
        AIMessage(content="Reliance closed at ₹999.00 on 26 Dec 2026. It rose."),
        AIMessage(content="", tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="c1")]),
        AIMessage(content="It closed at ₹2,936.25."),
    ])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)
    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "And Reliance?"))
    _assert_ends_with_single_done_or_error(events)
    assert "999" not in "".join(ev.data["text"] for ev in events if ev.name == "token")
    assert store.messages("alice", sess.id)[1].text == "It closed at ₹2,936.25."


def test_a_wrong_percentage_is_never_shown_or_saved(tmp_path, settings, wh_root, config_root):
    right = "It closed at ₹2,936.25. It was up 1.25% on the day."
    fake = ScriptedChatModel([
        _lookup("RELIANCE"), AIMessage(content="It closed at ₹2,936.25. It was up 36.25% on the day."), AIMessage(content=right),
    ])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)
    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "And Reliance?"))
    assert "36.25%" not in "".join(str(ev.data) for ev in events if ev.name in ("token", "rewrite"))
    assert _shown(events) == store.messages("alice", sess.id)[1].text == right


def test_text_that_only_looks_like_a_price_is_shown_whole(tmp_path, settings, wh_root, config_root):
    text = "The market is closed on Sundays. If a stock is trading at ₹100, one share costs ₹100. Nothing is closed"
    runner, store, gate = _make_runner(
        tmp_path, settings, wh_root, config_root, lambda: ScriptedChatModel([AIMessage(content=text)])
    )
    sess = store.create_session("alice", None)
    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "When is the market open?"))
    tokens = [ev.data["text"] for ev in events if ev.name == "token"]
    assert "".join(tokens) == text == store.messages("alice", sess.id)[1].text
    assert len(tokens) > 3  # still streamed, sentence by sentence


def _shown(events: list[ChatEvent]) -> str:
    """What the reader has on the screen once every event but the last has arrived."""
    text = ""
    for event in events:
        if event.name == "token":
            text += event.data["text"]
        elif event.name == "rewrite":
            text = event.data["text"]
    return text


def _lookup(symbol: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[tool_call(name="get_stock", args={"symbol": symbol}, id=f"c-{symbol}")])


@pytest.mark.parametrize("context", [None, {"kind": "stock", "symbol": "TCS"}])
def test_a_failed_or_unrelated_lookup_does_not_let_a_price_through(tmp_path, settings, wh_root, config_root, context):
    script = [] if context else [_lookup("AAPL")]
    made_up = [AIMessage(content="Here you go. Apple closed at $197.57."), AIMessage(content="AAPL: $197.57")]
    fake = ScriptedChatModel([*script, *made_up, AIMessage(content="Apple isn't available.")])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)
    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "And Apple?", context))
    assert "197" not in "".join(str(ev.data) for ev in events if ev.name in ("token", "rewrite"))
    assert _shown(events) == store.messages("alice", sess.id)[1].text == "Apple isn't available."


@pytest.mark.parametrize("answers", [
    ["TCS closed at ₹999.", "TCS closed at ₹3,800."],
    ["A word first. TCS closed at ₹999.", "TCS: ₹999.00", "TCS closed at ₹3,800."],
    ["TCS closed at ₹999."] * 3,
])
def test_a_refused_answer_leaves_nothing_on_the_screen(tmp_path, settings, wh_root, config_root, answers):
    fake = ScriptedChatModel([_lookup("TCS"), *(AIMessage(content=text) for text in answers)])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)
    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "TCS?"))
    assert "999" not in "".join(str(ev.data) for ev in events if ev.name in ("token", "rewrite"))
    expected = answers[-1] if "999" not in answers[-1] else FALLBACK_ANSWER
    assert _shown(events) == store.messages("alice", sess.id)[1].text == expected


@pytest.mark.parametrize(("text", "after", "kept"), [
    ("Trading days exclude holidays and more", 3, "Trading days exclude "),
    ("A price is what you pay. TCS closed at ₹999.00 today", 10, "A price is what you pay. TCS "),  # "TCS" was already shown
])
def test_a_turn_that_ends_early_keeps_the_text_it_held_back(
    tmp_path, settings, wh_root, config_root, text, after, kept
):
    fake = ScriptedChatModel([
        ScriptedStep(message=AIMessage(content=text), error=TimeoutError(), error_after_chunks=after)
    ])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)
    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "Trading days?"))
    assert events[-1].data["partial"]["text"] == store.messages("alice", sess.id)[1].text == kept


def test_a_market_time_is_no_price(tmp_path, settings, wh_root, config_root):
    text = "The market closed at 3:30 p.m. on Monday."
    fake = ScriptedChatModel([AIMessage(content=text)])
    runner, store, gate = _make_runner(tmp_path, settings, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)
    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "When did the market close?"))
    assert _shown(events) == text and len(fake.calls) == 1


def test_reasoning_never_shows_a_made_up_price(tmp_path, settings, wh_root, config_root):
    thought = "The user asks about Apple. Apple closed at $197.57. I can't look it up"
    fake = ScriptedChatModel([AIMessage(content="Not available.", additional_kwargs={"reasoning_content": thought})])
    think = replace(settings, ollama_think=True)
    runner, store, gate = _make_runner(tmp_path, think, wh_root, config_root, lambda: fake)
    sess = store.create_session("alice", None)
    events = asyncio.run(_collect_turn(runner, gate, "alice", sess.id, "And Apple?"))
    shown = "".join(ev.data["text"] for ev in events if ev.name == "reasoning")
    assert shown == "The user asks about Apple. I can't look it up"
