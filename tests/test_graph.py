import ast
import asyncio
import hashlib
import json
import re
from datetime import date
from pathlib import Path

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call
import ollama
import pytest

from agent.graph import (
    FALLBACK_ANSWER,
    MAX_RETRIES,
    MAX_TOOL_ROUNDS,
    RETRY_ANSWER_INSTRUCTION,
    RETRY_NEXT_TOOL_INSTRUCTION,
    RETRY_FIGURE_INSTRUCTION,
    RETRY_TOOL_INSTRUCTION,
    build_graph,
    visible_text,
    with_written_dates,
)
from agent.tools import make_tools
from config.settings import BASE_DIR
from core.markets import IN, US
from core.universe import Universe, UniverseStock
import prompts
from prompts import LOOKUP_RULE, SYSTEM_PROMPT, system_prompt
from tests.fakes import ScriptedChatModel

TODAY = date(2026, 12, 9)
FORBIDDEN_US_TICKERS = ("AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "NVDA", "TSLA", "META", "SPY", "QQQ")
READER_SYSTEM_PROMPT_SHA256 = "75a7876a35fb0ebc45235a2d07b0a9971415c950273c79beab1e946c966c302e"
READER_LOOKUP_RULE_SHA256 = "370fac5628a72732327fb5e846db8ed8a3c4beb9186aa9d67c4a8c9656c68f5b"
READER_RENDERED_SHA256 = {
    "none": "c5f05705fc8a8b41f09ecf60e11a84887f7b243b5023a37b456aee554a22577b",
    "stock": "448640cab192d2f82f089ad84dda7b0076b7dbc95343721903ed4f5974225c14",
    "watchlist": "5f8c6e9589947c1d0aa05e8fd7248ed6724dbd0e209150acbbafd9c826008c1f",
    "funds": "d274668738557eb8f273a377e76c701d0d1dff056d6d527aae9a41731ff9ff9e",
}


def test_graph_answers_without_tools(ctx):
    tools = make_tools(ctx)
    fake = ScriptedChatModel([AIMessage(content="FinAiMine tracks NSE Nifty 50 stocks.")])
    graph = build_graph(fake, tools)

    result = graph.invoke({"messages": [HumanMessage(content="What do you track?")]})

    assert result["messages"][-1].content == "FinAiMine tracks NSE Nifty 50 stocks."
    assert len(fake.calls) == 1
    assert fake.calls[0].tools == [t.name for t in tools]


def test_graph_runs_a_tool_then_answers(ctx):
    tools = make_tools(ctx)
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="call_rel")],
            ),
            AIMessage(content="RELIANCE closed at ₹2,936.25 on 2026-12-09."),
        ]
    )
    graph = build_graph(fake, tools)

    result = graph.invoke({"messages": [HumanMessage(content="How did RELIANCE close?")]})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    payload = json.loads(tool_messages[0].content)
    assert payload["source"]
    assert payload["as_of"] == "2026-12-09"
    assert payload["close"] == 2936.25
    assert result["messages"][-1].content == "RELIANCE closed at ₹2,936.25 on 2026-12-09."
    assert len(fake.calls) == 2
    assert any(isinstance(m, ToolMessage) for m in fake.calls[1].messages)


def test_bad_tool_call_becomes_a_failed_step_and_the_run_continues(ctx):
    tools = make_tools(ctx)
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call(name="does_not_exist", args={"symbol": "RELIANCE"}, id="bad_1")],
            ),
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args={"wrong_param": 123}, id="bad_2")],
            ),
            AIMessage(content="I could not retrieve that with those tool arguments."),
        ]
    )
    graph = build_graph(fake, tools)

    result = graph.invoke({"messages": [HumanMessage(content="Check RELIANCE")]})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 2
    assert all(m.status == "error" for m in tool_messages)
    assert tool_messages[0].tool_call_id == "bad_1"
    assert tool_messages[1].tool_call_id == "bad_2"
    assert result["messages"][-1].content == "I could not retrieve that with those tool arguments."
    assert len(fake.calls) == 3


class _AlwaysToolCallingFake(ScriptedChatModel):
    """Emits a tool call whenever tools are bound, and answers with text when unbound."""

    def _next_step(self, messages):
        self._state.calls.append(self._record_call(messages))
        if self._bound_tools:
            idx = len(self._state.calls)
            return AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id=f"loop_{idx}")],
            )
        return AIMessage(content="Reached tool limit; here is the summary.")


def test_tool_rounds_are_capped(ctx):
    tools = make_tools(ctx)
    fake = _AlwaysToolCallingFake()
    graph = build_graph(fake, tools)

    result = graph.invoke({"messages": [HumanMessage(content="Keep checking RELIANCE")]})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert MAX_TOOL_ROUNDS == 4
    assert len(tool_messages) == MAX_TOOL_ROUNDS
    assert len(fake.calls) == MAX_TOOL_ROUNDS + 1
    assert all(call.tools for call in fake.calls[:-1])
    assert fake.calls[-1].tools == []
    assert result["messages"][-1].content == "Reached tool limit; here is the summary."


def test_tool_cap_stops_even_if_unbound_model_returns_tool_call(ctx):
    tools = make_tools(ctx)
    tool_msg = AIMessage(
        content="Stopped.",
        tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="tc")],
    )
    fake = ScriptedChatModel([tool_msg] * 8)
    graph = build_graph(fake, tools)

    result = graph.invoke({"messages": [HumanMessage(content="Loop forever")]})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == MAX_TOOL_ROUNDS
    assert len(fake.calls) == MAX_TOOL_ROUNDS + 1
    assert fake.calls[-1].tools == []


def test_round_count_resets_after_last_human_message(ctx):
    tools = make_tools(ctx)
    fake = _AlwaysToolCallingFake()
    graph = build_graph(fake, tools)

    prior_turn = [
        HumanMessage(content="First question"),
        AIMessage(
            content="",
            tool_calls=[tool_call(name="get_stock", args={"symbol": "TCS"}, id="old_1")],
        ),
        ToolMessage(content='{"close": 3800}', name="get_stock", tool_call_id="old_1"),
        AIMessage(
            content="",
            tool_calls=[tool_call(name="get_stock", args={"symbol": "TCS"}, id="old_2")],
        ),
        ToolMessage(content='{"close": 3800}', name="get_stock", tool_call_id="old_2"),
        AIMessage(content="TCS closed at 3800."),
        HumanMessage(content="Second question"),
    ]
    result = graph.invoke({"messages": prior_turn})

    new_tool_messages = [m for m in result["messages"][len(prior_turn) :] if isinstance(m, ToolMessage)]
    assert len(new_tool_messages) == MAX_TOOL_ROUNDS
    assert len(fake.calls) == MAX_TOOL_ROUNDS + 1
    assert fake.calls[-1].tools == []


def test_graph_streams_chunks_and_updates(ctx):
    tools = make_tools(ctx)
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="stream_1")],
            ),
            AIMessage(
                content="RELIANCE closed higher today.",
                additional_kwargs={"reasoning_content": "Checking close price."},
            ),
        ]
    )
    graph = build_graph(fake, tools)

    async def collect():
        token_pieces: list[str] = []
        reasoning_pieces: list[str] = []
        updates: list[tuple[str, dict]] = []
        async for mode, data in graph.astream(
            {"messages": [HumanMessage(content="Check RELIANCE")]},
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                msg, _meta = data
                if isinstance(msg, AIMessageChunk):
                    reasoning = msg.additional_kwargs.get("reasoning_content")
                    if isinstance(reasoning, str) and reasoning:
                        reasoning_pieces.append(reasoning)
                    if isinstance(msg.content, str) and msg.content:
                        token_pieces.append(msg.content)
            elif mode == "updates":
                for node_name, node_update in data.items():
                    updates.append((node_name, node_update))
        return token_pieces, reasoning_pieces, updates

    token_pieces, reasoning_pieces, updates = asyncio.run(collect())
    assert len(token_pieces) >= 2
    assert "".join(token_pieces) == "RELIANCE closed higher today."
    assert "".join(reasoning_pieces) == "Checking close price."
    assert [name for name, _ in updates] == ["agent", "tools", "agent"]
    assert updates[0][1]["messages"][0].tool_calls == [
        {"name": "get_stock", "args": {"symbol": "RELIANCE"}, "id": "stream_1", "type": "tool_call"}
    ]
    assert isinstance(updates[1][1]["messages"][0], ToolMessage)


def test_system_prompt_context_lines():
    universe = Universe(
        stocks=[
            UniverseStock(ticker="RELIANCE.NS", symbol="RELIANCE", name="Reliance Industries Ltd"),
            UniverseStock(ticker="TCS.NS", symbol="TCS", name="Tata Consultancy Services"),
        ],
        fund_codes=["120716"],
    )

    stock_prompt = system_prompt({"kind": "stock", "symbol": "reliance.ns"}, universe, TODAY, role="reader", predictions=True)
    assert stock_prompt.startswith(SYSTEM_PROMPT)
    assert "The user is asking about RELIANCE (Reliance Industries Ltd)." in stock_prompt
    assert "Today is 2026-12-09 (IST); the latest session may be earlier: give the date the tool returned." in stock_prompt

    watchlist_prompt = system_prompt({"kind": "watchlist"}, universe, TODAY, role="reader", predictions=True)
    assert watchlist_prompt.startswith(SYSTEM_PROMPT)
    assert "The user is asking about their watchlist: call get_my_watchlist first." in watchlist_prompt
    assert "Today is 2026-12-09 (IST); the latest session may be earlier: give the date the tool returned." in watchlist_prompt

    funds_prompt = system_prompt({"kind": "funds"}, universe, TODAY, role="reader", predictions=True)
    assert funds_prompt.startswith(SYSTEM_PROMPT)
    assert "The user is asking about mutual funds." in funds_prompt
    assert "Today is 2026-12-09 (IST); the latest session may be earlier: give the date the tool returned." in funds_prompt

    none_prompt = system_prompt(None, universe, TODAY, role="reader", predictions=True)
    assert none_prompt.startswith(SYSTEM_PROMPT)
    assert "The user is asking about" not in none_prompt
    assert "Today is 2026-12-09 (IST); the latest session may be earlier: give the date the tool returned." in none_prompt


@pytest.mark.parametrize("role", ["reader", "writer", "contributor", "admin"])
def test_reader_and_above_prompts_are_byte_for_byte_unchanged(role):
    universe = Universe(
        stocks=[UniverseStock(ticker="RELIANCE.NS", symbol="RELIANCE", name="Reliance Industries")],
        fund_codes=["120716"],
    )
    assert hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest() == READER_SYSTEM_PROMPT_SHA256
    assert hashlib.sha256(LOOKUP_RULE.encode("utf-8")).hexdigest() == READER_LOOKUP_RULE_SHA256
    variants = {
        "none": None,
        "stock": {"kind": "stock", "symbol": "RELIANCE"},
        "watchlist": {"kind": "watchlist"},
        "funds": {"kind": "funds"},
    }
    for key, context in variants.items():
        rendered = system_prompt(context, universe, TODAY, role=role, predictions=True)
        assert rendered.count(f"{prompts.NO_US_RULE}\n\n") == 1
        rendered = rendered.replace(f"{prompts.NO_US_RULE}\n\n", "")
        assert hashlib.sha256(rendered.encode("utf-8")).hexdigest() == READER_RENDERED_SHA256[key], (role, key)


def test_system_prompt_requires_role_and_predictions():
    universe = Universe(stocks=[], fund_codes=[])
    with pytest.raises(TypeError):
        system_prompt(None, universe, TODAY)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        system_prompt(None, universe, TODAY, role="viewer")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        system_prompt(None, universe, TODAY, predictions=False)  # type: ignore[call-arg]


def test_viewer_and_no_predictions_prompt_variants():
    universe = Universe(
        stocks=[UniverseStock(ticker="RELIANCE.NS", symbol="RELIANCE", name="Reliance Industries")],
        fund_codes=["120716"],
    )
    assert prompts._ESTIMATE_RULE_WITH_PREDICTIONS in SYSTEM_PROMPT

    viewer_off = system_prompt(None, universe, TODAY, role="viewer", predictions=False)
    assert "search_workspace_wiki" not in viewer_off
    assert "project documentation" not in viewer_off.lower()
    assert "zero-return baseline" not in viewer_off.lower()
    assert "Model estimates:" not in viewer_off
    assert "past_test" not in viewer_off.lower()
    assert "experimental" not in viewer_off.lower()
    assert "target date" not in viewer_off.lower()
    assert "1D" not in viewer_off
    assert "6M" not in viewer_off and "1Y" not in viewer_off
    assert "not available to this account" in viewer_off
    assert "price forecast or target" in viewer_off
    assert "historical data" in viewer_off
    assert viewer_off.endswith(LOOKUP_RULE)
    assert "$" not in viewer_off and "confidence" not in viewer_off.lower()
    assert "70" not in viewer_off and "30" not in viewer_off
    for ticker in FORBIDDEN_US_TICKERS:
        assert not re.search(rf"\b{ticker}\b", viewer_off)

    # Viewer with predictions enabled: still no wiki, keeps original model estimate rule.
    viewer_on = system_prompt(None, universe, TODAY, role="viewer", predictions=True)
    assert "search_workspace_wiki" not in viewer_on
    assert "project documentation" not in viewer_on.lower()
    assert "quote the past_test sentence" in viewer_on
    assert "6M/1Y experimental" in viewer_on
    assert "not available to this account" not in viewer_on.replace(prompts.NO_US_RULE, "")

    # Reader with predictions disabled: keeps wiki, replaces model estimate rule.
    reader_off = system_prompt(None, universe, TODAY, role="reader", predictions=False)
    assert "Call search_workspace_wiki first" in reader_off
    assert "project documentation" in reader_off
    assert "Model estimates:" not in reader_off
    assert "past_test" not in reader_off.lower()
    assert "experimental" not in reader_off.lower()
    assert "zero-return baseline" not in reader_off.lower()
    assert "not available to this account" in reader_off
    assert "price forecast or target" in reader_off


def test_prompt_has_no_dollar_confidence_or_us_ticker():
    universe = Universe(
        stocks=[UniverseStock(ticker="RELIANCE.NS", symbol="RELIANCE", name="Reliance Industries Ltd")],
        fund_codes=["120716"],
    )
    variants = [
        SYSTEM_PROMPT,
        system_prompt(None, universe, TODAY, role="reader", predictions=True),
        system_prompt({"kind": "stock", "symbol": "RELIANCE"}, universe, TODAY, role="reader", predictions=True),
        system_prompt({"kind": "watchlist"}, universe, TODAY, role="reader", predictions=True),
        system_prompt({"kind": "funds"}, universe, TODAY, role="reader", predictions=True),
        system_prompt(None, universe, TODAY, role="viewer", predictions=False),
    ]
    for text in variants:
        assert "$" not in text
        assert "confidence" not in text.lower()
        for ticker in FORBIDDEN_US_TICKERS:
            assert not re.search(rf"\b{ticker}\b", text), f"Unexpected US ticker {ticker} in prompt"
        assert len(text.replace(prompts.NO_US_RULE, "").split()) < 500
    assert not hasattr(prompts, "STOCK_CONTEXT_PROMPT")
    assert not hasattr(prompts, "DASHBOARD_SUMMARY_PROMPT")
    assert not hasattr(prompts, "PREDICTION_DISCLAIMER")


def test_prompt_makes_every_question_a_fresh_lookup_and_forbids_copying_steps_lines():
    """Found live: asked "And TCS?" after a RELIANCE answer, the model wrote its own ``Steps:`` line and
    invented TCS figures instead of calling a tool, or copied RELIANCE figures into a comparison table without
    fetching RELIANCE again in that turn."""
    text = " ".join(SYSTEM_PROMPT.split())
    assert "Steps:" in text
    assert 'Never write a "Steps:" line yourself' in text
    assert "never reuse, copy, or guess figures from an earlier reply" in text
    assert "to compare against the previous stock" in text
    assert "call the tools again in this turn" in text


def test_prompt_forbids_invented_example_numbers_in_general_answers():
    """Found live: "What does delivery % tell me?" got "60-80%+" and "What are the risks of buying after a
    big delivery spike?" got "overbought (above 70)" because the prompt itself mentioned RSI 70 or 30."""
    text = " ".join(SYSTEM_PROMPT.split())
    assert "do not invent example percentages, thresholds, ranges, indicator levels, or prices" in text
    assert "describe concepts such as overbought or oversold in words without numbers" in text
    assert "70" not in text
    assert "30" not in text


def test_the_only_date_in_the_prompt_is_today():
    """Found live: an example date in the rules was given as the day of the session ("closed on 9 Dec 2026")."""
    universe = Universe(stocks=[], fund_codes=[])
    for market in (IN, US):
        text = system_prompt(None, universe, TODAY, role="reader", predictions=True, market=market, us_access=True)
        assert re.findall(r"\d{4}-\d\d-\d\d|\d{1,2} [A-Z][a-z]{2,8} \d{4}", text) == [TODAY.isoformat()]


def test_prompt_asks_for_figures_exactly_as_the_tools_return_them():
    """Found live: comparisons and summaries rounded -15.91% to "nearly 16%" / "about 16%" and
    differences like 11.72 to "roughly 12 points"."""
    text = " ".join(SYSTEM_PROMPT.split())
    assert "Quote figures and differences exactly as the tools return them" in text
    assert "in prose summaries as well as tables" in text
    assert "do not round them, paraphrase them" in text
    assert "turn them into ranges or approximations" in text


def test_prompt_includes_ux_presentation_and_boundary_rules_without_decimal_rounding():
    text = " ".join(SYSTEM_PROMPT.split())
    assert "Do not announce which tools you are about to call or narrate your plan." in text
    assert "Write dates exactly as the tools give them." in text
    assert 'When a value is missing, say "not available", never "null" or "None".' in text
    assert "Do not explain a move with causes the tools did not return." in text
    assert "End with the last fact; do not offer follow-ups or ask what the reader wants next." in text
    assert "decimal" not in text.lower()
    # Keep existing missing-field grounding rule intact alongside the display rule.
    assert "If a field is null or missing, keep it missing and say so plainly—never substitute zero or guess." in text


def test_prompt_ends_with_the_rule_that_a_follow_up_starts_with_a_tool_call():
    """The last thing the model reads before the chat: found live, the closing position matters for follow-ups."""
    universe = Universe(stocks=[UniverseStock(ticker="RELIANCE.NS", symbol="RELIANCE", name="Reliance")], fund_codes=[])
    for context in (None, {"kind": "stock", "symbol": "RELIANCE"}, {"kind": "watchlist"}):
        text = system_prompt(context, universe, TODAY, role="reader", predictions=True)
        assert text.endswith(LOOKUP_RULE)
        assert text.index("Today is 2026-12-09") < text.index(LOOKUP_RULE)
    assert 'a short follow-up such as "And TCS?"' in LOOKUP_RULE
    assert "your first move is to call a tool" in LOOKUP_RULE
    assert "Do not announce a lookup in words and then answer without making it." in LOOKUP_RULE


def test_no_inline_imports_in_agent():
    agent_dir = BASE_DIR / "agent"
    api_dir = BASE_DIR / "api"
    files = [
        *sorted(agent_dir.glob("*.py")),
        Path(prompts.__file__).resolve(),
        api_dir / "routes_chat.py",
        api_dir / "chat_schemas.py",
    ]
    assert len(files) >= 6
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        top_ids = {id(node) for node in tree.body}
        nested_imports = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom)) and id(node) not in top_ids
        ]
        assert nested_imports == [], f"Inline import in {path}"


def _malformed_tool_call_error(*, status_code: int = 500) -> ollama.ResponseError:
    if status_code == -1:
        return ollama.ResponseError("expected element type <function> but have <parameter>")
    return ollama.ResponseError(
        '{"error":"expected element type <function> but have <parameter>"}',
        status_code=status_code,
    )


def test_visible_text_strips_think_spans_and_orphan_close():
    assert visible_text("") == ""
    assert visible_text("   \n\t  ").strip() == ""
    assert visible_text("<think>just planning</think>") == ""
    assert visible_text("  <think>just planning</think>\n ").strip() == ""
    assert visible_text("<think>unclosed") == ""
    assert visible_text("plan</think>") == ""
    assert visible_text("plan</think>\n\nAnswer.") == "\n\nAnswer."
    assert visible_text("5 < 10") == "5 < 10"


@pytest.mark.parametrize("status_code", [500, -1])
def test_sync_retries_malformed_tool_call_error_then_succeeds(ctx, status_code):
    tools = make_tools(ctx)
    fake = ScriptedChatModel(
        [
            _malformed_tool_call_error(status_code=status_code),
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="r1")],
            ),
            AIMessage(content="RELIANCE closed at ₹2,936.25."),
        ]
    )
    graph = build_graph(fake, tools)

    result = graph.invoke({"messages": [HumanMessage(content="How big is Reliance?")]})

    assert len(fake.calls) == 3
    assert [type(m) for m in fake.calls[0].messages] == [HumanMessage]
    assert len(fake.calls[1].messages) == 2
    assert isinstance(fake.calls[1].messages[-1], HumanMessage)
    assert fake.calls[1].messages[-1].content == RETRY_TOOL_INSTRUCTION
    # The corrective instruction never enters the graph state.
    assert all(m.content != RETRY_TOOL_INSTRUCTION for m in result["messages"])
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "r1" for m in result["messages"])
    assert result["messages"][-1].content == "RELIANCE closed at ₹2,936.25."


@pytest.mark.parametrize(
    "blank_msg",
    [
        AIMessage(content=""),
        AIMessage(content="   \n\t  "),
        AIMessage(content="<think>only thinking</think>"),
        AIMessage(content="<think>unclosed thinking"),
        AIMessage(content="reasoning</think>"),
    ],
)
def test_sync_retries_blank_or_think_only_reply_then_succeeds(ctx, blank_msg):
    tools = make_tools(ctx)
    fake = ScriptedChatModel([blank_msg, AIMessage(content="Real answer.")])
    graph = build_graph(fake, tools)

    result = graph.invoke({"messages": [HumanMessage(content="Explain delivery %")]})

    assert len(fake.calls) == 2
    assert fake.calls[1].messages[-1].content == RETRY_TOOL_INSTRUCTION
    assert all(m.content != RETRY_TOOL_INSTRUCTION for m in result["messages"])
    assert result["messages"][-1].content == "Real answer."


def test_sync_returns_fallback_after_max_retries_without_stacking_instructions(ctx):
    tools = make_tools(ctx)
    fake = ScriptedChatModel(
        [
            _malformed_tool_call_error(),
            AIMessage(content="   "),
            AIMessage(content="<think>still nothing</think>"),
        ]
    )
    graph = build_graph(fake, tools)

    result = graph.invoke({"messages": [HumanMessage(content="How big is Infosys?")]})

    assert len(fake.calls) == MAX_RETRIES + 1 == 3
    # Every retry appends exactly one instruction to the original messages (never stacked).
    assert len(fake.calls[0].messages) == 1
    assert len(fake.calls[1].messages) == 2
    assert len(fake.calls[2].messages) == 2
    assert fake.calls[1].messages[-1].content == RETRY_TOOL_INSTRUCTION
    assert fake.calls[2].messages[-1].content == RETRY_TOOL_INSTRUCTION
    assert all(m.content != RETRY_TOOL_INSTRUCTION for m in result["messages"])
    assert result["messages"][-1].content == FALLBACK_ANSWER


def test_async_retries_blank_after_tool_result_with_answer_now_instruction(ctx):
    tools = make_tools(ctx)
    fake = ScriptedChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="t1")],
            ),
            AIMessage(content=""),
            AIMessage(content="RELIANCE closed at ₹2,936.25."),
        ]
    )
    graph = build_graph(fake, tools)

    result = asyncio.run(graph.ainvoke({"messages": [HumanMessage(content="Check RELIANCE")]}))

    assert len(fake.calls) == 3
    assert any(isinstance(m, ToolMessage) for m in fake.calls[1].messages)
    assert isinstance(fake.calls[2].messages[-1], HumanMessage)
    assert fake.calls[2].messages[-1].content == RETRY_ANSWER_INSTRUCTION
    assert all(m.content != RETRY_ANSWER_INSTRUCTION for m in result["messages"])
    assert result["messages"][-1].content == "RELIANCE closed at ₹2,936.25."


def test_malformed_second_tool_call_is_asked_for_again_not_answered_from_memory(ctx):
    fake = ScriptedChatModel(
        [
            AIMessage(content="", tool_calls=[tool_call(name="find_securities", args={"query": "rel"}, id="t1")]),
            ollama.ResponseError("expected element type <function> but have <parameter>", 500),
            AIMessage(content="", tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="t2")]),
            AIMessage(content="Done."),
        ]
    )
    result = asyncio.run(
        build_graph(fake, make_tools(ctx)).ainvoke({"messages": [HumanMessage(content="How big is Reliance?")]})
    )
    assert fake.calls[2].messages[-1].content == RETRY_NEXT_TOOL_INSTRUCTION
    assert [m.name for m in result["messages"] if isinstance(m, ToolMessage)] == ["find_securities", "get_stock"]


def test_async_no_tools_bound_uses_answer_now_instruction():
    fake = ScriptedChatModel([AIMessage(content=""), AIMessage(content="Plain answer.")])
    graph = build_graph(fake, [])

    result = asyncio.run(graph.ainvoke({"messages": [HumanMessage(content="What is delivery %?")]}))

    assert len(fake.calls) == 2
    assert fake.calls[0].tools == []
    assert fake.calls[1].tools == []
    assert fake.calls[1].messages[-1].content == RETRY_ANSWER_INSTRUCTION
    assert all(m.content != RETRY_ANSWER_INSTRUCTION for m in result["messages"])
    assert result["messages"][-1].content == "Plain answer."


def test_sync_and_async_do_not_retry_other_errors(ctx):
    tools = make_tools(ctx)
    errors = [
        ollama.ResponseError("model not found", status_code=404),
        ollama.ResponseError("out of memory", status_code=500),
        ConnectionRefusedError("refused"),
        TimeoutError("timed out"),
        RuntimeError("boom"),
    ]
    for exc in errors:
        fake_sync = ScriptedChatModel([exc, AIMessage(content="Should not reach")])
        with pytest.raises(type(exc)):
            build_graph(fake_sync, tools).invoke({"messages": [HumanMessage(content="Hi")]})
        assert len(fake_sync.calls) == 1

        fake_async = ScriptedChatModel([exc, AIMessage(content="Should not reach")])
        with pytest.raises(type(exc)):
            asyncio.run(build_graph(fake_async, tools).ainvoke({"messages": [HumanMessage(content="Hi")]}))
        assert len(fake_async.calls) == 1


def test_retry_after_tool_cap_uses_unbound_model_and_answer_now_instruction(ctx):
    tools = make_tools(ctx)
    script: list[AIMessage] = [
        AIMessage(
            content="",
            tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id=f"c{i}")],
        )
        for i in range(MAX_TOOL_ROUNDS)
    ]
    script.extend([AIMessage(content=""), AIMessage(content="Final summary.")])
    fake = ScriptedChatModel(script)
    graph = build_graph(fake, tools)

    result = graph.invoke({"messages": [HumanMessage(content="Keep checking RELIANCE")]})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == MAX_TOOL_ROUNDS
    assert len(fake.calls) == MAX_TOOL_ROUNDS + 2
    assert fake.calls[-2].tools == []
    assert fake.calls[-1].tools == []
    assert fake.calls[-1].messages[-1].content == RETRY_ANSWER_INSTRUCTION
    assert result["messages"][-1].content == "Final summary."


@pytest.mark.parametrize("use_async", [False, True])
def test_a_price_without_a_lookup_is_asked_for_again(ctx, use_async):
    lookup = AIMessage(content="", tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="c1")])
    fake = ScriptedChatModel([
        AIMessage(content="Reliance closed at ₹999.00."), lookup, AIMessage(content="Reliance closed at ₹2,936.25."),
    ])
    graph = build_graph(fake, make_tools(ctx))
    state = {"messages": [HumanMessage(content="And Reliance?")]}
    out = asyncio.run(graph.ainvoke(state)) if use_async else graph.invoke(state)
    assert out["messages"][-1].content == "Reliance closed at ₹2,936.25."
    assert "₹999.00" not in " ".join(str(m.content) for m in out["messages"])
    assert fake.calls[1].messages[-1].content == RETRY_TOOL_INSTRUCTION


def test_a_price_made_up_every_time_ends_in_the_fallback(ctx):
    fake = ScriptedChatModel([AIMessage(content="Reliance closed at ₹999.00.")] * 3)
    out = build_graph(fake, make_tools(ctx)).invoke({"messages": [HumanMessage(content="And Reliance?")]})
    assert out["messages"][-1].content == FALLBACK_ANSWER


@pytest.mark.parametrize(("symbol", "found"), [("AAPL", False), ("TCS", True)])
def test_a_price_no_lookup_returned_is_asked_for_again(ctx, symbol, found):
    """A failed lookup and another stock's figures don't vouch for a price."""
    lookup = AIMessage(content="", tool_calls=[tool_call(name="get_stock", args={"symbol": symbol}, id="c1")])
    refusal = "Apple isn't available to this account."
    fake = ScriptedChatModel([lookup, AIMessage(content="Apple closed at $197.57."), AIMessage(content=refusal)])
    out = build_graph(fake, make_tools(ctx)).invoke({"messages": [HumanMessage(content="And Apple?")]})
    assert ("error" not in json.loads(out["messages"][2].content)) is found
    assert out["messages"][-1].content == refusal
    assert fake.calls[2].messages[-1].content == RETRY_FIGURE_INSTRUCTION


def test_the_model_reads_dates_as_an_answer_writes_them(ctx):
    """Found live: told only how to write dates, it gave the example's date or "D Jan 1 2027"."""
    lookup = AIMessage(content="", tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="c1")])
    fake = ScriptedChatModel([lookup, AIMessage(content=""), AIMessage(content="Done.")])
    out = build_graph(fake, make_tools(ctx)).invoke({"messages": [HumanMessage(content="And Reliance on 2026-12-09?")]})
    for call in fake.calls[1:]:  # the retry too
        assert call.messages[0].content == "And Reliance on 2026-12-09?"
        seen = json.loads(call.messages[2].content)
        assert seen["as_of"] == seen["date"] == "9 Dec 2026"
    stored = json.loads(out["messages"][2].content)
    assert stored["as_of"] == stored["date"] == "2026-12-09"


@pytest.mark.parametrize(("text", "expected"), [
    ('{"date": "2027-01-01"}', '{"date": "1 Jan 2027"}'),
    ("from 2026-12-31 to 2027-01-02.", "from 31 Dec 2026 to 2 Jan 2027."),
    ('"2026-12-31T10:50:00+05:30"', '"2026-12-31T10:50:00+05:30"'),
    ("https://example.com/2026-12-31/story", "https://example.com/2026-12-31/story"),
    ("order 2026-13-45, a2026-12-31", "order 2026-13-45, a2026-12-31"),
])  # fmt: skip
def test_only_plain_dates_are_rewritten(text, expected):
    assert with_written_dates(text) == expected


def test_an_amount_given_as_a_percentage_is_asked_for_again(ctx):
    """RELIANCE rose ₹36.25, which is 1.25%."""
    lookup = AIMessage(content="", tool_calls=[tool_call(name="get_stock", args={"symbol": "RELIANCE"}, id="c1")])
    right = "Reliance closed at ₹2,936.25, up 1.25%."
    fake = ScriptedChatModel([lookup, AIMessage(content="Reliance closed at ₹2,936.25, up 36.25%."), AIMessage(content=right)])
    out = build_graph(fake, make_tools(ctx)).invoke({"messages": [HumanMessage(content="And Reliance?")]})
    assert out["messages"][-1].content == right
    assert fake.calls[2].messages[-1].content == RETRY_FIGURE_INSTRUCTION


def test_a_price_is_still_checked_when_no_more_lookups_are_allowed(ctx):
    lookups = [
        AIMessage(content="", tool_calls=[tool_call(name="get_stock", args={"symbol": "ZZZZ"}, id=f"c{i}")])
        for i in range(MAX_TOOL_ROUNDS)
    ]
    fake = ScriptedChatModel([*lookups, *[AIMessage(content="Apple closed at $197.57.")] * (MAX_RETRIES + 1)])
    out = build_graph(fake, make_tools(ctx)).invoke({"messages": [HumanMessage(content="And Apple?")]})
    assert out["messages"][-1].content == FALLBACK_ANSWER
