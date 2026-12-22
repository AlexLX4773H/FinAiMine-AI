"""LangGraph agent graph with a capped tool-calling loop."""

from collections.abc import Sequence
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

MAX_TOOL_ROUNDS = 4
RECURSION_LIMIT = 2 * MAX_TOOL_ROUNDS + 4


def _tool_rounds_since_last_human(messages: Sequence[BaseMessage]) -> int:
    """Count AI messages that requested tools since the most recent human message."""
    last_human = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human = idx
    return sum(
        1
        for msg in messages[last_human + 1 :]
        if isinstance(msg, AIMessage) and bool(msg.tool_calls)
    )


def _route_after_agent(state: MessagesState) -> Literal["tools", "__end__"]:
    """Route via ``tools_condition`` unless ``MAX_TOOL_ROUNDS`` has already been exceeded."""
    if _tool_rounds_since_last_human(state["messages"]) > MAX_TOOL_ROUNDS:
        return "__end__"
    return tools_condition(state)


def build_graph(model: BaseChatModel, tools: list[BaseTool]) -> CompiledStateGraph:
    """Build the assistant ``StateGraph`` over ``model`` and ``tools`` capped at ``MAX_TOOL_ROUNDS``."""
    bound_model = model.bind_tools(tools) if tools else model

    def _select_model(state: MessagesState):
        if not tools or _tool_rounds_since_last_human(state["messages"]) >= MAX_TOOL_ROUNDS:
            return model
        return bound_model

    def _call_model_sync(state: MessagesState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
        response = _select_model(state).invoke(state["messages"], config=config)
        return {"messages": [response]}

    async def _call_model_async(state: MessagesState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
        response = await _select_model(state).ainvoke(state["messages"], config=config)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", RunnableLambda(_call_model_sync, afunc=_call_model_async))
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", _route_after_agent)
    graph.add_edge("tools", "agent")
    return graph.compile().with_config({"recursion_limit": RECURSION_LIMIT})
