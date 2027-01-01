"""What an account without US stocks is offered and answered: every tool, argument, output and prompt.

``saved_india_answers.json`` holds this for the fixture world, written from the code before US stocks
(72fe02f). Updated since: the ``compare_stocks`` tool description and schema for its optional period, in the
outputs ``change`` and index levels (text with its unit) and percentages (two decimals), and in the prompts the
two sentences on dates.
``test_countries.py`` compares.
"""

from dataclasses import replace
from datetime import date
import json
from pathlib import Path

from agent.tools import ToolContext, make_tools
from config.settings import Settings
from core.state_store import StateStore
from core.universe import load_universe
from core.warehouse import Warehouse
from prompts import system_prompt

SAVED = Path(__file__).with_name("saved_india_answers.json")
CALLS: tuple[tuple[str, dict], ...] = (
    ("find_securities", {"query": "Reliance Industries"}), ("find_securities", {"query": "nifty"}),
    ("find_securities", {"query": "a"}), ("find_securities", {"query": "sp500"}), ("find_securities", {"query": "apple"}),
    ("get_stock", {"symbol": "RELIANCE"}), ("get_stock", {"symbol": "tcs.ns"}), ("get_stock", {"symbol": "AAPL"}),
    ("get_stock", {"symbol": "BRK.B"}),
    ("get_price_history", {"symbol": "RELIANCE", "period": "1y"}), ("get_price_history", {"symbol": "TCS", "period": "10y"}),
    ("get_price_history", {"symbol": "nifty50", "period": "3m"}), ("get_price_history", {"symbol": "sp500"}),
    ("compare_stocks", {"symbols": ["RELIANCE", "TCS"]}), ("compare_stocks", {"symbols": ["AAPL", "TCS"]}),
    ("compare_stocks", {"symbols": ["AAPL", "MSFT"]}), ("compare_stocks", {"symbols": ["TCS"]}),
    ("screen_stocks", {}), ("screen_stocks", {"sort_by": "delivery_pct", "order": "asc", "delivery_spike": False}),
    ("get_market_overview", {}),
    ("get_news", {"days": 30}), ("get_news", {"symbols": ["RELIANCE", "AAPL"]}), ("get_news", {"symbols": ["AAPL"]}),
    ("get_predictions", {}), ("get_predictions", {"horizon": "1D"}), ("get_predictions", {"symbol": "RELIANCE"}),
    ("get_predictions", {"symbol": "RELIANCE", "horizon": "1D"}), ("get_predictions", {"symbol": "AAPL"}),
    ("get_funds", {}), ("get_funds", {"codes": ["1"]}), ("get_my_watchlist", {}),
)  # fmt: skip
CONTEXTS = (None, {"kind": "stock", "symbol": "RELIANCE"}, {"kind": "watchlist"}, {"kind": "funds"})


def india_context(settings: Settings, wh_root: Path, config_root: Path, db: Path) -> ToolContext:
    wh = Warehouse(wh_root)
    store = StateStore(db)
    items = [{"kind": "stock", "id": "RELIANCE"}, {"kind": "fund", "id": "120716"}]
    store.put("alice", "watchlist", {"items": items}, 0)
    return ToolContext(
        warehouse=wh, universe=load_universe(config_root, wh), settings=settings, state_store=store, username="alice",
        today=date(2026, 12, 9), role="reader", predictions=True,
    )  # fmt: skip


def collect(ctx: ToolContext) -> dict[str, dict]:
    offered, outputs, prompts = {}, {}, {}
    for role, predictions in (("reader", True), ("reader", False), ("viewer", False)):
        key = f"{role}, predictions {'on' if predictions else 'off'}"
        account = replace(ctx, role=role, predictions=predictions)
        tools = {tool.name: tool for tool in make_tools(account)}
        offered[key] = {
            name: json.dumps([tool.description, tool.tool_call_schema.model_json_schema()], ensure_ascii=False)
            for name, tool in tools.items()
        }
        for context in CONTEXTS:
            prompt = system_prompt(context, ctx.universe, ctx.today, role=role, predictions=predictions)
            prompts[f"{key}, {context}"] = prompt
        if role == "reader":
            outputs[key] = {f"{name} {args}": tools[name].invoke(args) for name, args in CALLS if name in tools}
    return {"tools": offered, "outputs": outputs, "prompts": prompts}
