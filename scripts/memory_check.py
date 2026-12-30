"""Peak memory and call times of the assistant's tools over generated tables. Linux only.

``python -m scripts.memory_check <warehouse> india|first|refresh|concurrent``, one fresh process per
scenario. The tables come from ``generate`` in FinAiMine-Data's ``scripts/memory_check.py``. ``refresh``
appends a row to every US table, so point it at a copy you can throw away.
"""

import json
import multiprocessing
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from agent.tools import ToolContext, make_tools
from config.settings import load_settings
from core.markets import IN, US, Market
from core.state_store import StateStore
from core.universe import Universe, UniverseStock
from core.warehouse import TABLES, Warehouse

TODAY = date(2026, 12, 29)
STOCKS = {"IN": 73, "US": 503}


def peak_mb() -> float:
    line = next(x for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("VmHWM:"))
    return int(line.split()[1]) * 1024 / 1e6


def tool_calls(root: Path, market: Market, state: Path) -> dict[str, Callable[[], str]]:
    """One call per kind of tool, over a warehouse that looks for a new version on every read."""
    wh = Warehouse(root, recheck_s=0.0) if market == IN else Warehouse(root, market=market, recheck_s=0.0)
    stocks = [UniverseStock(name, name, name) for name in (f"S{i:04d}" for i in range(STOCKS[market.id]))]
    settings = load_settings({"FINAIMINE_AUTH_MODE": "dev", "DELTA_WAREHOUSE_PATH": str(root)})
    ctx = ToolContext(warehouse=wh, universe=Universe(stocks, []), settings=settings, state_store=StateStore(state),
                      username="check", today=TODAY, role="reader", predictions=True)  # fmt: skip
    tools = {tool.name: tool for tool in make_tools(ctx)}
    calls = [
        ("get_stock", {"symbol": "S0001"}), ("get_market_overview", {}), ("get_news", {}),
        ("get_predictions", {"symbol": "S0001", "horizon": "1M"}), ("screen_stocks", {}),
        ("get_news", {"symbols": ["S0002"], "days": 30}), ("get_predictions", {"horizon": "1W"}),
        ("get_price_history", {"symbol": "S0003", "period": "10y"}),
    ]  # fmt: skip
    return {f"{i} {name}": lambda name=name, args=args: tools[name].invoke(args) for i, (name, args) in enumerate(calls)}


def move_versions(root: Path) -> None:
    for name in TABLES.values():
        path = root / (US.db_prefix + name)
        if DeltaTable.is_deltatable(str(path)):
            write_deltalake(str(path), pa.table(DeltaTable(str(path)).to_pyarrow_dataset().head(1)), mode="append")


def main(root: Path, scenario: str) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        for call in tool_calls(root, IN, Path(tmp) / "in.db").values():
            call()
        report: dict[str, object] = {"scenario": scenario, "india_peak_mb": round(peak_mb())}
        if scenario != "india":
            calls = tool_calls(root, US, Path(tmp) / "us.db")
            started = time.perf_counter()
            if scenario == "concurrent":
                barrier = threading.Barrier(len(calls))
                with ThreadPoolExecutor(len(calls)) as pool:
                    list(pool.map(lambda call: (barrier.wait(), call()), calls.values()))
            else:
                for call in calls.values():
                    call()
            report["cold_s"] = round(time.perf_counter() - started, 1)
            if scenario == "refresh":
                writer = multiprocessing.get_context("spawn").Process(target=move_versions, args=(root,))
                writer.start()  # in its own process, so this one's peak is the reader's alone
                writer.join()
                if writer.exitcode:
                    raise RuntimeError("could not move the US tables to a new version")
                for call in calls.values():  # the old values stay in use until each new one is built
                    call()
            report["peak_mb"] = round(peak_mb())
            warm = {}
            for name, call in calls.items():
                times = []
                for _ in range(5):
                    started = time.perf_counter()
                    call()
                    times.append(time.perf_counter() - started)
                warm[name] = round(1000 * sorted(times)[2])
            report["warm_ms"] = warm
            report["final_peak_mb"] = round(peak_mb())
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2]))
