"""The loop that builds what the tools need before anyone asks."""

import asyncio
from contextlib import suppress
from functools import partial
import logging
import threading
import time

from deltalake import DeltaTable, write_deltalake
from fastapi.testclient import TestClient
import httpx
import pyarrow as pa
import pytest

from agent.gate import RunGate
from config.settings import load_settings
from core import prepare
from core.forecasts import load_forecast_snapshot
from core.markets import IN, US
from core.news import load_articles
from core.stock_rows import load_snapshot
from core.universe import load_universe
from core.warehouse import TABLES, Warehouse
from main import create_app
from tests.fakes import ScriptedChatModel
from tests.test_us_data import us_root  # noqa: F401 - a fixture


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(prepare, "FIRST_DELAY_S", 0.0)
    monkeypatch.setattr(prepare, "ROUND_S", 0.01)
    monkeypatch.setattr(prepare, "BUSY_POLL_S", 0.005)


async def until(done, limit_s: float = 20.0) -> None:
    end = time.monotonic() + limit_s
    while not done():
        assert time.monotonic() < end, "it never happened"
        await asyncio.sleep(0.005)


def run_until(markets, settings, done, *, busy=lambda: False) -> None:
    """Run the loop until ``done()`` holds, then stop it the way the app does."""

    async def scenario() -> None:
        task = asyncio.create_task(prepare.keep_prepared(markets, settings, busy))
        try:
            await until(lambda: task.done() or done())
            assert not task.done(), "the loop ended by itself"
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def one_step(monkeypatch, work) -> None:
    monkeypatch.setattr(prepare, "steps", lambda _: (("thing", work),))


def countries(root, config_root):
    warehouses = {market.id: Warehouse(root, market=market, recheck_s=0.0) for market in (IN, US)}

    def load(market):
        return warehouses[market.id], load_universe(config_root, warehouses[market.id], market=market)

    return warehouses, [(market.id, partial(load, market)) for market in (IN, US)]


def test_both_countries_are_built_once_and_a_new_version_builds_again(us_root, config_root, settings, monkeypatch, caplog):  # noqa: F811
    warehouses, markets = countries(us_root, config_root)
    seen: list[tuple[str, tuple]] = []
    real = prepare.steps(settings)

    def note(wh, uni) -> None:
        seen.append((wh.market.id, (id(load_snapshot(wh)), id(load_articles(wh, uni)), id(load_forecast_snapshot(wh)))))

    monkeypatch.setattr(prepare, "steps", lambda _: (*real, ("note", note)))
    run_until(markets, settings, lambda: len(seen) >= 6)
    first = dict(seen)
    assert first.keys() == {"IN", "US"} and set(seen) == set(first.items())  # each later round found the same values
    assert not [record for record in caplog.records if record.name == prepare.__name__]

    path = str(us_root / (US.db_prefix + TABLES["gold_stock_features"]))
    write_deltalake(path, pa.table(DeltaTable(path).to_pyarrow_dataset().head(1)), mode="append")
    seen.clear()
    run_until(markets, settings, lambda: len(seen) >= 2)
    second = dict(seen)
    assert second["US"][0] != first["US"][0] and second["IN"] == first["IN"]
    assert id(load_snapshot(warehouses["US"])) == second["US"][0]  # what a tool gets now


def test_a_country_without_tables_is_skipped(wh_root, config_root, settings, monkeypatch):
    _, markets = countries(wh_root, config_root)
    seen: list[str] = []
    one_step(monkeypatch, lambda wh, _: seen.append(wh.market.id))
    run_until(markets, settings, lambda: len(seen) >= 3)
    assert set(seen) == {"IN"}


def test_an_error_is_logged_once_and_the_loop_goes_on(wh_root, config_root, settings, monkeypatch, caplog):
    _, markets = countries(wh_root, config_root)
    tries, later = [], []

    def fails(*_) -> None:
        tries.append(1)
        raise ValueError("torn table" if len(tries) < 4 else "another fault")

    monkeypatch.setattr(prepare, "steps", lambda _: (("thing", fails), ("next", lambda *_: later.append(1))))
    with caplog.at_level(logging.WARNING, logger=prepare.__name__):
        run_until(markets, settings, lambda: len(later) >= 6)
    logged = [record.getMessage() for record in caplog.records if record.name == prepare.__name__]
    assert len(logged) == 2 and "torn table" in logged[0] and "another fault" in logged[1]


def test_a_list_of_stocks_that_cannot_be_read_does_not_stop_the_other_country(us_root, config_root, settings, monkeypatch, caplog):  # noqa: F811
    _, markets = countries(us_root, config_root)

    def broken():
        raise OSError("locked")

    seen: list[str] = []
    one_step(monkeypatch, lambda wh, _: seen.append(wh.market.id))
    run_until([("IN", broken), markets[1]], settings, lambda: len(seen) >= 3)
    assert set(seen) == {"US"}
    assert sum("locked" in record.getMessage() for record in caplog.records) == 1


def test_it_waits_while_a_question_runs_and_does_one_thing_at_a_time(wh_root, config_root, settings, monkeypatch):
    _, markets = countries(wh_root, config_root)
    running, most, seen = [], [], []

    def work(*_) -> None:
        running.append(1)
        most.append(len(running))
        time.sleep(0.01)
        running.pop()
        seen.append(threading.current_thread() is threading.main_thread())

    one_step(monkeypatch, work)

    async def scenario() -> None:
        gate = RunGate(max_concurrent=1, max_queue=1)
        ticket = gate.try_join()
        assert gate.busy
        task = asyncio.create_task(prepare.keep_prepared(markets, settings, lambda: gate.busy))
        await asyncio.sleep(0.15)
        assert seen == []
        ticket.release()
        assert not gate.busy
        await until(lambda: len(seen) >= 3)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert not any(seen) and max(most) == 1


def build(tmp_path, wh_root, config_root, warmup: str):
    settings = load_settings({
        "FINAIMINE_AUTH_MODE": "dev", "DELTA_WAREHOUSE_PATH": str(wh_root), "CONFIG_STORE_PATH": str(config_root),
        "STATE_DB_PATH": str(tmp_path / "s" / "state.db"), "CHAT_DB_PATH": str(tmp_path / "s" / "chat.db"),
        "CHAT_WARMUP": warmup,
    })  # fmt: skip
    ollama = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"models": []})))
    return create_app(settings, model_factory=lambda: ScriptedChatModel([]), ollama_client=ollama)


def test_the_app_runs_the_loop_and_stops_it_cleanly(tmp_path, wh_root, config_root, monkeypatch, caplog):
    seen: list[float] = []
    one_step(monkeypatch, lambda *_: seen.append(time.monotonic()))
    with TestClient(build(tmp_path, wh_root, config_root, "true")) as http:
        end = time.monotonic() + 20
        while len(seen) < 2 and time.monotonic() < end:
            time.sleep(0.01)
        assert len(seen) >= 2 and http.get("/api/health").status_code == 200
    stopped = len(seen)
    time.sleep(0.1)
    assert len(seen) == stopped
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


def test_without_the_warm_up_nothing_is_prepared(tmp_path, wh_root, config_root, monkeypatch):
    seen: list[int] = []
    one_step(monkeypatch, lambda *_: seen.append(1))
    with TestClient(build(tmp_path, wh_root, config_root, "false")):
        time.sleep(0.2)
    assert seen == []
