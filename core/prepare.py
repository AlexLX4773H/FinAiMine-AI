"""Builds what the Assistant's tools need before anyone asks.

After new tables arrive, the first question that needs them would wait 7 to 25 seconds. This loop asks for
the same cached values the tools ask for, one at a time in a worker thread, and leaves the thread alone
while a question is being answered. When no table has moved, a round only checks versions.
"""

import asyncio
from collections.abc import Callable, Sequence
import logging

from config.settings import Settings
from core.forecasts import load_forecast_snapshot
from core.market import build_market_overview
from core.markets import MarketId
from core.news import load_articles
from core.stock_rows import build_stocks_response, load_snapshot
from core.universe import Universe
from core.warehouse import Warehouse

logger = logging.getLogger(__name__)

FIRST_DELAY_S = 5.0
ROUND_S = 300.0
BUSY_POLL_S = 1.0

LoadMarket = Callable[[], tuple[Warehouse, Universe]]


def steps(settings: Settings) -> tuple[tuple[str, Callable[[Warehouse, Universe], object]], ...]:
    """What to build for one country, by name. Later steps reuse earlier ones."""
    return (
        ("snapshot", lambda wh, _: load_snapshot(wh)),
        ("stock rows", lambda wh, uni: build_stocks_response(wh, uni, settings)),
        ("overview", lambda wh, uni: build_market_overview(wh, uni, settings)),
        ("overview without estimates", lambda wh, uni: build_market_overview(wh, uni, settings, predictions=False)),
        ("articles", load_articles),
        ("forecasts", lambda wh, _: load_forecast_snapshot(wh)),
    )


async def keep_prepared(
    markets: Sequence[tuple[MarketId, LoadMarket]], settings: Settings, busy: Callable[[], bool]
) -> None:
    """Prepare every country that has tables, now and every ``ROUND_S`` seconds, until cancelled."""
    failed: dict[tuple[MarketId, str], str] = {}  # the last error of each step, so that it is logged once

    async def attempt(market: MarketId, name: str, work: Callable[[], object]) -> object:
        while busy():
            await asyncio.sleep(BUSY_POLL_S)
        try:
            value = await asyncio.to_thread(work)
        except Exception as exc:
            if failed.get((market, name)) != repr(exc):
                failed[(market, name)] = repr(exc)
                logger.warning("Could not prepare the %s %s: %r", market, name, exc)
            return None
        failed.pop((market, name), None)
        return value

    await asyncio.sleep(FIRST_DELAY_S)
    while True:
        for market, load in markets:
            loaded = await attempt(market, "list of stocks", lambda load=load: _with_tables(load))
            if loaded is None:
                continue
            wh, uni = loaded
            for name, build in steps(settings):
                await attempt(market, name, lambda build=build, wh=wh, uni=uni: build(wh, uni))
        await asyncio.sleep(ROUND_S)


def _with_tables(load: LoadMarket) -> tuple[Warehouse, Universe] | None:
    """The country's warehouse and stocks, or None before its first load."""
    wh, uni = load()
    return (wh, uni) if wh.versions(("gold_stock_features",)) != (None,) else None
