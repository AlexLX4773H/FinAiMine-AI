"""
FinAiMine-AI — FastAPI Application Entry Point
LangChain Agent + FastAPI Backend for Stock Market Analysis & ML Predictions
"""

import asyncio
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from functools import partial

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send
import uvicorn

from agent.countries import MarketData
from agent.gate import RunGate
from agent.llm import make_chat_model, model_status, warm_up
from agent.runner import ToolObserver, TurnRunner
from agent.tools import ToolContext
from api.deps import EXPECTED_ACCOUNT_HEADER, EXPECTED_USER_HEADER, today_in
from config.settings import Settings, load_settings
from core.auth import Role, SESSION_SCOPE_HEADER, SessionChecker
from core.chat_store import ChatStore
from core.markets import IN, MARKETS, US, MarketId
from core.prepare import keep_prepared
from core.state_store import StateStore
from core.universe import Universe, load_universe
from core.warehouse import Warehouse
from api.routes_me import router as me_router
from api.routes_index import router as index_router
from api.routes_market import router as market_router
from api.routes_funds import router as funds_router
from api.routes_news import router as news_router
from api.routes_search import router as search_router
from api.routes_chat import router as chat_router
from api.routes_stocks import router as stocks_router
from api.routes_workspace_assistant import router as workspace_assistant_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per whoami cache miss is noise
logger = logging.getLogger("FinAiMine-AI")

PRIVATE_PATH = "/api/me"
DEV_MODE_WARNING = (
    "FINAIMINE_AUTH_MODE is 'dev': everyone is signed in as admin and the API docs are served. "
    "Never use dev mode when deployed."
)


class PrivateNoStore:
    """Sets ``Cache-Control: private, no-store`` on every ``/api/me`` and ``/api/me/*`` response, errors included."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or not (path == PRIVATE_PATH or path.startswith(PRIVATE_PATH + "/")):
            await self.app(scope, receive, send)
            return

        async def send_private(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "private, no-store"
            await send(message)

        await self.app(scope, receive, send_private)


def create_app(
    settings: Settings | None = None,
    *,
    session_checker: SessionChecker | None = None,
    warehouse: Warehouse | None = None,
    state_store: StateStore | None = None,
    tool_observer: ToolObserver | None = None,
    model_factory: Callable[[], BaseChatModel] | None = None,
    ollama_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build the app. The last three arguments are test seams; production passes none of them.

    ``tool_observer`` sees every tool call the assistant makes, ``model_factory`` replaces the
    Ollama chat model, and ``ollama_client`` replaces the shared HTTP client for the status route,
    the run probe and the warm-up (the app never closes a client it was given).
    """
    settings = settings or load_settings()
    if settings.auth_mode == "dev":
        logger.warning(DEV_MODE_WARNING)
    owned_checker: SessionChecker | None = None
    if session_checker is None and settings.auth_mode == "session":
        owned_checker = session_checker = SessionChecker(settings.workspace_url)

    owned_ollama: httpx.AsyncClient | None = None

    def shared_ollama() -> httpx.AsyncClient:
        """The one Ollama client: the injected one, or one made on first use and closed at shutdown."""
        nonlocal owned_ollama
        if ollama_client is not None:
            return ollama_client
        if owned_ollama is None:
            owned_ollama = httpx.AsyncClient()
        return owned_ollama

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("FinAiMine-AI service is starting up on %s:%d...", settings.host, settings.port)
        background: list[asyncio.Task[None]] = []
        if settings.chat_warmup:
            markets = [(market, partial(load_market, market)) for market in MARKETS]
            background = [
                asyncio.create_task(warm_up(settings, shared_ollama())),
                asyncio.create_task(keep_prepared(markets, settings, lambda: app.state.run_gate.busy)),
            ]
        try:
            yield
        finally:
            for task in background:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            if owned_ollama is not None:
                await owned_ollama.aclose()
            if owned_checker is not None:
                owned_checker.close()
            logger.info("FinAiMine-AI service is shutting down...")

    # Every endpoint except /api/health needs a signed-in user, and the interactive docs can't, so
    # they are served in dev mode only.
    docs = {} if settings.auth_mode == "dev" else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(
        title="Fin AI Mine API",
        description=(
            "Platform API for the Fin AI Mine UI: Indian stocks, mutual funds, market, news, search "
            "and per-user saved state, read from the shared Delta warehouse, plus the chat agent. "
            "Every endpoint except /api/health needs a signed-in user."
        ),
        version="1.0.0",
        lifespan=lifespan,
        **docs,
    )
    app.state.settings = settings
    app.state.session_checker = session_checker
    app.state.warehouse = warehouse if warehouse is not None else Warehouse(settings.warehouse_path)
    app.state.us_warehouse = Warehouse(settings.warehouse_path, market=US)
    if state_store is None:
        settings.state_db_path.parent.mkdir(parents=True, exist_ok=True)
        state_store = StateStore(settings.state_db_path)
    app.state.state_store = state_store
    app.state.chat_store = ChatStore(settings.chat_db_path)
    app.state.run_gate = RunGate(settings.chat_max_concurrent_runs, settings.chat_max_queue)
    app.state.ollama_client = shared_ollama
    app.state.workspace_model_factory = model_factory or (lambda: make_chat_model(settings, num_predict=600))

    def load_market(market: MarketId) -> tuple[Warehouse, Universe]:
        wh = app.state.warehouse if market == IN.id else app.state.us_warehouse
        return wh, load_universe(settings.config_store_path, wh, market=MARKETS[market])

    def market_data(market: MarketId) -> MarketData:
        return MarketData(*load_market(market), today_in(MARKETS[market]))

    def tool_context(
        username: str, role: Role, predictions: bool, *, market: MarketId = "IN", us_access: bool = False
    ) -> ToolContext:
        """What a turn's tools may read. Nothing about US stocks reaches an account without access to them."""
        if market == US.id and not us_access:
            raise PermissionError("US stocks are not available to this account")
        screen = market_data(market)
        other = market_data("US" if market == IN.id else "IN") if us_access else None
        return ToolContext(
            warehouse=screen.warehouse,
            universe=screen.universe,
            settings=settings,
            state_store=app.state.state_store,
            username=username,
            today=screen.today,
            role=role,
            predictions=predictions,
            other=other,
        )

    app.state.tool_context = tool_context

    app.state.turn_runner = TurnRunner(
        store=app.state.chat_store,
        gate=app.state.run_gate,
        settings=settings,
        model_factory=model_factory or (lambda: make_chat_model(settings)),
        tool_context=tool_context,
        status_probe=lambda: model_status(settings, shared_ollama()),
        tool_observer=tool_observer,
        account=None if settings.auth_mode == "dev" else lambda cookie: app.state.session_checker.check(cookie),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.ui_origins),
        allow_credentials=True,
        allow_methods=["GET", "PUT", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type", SESSION_SCOPE_HEADER, EXPECTED_USER_HEADER, EXPECTED_ACCOUNT_HEADER],
    )
    app.add_middleware(PrivateNoStore)

    app.include_router(me_router)
    app.include_router(index_router)
    app.include_router(market_router)
    app.include_router(funds_router)
    app.include_router(news_router)
    app.include_router(search_router)
    app.include_router(stocks_router)
    app.include_router(chat_router)
    app.include_router(workspace_assistant_router)

    @app.get("/api/health")
    def health_check():
        return {"status": "healthy"}

    return app


if __name__ == "__main__":
    _settings = load_settings()
    # Auto-reload is a development convenience: only in dev mode.
    uvicorn.run(
        "main:create_app",
        factory=True,
        host=_settings.host,
        port=_settings.port,
        reload=_settings.auth_mode == "dev",
    )
