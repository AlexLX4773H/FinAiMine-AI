"""
FinAiMine-AI — FastAPI Application Entry Point
LangChain Agent + FastAPI Backend for Stock Market Analysis & ML Predictions
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send
import uvicorn

from config.settings import Settings, load_settings
from core.auth import SessionChecker
from core.state_store import StateStore
from core.warehouse import Warehouse
from api.routes_me import router as me_router
from api.routes_index import router as index_router
from api.routes_market import router as market_router
from api.routes_funds import router as funds_router
from api.routes_news import router as news_router
from api.routes_search import router as search_router
from api.routes_chat import router as chat_router
from api.routes_stocks import router as stocks_router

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
) -> FastAPI:
    settings = settings or load_settings()
    if settings.auth_mode == "dev":
        logger.warning(DEV_MODE_WARNING)
    owned_checker: SessionChecker | None = None
    if session_checker is None and settings.auth_mode == "session":
        owned_checker = session_checker = SessionChecker(settings.workspace_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("FinAiMine-AI service is starting up on %s:%d...", settings.host, settings.port)
        yield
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
    if state_store is None:
        settings.state_db_path.parent.mkdir(parents=True, exist_ok=True)
        state_store = StateStore(settings.state_db_path)
    app.state.state_store = state_store

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.ui_origins),
        allow_credentials=True,
        allow_methods=["GET", "PUT", "POST"],
        allow_headers=["Content-Type"],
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
