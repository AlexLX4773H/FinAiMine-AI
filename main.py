"""
FinAiMine-AI — FastAPI Application Entry Point
LangChain Agent + FastAPI Backend for Stock Market Analysis & ML Predictions
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from config.settings import Settings, load_settings
from api.routes_chat import router as chat_router
from api.routes_stocks import router as stocks_router
from api.routes_dashboard import router as dashboard_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("FinAiMine-AI")


def create_app(
    settings: Settings | None = None,
    *,
    session_checker: object | None = None,  # Task 4 tightens this to SessionChecker | None
    warehouse: object | None = None,  # Task 2 tightens this to Warehouse | None
) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("FinAiMine-AI service is starting up on %s:%d...", settings.host, settings.port)
        yield
        logger.info("FinAiMine-AI service is shutting down...")

    app = FastAPI(
        title="Fin AI Mine API",
        description="AI-powered Stock Market Analysis & Prediction System (LangChain, PySpark, Delta Lake, Ollama)",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.session_checker = session_checker
    app.state.warehouse = warehouse

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.ui_origins),
        allow_credentials=True,
        allow_methods=["GET", "PUT", "POST"],
        allow_headers=["Content-Type"],
    )

    # Legacy routers: removed in Task 12.
    app.include_router(chat_router)
    app.include_router(stocks_router)
    app.include_router(dashboard_router)

    @app.get("/")
    def root():
        return {
            "service": "FinAiMine-AI",
            "status": "online",
            "docs_url": "/docs",
            "version": "1.0.0",
            "description": "Stock Market Analysis & Prediction Agent backend",
        }

    @app.get("/api/health")
    def health_check():
        return {"status": "healthy"}

    return app


if __name__ == "__main__":
    _settings = load_settings()
    uvicorn.run("main:create_app", factory=True, host=_settings.host, port=_settings.port, reload=True)
