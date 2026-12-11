"""FastAPI dependencies shared by the platform routes."""

import logging
from datetime import date, datetime
from zoneinfo import ZoneInfo

from fastapi import HTTPException, Request

from config.settings import Settings
from core.auth import SESSION_COOKIE, User, WorkspaceUnavailable
from core.state_store import StateStore
from core.universe import Universe, load_universe
from core.warehouse import Warehouse

logger = logging.getLogger(__name__)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_warehouse(request: Request) -> Warehouse:
    return request.app.state.warehouse


def get_state_store(request: Request) -> StateStore:
    return request.app.state.state_store


def get_universe(request: Request) -> Universe:
    settings = get_settings(request)
    return load_universe(settings.config_store_path, get_warehouse(request))


def current_user(request: Request) -> User:
    """The signed-in user. A plain ``def``, so FastAPI runs the blocking check in its threadpool."""
    if get_settings(request).auth_mode == "dev":
        return User("dev", "admin")
    try:
        user = request.app.state.session_checker.check(request.cookies.get(SESSION_COOKIE))
    except WorkspaceUnavailable as exc:
        logger.warning("sign-in check failed: %s", exc)
        raise HTTPException(503, "Can't check your sign-in right now.") from None
    if user is None:
        raise HTTPException(401, "login required")
    return user


def today_ist() -> date:
    """Today's date in India (a dependency so tests can pin it)."""
    return datetime.now(ZoneInfo("Asia/Kolkata")).date()
