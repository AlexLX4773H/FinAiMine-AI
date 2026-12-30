"""FastAPI dependencies shared by the platform routes."""

import logging
from collections.abc import Callable
from datetime import date, datetime

import httpx
from fastapi import Depends, HTTPException, Request
from starlette.requests import HTTPConnection

from agent.gate import RunGate
from agent.runner import TurnRunner
from config.settings import Settings
from core.auth import UI_SESSION_COOKIE, User, WorkspaceUnavailable
from core.chat_store import ChatStore
from core.markets import IN, MARKETS, US, Market, MarketId
from core.state_store import StateStore
from core.universe import Universe, load_universe
from core.warehouse import Warehouse

logger = logging.getLogger(__name__)
EXPECTED_USER_HEADER = "X-FinAiMine-Expected-User"
EXPECTED_ACCOUNT_HEADER = "X-FinAiMine-Expected-Account"


def get_settings(request: HTTPConnection) -> Settings:
    return request.app.state.settings


def get_warehouse(request: Request) -> Warehouse:
    return request.app.state.warehouse


def get_state_store(request: Request) -> StateStore:
    return request.app.state.state_store


def get_chat_store(request: Request) -> ChatStore:
    return request.app.state.chat_store


def get_run_gate(request: Request) -> RunGate:
    return request.app.state.run_gate


def get_turn_runner(request: Request) -> TurnRunner:
    return request.app.state.turn_runner


def get_ollama_client(request: Request) -> httpx.AsyncClient:
    """The one Ollama client the status route, the run probe and the warm-up share."""
    return request.app.state.ollama_client()


def get_universe(request: Request) -> Universe:
    settings = get_settings(request)
    return load_universe(settings.config_store_path, get_warehouse(request))


def get_universe_of(request: Request) -> Callable[[MarketId], Universe]:
    """Loads a country's universe when asked. Only the chat needs both: every other route is India's."""
    state = request.app.state
    warehouses = {IN.id: state.warehouse, US.id: state.us_warehouse}
    return lambda market: load_universe(state.settings.config_store_path, warehouses[market], market=MARKETS[market])


def current_user(request: HTTPConnection) -> User:
    """The signed-in UI user (reads ``finaimine_ui_session`` only; never ``finaimine_session``).

    A plain ``def``, so FastAPI runs the blocking check in its threadpool.
    Takes an ``HTTPConnection``, the base of both ``Request`` and ``WebSocket``.
    """
    if get_settings(request).auth_mode == "dev":
        return User(username="dev", role="admin", predictions=True, us_access=True)
    try:
        user = request.app.state.session_checker.check(request.cookies.get(UI_SESSION_COOKIE))
    except WorkspaceUnavailable as exc:
        logger.warning("sign-in check failed: %s", exc)
        raise HTTPException(503, "Can't check your sign-in right now.") from None
    if user is None:
        raise HTTPException(401, "login required")
    return user


def own_origin(conn: HTTPConnection) -> str:
    """The origin this connection was made to (a websocket's ws/wss maps to http/https)."""
    scheme = {"ws": "http", "wss": "https"}.get(conn.url.scheme, conn.url.scheme)
    return f"{scheme}://{conn.url.netloc}"


def origin_allowed(conn: HTTPConnection) -> bool:
    """True when the ``Origin`` header is absent, this service's own, or one of ``UI_ORIGINS``.

    Browsers always send ``Origin`` on cross-site writes and websocket handshakes, so a missing
    header means a non-browser client, which has no ambient cookie to ride.
    """
    origin = conn.headers.get("origin")
    return origin is None or origin == own_origin(conn) or origin in get_settings(conn).ui_origins


def require_expected_account(request: Request, user: User = Depends(current_user)) -> None:
    """Refuse a request made for another account than the signed-in one (a stale tab): by name, and by permanent id."""
    name = request.headers.get(EXPECTED_USER_HEADER)
    account = request.headers.get(EXPECTED_ACCOUNT_HEADER)
    # Without an id from Data (or in dev mode) there is nothing to compare the second one with.
    if (name is not None and name.strip().lower() != user.username.lower()) or (
        account is not None and user.account_id is not None and account.strip() != user.account_id
    ):
        raise HTTPException(412, "Account changed in another tab.")


def require_json_write(request: Request, user: User = Depends(current_user)) -> None:
    """Refuse cross-site writes and stale-tab account mismatches before the endpoint touches the body.

    Other apps on the same host count as same-site, so SameSite cookies don't stop them, and a
    ``text/plain`` request skips the CORS preflight. Requiring JSON and a known Origin closes both.
    Declare it after ``current_user``, so signing in is checked first.
    """
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(415, "Send JSON.")
    if not origin_allowed(request):
        raise HTTPException(403, "Origin not allowed.")
    require_expected_account(request, user)


def today_ist() -> date:
    """Today's date in India (a dependency so tests can pin it)."""
    return today_in(IN)


def today_in(market: Market) -> date:
    return datetime.now(market.tz).date()
