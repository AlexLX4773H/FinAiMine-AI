"""GET /api/me, and the signed-in user's saved UI state under /api/me/state/{key}."""

import json

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from api.deps import current_user, get_settings, get_state_store
from api.schemas import Me, StateOut, StatePutIn, StatePutOut
from core.auth import User
from core.state_store import KEY_RE, MAX_VALUE_BYTES, StateStore, VersionConflict, serialise

router = APIRouter()

MAX_BODY_BYTES = 512 * 1024
TOO_LARGE = "Saved state is too large."
BAD_BODY = "Send {value, version} with an integer version."


@router.get("/api/me", response_model=Me)
def me(user: User = Depends(current_user)) -> Me:
    return Me(username=user.username, role=user.role)


def _check_key(key: str) -> None:
    if not KEY_RE.fullmatch(key):
        raise HTTPException(400, "Unknown state key.")


@router.get("/api/me/state/{key:path}", response_model=StateOut)
def get_state(
    key: str,
    user: User = Depends(current_user),
    store: StateStore = Depends(get_state_store),
) -> StateOut:
    _check_key(key)
    value, version = store.get(user.username, key)
    return StateOut(key=key, value=value, version=version)


def _check_csrf(request: Request) -> None:
    """Refuse cross-site writes before the body is read.

    Other apps on the same host count as same-site, so SameSite cookies don't stop them, and a
    ``text/plain`` request skips the CORS preflight. Requiring JSON and a known Origin closes both.
    """
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(415, "Send JSON.")
    origin = request.headers.get("origin")
    if origin is not None:
        own_origin = f"{request.url.scheme}://{request.url.netloc}"
        if origin != own_origin and origin not in get_settings(request).ui_origins:
            raise HTTPException(403, "Origin not allowed.")


def _declared_length(request: Request) -> int:
    try:
        return int(request.headers.get("content-length", "0"))
    except ValueError:
        raise HTTPException(400, "Bad Content-Length.") from None


@router.put("/api/me/state/{key:path}", response_model=StatePutOut, responses={409: {"model": StateOut}})
async def put_state(
    key: str,
    request: Request,
    user: User = Depends(current_user),
    store: StateStore = Depends(get_state_store),
):
    _check_csrf(request)
    _check_key(key)
    if _declared_length(request) > MAX_BODY_BYTES:
        raise HTTPException(413, TOO_LARGE)
    raw = await request.body()
    if len(raw) > MAX_BODY_BYTES:  # no Content-Length, e.g. a chunked upload
        raise HTTPException(413, TOO_LARGE)

    try:
        body = StatePutIn.model_validate(json.loads(raw), strict=True)
    except (ValueError, RecursionError, ValidationError):
        raise HTTPException(422, BAD_BODY) from None
    if body.version < 0:
        raise HTTPException(422, BAD_BODY)
    try:
        serialised = serialise(body.value)
    except (ValueError, RecursionError):  # NaN or infinity, or nesting too deep
        raise HTTPException(422, BAD_BODY) from None
    if len(serialised) > MAX_VALUE_BYTES:
        raise HTTPException(413, TOO_LARGE)

    try:
        version = await run_in_threadpool(store.put, user.username, key, body.value, body.version)
    except VersionConflict as conflict:
        stored = StateOut(key=key, value=conflict.value, version=conflict.version)
        return JSONResponse(stored.model_dump(), status_code=409)
    return StatePutOut(key=key, version=version)
