"""GET /api/me, and the signed-in user's saved UI state under /api/me/state/{key}."""

import json

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from api.deps import current_user, get_settings, get_state_store
from api.schemas import Me, StateOut, StatePutIn, StatePutOut
from core.auth import User
from core.state_store import (
    KEY_RE,
    MAX_VALUE_BYTES,
    MAX_VALUE_DEPTH,
    StateStore,
    VersionConflict,
    nesting_depth,
    serialise,
)

router = APIRouter()

MAX_BODY_BYTES = 512 * 1024
TOO_LARGE = "Saved state is too large."
BAD_BODY = "Send {value, version} with an integer version."
TOO_DEEP = "Saved state is nested too deeply."


@router.get("/api/me", response_model=Me)
def me(user: User = Depends(current_user)) -> Me:
    return Me(username=user.username, role=user.role)


def _check_key(key: str) -> None:
    if not KEY_RE.fullmatch(key):
        raise HTTPException(400, "Unknown state key.")


@router.get("/api/me/state/{key:path}", responses={200: {"model": StateOut}})
def get_state(
    key: str,
    user: User = Depends(current_user),
    store: StateStore = Depends(get_state_store),
) -> Response:
    _check_key(key)
    value_json, version = store.get_json(user.username, key)
    # The stored text goes out as it is: pydantic would re-serialise the value and give up on deep nesting.
    body = f'{{"key":{json.dumps(key)},"value":{value_json},"version":{version}}}'
    return Response(body, media_type="application/json")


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
    chunks: list[bytes] = []
    received = 0
    async for chunk in request.stream():  # no Content-Length, e.g. a chunked upload: stop at the limit
        received += len(chunk)
        if received > MAX_BODY_BYTES:
            raise HTTPException(413, TOO_LARGE)
        chunks.append(chunk)
    raw = b"".join(chunks)

    try:
        body = StatePutIn.model_validate(json.loads(raw), strict=True)
    except RecursionError:  # the JSON parser's own nesting limit
        raise HTTPException(422, TOO_DEEP) from None
    except (ValueError, ValidationError):
        raise HTTPException(422, BAD_BODY) from None
    if body.version < 0:
        raise HTTPException(422, BAD_BODY)
    if nesting_depth(body.value) > MAX_VALUE_DEPTH:
        raise HTTPException(422, TOO_DEEP)
    try:
        serialised = serialise(body.value)
    except ValueError:  # NaN or infinity
        raise HTTPException(422, BAD_BODY) from None
    if len(serialised) > MAX_VALUE_BYTES:
        raise HTTPException(413, TOO_LARGE)

    try:
        version = await run_in_threadpool(store.put, user.username, key, body.value, body.version)
    except VersionConflict as conflict:
        return JSONResponse({"key": key, "value": conflict.value, "version": conflict.version}, status_code=409)
    return StatePutOut(key=key, version=version)
