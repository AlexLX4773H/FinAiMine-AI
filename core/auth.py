"""Sign-in check: ask the workspace app whether a UI session cookie is valid.

The workspace (FinAiMine-Data's jobrunner) owns sign-in and sets the ``finaimine_ui_session``
cookie for the dashboard UI (separate from the workspace's ``finaimine_session`` cookie). This
module forwards only ``finaimine_ui_session`` to ``GET /ui/whoami`` and caches the answer briefly.
The raw cookie is only ever sent in the ``Cookie`` header; it is never stored, logged or used as a
cache key (the key is its SHA-256).
"""

import hashlib
import http.cookiejar
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_args

import httpx

UI_SESSION_COOKIE = "finaimine_ui_session"
WORKSPACE_SESSION_COOKIE = "finaimine_session"
SESSION_COOKIE = UI_SESSION_COOKIE
SESSION_SCOPE_HEADER = "X-FinAiMine-Session-Scope"
Role = Literal["viewer", "reader", "writer", "contributor", "admin"]
ROLES = frozenset(get_args(Role))
# The workspace cookie is a Starlette SessionMiddleware token: base64 data, then itsdangerous's
# ".timestamp.signature". Anything else is rejected before it can reach an outgoing header.
_TOKEN = re.compile(r"[A-Za-z0-9+/=._-]{1,4096}")
WHOAMI_TIMEOUT_S = 3.0
DEFAULT_MAX_ENTRIES = 4096


def valid_session_cookie(cookie: str | None) -> bool:
    return bool(cookie and _TOKEN.fullmatch(cookie))


def predictions_from_whoami(body: dict, role: str) -> bool:
    """Read ``predictions`` from a whoami body; fall back to ``role != 'viewer'`` when missing or non-bool."""
    raw = body.get("predictions")
    return raw if isinstance(raw, bool) else role != "viewer"


def us_access_from_whoami(body: dict) -> bool:
    return body.get("us_access") is True


def account_id_from_whoami(body: dict) -> str | None:
    raw = body.get("account_id")
    return raw if isinstance(raw, str) and raw else None


@dataclass(frozen=True)
class User:
    username: str
    role: Role
    predictions: bool
    us_access: bool = False
    account_id: str | None = None  # permanent, unlike the name; None from a Data that doesn't report it


class WorkspaceUnavailable(Exception):
    """The workspace could not give a usable yes or no."""


class SessionChecker:
    """Validates UI session cookies against the workspace's /ui/whoami, caching each answer for ``ttl_s``."""

    def __init__(
        self,
        workspace_url: str,
        transport: httpx.BaseTransport | None = None,
        ttl_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> None:
        self._url = f"{workspace_url.rstrip('/')}/ui/whoami"
        self._ttl_s = ttl_s
        self._clock = clock
        self._max_entries = max_entries
        # Refuse cookies in the client jar so a Set-Cookie for one user can never leak to another.
        self._client = httpx.Client(
            transport=transport,
            timeout=WHOAMI_TIMEOUT_S,
            follow_redirects=False,
            cookies=http.cookiejar.CookieJar(http.cookiejar.DefaultCookiePolicy(allowed_domains=[])),
        )
        # sha256(cookie) -> (expires_at, user or None); dict order is insertion order, oldest first.
        self._cache: dict[str, tuple[float, User | None]] = {}
        self._lock = threading.Lock()

    def check(self, cookie: str | None) -> User | None:
        """Return the signed-in user, or None when there is no valid session.

        Raises WorkspaceUnavailable when the workspace gives any other answer.
        """
        if cookie is None or not valid_session_cookie(cookie):
            return None
        key = hashlib.sha256(cookie.encode()).hexdigest()

        with self._lock:
            entry = self._cache.get(key)
            if entry is not None and entry[0] > self._clock():
                return entry[1]

        user = self._ask_workspace(cookie)
        self._store(key, user)
        return user

    def close(self) -> None:
        self._client.close()

    def _ask_workspace(self, cookie: str) -> User | None:
        try:
            response = self._client.get(
                self._url,
                headers={"Cookie": f"{UI_SESSION_COOKIE}={cookie}", SESSION_SCOPE_HEADER: "ui"},
            )
        except httpx.HTTPError as exc:
            raise WorkspaceUnavailable(f"workspace unreachable: {type(exc).__name__}") from exc

        if response.status_code == 401:
            return None
        if response.status_code != 200:
            raise WorkspaceUnavailable(f"workspace answered {response.status_code}")

        try:
            body = response.json()
        except ValueError as exc:
            raise WorkspaceUnavailable("workspace answered 200 with invalid JSON") from exc
        if not isinstance(body, dict):
            raise WorkspaceUnavailable("workspace answered 200 with an unexpected body")
        username, role = body.get("user"), body.get("role")
        if not isinstance(username, str) or not username or not isinstance(role, str) or role not in ROLES:
            raise WorkspaceUnavailable("workspace answered 200 with an unexpected body")
        return User(
            username=username, role=role, predictions=predictions_from_whoami(body, role),
            us_access=us_access_from_whoami(body), account_id=account_id_from_whoami(body),
        )

    def _store(self, key: str, user: User | None) -> None:
        """Cache an answer under ``key``: drop expired entries, then the oldest beyond the cap."""
        with self._lock:
            now = self._clock()
            # Insertion order is expiry order (constant TTL, monotonic clock): stop at the first live entry.
            while self._cache:
                oldest = next(iter(self._cache))
                if self._cache[oldest][0] > now:
                    break
                del self._cache[oldest]
            self._cache.pop(key, None)  # re-insert at the newest position
            self._cache[key] = (now + self._ttl_s, user)
            while len(self._cache) > self._max_entries:
                del self._cache[next(iter(self._cache))]
