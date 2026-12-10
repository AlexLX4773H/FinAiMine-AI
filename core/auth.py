"""Sign-in check: ask the workspace app whether a session cookie is valid.

The workspace (FinAiMine-Data's jobrunner) owns sign-in and sets the ``finaimine_session``
cookie. This module forwards that cookie to the workspace's ``GET /api/whoami`` and caches the
answer briefly. The raw cookie is only ever sent in the ``Cookie`` header; it is never stored,
logged or used as a cache key (the key is its SHA-256).
"""

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

SESSION_COOKIE = "finaimine_session"
ROLES = frozenset({"reader", "writer", "contributor", "admin"})
WHOAMI_TIMEOUT_S = 3.0
DEFAULT_MAX_ENTRIES = 4096


@dataclass(frozen=True)
class User:
    username: str
    role: str


class WorkspaceUnavailable(Exception):
    """The workspace could not give a usable yes or no."""


class SessionChecker:
    """Validates session cookies against the workspace, caching each answer for ``ttl_s``."""

    def __init__(
        self,
        workspace_url: str,
        transport: httpx.BaseTransport | None = None,
        ttl_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> None:
        self._url = f"{workspace_url.rstrip('/')}/api/whoami"
        self._ttl_s = ttl_s
        self._clock = clock
        self._max_entries = max_entries
        self._client = httpx.Client(transport=transport, timeout=WHOAMI_TIMEOUT_S, follow_redirects=False)
        # sha256(cookie) -> (expires_at, user or None); dict order is insertion order, oldest first.
        self._cache: dict[str, tuple[float, User | None]] = {}
        self._lock = threading.Lock()

    def check(self, cookie: str | None) -> User | None:
        """Return the signed-in user, or None when there is no valid session.

        Raises WorkspaceUnavailable when the workspace gives any other answer.
        """
        if not cookie:
            return None
        key = hashlib.sha256(cookie.encode()).hexdigest()

        with self._lock:
            entry = self._cache.get(key)
            if entry is not None and entry[0] > self._clock():
                return entry[1]

        user = self._ask_workspace(cookie)
        self._store(key, user)
        return user

    def _ask_workspace(self, cookie: str) -> User | None:
        try:
            response = self._client.get(self._url, headers={"Cookie": f"{SESSION_COOKIE}={cookie}"})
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
        if not isinstance(username, str) or role not in ROLES:
            raise WorkspaceUnavailable("workspace answered 200 with an unexpected body")
        return User(username=username, role=role)

    def _store(self, key: str, user: User | None) -> None:
        """Cache an answer under ``key``: drop expired entries, then the oldest beyond the cap."""
        with self._lock:
            now = self._clock()
            for stale in [k for k, (expires_at, _) in self._cache.items() if expires_at <= now]:
                del self._cache[stale]
            self._cache.pop(key, None)  # re-insert at the newest position
            self._cache[key] = (now + self._ttl_s, user)
            while len(self._cache) > self._max_entries:
                del self._cache[next(iter(self._cache))]
