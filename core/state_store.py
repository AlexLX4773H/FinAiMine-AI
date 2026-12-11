"""Per-user saved UI state in SQLite, with optimistic versions.

The server stores each value as JSON text and never interprets it; the shapes belong to the UI.
Every call opens its own connection, so the store is safe to share between threads and processes.
"""

import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

KEY_RE = re.compile(r"^(watchlist|layouts|formulas|prefs|drawings:[A-Z0-9&-]{1,20})$")
MAX_VALUE_BYTES = 256 * 1024
MAX_VALUE_DEPTH = 64

_SCHEMA = """
CREATE TABLE IF NOT EXISTS user_state (
    username   TEXT NOT NULL,
    key        TEXT NOT NULL,
    value_json TEXT NOT NULL,
    version    INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (username, key)
)
"""


class VersionConflict(Exception):
    """The stored version differs from the one the caller last read."""

    def __init__(self, value: Any | None, version: int) -> None:
        super().__init__(f"stored version is {version}")
        self.value = value
        self.version = version


def serialise(value: Any) -> bytes:
    """The compact UTF-8 JSON form that is stored and size-checked.

    Raises ``ValueError`` for NaN or infinity, which JSON cannot carry.
    """
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def nesting_depth(value: Any) -> int:
    """How many containers deep ``value`` goes (a scalar is 0, ``[[1]]`` is 2). Iterative, so it can't overflow."""
    deepest = 0
    stack = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            children = node.values()
        elif isinstance(node, list):
            children = node
        else:
            continue
        depth += 1
        deepest = max(deepest, depth)
        stack.extend((child, depth) for child in children)
    return deepest


class StateStore:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None: no implicit transactions, so put() controls BEGIN IMMEDIATE itself.
        return sqlite3.connect(self._path, timeout=5, isolation_level=None)

    def get(self, username: str, key: str) -> tuple[Any | None, int]:
        """The stored ``(value, version)``, or ``(None, 0)`` when nothing is saved."""
        value_json, version = self.get_json(username, key)
        return json.loads(value_json), version

    def get_json(self, username: str, key: str) -> tuple[str, int]:
        """The stored value as JSON text and its version; ``("null", 0)`` when nothing is saved.

        Lets a route send the value on without parsing and re-serialising it.
        """
        with closing(self._connect()) as conn:
            return self._read_json(conn, username, key)

    def put(self, username: str, key: str, value: Any, expected_version: int) -> int:
        """Save ``value`` and return the new version, or raise ``VersionConflict``."""
        value_json = serialise(value).decode("utf-8")
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                stored_value, stored_version = self._read(conn, username, key)
                if stored_version != expected_version:
                    raise VersionConflict(stored_value, stored_version)
                new_version = stored_version + 1
                conn.execute(
                    "INSERT INTO user_state (username, key, value_json, version, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT (username, key) DO UPDATE SET "
                    "value_json = excluded.value_json, version = excluded.version, updated_at = excluded.updated_at",
                    (username, key, value_json, new_version, datetime.now(timezone.utc).isoformat()),
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            return new_version

    @staticmethod
    def _read_json(conn: sqlite3.Connection, username: str, key: str) -> tuple[str, int]:
        row = conn.execute(
            "SELECT value_json, version FROM user_state WHERE username = ? AND key = ?", (username, key)
        ).fetchone()
        return ("null", 0) if row is None else (row[0], row[1])

    @classmethod
    def _read(cls, conn: sqlite3.Connection, username: str, key: str) -> tuple[Any | None, int]:
        value_json, version = cls._read_json(conn, username, key)
        return json.loads(value_json), version
