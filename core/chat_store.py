"""Per-user chat sessions and messages in SQLite.

Every call opens its own connection with WAL mode and ``PRAGMA foreign_keys=ON``,
using ``BEGIN IMMEDIATE`` for writes so concurrent requests remain safe across
threads and processes.
"""

import base64
import binascii
import json
import re
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Literal
from uuid import uuid4

from core.markets import IN, MarketId

ChatContext = dict

DEFAULT_TITLE = "New chat"
_VALID_ROLES = ("user", "assistant")
_VALID_STATUSES = ("complete", "stopped", "failed")
_CURSOR_RE = re.compile(r"[A-Za-z0-9_-]+={0,2}")
_BUSY_TIMEOUT_SECONDS = 30.0

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS chat_sessions (
        id           TEXT PRIMARY KEY,
        username     TEXT NOT NULL,
        title        TEXT NOT NULL,
        context_json TEXT,
        created_at   TEXT NOT NULL,
        updated_at   TEXT NOT NULL,
        market       TEXT NOT NULL DEFAULT 'IN'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chat_messages (
        id           TEXT PRIMARY KEY,
        session_id   TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
        seq          INTEGER NOT NULL,
        role         TEXT NOT NULL,
        text         TEXT NOT NULL,
        status       TEXT NOT NULL,
        steps_json   TEXT NOT NULL,
        sources_json TEXT NOT NULL,
        context_json TEXT,
        created_at   TEXT NOT NULL,
        elapsed_ms   INTEGER,
        predictions  INTEGER,
        cross_country INTEGER NOT NULL DEFAULT 0,
        uses_us      INTEGER NOT NULL DEFAULT 0,
        suggestions_json TEXT NOT NULL DEFAULT '[]',
        UNIQUE (session_id, seq)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chat_daily_questions (
        username TEXT PRIMARY KEY,
        day      TEXT NOT NULL,
        asked    INTEGER NOT NULL
    )
    """,
)

_SESSION_SELECT = """
SELECT s.id,
       s.username,
       s.title,
       s.context_json,
       s.created_at,
       s.updated_at,
       (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count,
       s.market
FROM chat_sessions s
"""


@dataclass(frozen=True)
class SessionRecord:
    """One chat session belonging to a single user."""

    id: str
    username: str
    title: str
    context: ChatContext | None
    created_at: datetime
    updated_at: datetime
    message_count: int
    market: MarketId = "IN"


@dataclass(frozen=True)
class MessageRecord:
    """One message stored inside a chat session."""

    id: str
    session_id: str
    seq: int
    role: Literal["user", "assistant"]
    text: str
    status: Literal["complete", "stopped", "failed"]
    steps: list[dict]
    sources: list[dict]
    context: ChatContext | None
    created_at: datetime
    elapsed_ms: int | None
    predictions: bool | None = None  # whether the account could see predictions; None before it was recorded
    cross_country: bool = False
    uses_us: bool = False
    suggestions: list[str] = field(default_factory=list)


class BadCursor(ValueError):
    """Raised when a session-list pagination cursor is malformed."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _format_ts(dt: datetime) -> str:
    # Fixed microsecond width keeps ISO strings and SQLite lexicographical order identical.
    return _to_utc(dt).isoformat(timespec="microseconds")


def _parse_ts(raw: str) -> datetime:
    return _to_utc(datetime.fromisoformat(raw))


def _dump_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _encode_cursor(updated_at: datetime, session_id: str) -> str:
    payload = f"{_format_ts(updated_at)}|{session_id}".encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[str, str]:
    if not isinstance(cursor, str) or not _CURSOR_RE.fullmatch(cursor):
        raise BadCursor("malformed cursor")
    try:
        raw = base64.b64decode(cursor.encode("ascii"), altchars=b"-_", validate=True).decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError, binascii.Error, ValueError) as exc:
        raise BadCursor("malformed cursor") from exc
    parts = raw.split("|")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise BadCursor("malformed cursor")
    ts_raw, session_id = parts
    if "T" not in ts_raw and "t" not in ts_raw and " " not in ts_raw:
        raise BadCursor("malformed cursor")
    try:
        dt = datetime.fromisoformat(ts_raw)
    except ValueError as exc:
        raise BadCursor("malformed cursor") from exc
    if dt.tzinfo is None:
        raise BadCursor("malformed cursor")
    return _format_ts(dt), session_id


def _row_to_session(row: tuple[Any, ...]) -> SessionRecord:
    return SessionRecord(
        id=row[0],
        username=row[1],
        title=row[2],
        context=json.loads(row[3]) if row[3] is not None else None,
        created_at=_parse_ts(row[4]),
        updated_at=_parse_ts(row[5]),
        message_count=row[6],
        market=row[7],
    )


def _row_to_message(row: tuple[Any, ...]) -> MessageRecord:
    return MessageRecord(
        id=row[0],
        session_id=row[1],
        seq=row[2],
        role=row[3],
        text=row[4],
        status=row[5],
        steps=json.loads(row[6]),
        sources=json.loads(row[7]),
        context=json.loads(row[8]) if row[8] is not None else None,
        created_at=_parse_ts(row[9]),
        elapsed_ms=row[10],
        predictions=None if row[11] is None else bool(row[11]),
        cross_country=bool(row[12]),
        uses_us=bool(row[13]),
        suggestions=json.loads(row[14]),
    )


class ChatStore:
    """SQLite-backed store for per-user chat sessions and their messages."""

    def __init__(self, path: Path, *, clock: Callable[[], datetime] | None = None) -> None:
        self._path = Path(path)
        self._clock = clock or _utc_now
        if str(self._path) != ":memory:":
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._enable_wal()
        with self._write() as conn:
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
            for table, additions in (
                ("chat_sessions", {"market": "TEXT NOT NULL DEFAULT 'IN'"}),
                ("chat_messages", {
                    "predictions": "INTEGER",
                    "cross_country": "INTEGER NOT NULL DEFAULT 0",
                    "uses_us": "INTEGER NOT NULL DEFAULT 0",
                    "suggestions_json": "TEXT NOT NULL DEFAULT '[]'",
                }),
            ):
                columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
                for column, definition in additions.items():
                    if column not in columns:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_market_updated "
                "ON chat_sessions (username, market, updated_at DESC, id DESC)"
            )
            conn.execute("DROP INDEX IF EXISTS idx_chat_sessions_user_updated")
            conn.execute("PRAGMA user_version = 4")

    def _enable_wal(self) -> None:
        # SQLite can skip the busy handler when concurrent startup attempts switch journal mode.
        deadline = monotonic() + _BUSY_TIMEOUT_SECONDS
        with closing(self._connect()) as conn:
            while True:
                try:
                    if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                        conn.execute("PRAGMA journal_mode=WAL").fetchone()
                    return
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or monotonic() >= deadline:
                        raise
                    sleep(0.01)

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None lets _write() manage BEGIN IMMEDIATE / COMMIT explicitly.
        conn = sqlite3.connect(self._path, timeout=_BUSY_TIMEOUT_SECONDS, isolation_level=None)
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def create_session(
        self, username: str, context: ChatContext | None, *, market: MarketId = "IN"
    ) -> SessionRecord:
        """Create a new chat session owned by ``username`` with the default title."""
        session_id = uuid4().hex
        now_dt = _to_utc(self._clock())
        now_str = _format_ts(now_dt)
        context_json = _dump_json(context) if context is not None else None
        with self._write() as conn:
            conn.execute(
                "INSERT INTO chat_sessions (id, username, title, context_json, created_at, updated_at, market) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, username, DEFAULT_TITLE, context_json, now_str, now_str, market),
            )
        return SessionRecord(
            id=session_id,
            username=username,
            title=DEFAULT_TITLE,
            context=json.loads(context_json) if context_json is not None else None,
            created_at=now_dt,
            updated_at=now_dt,
            message_count=0,
            market=market,
        )

    def list_sessions(
        self, username: str, limit: int, cursor: str | None, *, market: MarketId = "IN"
    ) -> tuple[list[SessionRecord], str | None]:
        """List ``username``'s sessions newest-first using opaque keyset pagination."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        decoded = _decode_cursor(cursor) if cursor is not None else None

        with closing(self._connect()) as conn:
            if decoded is None:
                rows = conn.execute(
                    f"{_SESSION_SELECT} WHERE s.username = ? AND s.market = ? "
                    "ORDER BY s.updated_at DESC, s.id DESC LIMIT ?",
                    (username, market, limit + 1),
                ).fetchall()
            else:
                cursor_updated_at, cursor_id = decoded
                rows = conn.execute(
                    f"{_SESSION_SELECT} "
                    "WHERE s.username = ? AND s.market = ? AND (s.updated_at, s.id) < (?, ?) "
                    "ORDER BY s.updated_at DESC, s.id DESC LIMIT ?",
                    (username, market, cursor_updated_at, cursor_id, limit + 1),
                ).fetchall()

        has_more = len(rows) > limit
        records = [_row_to_session(row) for row in rows[:limit]]
        next_cursor = _encode_cursor(records[-1].updated_at, records[-1].id) if has_more and records else None
        return records, next_cursor

    def get_session(self, username: str, session_id: str) -> SessionRecord | None:
        """Return the session if it exists and belongs to ``username``, else ``None``."""
        with closing(self._connect()) as conn:
            return self._fetch_session(conn, username, session_id)

    def rename_session(self, username: str, session_id: str, title: str) -> SessionRecord | None:
        """Update the session title without changing ``updated_at``, or return ``None``."""
        with self._write() as conn:
            cur = conn.execute(
                "UPDATE chat_sessions SET title = ? WHERE id = ? AND username = ?",
                (title, session_id, username),
            )
            if cur.rowcount == 0:
                return None
            return self._fetch_session(conn, username, session_id)

    def delete_session(self, username: str, session_id: str) -> bool:
        """Delete ``username``'s session and cascade to its messages; return whether one existed."""
        with self._write() as conn:
            cur = conn.execute(
                "DELETE FROM chat_sessions WHERE id = ? AND username = ?",
                (session_id, username),
            )
            return cur.rowcount > 0

    def take_question(self, username: str, limit: int) -> bool:
        """Count one question for ``username`` today (India time); ``False``, uncounted, once ``limit`` is reached.

        Kept apart from the messages, so deleting a chat doesn't give its questions back.
        """
        day = _to_utc(self._clock()).astimezone(IN.tz).date().isoformat()
        with self._write() as conn:
            cur = conn.execute(
                "INSERT INTO chat_daily_questions (username, day, asked) VALUES (?, ?, 1) "
                "ON CONFLICT (username) DO UPDATE SET "
                "asked = CASE WHEN day = excluded.day THEN asked + 1 ELSE 1 END, day = excluded.day "
                "WHERE day <> excluded.day OR asked < ?",
                (username, day, limit),
            )
            return cur.rowcount > 0

    def add_message(
        self,
        username: str,
        session_id: str,
        *,
        role: str,
        text: str,
        status: str = "complete",
        steps: Sequence[dict] = (),
        sources: Sequence[dict] = (),
        context: ChatContext | None = None,
        elapsed_ms: int | None = None,
        message_id: str | None = None,
        predictions: bool | None = None,
        cross_country: bool = False,
        uses_us: bool = False,
    ) -> MessageRecord:
        """Append a message to ``username``'s session and bump ``updated_at``."""
        if role not in _VALID_ROLES:
            raise ValueError(f"role must be one of {_VALID_ROLES}, got {role!r}")
        if status not in _VALID_STATUSES:
            raise ValueError(f"status must be one of {_VALID_STATUSES}, got {status!r}")

        msg_id = message_id if message_id is not None else uuid4().hex
        steps_json = _dump_json(list(steps))
        sources_json = _dump_json(list(sources))
        context_json = _dump_json(context) if context is not None else None

        with self._write() as conn:
            owner_row = conn.execute(
                "SELECT 1 FROM chat_sessions WHERE id = ? AND username = ?",
                (session_id, username),
            ).fetchone()
            if owner_row is None:
                raise LookupError(f"No such chat session: {session_id}")

            seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM chat_messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]
            now_dt = _to_utc(self._clock())
            now_str = _format_ts(now_dt)

            conn.execute(
                "INSERT INTO chat_messages "
                "(id, session_id, seq, role, text, status, steps_json, sources_json, context_json, created_at, "
                "elapsed_ms, predictions, cross_country, uses_us) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    msg_id,
                    session_id,
                    seq,
                    role,
                    text,
                    status,
                    steps_json,
                    sources_json,
                    context_json,
                    now_str,
                    elapsed_ms,
                    None if predictions is None else int(predictions),
                    int(cross_country),
                    int(uses_us),
                ),
            )
            conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE id = ? AND username = ?",
                (now_str, session_id, username),
            )

        return MessageRecord(
            id=msg_id,
            session_id=session_id,
            seq=seq,
            role=role,
            text=text,
            status=status,
            steps=json.loads(steps_json),
            sources=json.loads(sources_json),
            context=json.loads(context_json) if context_json is not None else None,
            created_at=now_dt,
            elapsed_ms=elapsed_ms,
            predictions=predictions,
            cross_country=cross_country,
            uses_us=uses_us,
        )

    def messages(self, username: str, session_id: str) -> list[MessageRecord]:
        """Return all messages in ``username``'s session ordered oldest-first."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT m.id, m.session_id, m.seq, m.role, m.text, m.status, "
                "m.steps_json, m.sources_json, m.context_json, m.created_at, m.elapsed_ms, m.predictions, "
                "m.cross_country, m.uses_us, m.suggestions_json "
                "FROM chat_messages m "
                "JOIN chat_sessions s ON s.id = m.session_id "
                "WHERE m.session_id = ? AND s.username = ? "
                "ORDER BY m.seq ASC",
                (session_id, username),
            ).fetchall()
        return [_row_to_message(row) for row in rows]

    def save_suggestions(self, username: str, session_id: str, message_id: str, questions: list[str]) -> bool:
        """Attach once, only while this is still the owner's latest completed answer."""
        with self._write() as conn:
            return conn.execute(
                """
                UPDATE chat_messages SET suggestions_json = ?
                WHERE id = ? AND session_id = ? AND role = 'assistant' AND status = 'complete'
                  AND suggestions_json = '[]'
                  AND session_id IN (SELECT id FROM chat_sessions WHERE username = ?)
                  AND seq = (SELECT MAX(seq) FROM chat_messages WHERE session_id = ?)
                """,
                (_dump_json(questions), message_id, session_id, username, session_id),
            ).rowcount == 1

    def set_title_if_default(self, username: str, session_id: str, title: str) -> bool:
        """Set the session title only if it is still ``DEFAULT_TITLE``, leaving ``updated_at`` unchanged."""
        with self._write() as conn:
            cur = conn.execute(
                "UPDATE chat_sessions SET title = ? WHERE id = ? AND username = ? AND title = ?",
                (title, session_id, username, DEFAULT_TITLE),
            )
            return cur.rowcount > 0

    @staticmethod
    def _fetch_session(conn: sqlite3.Connection, username: str, session_id: str) -> SessionRecord | None:
        row = conn.execute(
            f"{_SESSION_SELECT} WHERE s.id = ? AND s.username = ?",
            (session_id, username),
        ).fetchone()
        return _row_to_session(row) if row is not None else None
