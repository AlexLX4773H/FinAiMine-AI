import base64
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from core.chat_store import DEFAULT_TITLE, BadCursor, ChatStore, MessageRecord, SessionRecord


def _make_clock(start: datetime | None = None):
    current = start or datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)

    def now() -> datetime:
        return current

    def advance(seconds: float) -> datetime:
        nonlocal current
        current = current + timedelta(seconds=seconds)
        return current

    return now, advance


def test_create_then_get_round_trips(tmp_path):
    store = ChatStore(tmp_path / "state" / "chat.db")
    context = {"kind": "stock", "symbol": "RELIANCE"}

    created = store.create_session("alice", context)

    assert isinstance(created, SessionRecord)
    assert len(created.id) == 32
    assert created.username == "alice"
    assert created.title == DEFAULT_TITLE == "New chat"
    assert created.context == context
    assert created.created_at == created.updated_at
    assert created.message_count == 0

    fetched = store.get_session("alice", created.id)
    assert fetched == created

    no_context = store.create_session("alice", None)
    assert no_context.context is None
    assert store.get_session("alice", no_context.id) == no_context


def test_schema_version_and_wal(tmp_path):
    db_path = tmp_path / "chat.db"
    ChatStore(db_path)

    with sqlite3.connect(db_path) as conn:
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        user_version = conn.execute("PRAGMA user_version").fetchone()[0]
        indexes = [r[1] for r in conn.execute("PRAGMA index_list('chat_sessions')").fetchall()]

    assert journal_mode.lower() == "wal"
    assert user_version == 4
    assert any("chat_sessions" in name or "user" in name for name in indexes)


def test_predictions_flag_round_trips_and_an_older_database_is_upgraded(tmp_path):
    db_path = tmp_path / "chat.db"
    store = ChatStore(db_path)
    sess = store.create_session("alice", None)
    store.add_message("alice", sess.id, role="assistant", text="old answer")
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("ALTER TABLE chat_messages DROP COLUMN predictions")
        conn.commit()

    for _ in range(2):  # opening it again must not try to add the column twice
        store = ChatStore(db_path)
    added = [store.add_message("alice", sess.id, role="assistant", text="new", predictions=on) for on in (True, False)]

    loaded = store.messages("alice", sess.id)
    assert [(m.text, m.predictions) for m in loaded] == [("old answer", None), ("new", True), ("new", False)]
    assert loaded[1:] == added


def test_users_never_see_each_others_sessions(tmp_path):
    store = ChatStore(tmp_path / "chat.db")
    alice_sess = store.create_session("alice", {"kind": "watchlist"})
    store.rename_session("alice", alice_sess.id, "Alice's private title")
    store.add_message("alice", alice_sess.id, role="user", text="What is on my watchlist?")

    assert store.get_session("bob", alice_sess.id) is None
    assert store.rename_session("bob", alice_sess.id, "Hijacked") is None
    assert store.set_title_if_default("bob", alice_sess.id, "Hijacked") is False
    assert store.delete_session("bob", alice_sess.id) is False
    assert store.messages("bob", alice_sess.id) == []
    with pytest.raises(LookupError):
        store.add_message("bob", alice_sess.id, role="user", text="Sneaky")
    assert store.list_sessions("bob", limit=10, cursor=None) == ([], None)

    bob_sess = store.create_session("bob", None)
    alice_sessions, _ = store.list_sessions("alice", limit=10, cursor=None)
    assert [s.id for s in alice_sessions] == [alice_sess.id]
    assert bob_sess.id != alice_sess.id

    with pytest.raises(LookupError):
        store.add_message("alice", "missing-session-id", role="user", text="Missing")

    alice_after = store.get_session("alice", alice_sess.id)
    assert alice_after is not None
    assert alice_after.title == "Alice's private title"
    assert alice_after.message_count == 1
    assert len(store.messages("alice", alice_sess.id)) == 1


def test_list_is_newest_first_and_pages_with_a_cursor(tmp_path):
    now, advance = _make_clock()
    store = ChatStore(tmp_path / "chat.db", clock=now)

    created: list[SessionRecord] = []
    for i in range(5):
        advance(10)
        created.append(store.create_session("alice", None))

    expected_ids = [s.id for s in reversed(created)]

    page1, cursor1 = store.list_sessions("alice", limit=2, cursor=None)
    assert len(page1) == 2
    assert cursor1 is not None

    page2, cursor2 = store.list_sessions("alice", limit=2, cursor=cursor1)
    assert len(page2) == 2
    assert cursor2 is not None

    page3, cursor3 = store.list_sessions("alice", limit=2, cursor=cursor2)
    assert len(page3) == 1
    assert cursor3 is None

    seen_ids = [s.id for s in page1 + page2 + page3]
    assert seen_ids == expected_ids
    assert len(set(seen_ids)) == 5

    # Adding a message to the oldest session bumps its updated_at and moves it to the top.
    oldest = created[0]
    advance(10)
    store.add_message("alice", oldest.id, role="user", text="Revive oldest chat")

    reordered, _ = store.list_sessions("alice", limit=10, cursor=None)
    assert reordered[0].id == oldest.id
    assert reordered[0].message_count == 1
    assert [s.id for s in reordered[1:]] == expected_ids[:-1]


def test_list_pagination_is_stable_across_equal_timestamps(tmp_path):
    now, _ = _make_clock()
    store = ChatStore(tmp_path / "chat.db", clock=now)

    sessions = [store.create_session("alice", None) for _ in range(5)]
    expected_ids = sorted([s.id for s in sessions], reverse=True)

    collected: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        page, cursor = store.list_sessions("alice", limit=2, cursor=cursor)
        collected.extend(s.id for s in page)
        pages += 1
        if cursor is None:
            break

    assert pages == 3
    assert collected == expected_ids


@pytest.mark.parametrize(
    "bad_cursor",
    [
        "",
        "x",
        "not-base64",
        base64.urlsafe_b64encode(b"no-pipe").decode("ascii"),
        base64.urlsafe_b64encode(b"not-a-timestamp|abc123").decode("ascii"),
        base64.urlsafe_b64encode(b"2026-12-21|abc123").decode("ascii"),
        base64.urlsafe_b64encode(b"2026-12-21T10:00:00+00:00|").decode("ascii"),
        base64.urlsafe_b64encode(b"2026-12-21T10:00:00+00:00|a|b").decode("ascii"),
        base64.b64encode(b"2026-12-21T10:00:00+00:00|\xff").decode("ascii"),
    ],
)
def test_bad_cursor_raises_bad_cursor(tmp_path, bad_cursor):
    store = ChatStore(tmp_path / "chat.db")
    store.create_session("alice", None)

    with pytest.raises(BadCursor):
        store.list_sessions("alice", limit=10, cursor=bad_cursor)


def test_messages_keep_order_steps_and_sources(tmp_path):
    now, advance = _make_clock()
    store = ChatStore(tmp_path / "chat.db", clock=now)
    sess = store.create_session("alice", {"kind": "stock", "symbol": "RELIANCE"})

    advance(1)
    user_msg = store.add_message(
        "alice",
        sess.id,
        role="user",
        text="How did RELIANCE close?",
        context={"kind": "stock", "symbol": "RELIANCE"},
    )

    steps = [
        {
            "id": "call_1",
            "tool": "get_stock",
            "label": "Reading RELIANCE",
            "state": "done",
            "source": "gold_stock_features",
            "as_of": "2026-12-18",
        }
    ]
    sources = [{"table": "gold_stock_features", "as_of": "2026-12-18"}]

    advance(2)
    assistant_msg = store.add_message(
        "alice",
        sess.id,
        role="assistant",
        text="RELIANCE closed at ₹1,285.40.",
        status="complete",
        steps=steps,
        sources=sources,
        elapsed_ms=1450,
        message_id="custom-msg-id",
    )

    assert isinstance(user_msg, MessageRecord)
    assert user_msg.seq == 1
    assert user_msg.steps == []
    assert user_msg.sources == []
    assert user_msg.context == {"kind": "stock", "symbol": "RELIANCE"}
    assert user_msg.elapsed_ms is None

    assert assistant_msg.id == "custom-msg-id"
    assert assistant_msg.seq == 2
    assert assistant_msg.status == "complete"
    assert assistant_msg.steps == steps
    assert assistant_msg.sources == sources
    assert assistant_msg.context is None
    assert assistant_msg.elapsed_ms == 1450

    loaded = store.messages("alice", sess.id)
    assert loaded == [user_msg, assistant_msg]
    fetched_sess = store.get_session("alice", sess.id)
    assert fetched_sess is not None
    assert fetched_sess.message_count == 2


def test_delete_cascades_messages(tmp_path):
    db_path = tmp_path / "chat.db"
    store = ChatStore(db_path)
    sess = store.create_session("alice", None)
    store.add_message("alice", sess.id, role="user", text="First")
    store.add_message("alice", sess.id, role="assistant", text="Second")

    assert store.delete_session("alice", sess.id) is True
    assert store.delete_session("alice", sess.id) is False
    assert store.get_session("alice", sess.id) is None
    assert store.messages("alice", sess.id) == []

    with sqlite3.connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM chat_messages WHERE session_id = ?", (sess.id,)).fetchone()[0]
    assert count == 0


def test_set_title_if_default_only_once(tmp_path):
    now, advance = _make_clock()
    store = ChatStore(tmp_path / "chat.db", clock=now)
    sess = store.create_session("alice", None)
    created_updated_at = sess.updated_at

    advance(60)
    assert store.set_title_if_default("alice", sess.id, "RELIANCE performance") is True
    assert store.set_title_if_default("alice", sess.id, "Should be ignored") is False
    loaded = store.get_session("alice", sess.id)
    assert loaded is not None
    assert loaded.title == "RELIANCE performance"
    assert loaded.updated_at == created_updated_at

    sess2 = store.create_session("alice", None)
    renamed = store.rename_session("alice", sess2.id, "Manually named")
    assert renamed is not None
    assert renamed.title == "Manually named"
    assert renamed.updated_at == sess2.updated_at
    assert store.set_title_if_default("alice", sess2.id, "Auto title") is False
    loaded2 = store.get_session("alice", sess2.id)
    assert loaded2 is not None
    assert loaded2.title == "Manually named"


def test_concurrent_add_message_keeps_seq_unique(tmp_path):
    db_path = tmp_path / "chat.db"
    store = ChatStore(db_path)
    sess = store.create_session("alice", None)

    threads = 8
    per_thread = 10
    stores = [ChatStore(db_path) for _ in range(threads)]
    barrier = threading.Barrier(threads)
    errors: list[BaseException] = []

    def worker(idx: int) -> None:
        barrier.wait()
        try:
            for j in range(per_thread):
                stores[idx].add_message("alice", sess.id, role="user", text=f"t{idx}-m{j}")
        except BaseException as exc:
            errors.append(exc)

    workers = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()

    assert errors == []
    msgs = store.messages("alice", sess.id)
    assert len(msgs) == threads * per_thread
    assert [m.seq for m in msgs] == list(range(1, threads * per_thread + 1))
    fetched = store.get_session("alice", sess.id)
    assert fetched is not None
    assert fetched.message_count == threads * per_thread


def test_times_are_utc_aware(tmp_path):
    store = ChatStore(tmp_path / "chat.db")
    sess = store.create_session("alice", None)
    msg = store.add_message("alice", sess.id, role="user", text="Hello")

    assert sess.created_at.tzinfo == timezone.utc
    assert sess.updated_at.tzinfo == timezone.utc
    assert msg.created_at.tzinfo == timezone.utc

    fetched = store.get_session("alice", sess.id)
    assert fetched is not None
    assert fetched.created_at.tzinfo == timezone.utc
    assert fetched.updated_at.tzinfo == timezone.utc

    loaded_msgs = store.messages("alice", sess.id)
    assert len(loaded_msgs) == 1
    assert loaded_msgs[0].created_at.tzinfo == timezone.utc

    ist = timezone(timedelta(hours=5, minutes=30))
    ist_store = ChatStore(tmp_path / "ist_chat.db", clock=lambda: datetime(2026, 12, 21, 20, 0, 0, tzinfo=ist))
    ist_sess = ist_store.create_session("alice", None)
    assert ist_sess.created_at == datetime(2026, 12, 21, 14, 30, 0, tzinfo=timezone.utc)
    assert ist_sess.created_at.tzinfo == timezone.utc


def test_version_one_migrates_without_changing_old_content(tmp_path):
    path = tmp_path / "legacy.db"
    timestamp = "2026-12-21T10:00:00.000000+00:00"
    session = ("legacy", "alice", "Old chat", '{"kind":"watchlist"}', timestamp, timestamp)
    message = ("answer", "legacy", 1, "assistant", "Old answer", "complete",
               "[]", '[{"table":"prices","as_of":null}]', None, timestamp, 42, 1)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE chat_sessions (
                id TEXT PRIMARY KEY, username TEXT NOT NULL, title TEXT NOT NULL,
                context_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE INDEX idx_chat_sessions_user_updated
                ON chat_sessions (username, updated_at DESC, id DESC);
            CREATE TABLE chat_messages (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                seq INTEGER NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL, status TEXT NOT NULL,
                steps_json TEXT NOT NULL, sources_json TEXT NOT NULL, context_json TEXT,
                created_at TEXT NOT NULL, elapsed_ms INTEGER, predictions INTEGER, UNIQUE (session_id, seq)
            );
            PRAGMA user_version = 1;
        """)
        conn.execute("INSERT INTO chat_sessions VALUES (?, ?, ?, ?, ?, ?)", session)
        conn.execute("INSERT INTO chat_messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", message)

    start = threading.Barrier(2)

    def open_at_once():
        start.wait(timeout=5)
        return ChatStore(path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(open_at_once)
        second = pool.submit(open_at_once)
        assert first.result().get_session("alice", "legacy").market == "IN"
        assert second.result().get_session("alice", "legacy").market == "IN"

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA user_version = 1")
        conn.execute(
            "INSERT INTO chat_sessions (id, username, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("later", "alice", "Written by old app", timestamp, timestamp),
        )

    store = ChatStore(path)
    assert {record.id: record.market for record in store.list_sessions("alice", 10, None)[0]} == {
        "legacy": "IN", "later": "IN",
    }
    assert store.list_sessions("alice", 10, None, market="US") == ([], None)
    assert store.messages("alice", "legacy")[0].cross_country is False
    assert store.messages("alice", "legacy")[0].uses_us is False
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (4,)
        assert conn.execute("SELECT * FROM chat_sessions WHERE id = 'legacy'").fetchone() == (*session, "IN")
        assert conn.execute("SELECT * FROM chat_messages").fetchone() == (*message, 0, 0, "[]")


def test_market_paging_filters_before_limit_and_uses_index(tmp_path):
    path = tmp_path / "chat.db"
    clock, advance = _make_clock()
    store = ChatStore(path, clock=clock)
    expected = {"IN": [], "US": []}
    for market in ("IN", "US") * 5:
        expected[market].insert(0, store.create_session("alice", None, market=market).id)
        advance(1)
    for market, ids in expected.items():
        page, cursor = store.list_sessions("alice", 2, None, market=market)
        assert [record.id for record in page] == ids[:2]
        page, cursor = store.list_sessions("alice", 2, cursor, market=market)
        assert [record.id for record in page] == ids[2:4]
        page, cursor = store.list_sessions("alice", 2, cursor, market=market)
        assert [record.id for record in page] == ids[4:]
        assert cursor is None

    with closing(sqlite3.connect(path)) as conn:
        plan = conn.execute(
            "EXPLAIN QUERY PLAN SELECT id FROM chat_sessions WHERE username = ? AND market = ? "
            "ORDER BY updated_at DESC, id DESC LIMIT ?", ("alice", "US", 2),
        ).fetchall()
    assert any("username=? AND market=?" in row[3] for row in plan)
    assert all("TEMP B-TREE" not in row[3] for row in plan)


def test_daily_questions_stop_at_the_limit_and_start_again_at_midnight_in_india(tmp_path):
    now = datetime(2027, 1, 1, 18, 29, tzinfo=timezone.utc)  # 23:59 in India
    store = ChatStore(tmp_path / "chat.db", clock=lambda: now)

    assert [store.take_question("alice", 2) for _ in range(3)] == [True, True, False]
    assert store.take_question("bob", 2)
    assert not ChatStore(tmp_path / "chat.db", clock=lambda: now).take_question("alice", 2)  # kept over a restart

    now += timedelta(minutes=1)
    assert [store.take_question("alice", 2) for _ in range(3)] == [True, True, False]


def test_deleting_chats_does_not_give_questions_back(tmp_path):
    store = ChatStore(tmp_path / "chat.db")
    session = store.create_session("alice", None)
    assert store.take_question("alice", 1)
    assert store.delete_session("alice", session.id)
    assert not store.take_question("alice", 1)


def test_concurrent_questions_never_pass_the_daily_limit(tmp_path):
    store = ChatStore(tmp_path / "chat.db")
    with ThreadPoolExecutor(max_workers=8) as pool:
        taken = list(pool.map(lambda _: store.take_question("alice", 5), range(20)))
    assert taken.count(True) == 5
