from datetime import datetime, timezone

from core.chat_store import MessageRecord, SessionRecord
from core.chat_wire import message_wire, session_wire


def test_session_wire_shape_and_ist_offset():
    created = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    updated = datetime(2026, 12, 21, 18, 45, 30, 123456, tzinfo=timezone.utc)
    record = SessionRecord(
        id="sess123",
        username="alice",
        title="RELIANCE vs Nifty",
        context={"kind": "stock", "symbol": "RELIANCE"},
        created_at=created,
        updated_at=updated,
        message_count=4,
    )

    wire = session_wire(record)

    assert set(wire) == {"id", "title", "context", "created_at", "updated_at", "message_count", "market"}
    assert wire["id"] == "sess123"
    assert wire["title"] == "RELIANCE vs Nifty"
    assert wire["context"] == {"kind": "stock", "symbol": "RELIANCE"}
    assert wire["message_count"] == 4
    assert wire["created_at"].endswith("+05:30")
    assert wire["updated_at"].endswith("+05:30")
    assert wire["created_at"].startswith("2026-12-21T15:30:00")
    assert wire["updated_at"].startswith("2026-12-22T00:15:30.123456")


def test_message_wire_shape_and_ist_offset():
    created = datetime(2026, 12, 21, 14, 15, 0, tzinfo=timezone.utc)
    steps = [
        {
            "id": "call_1",
            "tool": "get_stock",
            "label": "Reading RELIANCE",
            "state": "done",
            "source": "gold_stock_features",
            "as_of": "2026-12-09",
        }
    ]
    sources = [{"table": "gold_stock_features", "as_of": "2026-12-09"}]
    assistant = MessageRecord(
        id="msg_2",
        session_id="sess123",
        seq=2,
        role="assistant",
        text="RELIANCE closed at ₹2,936.25.",
        status="complete",
        steps=steps,
        sources=sources,
        context=None,
        created_at=created,
        elapsed_ms=850,
    )

    wire = message_wire(assistant)

    assert set(wire) == {
        "id",
        "role",
        "text",
        "status",
        "steps",
        "sources",
        "context",
        "created_at",
        "elapsed_ms",
        "cross_country",
        "suggestions",
    }
    assert wire["id"] == "msg_2"
    assert wire["role"] == "assistant"
    assert wire["text"] == "RELIANCE closed at ₹2,936.25."
    assert wire["status"] == "complete"
    assert wire["steps"] == steps
    assert wire["sources"] == sources
    assert wire["context"] is None
    assert wire["elapsed_ms"] == 850
    assert wire["created_at"].endswith("+05:30")
    assert wire["created_at"].startswith("2026-12-21T19:45:00")

    user = MessageRecord(
        id="msg_1",
        session_id="sess123",
        seq=1,
        role="user",
        text="How did RELIANCE close?",
        status="complete",
        steps=[],
        sources=[],
        context={"kind": "stock", "symbol": "RELIANCE"},
        created_at=created,
        elapsed_ms=None,
    )
    user_wire = message_wire(user)
    assert user_wire["steps"] == []
    assert user_wire["sources"] == []
    assert user_wire["context"] == {"kind": "stock", "symbol": "RELIANCE"}
    assert user_wire["elapsed_ms"] is None
