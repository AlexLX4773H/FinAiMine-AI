"""Wire-format serializers for chat sessions and messages (design §7)."""

from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from core.chat_store import MessageRecord, SessionRecord
from core.markets import MARKETS

IST = ZoneInfo("Asia/Kolkata")


def format_ist(dt: datetime) -> str:
    """Format a datetime as ISO 8601 in IST (+05:30), treating naive values as UTC."""
    utc_dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return utc_dt.astimezone(IST).isoformat()


def session_wire(record: SessionRecord) -> dict[str, Any]:
    """Serialize a ``SessionRecord`` into the design §7 ``ChatSession`` dict."""
    return {
        "id": record.id,
        "title": record.title,
        "context": record.context,
        "created_at": format_ist(record.created_at),
        "updated_at": format_ist(record.updated_at),
        "message_count": record.message_count,
        "market": MARKETS[record.market].query,
    }


def message_wire(record: MessageRecord) -> dict[str, Any]:
    """Serialize a ``MessageRecord`` into the design §7 ``ChatMessage`` dict."""
    return {
        "id": record.id,
        "role": record.role,
        "text": record.text,
        "status": record.status,
        "steps": [dict(step) for step in record.steps],
        "sources": [dict(source) for source in record.sources],
        "context": record.context,
        "created_at": format_ist(record.created_at),
        "elapsed_ms": record.elapsed_ms,
        "cross_country": record.cross_country,
        "suggestions": list(record.suggestions),
    }
