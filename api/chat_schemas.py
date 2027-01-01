"""Pydantic models for the chat routes (design §7).

The ``*Out`` models validate exactly the dicts ``core.chat_wire`` produces for the stream and the
REST routes, so a field added to one and not the other fails here instead of drifting.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from core.stock_rows import normalise_symbol

MAX_TEXT_CHARS = 4000
MAX_TITLE_CHARS = 80
MAX_SYMBOL_CHARS = 40

# Whitespace is trimmed first, so the limits count what the model and the title will actually see.
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_CHARS)]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TITLE_CHARS)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- context chips ---------------------------------------------------------------------


class StockContext(_Strict):
    kind: Literal["stock"]
    symbol: str = Field(min_length=1, max_length=MAX_SYMBOL_CHARS)

    @field_validator("symbol")
    @classmethod
    def _normalise(cls, value: str) -> str:
        symbol = normalise_symbol(value)
        if not symbol:
            raise ValueError("symbol is empty")
        return symbol


class WatchlistContext(_Strict):
    kind: Literal["watchlist"]


class FundsContext(_Strict):
    kind: Literal["funds"]


ChatContextIn = Annotated[StockContext | WatchlistContext | FundsContext, Field(discriminator="kind")]

# ---- request bodies --------------------------------------------------------------------


class CreateSessionIn(_Strict):
    market: Literal["in", "us"] = "in"
    context: ChatContextIn | None = None


class RenameSessionIn(_Strict):
    title: Title


class SendMessageIn(_Strict):
    text: Text
    context: ChatContextIn | None = None


# ---- responses -------------------------------------------------------------------------


class ChatSessionOut(_Strict):
    id: str
    title: str
    context: ChatContextIn | None
    created_at: str
    updated_at: str
    message_count: int
    market: Literal["in", "us"]


class ChatStepOut(_Strict):
    id: str
    tool: str
    label: str
    state: Literal["running", "done", "failed"]
    source: str | None
    as_of: str | None


class SourceRefOut(_Strict):
    table: str
    as_of: str | None


class ChatMessageOut(_Strict):
    id: str
    role: Literal["user", "assistant"]
    text: str
    status: Literal["complete", "stopped", "failed"]
    steps: list[ChatStepOut]
    sources: list[SourceRefOut]
    context: ChatContextIn | None
    created_at: str
    elapsed_ms: int | None
    cross_country: bool
    suggestions: list[str] = Field(default_factory=list)


class SuggestionsOut(_Strict):
    suggestions: list[str]


class ChatSessionsOut(_Strict):
    sessions: list[ChatSessionOut]
    next_cursor: str | None


class ChatSessionDetailOut(_Strict):
    session: ChatSessionOut
    messages: list[ChatMessageOut]


class ChatStatusOut(_Strict):
    provider: str
    model: str
    available: bool
    loaded: bool
