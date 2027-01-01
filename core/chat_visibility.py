"""Which saved answers an account may see once its predictions or its US stocks are turned off.

Nothing is deleted: the answers come back if they are turned on again.
"""

import re
from collections.abc import Sequence
from dataclasses import replace

from core.chat_store import MessageRecord
from core.markets import MARKETS

PREDICTION_WORDS = re.compile(r"\b(model|guess|guesses|predictions?|accuracy|outlook|forecast)\b", re.I)
PREDICTION_TOOL = "get_predictions"
PREDICTION_SOURCES = frozenset(
    market.db_prefix + table
    for market in MARKETS.values()
    for table in ("gold_predictions", "gold_prediction_guesses", "gold_prediction_outcomes", "gold_prediction_backtests")
)
HIDDEN_ANSWER_TEXT = "This answer is hidden because model estimates are not available to this account."
HIDDEN_US_ANSWER_TEXT = "This answer is hidden because US stocks are not available to this account."


def message_has_source(msg: MessageRecord, tables: frozenset[str]) -> bool:
    named = [ref.get("table") for ref in msg.sources if isinstance(ref, dict)]
    named += [step.get("source") for step in msg.steps if isinstance(step, dict)]
    return any(
        part.strip() in tables for text in named if isinstance(text, str) for part in text.split(",")
    )


def message_used_tool(msg: MessageRecord, tool: str) -> bool:
    return any(isinstance(step, dict) and step.get("tool") == tool for step in msg.steps)


def prediction_answer_ids(messages: Sequence[MessageRecord]) -> set[str]:
    """Ids of the answers in one chat (oldest first) that used predictions or could repeat them.

    A follow-up such as "say that again" uses no tool, so every answer after the first one that used
    predictions counts too. Answers written while predictions were off never saw any and stay.
    """
    ids: set[str] = set()
    for msg in messages:
        if msg.role != "assistant" or msg.predictions is False:
            continue
        if ids or message_has_source(msg, PREDICTION_SOURCES) or message_used_tool(msg, PREDICTION_TOOL):
            ids.add(msg.id)
    return ids


def without_predictions(messages: Sequence[MessageRecord]) -> list[MessageRecord]:
    """The chat with those answers replaced by a short note, their steps and sources removed."""
    hidden = prediction_answer_ids(messages)
    visible = []
    for msg in messages:
        if msg.id in hidden:
            msg = replace(msg, text=HIDDEN_ANSWER_TEXT, steps=[], sources=[], suggestions=[])
        elif any(PREDICTION_WORDS.search(q) for q in msg.suggestions):
            msg = replace(msg, suggestions=[])
        visible.append(msg)
    return visible


def without_us(messages: Sequence[MessageRecord]) -> list[MessageRecord]:
    """The chat with the answers that used US data, or could repeat it, replaced by a short note.

    ``uses_us`` already carries over from answer to answer, so later ones are not hidden for their place
    in the chat: those written without access never saw US data. Apply ``without_predictions`` first, because
    it reads the steps and sources that this removes.
    """
    return [
        replace(msg, text=HIDDEN_US_ANSWER_TEXT, steps=[], sources=[], suggestions=[], cross_country=False)
        if msg.role == "assistant" and msg.uses_us
        else msg
        for msg in messages
    ]
