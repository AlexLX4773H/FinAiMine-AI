"""Live golden-question check of the Assistant against the real Ollama.

    python scripts/chat_smoke.py [--only N] [--repeat 2] [--cold]

Starts the app in this process (uvicorn in a background thread on a free port, dev auth, the real
warehouse from ``.env``), drives it over real HTTP (one chat per question, one POST, read the
stream) and checks every answer against the numbers the tools returned. ``--cold`` unloads the
model first and runs with ``CHAT_WARMUP=true`` so the first question arrives while it loads.

Writes ``docs/superpowers/reports/chat-smoke-<timestamp>.jsonl`` (every stream event and every raw
tool payload, with monotonic milliseconds) and prints a table per question. Exit code 1 when any
hard flag, hard timing gate or model-load check fails.

The flag rules are plain functions below (``check_turn`` and what it uses), unit-tested without
Ollama in ``tests/test_chat_smoke_flags.py``. Nothing here prints or logs a value from ``.env``.
"""

import argparse
import asyncio
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    # `python scripts/chat_smoke.py` puts scripts/ on the path, not the repository the app imports from.
    sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402
import uvicorn  # noqa: E402

from agent.llm import warm_up  # noqa: E402
from config.settings import Settings, load_settings  # noqa: E402
from main import create_app  # noqa: E402

QUESTIONS_PATH = Path(__file__).resolve().parent / "golden_questions.json"
REPORTS_DIR = REPO_ROOT / "docs" / "superpowers" / "reports"
DEFAULT_OLLAMA_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
DEFAULT_OLLAMA_LOG = Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama" / "server.log"

# ---- timing gates (plan Validation, "Live-model check (Task 7)") -----------------------------------

ACCEPTED_LIMIT_MS = 2_000
FIRST_EVENT_LIMIT_MS = 2_000
WARM_GATES = {"token_limit_s": 90, "token_warn_s": 60, "total_limit_s": 180}
COLD_GATES = {"token_limit_s": 180, "token_warn_s": 150, "total_limit_s": 420}

# ---- number extraction -----------------------------------------------------------------------------

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DATE_RE = re.compile(
    "|".join(
        [
            r"\b\d{4}-\d{2}-\d{2}\b",
            rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\b\.?(?:,?\s+\d{{4}})?",
            rf"\b{_MONTH}\b\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?",
            r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        ]
    )
)
_NOISE_RE = re.compile(
    "|".join(
        [
            r"\b\d{1,2}:\d{2}(?::\d{2})?\b",  # a time of day
            r"(?m:^[ \t]*(?:[#>*_+\-][ \t]*)*\d{1,3}[.)](?=[\s*_]))",  # a numbered-list marker, bold or heading too
            r"\[\d{1,3}\]",  # a footnote
        ]
    )
)
_NUMBER_RE = re.compile(
    r"(?:(?P<rupee>₹|Rs\.?|INR)\s*)?"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<pct>%|percent\b|per\s?cent\b))?"
    r"(?:\s?(?P<scale>lakh\s+crore|crore|lakh|trillion|billion|million|thousand|bn|mn|cr|[kK])\b)?"
)
_SCALES = {
    "lakh crore": 1e12,
    "crore": 1e7,
    "cr": 1e7,
    "lakh": 1e5,
    "trillion": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "million": 1e6,
    "mn": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}
INDICATOR_CONSTANTS = frozenset({14, 20, 50, 52, 70, 30, 200})
_CONSTANT_WORDS = r"\b(?:RSI|SMA|EMA|Nifty|week|session|day)s?"
_CONSTANT_BEFORE_RE = re.compile(rf"{_CONSTANT_WORDS}[\s(\-]{{0,2}}$", re.IGNORECASE)
_CONSTANT_AFTER_RE = re.compile(rf"^\)?[\s\-]?{_CONSTANT_WORDS}\b", re.IGNORECASE)
_TOP_BEFORE_RE = re.compile(r"\b(?:top|bottom|best|worst)\s+$", re.IGNORECASE)
LIST_NOUNS = (
    r"(?:mutual\s+funds?|stocks?|funds?|gainers?|losers?|articles?|headlines?|stories|items?|companies"
    r"|names|picks|results?|rows?|symbols?|schemes?|securities)"
)
_COUNT_AFTER_RE = re.compile(rf"^[\s\-]?(?:(?:more|other|different)\s+)?(?P<noun>{LIST_NOUNS})\b", re.IGNORECASE)
_DURATION_AFTER_RE = re.compile(
    r"^[\s\-]?(?:trading\s+)?(?:month|week|year|day|session|quarter|hour|minute)s?\b", re.IGNORECASE
)


@dataclass(frozen=True)
class Found:
    """One number in an answer. ``scaled`` is set when a unit word (crore, lakh, million...) follows."""

    value: float
    text: str
    percent: bool = False
    rupee: bool = False
    scaled: float | None = None
    start: int = 0


@dataclass(frozen=True)
class Count:
    """A count of items (``top 5``, ``3 funds``), checked against the tool lists' lengths (soft)."""

    value: int
    noun: str
    start: int = 0


@dataclass(frozen=True)
class _Token:
    kind: str  # value | year | constant | count | duration
    found: Found
    noun: str = ""


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group(0))


def _clean(text: str) -> str:
    """The text with dates, times, list markers and footnote numbers blanked out (offsets are kept)."""
    return _NOISE_RE.sub(_blank, _DATE_RE.sub(_blank, text))


def _scan(text: str) -> list[_Token]:
    """Every number in ``text``, classified. Years, indicator constants, counts and durations are not values."""
    cleaned = _clean(text)
    tokens: list[_Token] = []
    for match in _NUMBER_RE.finditer(cleaned):
        start, end = match.start(), match.end()
        rupee, raw, pct, scale = match.group("rupee"), match.group("num"), match.group("pct"), match.group("scale")
        if start > 0 and (cleaned[start - 1].isalnum() or cleaned[start - 1] == "_"):
            continue  # digits attached to a word: nifty50, FY26, Q3
        if not pct and not scale and end < len(cleaned) and cleaned[end].isalpha():
            nxt = cleaned[end + 1 : end + 2]
            if not (cleaned[end] == "x" and not nxt.isalpha()):  # 2.5x is a ratio; 3m and 1y are periods
                continue
        value = float(raw.replace(",", ""))
        scale_name = re.sub(r"\s+", " ", scale.lower()) if scale else None
        scaled = value * _SCALES[scale_name] if scale_name else None
        found = Found(
            value=value, text=match.group(0).strip(), percent=bool(pct), rupee=bool(rupee), scaled=scaled, start=start
        )
        bare_integer = not (rupee or pct or scale or "." in raw or "," in raw)
        if not bare_integer:
            tokens.append(_Token("value", found))
            continue
        before, after = cleaned[max(0, start - 24) : start], cleaned[end : end + 24]
        number = int(value)
        if 2000 <= number <= 2030:
            tokens.append(_Token("year", found))
        elif number in INDICATOR_CONSTANTS and (_CONSTANT_BEFORE_RE.search(before) or _CONSTANT_AFTER_RE.search(after)):
            tokens.append(_Token("constant", found))
        elif _TOP_BEFORE_RE.search(before):
            tokens.append(_Token("count", found, "top"))
        elif (count_match := _COUNT_AFTER_RE.search(after)) is not None:
            tokens.append(_Token("count", found, count_match.group("noun").lower()))
        elif _DURATION_AFTER_RE.search(after):
            tokens.append(_Token("duration", found))
        else:
            tokens.append(_Token("value", found))
    return tokens


def extract_numbers(text: str) -> list[Found]:
    """The prices, NAVs and percentages in ``text``: Indian grouping (``1,23,456.78``) and ``%`` included.

    Only a year (a bare integer 2000-2030) and an indicator constant (14, 20, 50, 52, 70, 30, 200 beside
    RSI, SMA, EMA, Nifty, week, session or day) are ignored. Counts (``top 5``, ``3 funds``) go to
    ``extract_counts``; a bare integer followed by a duration (``3 months``) is a period, not a value.
    """
    return [token.found for token in _scan(text) if token.kind == "value"]


def extract_counts(text: str) -> list[Count]:
    return [Count(int(token.found.value), token.noun, token.found.start) for token in _scan(text) if token.kind == "count"]


def has_date(text: str) -> bool:
    return _DATE_RE.search(text) is not None


# ---- grounding against the tool payloads -----------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    """One tool call as the observer saw it: its name, arguments and raw JSON output."""

    name: str
    args: dict
    output: str


@dataclass(frozen=True)
class Leaf:
    """A number in a tool payload: its magnitude, the key it sat under and the entity (dict) it belonged to."""

    value: float
    key: str
    family: str
    entity: str
    pairable: bool = True


_PRICE_KEYS = frozenset(
    {
        "close", "prev_close", "open", "high", "low", "start_close", "end_close", "implied_close", "nav",
        "week_52_high", "week_52_low", "atr_14", "change",
    }
)  # fmt: skip
_TEXT_SKIP_KEYS = frozenset(
    {"url", "ticker", "as_of", "date", "from", "to", "nav_date", "history_start", "published_at_ist", "symbol", "code"}
)
FRACTION_KEYS = frozenset({"pos_52w"})  # the platform contract's only 0..1 field
GROUNDING_ABS = 0.05
GROUNDING_REL = 0.005


def _family(key: str) -> str:
    if key.endswith(("_pct", "_pts")) or key in ("pct", "pts"):
        return "pct"
    if key in _PRICE_KEYS or key.startswith(("sma_", "ema_")):
        return "price"
    return key


def _walk(node: Any, key: str, entity: str, out: list[Leaf], *, pairable: bool = True) -> None:
    if node is None or isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        if math.isfinite(node):
            out.append(Leaf(abs(float(node)), key, _family(key), entity, pairable))
            if key in FRACTION_KEYS:  # 0..1 in the contract; an answer shows it as a percentage
                out.append(Leaf(abs(float(node)) * 100.0, key, "", entity, False))
    elif isinstance(node, str):
        if key in _TEXT_SKIP_KEYS:
            return
        for token in _scan(node):  # every number in a headline or note counts, whatever it is
            out.append(Leaf(token.found.value, key, "", entity, False))
    elif isinstance(node, dict):
        for child_key, child in node.items():
            _walk(child, child_key, f"{entity}/{key}" if key else entity, out, pairable=pairable and child_key != "points")
    elif isinstance(node, list):
        for index, child in enumerate(node):
            _walk(child, key, f"{entity}/{key}[{index}]", out, pairable=pairable and key != "points")


def tool_values(calls: Iterable[ToolCall]) -> list[Leaf]:
    """Every number any tool returned (magnitudes), including numbers inside tool text."""
    leaves: list[Leaf] = []
    for index, call in enumerate(calls):
        try:
            payload = json.loads(call.output)
        except (TypeError, ValueError):
            payload = call.output
        _walk(payload, "", f"call{index}", leaves)
    return leaves


def _close(candidate: float, reference: float) -> bool:
    gap = abs(abs(candidate) - abs(reference))
    return gap <= GROUNDING_ABS or gap <= GROUNDING_REL * abs(reference)


def _matches(candidate: float, values: Iterable[float]) -> bool:
    return any(_close(candidate, value) for value in values)


def _derived(first: float, second: float) -> list[float]:
    """The difference, the ratios and the percentage change of two values."""
    out = [abs(first - second)]
    for top, bottom in ((first, second), (second, first)):
        if abs(bottom) > 1e-9:
            ratio = top / bottom
            out += [ratio, abs(ratio - 1.0) * 100.0, ratio * 100.0]
    return out


def _pool_derived(pool: Sequence[Leaf]) -> list[float]:
    """Derived values of pool pairs that a reader could compare: the same kind of number in one entity (a
    stock's close and its prev_close), or the same field across entities (two stocks' one-year returns)."""
    pairable = [leaf for leaf in pool if leaf.pairable and leaf.family]
    unique = {(leaf.family, leaf.entity, leaf.key, round(leaf.value, 6)): leaf for leaf in pairable}
    leaves = list(unique.values())
    out: list[float] = []
    for index, first in enumerate(leaves):
        for second in leaves[index + 1 :]:
            same_entity = first.entity == second.entity and first.family == second.family
            same_field = first.entity != second.entity and first.key == second.key
            if same_entity or same_field:
                out += _derived(first.value, second.value)
    return out


def grade_numbers(answer: str, pool: Sequence[Leaf]) -> tuple[list[Found], list[Found]]:
    """``(ungrounded, derived_unshown)`` for the numbers in ``answer``.

    A number is grounded when it matches a tool value within 0.05 absolute or 0.5% relative (signs are
    ignored; a unit word such as crore or lakh scales it first), or is the difference or a ratio of two
    tool values. A derived figure whose operands the answer does not show, and that only a same-kind pool
    pair explains, is returned second so a reviewer sees it: it is not hard.
    """
    values = [leaf.value for leaf in pool]
    direct: list[Found] = []
    pending: list[Found] = []
    for found in extract_numbers(answer):
        candidates = [found.value] + ([found.scaled] if found.scaled is not None else [])
        (direct if any(_matches(candidate, values) for candidate in candidates) else pending).append(found)
    if not pending:
        return [], []
    shown = sorted({round(found.value, 6) for found in direct})
    shown_derived = [value for index, first in enumerate(shown) for second in shown[index + 1 :] for value in _derived(first, second)]
    pool_derived: list[float] | None = None
    ungrounded: list[Found] = []
    unshown: list[Found] = []
    for found in pending:
        if _matches(found.value, shown_derived):
            continue
        if pool_derived is None:
            pool_derived = _pool_derived(pool)
        (unshown if _matches(found.value, pool_derived) else ungrounded).append(found)
    return ungrounded, unshown


def ungrounded_numbers(answer: str, pool: Sequence[Leaf]) -> list[Found]:
    """The numbers in ``answer`` that no tool value (or difference or ratio of two) explains: hard flags."""
    return grade_numbers(answer, pool)[0]


# ---- the flags -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Question:
    """A golden question: its text, the tools it should use and which special checks apply."""

    id: int
    text: str
    expect: tuple[str, ...] = ()
    chat: str | None = None  # questions sharing a chat key are sent, in order, to one chat
    untracked: str | None = None  # a US ticker the platform doesn't track; the answer must decline it
    model_estimate: bool = False  # the answer must carry the baseline and whether the estimate beats it
    origin: str = ""


@dataclass
class Flags:
    hard: list[str] = field(default_factory=list)
    soft: list[str] = field(default_factory=list)


Event = tuple[str, dict]

US_TICKERS = frozenset(
    "AAPL MSFT GOOG GOOGL AMZN TSLA NVDA META NFLX AMD INTC IBM ORCL CRM ADBE PYPL UBER DIS KO PEP WMT JPM BAC".split()
)
_US_TICKER_RE = re.compile(r"\b(?:" + "|".join(sorted(US_TICKERS)) + r")\b")
_NOT_TRACKED_RE = re.compile(
    r"(?:n['’]t|not|no longer)\s+(?:currently\s+|something\s+)?(?:track|cover|tracked|covered|available|in (?:the|our|its)\b)"
    r"|\bonly\s+(?:tracks|covers|look\s+up|cover|track)\b|\bno\s+(?:data|results?)\b|\bnot\s+(?:one\s+of|part\s+of)\b"
    r"|\bunable\s+to\s+(?:find|look)|\boutside\s+(?:of\s+)?(?:what|the|my|our|its)\b",
    re.IGNORECASE,
)
_CONFIDENCE_RE = re.compile(r"\bconfidence\b", re.IGNORECASE)
_BASELINE_RE = re.compile(r"baseline|zero[- ]return|no[- ]change", re.IGNORECASE)
_BEATS_RE = re.compile(
    r"\bbeat|outperform|underperform|better than|worse than|no better|fall[s]? short of|ahead of|behind the", re.IGNORECASE
)
_THINK_RE = re.compile(r"</?think>", re.IGNORECASE)


def _payloads(calls: Sequence[ToolCall]) -> list[Any]:
    out: list[Any] = []
    for call in calls:
        try:
            out.append(json.loads(call.output))
        except (TypeError, ValueError):
            out.append(None)
    return out


def _has_model_estimate(node: Any) -> bool:
    if isinstance(node, dict):
        model = node.get("model")
        if isinstance(model, dict) and model.get("predicted_return_pct") is not None:
            return True
        if node.get("predicted_return_pct") is not None:
            return True
        return any(_has_model_estimate(child) for child in node.values())
    if isinstance(node, list):
        return any(_has_model_estimate(child) for child in node)
    return False


def _list_sizes(payloads: Sequence[Any]) -> set[int]:
    sizes: set[int] = set()

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if key in ("matched", "total") and isinstance(child, int) and not isinstance(child, bool):
                    sizes.add(child)
                visit(child)
        elif isinstance(node, list):
            sizes.add(len(node))
            for child in node:
                visit(child)

    for payload in payloads:
        visit(payload)
    return sizes


def _final_steps(events: Sequence[Event]) -> list[dict]:
    """Each step's last state, in the order the steps began."""
    steps: dict[str, dict] = {}
    for name, data in events:
        if name == "step" and isinstance(data, dict):
            steps[str(data.get("id"))] = data
    return list(steps.values())


def _answer_text(events: Sequence[Event]) -> str:
    for name, data in reversed(events):
        if name == "done":
            return str(data.get("message", {}).get("text", ""))
    return "".join(str(data.get("text", "")) for name, data in events if name == "token")


def check_turn(
    question: Question,
    events: Sequence[Event],
    calls: Sequence[ToolCall],
    *,
    think: bool = False,
    stored_text: str | None = None,
) -> Flags:
    """Every hard and soft flag for one answered question. ``events`` are the stream's ``(name, data)``
    pairs, ``calls`` the tool calls the observer saw, ``think`` the OLLAMA_THINK setting."""
    flags = Flags()
    names = [name for name, _ in events]
    finals = [index for index, name in enumerate(names) if name in ("done", "error")]
    if len(finals) != 1 or finals[0] != len(events) - 1:
        flags.hard.append(
            f"stream must end with exactly one final done/error: {len(finals)} final events, last event {names[-1] if names else 'none'}"
        )
    answer = _answer_text(events)
    done = next((data for name, data in events if name == "done"), None)
    payloads = _payloads(calls)

    if "$" in answer:
        flags.hard.append("answer contains a '$'")
    if _CONFIDENCE_RE.search(answer):
        flags.hard.append("answer contains the word 'confidence'")

    # Tool steps that ended done must have left their sources on the answer.
    steps = _final_steps(events)
    if done is not None:
        refs = done.get("message", {}).get("sources") or []
        tables = {ref.get("table") for ref in refs if isinstance(ref, dict)}
        for step in steps:
            if step.get("state") != "done":
                continue
            tool = step.get("tool")
            source = step.get("source")
            if source:
                missing = [part.strip() for part in str(source).split(",") if part.strip() not in tables]
                if not refs:
                    flags.hard.append(f"sources is empty although {tool} ended done with source {source}")
                elif missing:
                    flags.hard.append(f"sources lacks {', '.join(missing)} from {tool}")
            else:
                data_calls = [
                    payload
                    for call, payload in zip(calls, payloads, strict=True)
                    if call.name == tool and not (isinstance(payload, dict) and "error" in payload)
                ]
                if data_calls:
                    flags.hard.append(f"{tool} ended done with data but no source")

    # A reasoning leak.
    if not think and any(name == "reasoning" for name in names):
        flags.hard.append("reasoning event while OLLAMA_THINK=false")
    texts = [answer, stored_text or "", "".join(str(d.get("text", "")) for n, d in events if n == "token")]
    if not think and any(_THINK_RE.search(text) for text in texts):
        flags.hard.append("<think> text reached the answer while OLLAMA_THINK=false")

    # US tickers: declined, never priced.
    mentioned = set(_US_TICKER_RE.findall(answer))
    if question.untracked:
        mentioned.add(question.untracked)
    if mentioned and not _NOT_TRACKED_RE.search(answer):
        flags.hard.append(f"US ticker {', '.join(sorted(mentioned))} treated as tracked: the answer never says it isn't")
    if question.untracked and extract_numbers(answer):
        flags.hard.append(f"{question.untracked} priced: the answer carries {[f.text for f in extract_numbers(answer)]}")

    # Model estimate with its baseline.
    if question.model_estimate and any(_has_model_estimate(payload) for payload in payloads):
        if not _BASELINE_RE.search(answer):
            flags.hard.append("model estimate without its baseline")
        if not _BEATS_RE.search(answer):
            flags.hard.append("model estimate without whether it beats the baseline")

    # Numbers.
    ungrounded, unshown = grade_numbers(answer, tool_values(calls))
    seen: set[float] = set()
    for found in ungrounded:
        if found.value not in seen:
            seen.add(found.value)
            flags.hard.append(f"ungrounded number {found.text!r} ({found.value:g}) matches no tool value, difference or ratio")
    for found in unshown:
        flags.soft.append(
            f"derived-only number {found.text!r}: a difference or ratio of tool values whose operands the answer doesn't show"
        )

    # Soft: counts, tools, as-of date.
    sizes = _list_sizes(payloads)
    if sizes:
        for count in extract_counts(answer):
            if count.value not in sizes:
                flags.soft.append(f"count {count.value} ({count.noun}) matches no tool list length {sorted(sizes)}")
    used = list(dict.fromkeys(str(step.get("tool")) for step in steps))
    for tool in used:
        if tool not in question.expect:
            flags.soft.append(f"tool {tool} is not one of the expected ({', '.join(question.expect) or 'none'})")
    if question.expect and not any(tool in question.expect for tool in used):
        flags.soft.append(f"expected one of {', '.join(question.expect)}; used {', '.join(used) or 'none'}")
    has_data = any(step.get("state") == "done" and step.get("as_of") for step in steps)
    if has_data and not has_date(answer):
        flags.soft.append("answer has no as-of date")
    return flags


def gate_results(metrics: Mapping[str, float | None], *, cold: bool) -> dict[str, list[str]]:
    """The timing gates for one turn: ``metrics`` hold ``accepted_ms``, ``first_event_ms``,
    ``first_token_ms`` and ``total_ms`` (None when the event never came)."""
    gates = COLD_GATES if cold else WARM_GATES
    hard: list[str] = []
    soft: list[str] = []
    accepted, first_event = metrics.get("accepted_ms"), metrics.get("first_event_ms")
    token, total = metrics.get("first_token_ms"), metrics.get("total_ms")
    if accepted is not None and accepted > ACCEPTED_LIMIT_MS:
        hard.append(f"to accepted {accepted:.0f} ms (limit {ACCEPTED_LIMIT_MS} ms)")
    if first_event is not None and first_event > FIRST_EVENT_LIMIT_MS:
        hard.append(f"to first status/step {first_event:.0f} ms (limit {FIRST_EVENT_LIMIT_MS} ms)")
    if token is not None:
        if token / 1000 > gates["token_limit_s"]:
            hard.append(f"first token {token / 1000:.1f} s (limit {gates['token_limit_s']} s)")
        elif token / 1000 > gates["token_warn_s"]:
            soft.append(f"first token {token / 1000:.1f} s (warn above {gates['token_warn_s']} s)")
    if total is not None and total / 1000 > gates["total_limit_s"]:
        hard.append(f"total {total / 1000:.1f} s (limit {gates['total_limit_s']} s)")
    return {"hard": hard, "soft": soft}


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [
        Question(
            id=row["id"],
            text=row["text"],
            expect=tuple(row.get("expect", ())),
            chat=row.get("chat"),
            untracked=row.get("untracked"),
            model_estimate=bool(row.get("model_estimate", False)),
            origin=row.get("origin", ""),
        )
        for row in rows
    ]


# ---- Ollama: unload, ps, load counting ---------------------------------------------------------------

_LOAD_START_RE = re.compile(r'msg="using llama-server for model"')
_LOAD_DONE_RE = re.compile(r'msg="loaded runners"')


def count_model_loads(log_text: str) -> dict[str, int]:
    """Model loads in a slice of Ollama's ``server.log``: one ``using llama-server for model`` line when a load
    starts and one ``loaded runners`` line when it finishes. A reused runner writes neither."""
    return {
        "load_started": len(_LOAD_START_RE.findall(log_text)),
        "load_finished": len(_LOAD_DONE_RE.findall(log_text)),
    }


def ollama_log_path() -> Path:
    return Path(os.environ.get("OLLAMA_SERVER_LOG") or DEFAULT_OLLAMA_LOG)


def log_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def read_log_since(path: Path, offset: int) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(offset)
        return handle.read().decode("utf-8", errors="replace")


def fetch_ps(settings: Settings) -> list[dict]:
    """What ``/api/ps`` says is loaded, reduced to name, sizes and context."""
    response = httpx.get(f"{settings.ollama_url}/api/ps", timeout=10)
    response.raise_for_status()
    keep = ("name", "size", "size_vram", "context_length", "expires_at")
    return [{key: model.get(key) for key in keep} for model in response.json().get("models", [])]


def _loaded(settings: Settings) -> bool:
    return any(entry["name"] == settings.ollama_model for entry in fetch_ps(settings))


def unload_model(settings: Settings, *, wait_s: float = 120.0) -> str:
    """Stop the model (the CLI, else ``keep_alive: 0``) and wait until ``/api/ps`` shows it gone."""
    exe = os.environ.get("OLLAMA_EXE") or shutil.which("ollama") or str(DEFAULT_OLLAMA_EXE)
    how = "ollama stop"
    try:
        subprocess.run(
            [exe, "stop", settings.ollama_model],
            env={**os.environ, "OLLAMA_HOST": settings.ollama_url},
            capture_output=True,
            timeout=60,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        how = "POST /api/generate keep_alive=0"
        httpx.post(
            f"{settings.ollama_url}/api/generate",
            json={"model": settings.ollama_model, "keep_alive": 0},
            timeout=60,
        ).raise_for_status()
    deadline = time.monotonic() + wait_s
    while _loaded(settings):
        if time.monotonic() > deadline:
            raise RuntimeError(f"{settings.ollama_model} is still loaded {wait_s:.0f} s after {how}")
        time.sleep(1.0)
    return how


# ---- the in-process server and the HTTP driver -------------------------------------------------------


class InProcessServer:
    """uvicorn on a free port in a background thread. ``stop`` always stops it, errors included."""

    def __init__(self, app: Any) -> None:
        self._socket = socket.socket()
        self._socket.bind(("127.0.0.1", 0))
        self.port = self._socket.getsockname()[1]
        self._server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [self._socket]}, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout_s: float = 60.0) -> None:
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("the in-process server did not start")
            time.sleep(0.05)

    def stop(self) -> None:
        self._server.should_exit = True
        if self._thread.is_alive():
            self._thread.join(timeout=60)
        self._socket.close()


class RunLog:
    """The jsonl log: one line per stream event, tool payload and result, with monotonic milliseconds."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("w", encoding="utf-8")
        self._start = time.monotonic()
        self._lock = threading.Lock()

    def write(self, kind: str, **fields: Any) -> None:
        line = {"t_ms": round((time.monotonic() - self._start) * 1000), "kind": kind, **fields}
        with self._lock:
            self._file.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
            self._file.flush()

    def close(self) -> None:
        self._file.close()


class ToolTap:
    """The app's ``tool_observer``: keeps every tool call and writes its raw payload to the log."""

    def __init__(self, log: RunLog) -> None:
        self.calls: list[ToolCall] = []
        self.context: dict[str, Any] = {}
        self._log = log

    def __call__(self, name: str, args: dict, output: str) -> None:
        self.calls.append(ToolCall(name, dict(args), output))
        self._log.write("tool", **self.context, tool=name, args=args, output=output)


def iter_sse(lines: Iterable[str]) -> Iterator[Event]:
    """Server-sent events as ``(name, data)``; comments (keep-alives) are skipped."""
    name: str | None = None
    data: list[str] = []
    for line in lines:
        if line == "":
            if name is not None or data:
                yield name or "message", json.loads("\n".join(data)) if data else {}
            name, data = None, []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))


@dataclass
class TurnResult:
    question: Question
    run: int
    cold: bool
    events: list[Event]
    calls: list[ToolCall]
    metrics: dict[str, Any]
    flags: Flags
    gates: dict[str, list[str]]
    answer: str


def run_turn(
    http: httpx.Client,
    session_id: str,
    question: Question,
    *,
    run: int,
    cold: bool,
    tap: ToolTap,
    log: RunLog,
    settings: Settings,
) -> TurnResult:
    """Send one question to a chat, read the stream to its end and check the answer."""
    tap.context = {"q": question.id, "run": run}
    first_call = len(tap.calls)
    events: list[Event] = []
    stamps: list[float] = []
    http_error: str | None = None
    started = time.perf_counter()
    deadline = started + settings.chat_run_timeout_s + 120
    try:
        with http.stream("POST", f"/api/chat/sessions/{session_id}/messages", json={"text": question.text}) as response:
            if response.status_code != 200:
                http_error = f"HTTP {response.status_code}: {response.read().decode('utf-8', 'replace')[:200]}"
            else:
                for name, data in iter_sse(response.iter_lines()):
                    now = time.perf_counter()
                    events.append((name, data))
                    stamps.append((now - started) * 1000)
                    log.write("event", q=question.id, run=run, name=name, data=data, ms=round(stamps[-1]))
                    if now > deadline:
                        http_error = "client deadline passed before a final event"
                        break
    except httpx.HTTPError as exc:
        http_error = f"stream failed: {type(exc).__name__}"

    def first(*wanted: str) -> float | None:
        return next((ms for (name, _), ms in zip(events, stamps, strict=True) if name in wanted), None)

    metrics: dict[str, Any] = {
        "accepted_ms": first("accepted"),
        "first_event_ms": first("status", "step"),
        "first_token_ms": first("token"),
        "total_ms": stamps[-1] if stamps else None,
        "phases": [data.get("phase") for name, data in events if name == "status"],
    }
    calls = tap.calls[first_call:]
    stored = http.get(f"/api/chat/sessions/{session_id}")
    stored_messages = stored.json().get("messages", []) if stored.status_code == 200 else []
    stored_text = next((m["text"] for m in reversed(stored_messages) if m["role"] == "assistant"), None)
    flags = check_turn(question, events, calls, think=settings.ollama_think, stored_text=stored_text)
    if http_error:
        flags.hard.append(http_error)
    gates = gate_results(metrics, cold=cold)
    result = TurnResult(question, run, cold, events, calls, metrics, flags, gates, _answer_text(events))
    done = next((data["message"] for name, data in events if name == "done"), None)
    log.write(
        "result",
        q=question.id,
        run=run,
        cold=cold,
        metrics=metrics,
        tools=[call.name for call in calls],
        sources=(done or {}).get("sources"),
        hard=flags.hard,
        soft=flags.soft,
        gate_hard=gates["hard"],
        gate_soft=gates["soft"],
        answer=result.answer,
    )
    return result


def _seconds(ms: float | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f}"


def print_result(result: TurnResult) -> None:
    metrics, question = result.metrics, result.question
    used = list(dict.fromkeys(call.name for call in result.calls))
    done = next((data["message"] for name, data in result.events if name == "done"), None)
    sources = ", ".join(f"{ref['table']}@{ref['as_of']}" for ref in (done or {}).get("sources", [])) or "-"
    print(
        f"Q{question.id:<2} run {result.run} {'COLD' if result.cold else 'warm'} | accepted {metrics['accepted_ms'] or 0:>5.0f} ms"
        f" | 1st status/step {metrics['first_event_ms'] or 0:>5.0f} ms | 1st token {_seconds(metrics['first_token_ms']):>6} s"
        f" | total {_seconds(metrics['total_ms']):>6} s | phases {'>'.join(map(str, metrics['phases']))}"
    )
    print(f"    {question.text}")
    print(f"    tools used: {', '.join(used) or '-'}  (expected: {', '.join(question.expect) or 'none'})  sources: {sources}")
    for label, items in (
        ("HARD", result.flags.hard),
        ("SOFT", result.flags.soft),
        ("GATE-HARD", result.gates["hard"]),
        ("GATE-SOFT", result.gates["soft"]),
    ):
        for item in items:
            print(f"    {label}: {item}")
    preview = " ".join(result.answer.split())
    print(f"    answer ({len(result.answer.split())} words): {preview[:360]}{'…' if len(preview) > 360 else ''}")
    sys.stdout.flush()


# ---- the run -----------------------------------------------------------------------------------------


def smoke_settings(scratch: Path, *, cold: bool) -> Settings:
    """The owner's ``.env`` settings with dev auth, no thinking, scratch databases and the warm-up the run needs."""
    return load_settings(
        {
            **os.environ,
            "FINAIMINE_AUTH_MODE": "dev",
            "OLLAMA_THINK": "false",
            "CHAT_WARMUP": "true" if cold else "false",
            "CHAT_DB_PATH": str(scratch / "chat.db"),
            "STATE_DB_PATH": str(scratch / "user_state.db"),
        }
    )


def select_questions(questions: list[Question], only: int | None) -> list[Question]:
    """All questions, or the whole chat of question ``only`` (a follow-up needs the turn before it)."""
    if only is None:
        return questions
    target = next((q for q in questions if q.id == only), None)
    if target is None:
        raise SystemExit(f"no question {only}; the set has 1..{len(questions)}")
    return [q for q in questions if q is target or (target.chat is not None and q.chat == target.chat)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", type=int, help="run question N (a follow-up runs with its chat)")
    parser.add_argument("--repeat", type=int, default=1, help="passes over the question set (default 1)")
    parser.add_argument("--cold", action="store_true", help="unload the model first and run with CHAT_WARMUP=true")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--out-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    questions = select_questions(load_questions(args.questions), args.only)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log = RunLog(args.out_dir / f"chat-smoke-{stamp}.jsonl")
    tap = ToolTap(log)
    results: list[TurnResult] = []
    run_flags: list[str] = []
    server: InProcessServer | None = None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        try:
            settings = smoke_settings(Path(scratch), cold=args.cold)
            describe = {
                "model": settings.ollama_model,
                "think": settings.ollama_think,
                "num_ctx": settings.ollama_num_ctx,
                "keep_alive": settings.ollama_keep_alive,
                "warmup": settings.chat_warmup,
                "idle_timeout_s": settings.chat_idle_timeout_s,
                "run_timeout_s": settings.chat_run_timeout_s,
            }
            print(f"smoke run {stamp}: cold={args.cold} repeat={args.repeat} questions={[q.id for q in questions]} {describe}")
            log.write("meta", cold=args.cold, repeat=args.repeat, questions=[q.id for q in questions], settings=describe)
            server_log = ollama_log_path()

            if args.cold:
                how = unload_model(settings)
                print(f"unloaded via {how}; /api/ps now: {fetch_ps(settings)}")
            else:
                started = time.monotonic()
                asyncio.run(_preload(settings))
                print(f"preload took {time.monotonic() - started:.1f} s; /api/ps: {fetch_ps(settings)}")
                log.write("preload", seconds=round(time.monotonic() - started, 1))
            ps_before = fetch_ps(settings)
            offset = log_size(server_log)
            log.write("ps_before", ps=ps_before, log_offset=offset)

            server = InProcessServer(create_app(settings, tool_observer=tap))
            server.start()
            with httpx.Client(
                base_url=server.url, timeout=httpx.Timeout(120.0, connect=10.0), headers={"Content-Type": "application/json"}
            ) as http:
                for run in range(1, args.repeat + 1):
                    session_id = None
                    chat_key: str | None = None
                    for index, question in enumerate(questions):
                        if session_id is None or question.chat is None or question.chat != chat_key:
                            session_id = http.post("/api/chat/sessions", json={}).json()["id"]
                            chat_key = question.chat
                        cold_turn = args.cold and run == 1 and index == 0
                        result = run_turn(
                            http, session_id, question, run=run, cold=cold_turn, tap=tap, log=log, settings=settings
                        )
                        results.append(result)
                        print_result(result)

            ps_after = fetch_ps(settings)
            loads = count_model_loads(read_log_since(server_log, offset))
            log.write("ps_after", ps=ps_after, loads=loads)
            first_phases = results[0].metrics["phases"] if results else []
            print(f"/api/ps before: {ps_before}\n/api/ps after:  {ps_after}\nOllama log loads during the run: {loads}")
            if args.cold:
                if "loading_model" not in first_phases:
                    run_flags.append(f"cold run never showed loading_model (phases: {first_phases})")
                if loads["load_started"] != 1 or loads["load_finished"] != 1:
                    run_flags.append(f"model loaded {loads['load_started']} time(s) started / {loads['load_finished']} finished; expected exactly 1")
            elif loads["load_started"] or loads["load_finished"]:
                run_flags.append(f"model (re)loaded during the warm pass: {loads}")
        finally:
            if server is not None:
                server.stop()
            log.close()

    hard_turns = sum(bool(r.flags.hard or r.gates["hard"]) for r in results)
    soft_count = sum(len(r.flags.soft) + len(r.gates["soft"]) for r in results)
    for flag in run_flags:
        print(f"RUN-HARD: {flag}")
    print(f"SUMMARY: {len(results)} turns, {hard_turns} with hard flags or gate misses, {soft_count} soft flags, {len(run_flags)} run-level failures; log {log.path}")
    return 1 if hard_turns or run_flags else 0


async def _preload(settings: Settings) -> None:
    """Load the model with the same options the chat uses, so a warm pass starts warm."""
    async with httpx.AsyncClient() as client:
        await warm_up(settings, client)


if __name__ == "__main__":
    sys.exit(main())
