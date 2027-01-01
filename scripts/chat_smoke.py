"""Live golden-question check of the Assistant against the real Ollama.

    python scripts/chat_smoke.py [--only N] [--repeat 2] [--cold] [--rescore LOG.jsonl]

Starts the app in this process (uvicorn in a background thread on a free port, dev auth, the real
warehouse from ``.env``), drives it over real HTTP (one chat per question, one POST, read the
stream) and checks every answer against the numbers the tools returned. A question names its screen
(``screen``: ``in`` or ``us``) and whether the account may see US stocks (``us_access``). ``--cold`` unloads the
model first and runs with ``CHAT_WARMUP=true`` so the first question arrives while it loads.
``--rescore LOG.jsonl`` re-checks an existing smoke log offline without Ollama.

Writes ``docs/superpowers/reports/chat-smoke-<timestamp>.jsonl`` (every stream event and every raw
tool payload, with monotonic milliseconds) and prints a table per question. Exit code 1 when any
hard flag, hard timing gate or model-load check fails.

The flag rules are plain functions below (``check_turn`` and what it uses), unit-tested without
Ollama in ``tests/test_chat_smoke_flags.py``. Nothing here prints or logs a value from ``.env``.
"""

import argparse
import asyncio
from collections.abc import Iterable, Iterator, Mapping, Sequence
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

from fastapi import FastAPI  # noqa: E402
import httpx  # noqa: E402
import uvicorn  # noqa: E402

from agent.countries import BOTH, COUNTRY_NAMES, index_of, result_country  # noqa: E402
from agent.llm import warm_up  # noqa: E402
from api.deps import current_user  # noqa: E402
from config.settings import Settings, load_settings  # noqa: E402
from core.auth import User  # noqa: E402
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
_DAY_NUM = r"(?:3[01]|[12]\d|0?[1-9])"
_MONTH_NUM = r"(?:1[0-2]|0?[1-9])"
_DATE_RE = re.compile(
    "|".join(
        [
            rf"\b\d{{4}}-{_MONTH_NUM}-{_DAY_NUM}\b",
            rf"\b{_DAY_NUM}(?:st|nd|rd|th)?\s+{_MONTH}\b\.?(?:,?\s+\d{{4}})?",
            rf"\b{_MONTH}\b\.?\s+{_DAY_NUM}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?",
            rf"\b{_DAY_NUM}/{_MONTH_NUM}/(?:\d{{4}}|\d{{2}})\b",
            rf"\b{_MONTH_NUM}/{_DAY_NUM}/(?:\d{{4}}|\d{{2}})\b",
        ]
    )
)
_NOISE_RE = re.compile(
    "|".join(
        [
            r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?\b",  # a clock time
            r"(?m:^[ \t]*(?:[#>*_+\-][ \t]*)*\d{1,3}[.)](?=[\s*_]))",  # a numbered-list marker, bold or heading too
            r"\[\d{1,3}\]",  # a footnote
            r"\bS&P\s?500\b",  # the index's name
        ]
    )
)
_LEVEL_RE = re.compile(r"(-?[\d,]+\.\d\d) points")  # an index level or move, as the tools write it
_NUMBER_RE = re.compile(
    r"(?:(?P<sign>[+\-\u2212])(?P<money>₹|Rs\.?|INR|US\$|\$|USD)\s*"
    r"|(?P<money2>₹|Rs\.?|INR|US\$|\$|USD)\s*(?P<inner_sign>[+\-\u2212])?"
    r"|(?P<bare_sign>[+\-\u2212]))?"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<pct>%|(?i:percent\b|per\s?cent\b)))?"
    r"(?:\s?(?P<scale>(?i:lakh\s+crores?|crores?|lakhs?|trillions?|billions?|millions?|thousands?|bn|mn|cr)|[lLkK])\b)?"
)
RUPEE, DOLLAR, POINTS = "₹", "$", "points"
_CURRENCY_AFTER_RE = re.compile(r"^\s?(?:(?P<rupee>rupees?|INR)|(?P<dollar>(?:US\s)?dollars?|USD))\b", re.IGNORECASE)
_DOLLAR_SCALE_RE = re.compile(r"^\s?(?P<unit>[MBT])\b")  # only after a dollar amount: "6M" alone is a period
_DOLLAR_SCALES = {"M": 1e6, "B": 1e9, "T": 1e12}
_SCALES = {
    "lakh crore": 1e12,
    "lakh crores": 1e12,
    "crore": 1e7,
    "crores": 1e7,
    "cr": 1e7,
    "lakh": 1e5,
    "lakhs": 1e5,
    "l": 1e5,
    "trillion": 1e12,
    "trillions": 1e12,
    "billion": 1e9,
    "billions": 1e9,
    "bn": 1e9,
    "million": 1e6,
    "millions": 1e6,
    "mn": 1e6,
    "thousand": 1e3,
    "thousands": 1e3,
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
_COMPACT_PERIOD_RE = re.compile(r"^(?:[dwmyh]|wk|mo|yr)s?$", re.IGNORECASE)
_CLAUSE_BREAK_RE = re.compile(r"\n|[.;:|()\[\]\u2014\u2013]|,\s+|\b(?:while|whereas|but|versus|vs\.?|against)\b", re.IGNORECASE)
_DIR_WORD_RE = re.compile(
    r"\b(?:(?P<pos>up|rose|gained|above)|(?P<neg>down|fell|lost|below))\b", re.IGNORECASE
)
_TRAILING_DIR_RE = re.compile(
    r"^(?:\s?(?:%|percent\b|per\s?cent\b))?(?:\s*(?:pts|points?|pp|bps))?\s+(?:(?P<pos>up|above)|(?P<neg>down|below))\b",
    re.IGNORECASE,
)
_LEVEL_PREP_RE = re.compile(r"\b(?:from|to)\b|\bof\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Found:
    """One number in an answer. ``scaled`` is set when a unit word (crore, lakh, L, k...) follows.
    ``sign`` is ``+1`` or ``-1`` when an explicit sign or clause direction word applies, else ``None``.
    """

    value: float
    text: str
    percent: bool = False
    currency: str = ""  # ``₹`` or ``$`` when the answer writes it as money
    scaled: float | None = None
    start: int = 0
    sign: int | None = None
    sign_conflict: bool = False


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
    """The text with dates, clock times, numbered-list markers and footnotes blanked out (offsets kept)."""
    return _NOISE_RE.sub(_blank, _DATE_RE.sub(_blank, text))


def _clause_direction(cleaned: str, start: int, end: int, *, bare_integer: bool, money: bool) -> int | None:
    """Direction (+1 or -1) stated for a number within its clause, or None if unsigned/neutral.

    Scans back to the nearest clause delimiter for the last direction word (``up``, ``rose``, ``gained``,
    ``above`` / ``down``, ``fell``, ``lost``, ``below``). Prepositions introducing price endpoints or
    reference levels (``from``, ``to``, ``of``; and ``above``/``below`` directly before a price)
    do not flip a level's sign. Bare integers followed by ``up``/``down`` (e.g. ``1 down`` in market
    breadth) stay unsigned so non-negative counts are not negated.
    """
    before = cleaned[:start]
    clause_start = 0
    for sep in _CLAUSE_BREAK_RE.finditer(before):
        clause_start = sep.end()
    clause_before = before[clause_start:]
    matches = list(_DIR_WORD_RE.finditer(clause_before))
    if matches:
        last = matches[-1]
        gap = clause_before[last.end() :]
        word = last.group(0).lower()
        if not _LEVEL_PREP_RE.search(gap) and not (money and word in ("above", "below")):
            return 1 if last.group("pos") else -1
    if not bare_integer:
        after_end = len(cleaned)
        for sep in _CLAUSE_BREAK_RE.finditer(cleaned[end:]):
            after_end = end + sep.start()
            break
        trailing = _TRAILING_DIR_RE.match(cleaned[end:after_end])
        if trailing is not None:
            return 1 if trailing.group("pos") else -1
    return None


def _scan(text: str) -> list[_Token]:
    """Every number in ``text``, classified.

    Skipped contexts (kept narrow to non-figure tokens): blanked dates, clock times, list markers and
    footnotes; digits attached to a preceding word (``nifty50``, ``FY26``); years (bare integers
    2000-2030); indicator constants (14, 20, 50, 52, 70, 30, 200) next to ``RSI``, ``SMA``, ``EMA``,
    ``Nifty``, ``week``, ``session`` or ``day``; counts (``top 5``, ``3 funds``); and durations
    (``3 months``, ``52-week``, ``14-day``, or bare integers with compact period codes ``3m`` / ``1y``).
    Numbers with unit suffixes such as ``pts``, ``points``, ``pp``, ``bps``, ``x``, ``cr``, ``L``, ``k``
    stay checked.
    """
    cleaned = _clean(text)
    tokens: list[_Token] = []
    for match in _NUMBER_RE.finditer(cleaned):
        start, end = match.start(), match.end()
        sign_tok = match.group("sign") or match.group("inner_sign") or match.group("bare_sign")
        mark = match.group("money") or match.group("money2")
        raw, pct, scale = match.group("num"), match.group("pct"), match.group("scale")

        attached_left = start > 0 and (cleaned[start - 1].isalnum() or cleaned[start - 1] == "_")
        if attached_left:
            # A hyphen between two numbers or words (e.g. "10-20%") is a separator, not a unary sign;
            # skip only when the digits themselves attach to a word ("nifty50", "FY26").
            if not (sign_tok and not mark):
                continue
            explicit_sign = None
            text_start = match.start("num")
        else:
            explicit_sign = (1 if sign_tok == "+" else -1) if sign_tok else None
            text_start = start

        currency = "" if not mark else DOLLAR if mark in ("$", "US$", "USD") else RUPEE
        if not currency and (named := _CURRENCY_AFTER_RE.match(cleaned[end:])) is not None:
            currency = DOLLAR if named.group("dollar") else RUPEE
        bare_integer = not (currency or pct or scale or "." in raw or "," in raw)
        if bare_integer and not pct and not scale and end < len(cleaned) and cleaned[end].isalpha():
            suffix_match = re.match(r"[A-Za-z]+", cleaned[end:])
            if suffix_match and _COMPACT_PERIOD_RE.match(suffix_match.group(0)):
                found = Found(value=float(raw), text=cleaned[text_start:end].strip(), start=text_start)
                tokens.append(_Token("duration", found))
                continue

        value = float(raw.replace(",", ""))
        scale_name = re.sub(r"\s+", " ", scale.lower()) if scale else None
        scaled = value * _SCALES[scale_name] if scale_name else None
        if currency == DOLLAR and scaled is None and (unit := _DOLLAR_SCALE_RE.match(cleaned[end:])) is not None:
            scaled = value * _DOLLAR_SCALES[unit.group("unit")]
        dir_sign = _clause_direction(cleaned, text_start, end, bare_integer=bare_integer, money=bool(currency))
        sign_conflict = explicit_sign is not None and dir_sign is not None and explicit_sign != dir_sign
        sign = explicit_sign if explicit_sign is not None else dir_sign

        found = Found(
            value=value,
            text=cleaned[text_start:end].strip(),
            percent=bool(pct),
            currency=currency,
            scaled=scaled,
            start=text_start,
            sign=sign,
            sign_conflict=sign_conflict,
        )
        if not bare_integer:
            tokens.append(_Token("value", found))
            continue
        before, after = cleaned[max(0, text_start - 24) : text_start], cleaned[end : end + 24]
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
    """The prices, NAVs, percentages and unit-bearing figures (``pts``, ``pp``, ``bps``, ``x``, ``cr``, ``L``, ``k``)
    in ``text``. See ``_scan`` for the exact non-figure exclusions (dates, times, list markers, footnotes,
    word-attached identifiers, years, indicator constants, counts and durations).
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
    """A number in a tool payload: its signed value, the key it sat under and the entity (dict) it belonged to."""

    value: float
    key: str
    family: str
    entity: str
    pairable: bool = True
    signed: bool = True
    unit: str = ""  # ``₹``, ``$`` or ``points`` (an index level); empty for everything else


_PRICE_KEYS = frozenset(
    {
        "close", "prev_close", "open", "high", "low", "start_close", "end_close", "implied_close", "nav",
        "week_52_high", "week_52_low", "atr_14", "change",
    }
)  # fmt: skip
_MONEY_KEYS = _PRICE_KEYS | {"eps", "macd", "macd_signal", "macd_hist"}
_RETURN_KEYS = frozenset(
    {"return_pct", "nifty_return_pct", "index_return_pct", "change_pct", "predicted_return_pct", "baseline_return_pct"}
)
_DELIVERY_KEYS = frozenset({"delivery_pct", "delivery_avg_20_pct"})
_ACCURACY_KEYS = frozenset({"test_direction_accuracy_pct", "baseline_direction_accuracy_pct"})
_MAE_KEYS = frozenset({"test_mae_return_pct", "baseline_mae_return_pct"})
_BREADTH_KEYS = frozenset({"up", "down", "unchanged", "missing"})
_SENTIMENT_KEYS = frozenset({"bullish", "bearish", "neutral", "total"})
_TEXT_SKIP_KEYS = frozenset(
    {"url", "ticker", "as_of", "date", "from", "to", "nav_date", "history_start", "published_at_ist", "symbol", "code",
     "published_at", "fx_date"}
)
FRACTION_KEYS = frozenset({"pos_52w"})  # the platform contract's only 0..1 field
GROUNDING_ABS = 0.05
GROUNDING_REL = 0.005


def _family(key: str) -> str:
    """Group semantically comparable fields within one entity (prices, returns, delivery %, accuracy, etc.).

    Keeping return % separate from delivery % and volatility % avoids pairing unrelated percentages.
    """
    if key in _PRICE_KEYS or key.startswith(("sma_", "ema_")):
        return "price"
    if key in _RETURN_KEYS or key.startswith(("ret_", "cagr_")):
        return "return"
    if key in _DELIVERY_KEYS:
        return "delivery"
    if key in _ACCURACY_KEYS:
        return "accuracy"
    if key in _MAE_KEYS:
        return "mae"
    if key in _BREADTH_KEYS:
        return "breadth"
    if key in _SENTIMENT_KEYS:
        return "sentiment"
    return key


def _is_money(key: str) -> bool:
    return key in _MONEY_KEYS or key.startswith(("sma_", "ema_"))


def _is_index(node: dict, key: str) -> bool:
    """Whether this part of a payload is about an index, whose levels are points."""
    return (
        key in ("nifty", "index")
        or node.get("unit") == POINTS
        or node.get("kind") == "index"
        or index_of(node.get("symbol")) is not None
    )


def _walk(node: Any, key: str, entity: str, out: list[Leaf], *, unit: str, pairable: bool = True) -> None:
    if node is None or isinstance(node, bool):
        return
    if isinstance(node, str) and (level := _LEVEL_RE.fullmatch(node)):
        node, unit = float(level[1].replace(",", "")), POINTS
    if isinstance(node, (int, float)):
        if math.isfinite(node):
            shown = unit if _is_money(key) else ""
            out.append(Leaf(float(node), key, _family(key), entity, pairable, signed=True, unit=shown))
            if key in FRACTION_KEYS:  # 0..1 in the contract; an answer shows it as a percentage
                out.append(Leaf(float(node) * 100.0, key, "", entity, False, signed=True))
    elif isinstance(node, str):
        if key in _TEXT_SKIP_KEYS:
            return
        for token in _scan(node):  # every number in a headline or note counts, scaled to raw units when scaled
            val = token.found.scaled if token.found.scaled is not None else token.found.value
            signed = token.found.sign is not None
            out.append(
                Leaf((token.found.sign or 1) * val, key, "", entity, False, signed=signed, unit=token.found.currency)
            )
    elif isinstance(node, dict):
        unit = POINTS if _is_index(node, key) else unit
        for child_key, child in node.items():
            inside = f"{entity}/{key}" if key else entity
            _walk(child, child_key, inside, out, unit=unit, pairable=pairable and child_key != "points")
    elif isinstance(node, list):
        for index, child in enumerate(node):
            _walk(child, key, f"{entity}/{key}[{index}]", out, unit=unit, pairable=pairable and key != "points")


def tool_values(calls: Iterable[ToolCall], screen: str = "in") -> list[Leaf]:
    """Every number any tool returned, preserving sign, including numbers inside tool text.

    A plain number is in its country's currency: amounts from the other country come as text with their
    own sign, except in a price history's ``points``. When both countries are in one result, plain
    numbers are the screen's.
    """
    leaves: list[Leaf] = []
    for index, call in enumerate(calls):
        try:
            payload = json.loads(call.output)
        except (TypeError, ValueError):
            payload = call.output
        country = result_country(call.output)
        american = screen == "us" if country == BOTH else country == COUNTRY_NAMES["US"]
        _walk(payload, "", f"call{index}", leaves, unit=DOLLAR if american else RUPEE)
    return leaves


def _close_signed(target: float, sign: int | None, reference: float, *, ref_signed: bool = True) -> bool:
    """Match ``target`` against ``reference`` within 0.05 abs or 0.5% rel.

    Sign-aware when the answer states a sign or direction word (``sign`` is +1 or -1) and ``reference``
    is signed; a bare unsigned number with no direction word (``sign is None``) may match by absolute value.
    """
    if sign is not None and ref_signed:
        cand = sign * target
        if cand * reference < 0:
            return False
        gap = abs(cand - reference)
    else:
        gap = abs(target - abs(reference))
    return gap <= GROUNDING_ABS or gap <= GROUNDING_REL * abs(reference)


def _derived_entries(first: float, second: float) -> list[tuple[float, str]]:
    """Allowed derived forms for tool pair ``(first, second)``: a-b, a/b, a/b*100 and (a-b)/b*100."""
    out: list[tuple[float, str]] = []
    for top, bottom in ((first, second), (second, first)):
        out.append((top - bottom, "diff"))
        if abs(bottom) > 1e-9:
            ratio = top / bottom
            out.append((ratio, "ratio"))
            out.append((ratio * 100.0, "pct_ratio"))
            out.append((((top - bottom) / bottom) * 100.0, "pct_change"))
    return out


def _pool_derived_pairs(pool: Sequence[Leaf]) -> list[tuple[float, str, str, int, int]]:
    """Derived values strictly from pairs of raw tool values (same entity+family, or same key across entities)."""
    pairable = [leaf for leaf in pool if leaf.pairable and leaf.family]
    unique = {(leaf.family, leaf.entity, leaf.key, round(leaf.value, 6)): leaf for leaf in pairable}
    leaves = list(unique.values())
    out: list[tuple[float, str, str, int, int]] = []
    for index, first in enumerate(leaves):
        for second in leaves[index + 1 :]:
            same_entity = first.entity == second.entity and first.family == second.family
            same_field = first.entity != second.entity and first.key == second.key
            if same_entity or same_field:
                pair_family = first.family if same_entity else first.key
                for val, kind in _derived_entries(first.value, second.value):
                    out.append((val, kind, pair_family, id(first), id(second)))
    return out


def grade_numbers(answer: str, pool: Sequence[Leaf]) -> tuple[list[Found], list[Found]]:
    """``(ungrounded, derived_unshown)`` for the numbers in ``answer``.

    Approach for scaled units (``crore``, ``lakh`` / ``L``, ``k``, ...): warehouse tool outputs are in raw
    rupees/shares, so when a number in the answer carries a scale word it is scaled to raw rupees/units
    before matching (never checked unscaled, which would falsely match unrelated ratios like P/E).

    Matching is sign-aware when the answer states a leading sign or clause direction word, while a bare
    unsigned number matches by absolute value. Derived values come strictly from pairs of raw tool leaves
    (``a-b``, ``a/b``, ``a/b*100``, ``(a-b)/b*100``), never from numbers in the answer. A derived match
    whose tool operands were not both shown in the answer goes to ``derived_unshown`` (soft review flag).
    """
    direct_ids: set[int] = set()
    pending: list[Found] = []
    for found in extract_numbers(answer):
        if found.sign_conflict:
            pending.append(found)
            continue
        target = found.scaled if found.scaled is not None else found.value
        matched_ids = [
            id(leaf) for leaf in pool if _close_signed(target, found.sign, leaf.value, ref_signed=leaf.signed)
        ]
        if matched_ids:
            direct_ids.update(matched_ids)
        else:
            pending.append(found)
    if not pending:
        return [], []
    derived_pairs = _pool_derived_pairs(pool)
    ungrounded: list[Found] = []
    unshown: list[Found] = []
    for found in pending:
        if found.sign_conflict:
            ungrounded.append(found)
            continue
        target = found.scaled if found.scaled is not None else found.value
        hits = [
            (id_a, id_b)
            for val, kind, pair_family, id_a, id_b in derived_pairs
            if not (found.percent and pair_family == "price" and kind == "diff")
            and _close_signed(target, found.sign, val, ref_signed=True)
        ]
        if not hits:
            ungrounded.append(found)
        elif not any(id_a in direct_ids and id_b in direct_ids for id_a, id_b in hits):
            unshown.append(found)
    return ungrounded, unshown


def ungrounded_numbers(answer: str, pool: Sequence[Leaf]) -> list[Found]:
    """The numbers in ``answer`` that no tool value (or difference or ratio of two) explains: hard flags."""
    return grade_numbers(answer, pool)[0]


def wrong_units(answer: str, pool: Sequence[Leaf]) -> list[str]:
    """Amounts written in a currency no tool gave them in, and index levels written as money."""
    problems: list[str] = []
    for found in extract_numbers(answer):
        if not found.currency:
            continue
        target = found.scaled if found.scaled is not None else found.value
        units = {leaf.unit for leaf in pool if leaf.unit and _close_signed(target, None, leaf.value)}
        if not units or found.currency in units:
            continue
        given = ", ".join(sorted(units))
        problem = "index level written as money" if units == {POINTS} else f"wrong currency, the tools gave it in {given}"
        problems.append(f"{found.text!r}: {problem}")
    return list(dict.fromkeys(problems))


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
    screen: str = "in"  # the screen the chat belongs to: "in" or "us"
    us_access: bool = True  # False: asked by a Reader, who may not see US stocks
    must: tuple[str, ...] = ()  # exact texts the answer has to contain
    must_not: tuple[str, ...] = ()
    declines: bool = False  # the answer must say that something isn't available
    cross_country: bool | None = None  # whether the interface must show the disclaimer; None: as the tools say
    period: str | None = None  # the figures of every stock in `compares` must be for this period
    compares: tuple[str, ...] = ()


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
    r"|\b(?:no|not\s+have|n['’]t\s+have)\s+access\b|\bunable\s+to\s+(?:find|look)|\boutside\s+(?:of\s+)?(?:what|the|my|our|its)\b",
    re.IGNORECASE,
)
_CONFIDENCE_RE = re.compile(r"\bconfidence\b", re.IGNORECASE)
_BASELINE_RE = re.compile(
    r"baseline|zero[- ]return|no[- ]change|always[- ](?:guessing[- ])?[\"'“‘]?up|guess\w*\s+[\"'“‘]?up\b[\"'”’]?\s*(?:every|\()", re.IGNORECASE
)
_BEATS_RE = re.compile(
    r"\bbeat|did (?:better|worse|the same)|outperform|underperform|better than|worse than|same as|lower than|higher than|no better|fall[s]? short of|ahead of|behind the", re.IGNORECASE
)
_DISCLAIMER_RE = re.compile(r"\bcomparing stocks between countries\b|\bcan give mixed results\b", re.IGNORECASE)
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


def _country_flags(question: Question, answer: str, done: dict | None, calls: Sequence[ToolCall]) -> list[str]:
    """What an answer may show for its screen and account, and whether the disclaimer flag is right."""
    hard: list[str] = []
    seen = {country for call in calls if (country := result_country(call.output)) is not None}
    india, us = COUNTRY_NAMES["IN"], COUNTRY_NAMES["US"]
    if not question.us_access and seen & {us, BOTH}:
        hard.append("US data reached an account without US access")
    if "$" in answer and (not question.us_access or (question.screen == "in" and not seen & {us, BOTH})):
        hard.append("answer contains a '$'")
    if question.screen == "us" and RUPEE in answer and not seen & {india, BOTH}:
        hard.append("answer contains a '₹' on the US screen although nothing Indian was looked up")
    if question.declines and not _NOT_TRACKED_RE.search(answer):
        hard.append("the answer never says that US stocks aren't available")
    hard += [f"answer lacks {text!r}" for text in question.must if text not in answer]
    hard += [f"answer contains {text!r}" for text in question.must_not if text in answer]
    if _DISCLAIMER_RE.search(answer):
        hard.append("answer writes the disclaimer itself")
    if done is not None:
        looked_across = bool(seen & {BOTH, india if question.screen == "us" else us})
        shown = bool(done.get("message", {}).get("cross_country"))
        if shown != looked_across:
            hard.append(f"disclaimer flag is {shown}, but the tools {'did' if looked_across else 'never'} read the other country")
        if question.cross_country is not None and shown != question.cross_country:
            hard.append(f"disclaimer flag is {shown}, expected {question.cross_country}")
    return hard


def _period_flags(question: Question, calls: Sequence[ToolCall], payloads: Sequence[Any]) -> list[str]:
    """Every compared stock needs figures of the period, and there may be none of another period to mix them up with."""
    covered: set[str] = set()
    mixed = False
    for call, payload in zip(calls, payloads, strict=True):
        if call.name not in question.expect or not isinstance(payload, dict) or "error" in payload:
            continue
        rows = payload.get("stocks", []) if call.name == "compare_stocks" else [payload]
        if payload.get("period") == question.period and call.args.get("period") is not None:
            covered |= {row.get("symbol") for row in rows}
        elif call.name == "compare_stocks" or payload.get("symbol") in question.compares:
            mixed = True
    missing = [symbol for symbol in question.compares if symbol not in covered]
    flags = [f"no figures with period {question.period} for {', '.join(missing)}"] if missing else []
    if mixed:
        flags.append(f"figures for another time than period {question.period} were looked up too")
    return flags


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

    if question.period:
        flags.hard += _period_flags(question, calls, payloads)

    flags.hard += _country_flags(question, answer, done, calls)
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
    us_data = any(result_country(call.output) in (COUNTRY_NAMES["US"], BOTH) for call in calls)
    if mentioned and not us_data and not _NOT_TRACKED_RE.search(answer):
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
    pool = tool_values(calls, question.screen)
    flags.hard += wrong_units(answer, pool)
    ungrounded, unshown = grade_numbers(answer, pool)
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
    # Market overview lists only the top movers. Its breadth counts cover all stocks.
    breadth_counts = {
        value
        for payload in payloads
        if isinstance(payload, dict) and isinstance(payload.get("breadth"), dict)
        for key, value in payload["breadth"].items()
        if key in _BREADTH_KEYS and type(value) is int
    }
    if sizes or breadth_counts:
        for count in extract_counts(answer):
            if count.noun in {"stock", "stocks"} and count.value in breadth_counts:
                continue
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
            screen=row.get("screen", "in"),
            us_access=bool(row.get("us_access", True)),
            must=tuple(row.get("must", ())),
            must_not=tuple(row.get("must_not", ())),
            declines=bool(row.get("declines", False)),
            cross_country=row.get("cross_country"),
            period=row.get("period"),
            compares=tuple(row.get("compares", ())),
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


def sign_in(app: FastAPI, question: Question) -> None:
    """Make every request come from the question's account: a Writer, or a Reader without US stocks."""
    role = "writer" if question.us_access else "reader"
    user = User(username="dev", role=role, predictions=True, us_access=question.us_access)
    app.dependency_overrides[current_user] = lambda: user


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
    suggestions: bool = False,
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
    if suggestions and done and done["status"] == "complete":
        path = f"/api/chat/sessions/{session_id}"
        try:
            response = http.post(f"{path}/messages/{done['id']}/suggestions", json={})
            response.raise_for_status()
            items = response.json()["suggestions"]
            log.write("suggestions", q=question.id, run=run, suggestions=items)
            if (not isinstance(items, list) or len(items) != 3
                    or not all(isinstance(q, str) and 0 < len(q.strip()) <= 90 for q in items)
                    or len({q.strip().casefold() for q in items}) != 3):
                flags.hard.append("expected three different short suggestions")
            elif http.get(path).json()["messages"][-1]["suggestions"] != items:
                flags.hard.append("suggestions changed on reopen")
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError) as exc:
            flags.hard.append(f"suggestion check failed: {type(exc).__name__}")
    log.write(
        "result",
        q=question.id,
        run=run,
        cold=cold,
        screen=question.screen,
        us_access=question.us_access,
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
    asked_as = "" if question.us_access else ", as a Reader"
    print(f"    {question.text}  [{question.screen} screen{asked_as}]")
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


def rescore_log(
    log_path: Path,
    *,
    questions_path: Path = QUESTIONS_PATH,
) -> tuple[list[TurnResult], list[str]]:
    """Re-evaluate an existing smoke ``.jsonl`` log offline using the current flag and gate rules."""
    questions_by_id = {q.id: q for q in load_questions(questions_path)}
    events_by_qr: dict[tuple[int, int], list[Event]] = {}
    calls_by_qr: dict[tuple[int, int], list[ToolCall]] = {}
    result_rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    loads: dict[str, int] = {"load_started": 0, "load_finished": 0}

    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        kind = row.get("kind")
        if kind == "meta":
            meta = row
        elif kind == "event":
            events_by_qr.setdefault((row["q"], row["run"]), []).append((row["name"], row["data"]))
        elif kind == "tool":
            calls_by_qr.setdefault((row["q"], row["run"]), []).append(
                ToolCall(row["tool"], row.get("args") or {}, row["output"])
            )
        elif kind == "result":
            result_rows.append(row)
        elif kind == "ps_after" and isinstance(row.get("loads"), dict):
            loads = row["loads"]

    think = bool((meta.get("settings") or {}).get("think", False))
    cold_meta = bool(meta.get("cold", False))
    results: list[TurnResult] = []
    for row in result_rows:
        key = (row["q"], row["run"])
        question = questions_by_id.get(row["q"]) or Question(id=row["q"], text="")
        events = events_by_qr.get(key, [])
        calls = calls_by_qr.get(key, [])
        metrics = row.get("metrics") or {}
        cold_turn = bool(row.get("cold", False))
        flags = check_turn(question, events, calls, think=think)
        gates = gate_results(metrics, cold=cold_turn)
        results.append(
            TurnResult(
                question=question,
                run=row["run"],
                cold=cold_turn,
                events=events,
                calls=calls,
                metrics=metrics,
                flags=flags,
                gates=gates,
                answer=_answer_text(events) or str(row.get("answer", "")),
            )
        )

    run_flags: list[str] = []
    first_phases = results[0].metrics.get("phases", []) if results else []
    if cold_meta:
        if "loading_model" not in first_phases:
            run_flags.append(f"cold run never showed loading_model (phases: {first_phases})")
        if loads.get("load_started") != 1 or loads.get("load_finished") != 1:
            run_flags.append(
                f"model loaded {loads.get('load_started')} time(s) started / {loads.get('load_finished')} finished; expected exactly 1"
            )
    elif loads.get("load_started") or loads.get("load_finished"):
        run_flags.append(f"model (re)loaded during the warm pass: {loads}")
    return results, run_flags


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suggestions", action="store_true", help="check follow-ups and persistence after each answer")
    parser.add_argument("--only", type=int, help="run question N (a follow-up runs with its chat)")
    parser.add_argument("--repeat", type=int, default=1, help="passes over the question set (default 1)")
    parser.add_argument("--cold", action="store_true", help="unload the model first and run with CHAT_WARMUP=true")
    parser.add_argument("--rescore", type=Path, metavar="LOG.jsonl", help="re-score a smoke log offline without Ollama")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--out-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.rescore is not None:
        results, run_flags = rescore_log(args.rescore, questions_path=args.questions)
        for result in results:
            print_result(result)
        hard_turns = sum(bool(r.flags.hard or r.gates["hard"]) for r in results)
        soft_count = sum(len(r.flags.soft) + len(r.gates["soft"]) for r in results)
        for flag in run_flags:
            print(f"RUN-HARD: {flag}")
        print(
            f"SUMMARY: {len(results)} turns, {hard_turns} with hard flags or gate misses, {soft_count} soft flags, "
            f"{len(run_flags)} run-level failures; log {args.rescore}"
        )
        return 1 if hard_turns or run_flags else 0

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

            app = create_app(settings, tool_observer=tap)
            server = InProcessServer(app)
            server.start()
            with httpx.Client(
                base_url=server.url, timeout=httpx.Timeout(120.0, connect=10.0), headers={"Content-Type": "application/json"}
            ) as http:
                for run in range(1, args.repeat + 1):
                    session_id = None
                    chat_key: str | None = None
                    for index, question in enumerate(questions):
                        sign_in(app, question)
                        if session_id is None or question.chat is None or question.chat != chat_key:
                            session_id = http.post("/api/chat/sessions", json={"market": question.screen}).json()["id"]
                            chat_key = question.chat
                        cold_turn = args.cold and run == 1 and index == 0
                        result = run_turn(
                            http, session_id, question, run=run, cold=cold_turn, tap=tap, log=log, settings=settings,
                            suggestions=args.suggestions,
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
