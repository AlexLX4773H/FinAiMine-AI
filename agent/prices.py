"""Finds prices in an answer that no lookup of the same turn returned: the small local model makes some up.

A price counts as looked up when its number is in a successful result of this turn. A failed lookup, another
stock's figures, the wiki or the watchlist therefore never vouch for one. The same check decides what is
streamed (``agent.runner``) and which reply is accepted (``agent.graph``).
"""

from collections.abc import Iterable
import json
import re
from typing import Any

# Results that describe or list things and hold no price of a stock.
_NO_PRICES = frozenset({"search_workspace_wiki", "get_my_watchlist"})
_NOT_FIGURES = frozenset({"query", "source", "as_of", "href", "url"})

SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\bRs\.)(?<!\be\.g\.)(?<!\bapprox\.)\s+|\n+", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])\d++(?:,\d++)*+(?:\.\d++)?+")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_UNIT = re.compile(r"\s?(lakh crore|lakh|crore|k|thousand|million|billion|trillion)\b", re.IGNORECASE)
_UNITS = {
    "lakh crore": 1e12, "lakh": 1e5, "crore": 1e7, "k": 1e3, "thousand": 1e3,
    "million": 1e6, "billion": 1e9, "trillion": 1e12,
}  # fmt: skip

_CURRENCY = r"(?:[₹$]|\bRs\b\.?|\bINR\b|\bUSD\b)"
_FIGURE = r"(\d++(?:,\d++)*+(?:\.\d++)?+)"
# "closed at 3:30 p.m.", "closed at 15:30 IST", "closed at a 52-week high" and "closed at 2% higher" hold no price.
_NOT_A_PRICE = r"(?!:\d|\s?(?:%|[ap]\.?m\b|IST\b|E[SD]?T\b|hours?\b|o['’]?clock)|\s?-?(?:day|week|month|year)s?\b)"
_AMOUNT = rf"(?:{_CURRENCY}\s?{_FIGURE}|\bat\W{{1,4}}{_FIGURE}{_NOT_A_PRICE})"
_TRADED = re.compile(
    r"\b(?:closed|settled|(?:last|currently|now|is|was|are|were)\s+(?:trad(?:ed|ing)|quoted|priced))\b"
    rf"[^\n]{{0,40}}?{_AMOUNT}",
    re.IGNORECASE,
)
_PRICE_IS = re.compile(
    r"\b(?:(?:closing|current|latest|last|share|stock|market)\s+price|price|(?:last|previous)\s+close)\b"
    r"(?:\s+(?:of|for)\s+[^\n.:]{1,40}?)?"
    rf"\W{{0,4}}(?:\s*(?:is|was|stands\s+at|stood\s+at|of|at)\b)?\W{{0,4}}{_CURRENCY}\s?{_FIGURE}",
    re.IGNORECASE,
)
# "AAPL: $197.57", "**Apple** – $198.00", "| TCS | ₹3,800.00 |"
_LABELLED = re.compile(rf"^[\s*\-•|]*([^\n:|–—]{{1,40}}?)[\s*]*(?:[:|–—]|\s-\s)[\s*|]*{_CURRENCY}\s?{_FIGURE}")
_CELL = re.compile(r"\|\s*\**(\d++(?:,\d++)*+\.\d\d)\**\s*(?=\|)")
_WORKED_OUT = re.compile(
    r"\b(?:total|difference|gain|loss|profit|value|cost|amount|invest\w*|return|dividend|tax|fee|charge|minimum|maximum"
    r"|market\s+cap\w*|revenue|income|eps|change|target)\b",
    re.IGNORECASE,
)
_IMAGINED = re.compile(r"\b(?:suppose|imagine|assum(?:e|ing)|for\s+example|e\.g\.|let['’]?s\s+say|say,|if\b)", re.IGNORECASE)
_MAY_BECOME = re.compile(rf"\b(?:closed|closing|(?:last|previous)\s+close|settled|trad(?:ed|ing)|quoted|priced?)\b|{_CURRENCY}|^\s*\|.*\d", re.IGNORECASE)


def _numbers(text: str) -> set[float]:
    """Every whole number written in ``text``, however it is grouped; ``₹1.25 lakh`` also as 125,000."""
    found: set[float] = set()
    text = _DATE.sub(" ", text)
    for match in _NUMBER.finditer(text):
        value = float(match[0].replace(",", ""))
        found.add(value)
        if unit := _UNIT.match(text, match.end()):
            found.add(value * _UNITS[unit[1].lower()])
    return found


def _figures(value: Any) -> set[float]:
    if isinstance(value, bool) or value is None:
        return set()
    if isinstance(value, (int, float)):
        return {abs(float(value))}
    if isinstance(value, str):
        return _numbers(value)
    if isinstance(value, dict):
        parts: Iterable[Any] = (item for key, item in value.items() if key not in _NOT_FIGURES)
    else:
        parts = value
    return set().union(*(_figures(item) for item in parts))


def figures_of(tool: str | None, output: str) -> set[float]:
    """The figures a tool result vouches for: none for a failed lookup, the wiki or the watchlist."""
    if tool in _NO_PRICES:
        return set()
    try:
        parsed = json.loads(output)
    except (TypeError, ValueError):
        return set()
    if not isinstance(parsed, dict) or parsed.get("error"):
        return set()
    return _figures(parsed)


def _is_known(figure: str, known: set[float]) -> bool:
    """True when ``figure`` is one of ``known``, rounded or cut to the decimals it is written with."""
    decimals = len(figure.partition(".")[2])
    step = 10.0**-decimals
    value = float(figure.replace(",", ""))
    return any(abs(value - number) < (step if decimals else 0.501) for number in known)


def _is_imagined(sentence: str, start: int, figure: str) -> bool:
    """True for a round figure in an example ("if a stock is trading at ₹100"), not in "it closed at $197.57, if ..."."""
    if float(figure.replace(",", "")) % 1:
        return False
    before = [match for match in _IMAGINED.finditer(sentence) if match.start() <= start]
    return any(match[0].lower() != "if" or "," not in sentence[match.end() : start] for match in before)


def _stated(sentence: str, looked_up: bool) -> Iterable[tuple[int, str]]:
    """Where ``sentence`` gives a price, and the price as it is written."""
    for pattern in (_TRADED, _PRICE_IS):
        for match in pattern.finditer(sentence):
            yield match.start(), next(group for group in match.groups() if group)
    if (match := _LABELLED.search(sentence)) and not _WORKED_OUT.search(match[1]):
        yield match.start(), match[2]
    if not looked_up:
        for match in _CELL.finditer(sentence):
            yield match.start(), match[1]


def states_unknown_price(text: str, question: str, known: set[float]) -> bool:
    """True when ``text`` gives a price that is neither in ``known`` (this turn's results) nor in ``question``.

    An example ("if a stock is trading at ₹100") isn't a price.
    """
    allowed = known | _numbers(question)
    return any(
        not _is_known(figure, allowed) and not _is_imagined(sentence, start, figure)
        for sentence in SENTENCE_END.split(text)
        for start, figure in _stated(sentence, bool(known))
    )


def may_become_price(text: str) -> bool:
    """True while the last, unfinished sentence of ``text`` could still turn into a price."""
    return bool(_MAY_BECOME.search(SENTENCE_END.split(text)[-1]))
