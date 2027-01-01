"""Finds prices and percentages in an answer that no lookup of the same turn returned: the small local model makes some up.

A price counts as looked up when its number is in a successful result of this turn. A failed lookup, another
stock's figures, the wiki or the watchlist therefore never vouch for one. How far a price is from another figure
("trading ₹74.30 below its average") must be the difference of two looked-up figures. The same check decides what is
streamed (``agent.runner``) and which reply is accepted (``agent.graph``).

A percentage is checked where it describes a move ("down 0.3%"), once something was looked up. It must be one of the
percentages of the results, or follow from figures in the same sentence. The model wrote a fall of ₹0.30 as 0.3%.
"""

from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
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
# What one share is worth, and the rate it was converted with. The model once multiplied by a rate of its own.
_WORTH = re.compile(
    r"\b(?:worth|valued\s+at|costs?|equals?|equivalent\s+to|(?:converts?|comes?)\s+to"
    r"|in\s+(?:Indian\s+|US\s+)?(?:rupees|dollars|INR|USD))\b"
    rf"[^\n\d₹$]{{0,25}}{_CURRENCY}\s?{_FIGURE}"
    rf"|{_CURRENCY}\s?{_FIGURE}\W{{0,3}}\s(?:per|a|each)\s+share\b",
    re.IGNORECASE,
)
_NOT_ONE_SHARE = re.compile(
    rf"{_WORKED_OUT.pattern}|\b(?:\d[\d,.]*\s+(?:shares?|units?|stocks?)|holdings?|portfolio|position|stake|would|could|earn\w*)\b",
    re.IGNORECASE,
)
_RATE = re.compile(
    rf"\b(?:exchange|conversion)\s+rate\b(?:[^\n]{{0,40}}?{_CURRENCY}\s?{_FIGURE}"
    rf"|[^\n\d]{{0,30}}?(?:\b(?:is|was|at|(?<!as\s)of)|:)\W{{1,4}}{_FIGURE}{_NOT_A_PRICE})"
    rf"|(?:\$\s?1(?:\.0+)?|\b1\s?(?:USD|(?:US\s+)?dollar))\s*(?:=|≈|is|equals|to)\s*(?:about\s+)?{_CURRENCY}\s?{_FIGURE}",
    re.IGNORECASE,
)
_IMAGINED = re.compile(r"\b(?:suppose|imagine|assum(?:e|ing)|for\s+example|e\.g\.|let['’]?s\s+say|say,|if\b)", re.IGNORECASE)
# What makes an amount the distance to another figure: "₹74.30 below its average", "below its average by ₹74.30".
_DISTANCE_AFTER = re.compile(
    r"(?:\W{0,3}\([^()\n]{1,40}\))?\W{1,4}"
    r"(?:above|below|higher|lower|more|less|over|under|away|ahead|behind|short|off)\b",
    re.IGNORECASE,
)
_DISTANCE_BEFORE = re.compile(
    r"\b(?:by|(?:premium|discount|gap|distance)(?:\s+(?:of|is|was))?)\W{1,6}"
    rf"(?:(?:about|approximately|around|roughly|nearly|only|just)\W{{1,4}})?{_CURRENCY}?\s?$",
    re.IGNORECASE,
)
_AT = re.compile(rf"\bat\W{{1,4}}(?:{_CURRENCY}\s?)?$", re.IGNORECASE)
_MAY_BECOME = re.compile(
    r"\b(?:closed|closing|(?:last|previous)\s+close|settled|trad(?:ed|ing)|quoted|priced?|worth|valued|equivalent"
    rf"|(?:exchange|conversion)\s+rate)\b|{_CURRENCY}|^\s*\|.*\d",
    re.IGNORECASE,
)


_PERCENT = r"(\d++(?:,\d++)*+(?:\.\d++)?+)\s?(?:%|percent\b|per\s?cent\b)"
_ANY_PERCENT = re.compile(rf"(?<![\w.]){_PERCENT}", re.IGNORECASE)
_MINUS = re.compile(r"(?<![\w%.])[-−–]$")
_MOVE = (
    r"(?:up|down|higher|lower|r[io]se[ns]?|rising|f[ae]ll(?:s|en|ing)?|gain\w*|los(?:t|s|ses|es?|ing)|declin\w+|dropp?\w*|slipp?\w*"
    r"|slid|sank|climb\w*|jump\w*|surg\w+|advanc\w+|increas\w+|decreas\w+|mov(?:ed?|es|ing|ements?)|chang\w+|return\w*)"
)
_MOVED = (
    re.compile(rf"\b{_MOVE}\b[^%\n]{{0,60}}?(?<![\w.,])(?<!\d[-–—]){_PERCENT}", re.IGNORECASE),
    re.compile(rf"(?<![\w%.])[+\-−–]{_PERCENT}", re.IGNORECASE),  # a sign makes it a move: "TCS: -0.5%"
    re.compile(rf"(?<![\w.])(?<!\d[-–—]){_PERCENT}\W{{1,3}}{_MOVE}\b", re.IGNORECASE),
)
# Distances and comparisons, which the model works out from two looked-up figures ("22.7% below its 52-week high").
_WORKED_OUT_PERCENT = re.compile(
    r"\b(?:(?:above|below|than)(?!\s+(?:its|the)\s+(?:previous|last|prior)\b)|average|moving|[sd]ma|52[- ]?week|high|low|peak"
    r"|target|difference|gap|spread|ahead|behind|(?:out|under)-?perform\w*|beat\w*|lag\w*|trail\w*|both|combined|together|total)\b",
    re.IGNORECASE,
)
_CLAUSE_END = re.compile(r"[,;]\s|$")
# Also a number or percentage at the very end: "0.3%" may go on as "0.3% lower".
_MAY_MOVE = re.compile(rf"\b{_MOVE}\b|(?<![\w.])\d[\d,.]*(?:\s?(?:%|percent\b|per\s?cent\b)\W{{0,3}})?\s?\w*$", re.IGNORECASE)


@dataclass(frozen=True)
class Figures:
    """What lookups vouch for: every number, which of them are percentages, and the moves given as an amount."""

    numbers: frozenset[float] = frozenset()
    percents: frozenset[float] = frozenset()
    changes: frozenset[float] = frozenset()

    def __or__(self, other: "Figures") -> "Figures":
        return Figures(self.numbers | other.numbers, self.percents | other.percents, self.changes | other.changes)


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


def _percents(value: Any, key: str = "") -> set[float]:
    """The percentages of a result: fields named for one, and those written out in a text."""
    if isinstance(value, dict):
        return set().union(*(_percents(item, name) for name, item in value.items() if name not in _NOT_FIGURES))
    if isinstance(value, list):
        return set().union(*(_percents(item, key) for item in value))
    if isinstance(value, str):
        return {float(match[1].replace(",", "")) for match in _ANY_PERCENT.finditer(value)}
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return set()
    if key == "pos_52w":  # from 0 to 1, and shown as a percentage
        return {abs(value) * 100.0}
    return {abs(float(value))} if key.endswith(("_pct", "_pts")) else set()


def _changes(value: Any, key: str = "") -> set[float]:
    """The ``change`` fields of a result: amounts of money or index points."""
    if isinstance(value, dict):
        return set().union(*(_changes(item, name) for name, item in value.items()))
    if isinstance(value, list):
        return set().union(*(_changes(item, key) for item in value))
    return _figures(value) - {0.0} if key == "change" else set()


def figures_of(tool: str | None, output: str) -> Figures:
    """The figures a tool result vouches for: none for a failed lookup, the wiki or the watchlist."""
    if tool in _NO_PRICES:
        return Figures()
    try:
        parsed = json.loads(output)
    except (TypeError, ValueError):
        return Figures()
    if not isinstance(parsed, dict) or parsed.get("error"):
        return Figures()
    return Figures(frozenset(_figures(parsed)), frozenset(_percents(parsed)), frozenset(_changes(parsed)))


def _is_known(figure: str, known: Iterable[float]) -> bool:
    """True when ``figure`` is one of ``known``, rounded or cut to the decimals it is written with."""
    decimals = len(figure.partition(".")[2])
    step = 10.0**-decimals
    value = float(figure.replace(",", ""))
    return any(abs(value - number) < (step if decimals else 0.501) for number in known)


def _is_imagined(sentence: str, start: int, figure: str) -> bool:
    """True for a round figure in an example ("if a stock is trading at ₹100"), not in "it closed at $197.57, if ...".

    After the comma of an "if", only a figure from before it still belongs to the example.
    """
    value = float(figure.replace(",", ""))
    if value % 1:
        return False
    for match in _IMAGINED.finditer(sentence):
        if match.start() > start:
            break
        condition, comma, _ = sentence[match.end() : start].partition(", ")
        if match[0].lower() != "if" or not comma or value in _numbers(condition):
            return True
    return False


def _stated(sentence: str, looked_up: bool) -> Iterable[re.Match[str]]:
    """Where ``sentence`` gives a price. The last group that matched is the price as it is written."""
    for pattern in (_TRADED, _PRICE_IS, _WORTH, _RATE):
        for match in pattern.finditer(sentence):
            if pattern is not _WORTH or not _NOT_ONE_SHARE.search(sentence, 0, match.end()):
                yield match
    if (match := _LABELLED.search(sentence)) and not _WORKED_OUT.search(match[1]):
        yield match
    if not looked_up:
        yield from _CELL.finditer(sentence)


def _is_distance(price: re.Match[str], known: Iterable[float], prices: Iterable[float]) -> bool:
    """True when what reads as a price is how far a looked-up figure is from another one, and the sum is right."""
    sentence, (start, end) = price.string, price.span(price.lastindex)
    if _AT.search(sentence, 0, start) or not (_DISTANCE_AFTER.match(sentence, end) or _DISTANCE_BEFORE.search(sentence, 0, start)):
        return False
    figure = price[price.lastindex]
    distance, others = float(figure.replace(",", "")), sorted(prices)
    for number in known:
        for target in (number - distance, number + distance):
            place = bisect_left(others, target)
            if any(_is_known(figure, [abs(number - other)]) for other in others[max(place - 1, 0) : place + 1]):
                return True
    return False


def _is_worked_out(sentence: str, figure: str) -> bool:
    """True when ``figure`` percent is the change between two amounts of ``sentence``, or between two of its percentages."""
    percents = {
        float(match[1].replace(",", "")) * (-1 if _MINUS.search(sentence, 0, match.start()) else 1)
        for match in _ANY_PERCENT.finditer(sentence)
        if match[1] != figure
    }
    amounts = {number for number in _numbers(_ANY_PERCENT.sub(" ", sentence)) if number}
    results = [abs(a - b) for a, b in combinations(percents, 2)]
    for a, b in combinations(amounts, 2):
        results += [abs(a / b - 1.0) * 100.0, abs(b / a - 1.0) * 100.0]
    return _is_known(figure, results)


def _is_amount_as_percent(figure: str, changes: Iterable[float]) -> bool:
    """True when ``figure`` percent is really a move in rupees, dollars or points, with the same digits."""
    decimals = len(figure.partition(".")[2])
    value = float(figure.replace(",", ""))
    return any(round(change, decimals) == value and (decimals or change == value) for change in changes)


def _moves(sentence: str, changes: Iterable[float]) -> Iterable[str]:
    """The percentages of ``sentence`` that describe a move, or are one of ``changes`` with a % sign."""
    for match in _ANY_PERCENT.finditer(sentence):
        if _is_amount_as_percent(match[1], changes):
            yield match[1]
    for pattern in _MOVED:
        for match in pattern.finditer(sentence):
            clause_end = _CLAUSE_END.search(sentence, match.end()).start()
            if not _WORKED_OUT_PERCENT.search(sentence, match.start(), clause_end):
                yield match[1]


def _states_wrong_percent(sentence: str, allowed: set[float], known: Figures) -> bool:
    example = _IMAGINED.search(sentence)
    return any(
        not _is_known(figure, allowed)
        and not _is_worked_out(sentence, figure)
        and not (example and float(figure.replace(",", "")) % 1 == 0)
        for figure in _moves(sentence, known.changes)
    )


def states_unknown_figure(text: str, question: str, known: Figures) -> bool:
    """True when ``text`` gives a price, or the size of a move in percent, that nothing vouches for.

    ``known`` (this turn's results) and ``question`` do. An example ("if a stock is trading at ₹100") isn't a price.
    """
    asked = _numbers(question)
    prices, percents = known.numbers | asked, known.percents | asked
    return any(
        any(
            not _is_known(price[price.lastindex], prices)
            and not _is_imagined(sentence, price.start(), price[price.lastindex])
            and not _is_distance(price, known.numbers, prices)
            for price in _stated(sentence, bool(known.numbers))
        )
        or (bool(known.numbers) and _states_wrong_percent(sentence, percents, known))
        for sentence in SENTENCE_END.split(text)
    )


def may_become_figure(text: str) -> bool:
    """True while the last, unfinished sentence of ``text`` could still turn into a price or a move in percent."""
    sentence = SENTENCE_END.split(text)[-1]
    return bool(_MAY_BECOME.search(sentence) or _MAY_MOVE.search(sentence))
