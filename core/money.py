"""Amounts as finished text in the screen's currency.

The small local model gets currency arithmetic and large units wrong, so tools hand it text to quote.
"""

import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from numbers import Real

import pandas as pd

from core.calc import group_indian, num, rupees_text
from core.markets import MarketId
from core.warehouse import Warehouse

MAX_RATE_AGE = timedelta(days=7)
CRORE = 1e7
_DOLLAR_UNITS = ((1e6, "million"), (1e9, "billion"), (1e12, "trillion"))


@dataclass(frozen=True)
class FxRate:
    """Rupees for one dollar, and the day the rate is from."""

    rate: float
    date: date


def _build_rates(frame: pd.DataFrame) -> tuple[FxRate, ...]:
    """The usable USD to INR rates, oldest first; the last row of a day wins."""
    by_day: dict[date, float] = {}
    if {"rate_date", "base", "quote", "rate"}.issubset(frame.columns):
        pairs = frame[(frame["base"] == "USD") & (frame["quote"] == "INR")]
        for raw_day, raw_rate in zip(pairs["rate_date"], pairs["rate"]):
            rate, day = num(raw_rate), pd.to_datetime(raw_day, format="ISO8601", errors="coerce")
            if rate is not None and rate > 0 and not pd.isna(day):
                by_day[day.date()] = rate
    return tuple(FxRate(rate=by_day[day], date=day) for day in sorted(by_day))


def fx_on(wh: Warehouse, day: date) -> FxRate | None:
    """The rate for an amount from ``day``: that day's, or the last one before it.

    None when that is more than ``MAX_RATE_AGE`` older. A later rate is never used. Pass the
    warehouse of the *screen's* country: each has its own copy of the rates. ``day`` is the day of the
    amount, not of the question: a price's session date. For a market value or a yearly figure,
    which have no session, it is the day the figure was read.
    """
    rates = wh.derived(("silver_fx_rates",), "fx_rates", _build_rates)
    after = bisect_right(rates, day, key=lambda r: r.date)
    if after == 0:
        return None
    last = rates[after - 1]
    return last if day - last.date <= MAX_RATE_AGE else None


def _dollars(value: float) -> str:
    """``$1,234.56``, then ``$12.35 million`` from 1,000,000, billion from 1e9 and trillion from 1e12.

    Always two decimals. An amount that rounds up to the next unit is written in it: 999,999,999 is
    ``$1.00 billion``, not ``$1000.00 million``.
    """
    size = round(abs(value), 2)
    shown, smaller = f"{size:,.2f}", 1.0
    for unit, name in _DOLLAR_UNITS:
        if round(size / smaller, 2) >= unit / smaller:
            shown = f"{size / unit:,.2f} {name}"
        smaller = unit
    return f"{'-' if value < 0 and size else ''}${shown}"


def _rupees(value: float) -> str:
    """``₹1,23,456.78`` below one crore, and as ``rupees_text`` writes it from there."""
    size = round(abs(value), 2)
    if size >= CRORE:
        return rupees_text(math.copysign(size, value))
    whole, paise = f"{size:.2f}".split(".")
    return f"{'-' if value < 0 and size else ''}₹{group_indian(whole)}.{paise}"


_TEXT = {"IN": _rupees, "US": _dollars}


def money_text(amount: object, native: MarketId, screen: MarketId, fx: FxRate | None) -> str | None:
    """``amount``, in the currency of ``native``, as text for a screen of ``screen``.

    The converted amount comes first and the original follows in brackets: ``$15.20 (₹1,423.28)``.
    Without a rate, or on its own country's screen, the original stands alone. None for anything that
    is not a finite number. Zero is an amount. ``fx`` is ``fx_on`` for the day the amount is from.
    """
    if isinstance(amount, bool) or not isinstance(amount, (Real, Decimal)):
        return None
    value = num(amount)
    if value is None:
        return None
    original = _TEXT[native](value)
    if native == screen or fx is None:
        return original
    converted = num(value / fx.rate if native == "IN" else value * fx.rate)
    return original if converted is None else f"{_TEXT[screen](converted)} ({original})"
