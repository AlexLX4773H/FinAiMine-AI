"""Pure calculation helpers shared by the API routes.

Missing data is always ``None`` (never 0). Return windows are calendar-based and measured
from the last non-NaN value on or before the window start (API contract, Conventions).
"""

import html
import math
import re
from datetime import date

import pandas as pd

_TAG_RE = re.compile(r"<[^>]*>")

SPARK_LENGTH = 30
PRICE_DP = 2  # prices, levels, money
VALUE_DP = 4  # percents, percentage points, ratios and indicators


def num(x: object) -> float | None:
    """``x`` as a float, or None for None, NaN, +-inf and anything not numeric."""
    if x is None:
        return None
    try:
        value = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def pct(fraction: object) -> float | None:
    """A fraction (0.0125) as a percent number (1.25)."""
    value = num(fraction)
    return None if value is None else num(value * 100)


def _indian_grouping(digits: str) -> str:
    """``894500`` as ``8,94,500``."""
    head, tail = digits[:-3], digits[-3:]
    pairs = [head[max(0, end - 2) : end] for end in range(len(head), 0, -2)][::-1]
    return ",".join([*pairs, tail])


def rupees_text(amount: object) -> str | None:
    """A large rupee amount in crore, ready to quote: ``8944998154240`` as ``₹8,94,500 crore``.

    Tools return this instead of the raw number because the small local model gets the conversion wrong.
    """
    value = num(amount)
    if value is None:
        return None
    crore = abs(value) / 1e7
    if round(crore, 2) >= 1000:
        shown = f"{_indian_grouping(f'{crore:.0f}')} crore"
    elif crore >= 1:
        shown = f"{crore:.2f} crore"
    else:
        shown = _indian_grouping(f"{abs(value):.0f}")
    return f"{'-' if value < 0 else ''}₹{shown}"


def dated(df: pd.DataFrame, value_col: str) -> pd.Series:
    """``value_col`` as a float series indexed by ``datetime.date``, ascending, NaN kept."""
    index = pd.to_datetime(df["date"]).dt.date
    series = pd.Series(df[value_col].astype(float).to_numpy(), index=pd.Index(index, dtype=object))
    return series.sort_index()


def iso_dates(frame: pd.DataFrame, columns: tuple[str, ...] = ("date",)) -> pd.DataFrame:
    """``frame`` with each of ``columns`` it has as canonical ``YYYY-MM-DD`` strings (unparseable -> null)."""
    present = [c for c in columns if c in frame.columns]
    if frame.empty or not present:
        return frame
    # per element, so mixed formats (strings, dates, timestamps) survive
    parsed = {c: pd.to_datetime(frame[c], format="ISO8601", errors="coerce") for c in present}
    return frame.assign(**{c: p.dt.strftime("%Y-%m-%d") for c, p in parsed.items()})


def _window_ends(s: pd.Series, days: int, months: int) -> tuple[float, float] | None:
    """(start, end) values for the window ending at the series' last point, or None."""
    if s.empty:
        return None
    end = num(s.iloc[-1])
    if end is None:
        return None
    last: date = s.index[-1]
    cutoff = (pd.Timestamp(last) - pd.DateOffset(days=days, months=months)).date()
    before = s[s.index <= cutoff].dropna()
    if before.empty:
        return None
    start = num(before.iloc[-1])
    if start is None or start <= 0:
        return None
    return start, end


def window_return_pct(s: pd.Series, *, days: int = 0, months: int = 0) -> float | None:
    """Percent change from the last value on or before (last date - window) to the last value."""
    ends = _window_ends(s, days, months)
    if ends is None:
        return None
    start, end = ends
    return num((end / start - 1) * 100)


def cagr_pct(s: pd.Series, years: int) -> float | None:
    """Compound annual growth rate, in percent, over ``years`` calendar years."""
    ends = _window_ends(s, 0, 12 * years)
    if ends is None:
        return None
    start, end = ends
    if end <= 0:
        return None
    return num(((end / start) ** (1 / years) - 1) * 100)


def excess_pts(a: object, b: object) -> float | None:
    """``a - b`` in percentage points; None if either is missing."""
    left, right = num(a), num(b)
    if left is None or right is None:
        return None
    return left - right


def spark(s: pd.Series, n: int = 30) -> list[float | None]:
    """The last ``n`` values, oldest first, with missing values as None."""
    return [num(v) for v in s.iloc[-n:]]


def snippet(text: str | None, limit: int = 200) -> str:
    """Text with tags stripped, entities decoded and whitespace collapsed, cut on a word at ``limit`` with an ellipsis."""
    if not text:
        return ""
    plain = " ".join(html.unescape(_TAG_RE.sub(" ", text)).split())
    if len(plain) <= limit:
        return plain
    cut = plain.rfind(" ", 0, limit + 1)
    return (plain[:cut] if cut > 0 else plain[:limit]) + "…"


def round_or_none(x: object, dp: int) -> float | None:
    value = num(x)
    return None if value is None else round(value, dp)


def round_price(x: object) -> float | None:
    return round_or_none(x, PRICE_DP)


def round_value(x: object) -> float | None:
    return round_or_none(x, VALUE_DP)


def spark_30(series: pd.Series) -> list[float | None]:
    """The last 30 points of a series, oldest first, always 30 long (None-padded on the left, None for gaps)."""
    values = spark(series, SPARK_LENGTH)
    return [None] * (SPARK_LENGTH - len(values)) + values


def prev_value(series: pd.Series) -> float | None:
    """The last known value before the series' last point (what a 1-day return compares with)."""
    earlier = series.iloc[:-1].dropna()
    return None if earlier.empty else num(earlier.iloc[-1])
