"""The news feed: tracked articles grouped by URL, filtered, paged and summarised.

``silver_news`` has one row per (ticker, article). Rows sharing a URL are one article linked to
several stocks. Only enabled tickers count. Times are IST: an article's day is the local date of
its ``published_at_ist``, parsed to whole seconds so ordering and the cursor agree.
"""

import base64
import hashlib
import html
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from api.schemas import CoveredSymbol, DayCounts, NewsItem, NewsResponse, NewsSummary, Sentiment
from core.calc import round_value, snippet
from core.universe import Universe
from core.warehouse import Warehouse

NEWS_SOURCE = "silver_news"
IST = "Asia/Kolkata"
LABELS: tuple[Sentiment, ...] = ("bullish", "bearish", "neutral")
_LABEL_BY_TEXT: dict[str, Sentiment] = {label: label for label in LABELS}
DAILY_DAYS = 14
MOST_COVERED_LIMIT = 5
DEFAULT_WINDOW_DAYS = 7
# Times outside this range are treated as unparseable: pandas can't sort them as nanoseconds, and before
# 1945 the zone's offset is not +05:30. Real news is far inside it.
_EARLIEST = pd.Timestamp("1970-01-01", tz="UTC")
_LATEST = pd.Timestamp("2200-01-01", tz="UTC")
_COLUMNS = (
    "ticker", "headline", "source", "url", "published_at_ist", "content", "sentiment_label", "sentiment_compound",
)  # fmt: skip
_FIELDS = ("url", "when", "source", "headline", "content", "sentiment_label", "sentiment_compound")


class BadCursor(ValueError):
    """The ``cursor`` is not one this API issued."""


@dataclass(frozen=True)
class Article:
    id: str
    when: pd.Timestamp  # IST, whole seconds
    published: str
    day: date
    source: str
    headline: str
    url: str
    snippet: str
    symbols: tuple[str, ...]
    label: Sentiment | None
    compound: float | None


# ---- loading ---------------------------------------------------------------------------


def _label(raw: object) -> Sentiment | None:
    return _LABEL_BY_TEXT.get(raw.strip().lower()) if isinstance(raw, str) else None


def _text(raw: object) -> str:
    return raw if isinstance(raw, str) else ""


def _article(url: str, when: pd.Timestamp, source: object, headline: object, content: object,
             label: object, compound: object, symbols: tuple[str, ...]) -> Article:
    """One article from the fields of its first row (by ticker) and the sorted symbols of all its rows."""
    return Article(
        id=hashlib.sha1(url.encode("utf-8")).hexdigest(),
        when=when,
        published=when.isoformat(timespec="seconds"),
        day=when.date(),
        source=_text(source),
        headline=" ".join(html.unescape(_text(headline)).split()),
        url=url,
        snippet=snippet(_text(content)),
        symbols=symbols,
        label=_label(label),
        compound=round_value(compound),
    )


def _build_articles(frame: pd.DataFrame, symbol_of: dict[str, str]) -> tuple[Article, ...]:
    """Every tracked article, one per URL, from a copy of ``silver_news``. Built once per table version."""
    if frame.empty or any(col not in frame.columns for col in _COLUMNS):
        return ()
    tracked = frame["ticker"].isin(symbol_of)
    has_url = frame["url"].map(lambda u: isinstance(u, str) and bool(u.strip())).fillna(False).astype(bool)
    frame = frame[tracked & has_url]
    if frame.empty:
        return ()
    parsed = pd.to_datetime(frame["published_at_ist"], utc=True, errors="coerce", format="ISO8601")
    sane = parsed.between(_EARLIEST, _LATEST, inclusive="left").fillna(False).astype(bool)  # NaT is not between
    frame = frame[sane].assign(when=parsed[sane].dt.tz_convert(IST).dt.floor("s"))
    frame = frame.sort_values("ticker", kind="stable")

    symbols: dict[str, set[str]] = {}
    for url, ticker in zip(frame["url"], frame["ticker"]):
        symbols.setdefault(url, set()).add(symbol_of[ticker])
    first = frame.drop_duplicates("url")  # an article's fields come from its first row by ticker
    return tuple(
        _article(r.url, r.when, r.source, r.headline, r.content, r.sentiment_label, r.sentiment_compound,
                 tuple(sorted(symbols[r.url])))
        for r in first[list(_FIELDS)].itertuples(index=False)
    )  # fmt: skip


def load_articles(wh: Warehouse, uni: Universe) -> tuple[Article, ...]:
    """Every tracked article, one per URL, in no particular order.

    Memoised per ``silver_news`` version and set of tracked tickers; the tuple is shared, never mutate it.
    """
    symbol_of = {stock.ticker: stock.symbol for stock in uni.stocks}
    return wh.derived(
        ("silver_news",), "articles", lambda frame: _build_articles(frame, symbol_of), extra=tuple(sorted(symbol_of.items()))
    )


# ---- cursor ----------------------------------------------------------------------------


def _sort_key(article: Article) -> tuple[int, str]:
    return (-article.when.value, article.id)


def encode_cursor(article: Article) -> str:
    raw = json.dumps([article.published, article.id]).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_cursor(cursor: str) -> tuple[int, str]:
    """The sort key a cursor stands for. Raises ``BadCursor`` for anything we didn't issue."""
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        parts = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
    except ValueError as exc:  # not base64, not ascii, not utf-8, not JSON
        raise BadCursor(cursor) from exc
    if not (isinstance(parts, list) and len(parts) == 2 and all(isinstance(p, str) for p in parts)):
        raise BadCursor(cursor)
    when = pd.to_datetime(parts[0], utc=True, errors="coerce", format="ISO8601")
    if pd.isna(when) or not _EARLIEST <= when < _LATEST:
        raise BadCursor(cursor)
    return (-when.tz_convert(IST).floor("s").value, parts[1])


# ---- the query -------------------------------------------------------------------------


def _counts(label_counts: Counter[str | None]) -> dict[str, int]:
    return {label: label_counts[label] for label in LABELS}


def _daily(articles: list[Article], end: date) -> list[DayCounts]:
    """The 14 IST days ending at ``end``, oldest first, every day present."""
    tallies: dict[date, Counter[str | None]] = {}
    for a in articles:
        tallies.setdefault(a.day, Counter())[a.label] += 1
    days = [end - timedelta(days=n) for n in range(DAILY_DAYS - 1, -1, -1)]
    return [DayCounts(date=day.isoformat(), **_counts(tallies.get(day, Counter()))) for day in days]


def _item(a: Article) -> NewsItem:
    return NewsItem(
        id=a.id,
        published_at_ist=a.published,
        source=a.source,
        headline=a.headline,
        url=a.url,
        snippet=a.snippet,
        symbols=list(a.symbols),
        sentiment_label=a.label,
        sentiment_compound=a.compound,
    )


def query_news(
    wh: Warehouse,
    uni: Universe,
    *,
    symbols: list[str],
    sentiment: str | None,
    source: str | None,
    start: date | None,
    end: date | None,
    cursor: str | None,
    limit: int,
    today: date,
) -> NewsResponse:
    sentiment, source = sentiment or None, source or None  # an empty param means no filter
    after = decode_cursor(cursor) if cursor else None  # an empty cursor is the first page
    articles = load_articles(wh, uni)
    newest = max((a.day for a in articles), default=None)

    to = end if end is not None else today
    frm = start if start is not None else to - timedelta(days=DEFAULT_WINDOW_DAYS - 1)
    wanted = {s.strip().upper() for s in symbols if s.strip()}

    # Two shared filters, then the two summary exceptions peel one filter each.
    scoped = [
        a
        for a in articles
        if (not wanted or wanted.intersection(a.symbols)) and (sentiment is None or a.label == sentiment)
    ]
    in_window = [a for a in scoped if frm <= a.day <= to]
    filtered = [a for a in in_window if source is None or a.source == source]
    filtered.sort(key=_sort_key)

    daily_basis = [a for a in scoped if source is None or a.source == source]
    covered = Counter(symbol for a in filtered for symbol in a.symbols)
    ranked = sorted(covered.items(), key=lambda kv: (-kv[1], kv[0]))[:MOST_COVERED_LIMIT]
    labels = Counter(a.label for a in filtered)

    remaining = filtered if after is None else [a for a in filtered if _sort_key(a) > after]
    page = remaining[:limit]

    return NewsResponse(
        as_of=None if newest is None else newest.isoformat(),
        source=NEWS_SOURCE,
        items=[_item(a) for a in page],
        next_cursor=encode_cursor(page[-1]) if len(remaining) > limit else None,
        summary=NewsSummary(
            total=len(filtered),
            **_counts(labels),
            daily_14=_daily(daily_basis, to),
            most_covered=[CoveredSymbol(symbol=symbol, count=count) for symbol, count in ranked],
            sources=sorted({a.source for a in in_window if a.source}),
        ),
    )
