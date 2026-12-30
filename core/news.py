"""The news feed: tracked articles grouped by URL, filtered, paged and summarised.

``silver_news`` has one row per (ticker, article). Rows sharing a URL are one article linked to
several stocks. Only enabled tickers count. An article's day is the local date, in the market's own
zone, of the time it was published, parsed to whole seconds so ordering and the cursor agree.

The table grows every day, so its text is never held: a query filters an index of numbers
(``ArticleIndex``) and reads the text of the page it returns.
"""

import base64
import hashlib
import html
import json
from dataclasses import dataclass
from datetime import date, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from api.schemas import CoveredSymbol, DayCounts, NewsItem, NewsResponse, NewsSummary, Sentiment
from core.calc import round_value, snippet
from core.markets import MarketId
from core.universe import Universe
from core.warehouse import Warehouse, release_build_memory

NEWS_SOURCE = "silver_news"
# Where a row's publication time is, best first. They carry an offset, so any of them gives the same moment.
_TIME_COLUMNS: dict[MarketId, tuple[str, ...]] = {
    "IN": ("published_at_ist",),
    "US": ("published_at_local", "published_at_ist"),
}
LABELS: tuple[Sentiment, ...] = ("bullish", "bearish", "neutral")
_LABEL_BY_TEXT: dict[str, Sentiment] = {label: label for label in LABELS}
DAILY_DAYS = 14
MOST_COVERED_LIMIT = 5
DEFAULT_WINDOW_DAYS = 7
# Times outside this range are treated as unparseable: pandas can't sort them as nanoseconds, and before
# 1945 the zone's offset is not +05:30. Real news is far inside it.
_EARLIEST = pd.Timestamp("1970-01-01", tz="UTC")
_LATEST = pd.Timestamp("2200-01-01", tz="UTC")
_EPOCH_DAY = date(1970, 1, 1).toordinal()
_INDEXED = ("ticker", "url", "source", "sentiment_label")
_FIELDS = ("url", "when", "source", "headline", "content", "sentiment_label", "sentiment_compound")
_COLUMNS = ("ticker", *(name for name in _FIELDS if name != "when"))  # and one of the time columns
_NO_LABEL = len(LABELS)  # the code of an article with none of the three labels


class BadCursor(ValueError):
    """The ``cursor`` is not one this API issued."""


@dataclass(frozen=True)
class Article:
    id: str
    when: pd.Timestamp  # the market's own time, whole seconds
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
        id=_article_id(url),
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


def _objects(values: pd.Series) -> np.ndarray:
    """The values as Python objects. Iterating a text column itself is ten times slower."""
    return values.to_numpy(dtype=object)


def _article_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()


def _valid(frame: pd.DataFrame, tracked: dict[str, str], times: tuple[str, ...]) -> pd.DataFrame:
    """The rows with a tracked ticker, a URL and a usable time, which is added as ``when`` (UTC, whole seconds)."""
    pairs = zip(_objects(frame["ticker"]), _objects(frame["url"]))
    keep = [ticker in tracked and isinstance(url, str) and bool(url.strip()) for ticker, url in pairs]
    frame = frame[np.array(keep, dtype=bool)]
    present = [column for column in times if column in frame.columns]
    raw = frame[present[0]]
    for column in present[1:]:
        raw = raw.where(raw.notna(), frame[column])
    parsed = pd.to_datetime(raw, utc=True, errors="coerce", format="ISO8601")
    sane = parsed.between(_EARLIEST, _LATEST, inclusive="left").fillna(False).astype(bool)  # NaT is not between
    # Whole seconds first: in local time the hour that repeats in autumn can't be rounded.
    return frame[sane].assign(when=parsed[sane].dt.floor("s"))


@dataclass(frozen=True, eq=False)
class ArticleIndex:
    """What every query filters on, one entry per article, newest first. Shared: never mutate it.

    ``facts`` has the article's id, its time (negated nanoseconds, so ascending is newest first), its
    day, the codes of its source and label, and the position in ``tickers`` of its first ticker.
    ``links`` pairs an article's position with one in ``symbols``. ``tables`` stays on the version
    the index was built from, so a page's text always matches it.
    """

    tables: Warehouse
    tickers: tuple[str, ...]
    symbols: tuple[str, ...]
    sources: dict[str, int]
    facts: np.ndarray
    links: np.ndarray

    def page(self, positions: np.ndarray) -> list[Article]:
        """The articles at these positions. An article's fields come from its first row, by ticker."""
        if not len(positions):
            return []
        facts = self.facts[positions]
        wanted = [(self.tickers[row["ticker"]], row["id"].decode()) for row in facts]
        # The table has a folder per ticker: only those of the page's first tickers are opened.
        folders = ("ticker", "in", sorted({ticker for ticker, _ in wanted}))
        ids = {article_id for _, article_id in wanted}
        known = self.tables.rows(NEWS_SOURCE, ("url",), [folders])["url"].dropna().unique()
        urls = [url for url in known if _article_id(url) in ids]
        market = self.tables.market
        times = _TIME_COLUMNS[market.id]
        rows = self.tables.rows(NEWS_SOURCE, (*_COLUMNS, *times), [folders, ("url", "in", urls)])
        first: dict[tuple[str, str], tuple] = {}
        rows = _valid(rows, dict.fromkeys(self.tickers), times)
        for ticker, fields in zip(rows["ticker"], rows[list(_FIELDS)].itertuples(index=False)):
            first.setdefault((ticker, _article_id(fields.url)), fields)
        symbols: dict[int, list[str]] = {}
        for position, symbol in self.links[np.isin(self.links[:, 0], positions)]:
            symbols.setdefault(position, []).append(self.symbols[symbol])
        return [
            _article(*_local(first[key], market.tz), tuple(sorted(symbols[position])))
            for key, position in zip(wanted, positions)
        ]


def _local(fields: tuple, tz: ZoneInfo) -> tuple:
    url, when, *rest = fields
    return url, when.tz_convert(tz), *rest


def _build_articles(tables: Warehouse, symbol_of: dict[str, str]) -> ArticleIndex:
    """The index over a pinned ``silver_news``, read a piece at a time. Built once per table version."""
    tickers, symbols = tuple(sorted(symbol_of)), tuple(sorted(set(symbol_of.values())))
    times, tz = _TIME_COLUMNS[tables.market.id], tables.market.tz
    ranks = {ticker: i for i, ticker in enumerate(tickers)}
    labels = {label: i for i, label in enumerate(LABELS)}
    sources: dict[str, int] = {}
    fields = [("id", "S40"), ("time", "i8"), ("day", "i4"), ("source", "i4"), ("ticker", "i4"), ("label", "u1")]
    parts = [np.empty(0, dtype=fields)]
    columns = set(tables.columns(NEWS_SOURCE))
    if columns.issuperset(_COLUMNS) and not columns.isdisjoint(times):
        for batch in tables.batches(NEWS_SOURCE, (*_INDEXED, *times)):
            rows = _valid(batch, symbol_of, times)
            part = np.empty(len(rows), dtype=fields)
            part["id"] = [_article_id(url) for url in _objects(rows["url"])]
            part["time"] = -rows["when"].dt.as_unit("ns").astype("int64").to_numpy()
            local_midnight = rows["when"].dt.tz_convert(tz).dt.tz_localize(None).to_numpy().astype("datetime64[D]")
            part["day"] = local_midnight.astype("int64") + _EPOCH_DAY
            part["source"] = [sources.setdefault(_text(source), len(sources)) for source in _objects(rows["source"])]
            part["ticker"] = [ranks[ticker] for ticker in _objects(rows["ticker"])]
            part["label"] = [labels.get(_label(label), _NO_LABEL) for label in _objects(rows["sentiment_label"])]
            parts.append(part)
    rows = np.concatenate(parts)
    del parts

    # Rows of one article side by side, by ticker and then in the table's order: the sort is stable.
    rows = rows[np.lexsort((rows["ticker"], rows["id"]))]
    starts = np.ones(len(rows), dtype=bool)
    starts[1:] = rows["id"][1:] != rows["id"][:-1]
    article = np.cumsum(starts) - 1
    code_of = {symbol: i for i, symbol in enumerate(symbols)}
    codes = np.array([code_of[symbol_of[ticker]] for ticker in tickers], dtype=np.int64)
    facts = rows[starts]
    order = np.lexsort((facts["id"], facts["time"]))
    position = np.empty(len(order), dtype=np.int64)
    position[order] = np.arange(len(order))
    pairs = np.unique(position[article] * max(len(symbols), 1) + codes[rows["ticker"]]) if len(rows) else article
    links = np.stack(np.divmod(pairs, max(len(symbols), 1)), axis=1).astype(np.int32)
    return ArticleIndex(tables=tables, tickers=tickers, symbols=symbols, sources=sources, facts=facts[order], links=links)


def load_articles(wh: Warehouse, uni: Universe) -> ArticleIndex:
    """The index of every tracked article, memoised per ``silver_news`` version and set of tracked tickers."""
    symbol_of = {stock.ticker: stock.symbol for stock in uni.stocks}
    tables = wh.pin((NEWS_SOURCE,))

    def build() -> ArticleIndex:
        index = _build_articles(tables, symbol_of)
        release_build_memory()
        return index

    return wh.memo("articles", (tables.versions((NEWS_SOURCE,)), tuple(sorted(symbol_of.items()))), build)


# ---- cursor ----------------------------------------------------------------------------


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
    return (-when.floor("s").value, parts[1])


# ---- the query -------------------------------------------------------------------------


def _counts(by_label: np.ndarray) -> dict[str, int]:
    return {label: int(by_label[i]) for i, label in enumerate(LABELS)}


def _item(a: Article) -> NewsItem:
    """``published_at_ist`` is the response's name for the market's own time: a US article's has New York's offset."""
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
    index = load_articles(wh, uni)
    facts = index.facts
    article, symbol = index.links.T

    to = end if end is not None else today
    frm = start if start is not None else to - timedelta(days=DEFAULT_WINDOW_DAYS - 1)
    wanted = {s.strip().upper() for s in symbols if s.strip()}

    # Two shared filters, then the two summary exceptions peel one filter each.
    scoped = np.ones(len(facts), dtype=bool)
    if wanted:
        codes = [i for i, name in enumerate(index.symbols) if name in wanted]
        scoped[:] = False
        scoped[article[np.isin(symbol, codes)]] = True
    if sentiment is not None:
        scoped &= facts["label"] == (LABELS.index(sentiment) if sentiment in LABELS else -1)
    in_window = scoped & (facts["day"] >= frm.toordinal()) & (facts["day"] <= to.toordinal())
    from_source = np.ones(len(facts), dtype=bool) if source is None else facts["source"] == index.sources.get(source, -1)
    filtered = in_window & from_source

    first_day = to - timedelta(days=DAILY_DAYS - 1)
    daily = facts[scoped & from_source & (facts["day"] >= first_day.toordinal()) & (facts["day"] <= to.toordinal())]
    cells = (daily["day"] - first_day.toordinal()) * (_NO_LABEL + 1) + daily["label"]
    by_day = np.bincount(cells, minlength=DAILY_DAYS * (_NO_LABEL + 1)).reshape(DAILY_DAYS, -1)
    covered = np.bincount(symbol[filtered[article]], minlength=len(index.symbols))
    ranked = sorted(
        ((name, int(count)) for name, count in zip(index.symbols, covered) if count), key=lambda kv: (-kv[1], kv[0])
    )
    in_sources = set(np.unique(facts["source"][in_window]).tolist())

    remaining = np.flatnonzero(filtered)
    if after is not None:
        when, article_id = after
        times = facts["time"][remaining]
        ids = facts["id"][remaining]
        remaining = remaining[(times > when) | ((times == when) & (ids > article_id.encode("utf-8", "replace")))]
    page = index.page(remaining[:limit])

    return NewsResponse(
        as_of=date.fromordinal(int(facts["day"][0])).isoformat() if len(facts) else None,
        source=NEWS_SOURCE,
        items=[_item(a) for a in page],
        next_cursor=encode_cursor(page[-1]) if len(remaining) > limit else None,
        summary=NewsSummary(
            total=int(filtered.sum()),
            **_counts(np.bincount(facts["label"][filtered], minlength=_NO_LABEL + 1)),
            daily_14=[
                DayCounts(date=(first_day + timedelta(days=n)).isoformat(), **_counts(counts))
                for n, counts in enumerate(by_day)
            ],
            most_covered=[CoveredSymbol(symbol=name, count=count) for name, count in ranked[:MOST_COVERED_LIMIT]],
            sources=sorted(name for name, code in index.sources.items() if name and code in in_sources),
        ),
    )
