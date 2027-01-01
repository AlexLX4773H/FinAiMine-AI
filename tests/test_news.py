import base64
import hashlib
import json
import time
from contextlib import nullcontext
from datetime import date, timedelta

import pytest

from core.calc import snippet
from core import news
from core.news import NEWS_SOURCE, BadCursor, query_news
from core.universe import load_universe
from core.warehouse import Warehouse
from tests.factories import NEWS_SCHEMA, _write

TODAY = date(2026, 12, 9)
A, B, C, D = (f"https://news.example/{x}" for x in "abcd")


def article(
    ticker: str = "RELIANCE.NS",
    url: str | None = "https://news.example/x",
    when: str | None = "2026-12-09T10:30:00+05:30",
    *,
    source: str = "Fixture Wire",
    headline: str = "A headline",
    label: str | None = "Bullish",
    compound: float | None = 0.5,
    content: str | None = "Body text.",
) -> dict:
    return {
        "ticker": ticker,
        "headline": headline,
        "source": source,
        "url": url,
        "published_at": None,
        "published_at_ist": when,
        "content": content,
        "sentiment_compound": compound,
        "sentiment_label": label,
    }


def news_world(tmp_path, rows: list[dict]):
    """A warehouse holding only ``rows`` as silver_news; RELIANCE, TCS and INFY enabled, WIPRO disabled."""
    wh_root, config_root = tmp_path / "wh", tmp_path / "cfg"
    _write(wh_root, "silver_news", rows, NEWS_SCHEMA)
    config_root.mkdir()
    stocks = [
        {"ticker": "RELIANCE.NS", "enabled": True},
        {"ticker": "TCS.NS", "enabled": True},
        {"ticker": "INFY.NS", "enabled": True},
        {"ticker": "WIPRO.NS", "enabled": False},
    ]
    (config_root / "universe.json").write_text(json.dumps({"stocks": stocks}), encoding="utf-8")
    wh = Warehouse(wh_root)
    return wh, load_universe(config_root, wh), wh_root, config_root


def run(wh, uni, *, symbols=(), sentiment=None, source=None, start=None, end=None, cursor=None, limit=30, today=TODAY):
    return query_news(
        wh, uni, symbols=list(symbols), sentiment=sentiment, source=source,
        start=start, end=end, cursor=cursor, limit=limit, today=today,
    )  # fmt: skip


@pytest.fixture
def fx(wh_root, config_root):
    wh = Warehouse(wh_root)
    return wh, load_universe(config_root, wh)


def b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode()).decode()


def assert_empty_feed(feed) -> None:
    assert feed.items == [] and feed.next_cursor is None and feed.as_of is None
    assert feed.source == "silver_news"
    summary = feed.summary
    assert (summary.total, summary.bullish, summary.bearish, summary.neutral) == (0, 0, 0, 0)
    assert summary.most_covered == [] and summary.sources == []
    assert len(summary.daily_14) == 14
    assert all((d.bullish, d.bearish, d.neutral) == (0, 0, 0) for d in summary.daily_14)


# ---- the brief's tests -------------------------------------------------------------------


def test_default_window_is_7_days_ending_today(fx):
    result = run(*fx)
    assert [i.url for i in result.items] == [A, B, C, D]  # 12-03 is the 7th day, inclusive
    assert result.as_of == "2026-12-09"
    assert result.source == NEWS_SOURCE == "silver_news"
    assert result.next_cursor is None


def test_default_window_excludes_the_day_before_it(tmp_path):
    wh, uni, *_ = news_world(tmp_path, [article(url=A, when="2026-12-02T23:59:59+05:30"), article(url=B)])
    assert [i.url for i in run(wh, uni).items] == [B]


def test_article_linked_to_two_stocks_is_one_item(fx):
    result = run(*fx)
    first = result.items[0]
    assert first.symbols == ["RELIANCE", "TCS"]
    assert result.summary.total == 4  # a counts once, not twice
    assert result.summary.bullish == 1


def test_item_id_is_sha1_of_url(fx):
    item = run(*fx).items[0]
    assert item.id == hashlib.sha1(A.encode()).hexdigest()


def test_labels_lowercased_and_unknown_is_null(fx):
    by_url = {i.url: i for i in run(*fx).items}
    assert by_url[A].sentiment_label == "bullish"
    assert by_url[B].sentiment_label == "bearish"
    assert by_url[C].sentiment_label == "neutral"
    assert by_url[D].sentiment_label is None  # "Mixed"
    assert by_url[D].sentiment_compound == 0.05  # the score survives; only the label is unknown


def test_filter_by_symbol_and_sentiment(fx):
    assert [i.url for i in run(*fx, symbols=["TCS"]).items] == [A]
    assert [i.url for i in run(*fx, symbols=["RELIANCE"], sentiment="bearish").items] == [B]
    assert run(*fx, symbols=["TCS"], sentiment="bearish").items == []
    assert run(*fx, symbols=["NOSUCH"]).items == []  # unknown symbols match nothing


def test_symbols_are_trimmed_uppercased_and_blanks_ignored(fx):
    assert [i.url for i in run(*fx, symbols=[" tcs ", "", "  "]).items] == [A]
    assert len(run(*fx, symbols=["", " "]).items) == 4  # nothing left to filter on


def test_paging_with_cursor_no_overlap(fx):
    seen: list[str] = []
    cursor = None
    pages = 0
    while True:
        result = run(*fx, limit=2, cursor=cursor)
        assert len(result.items) <= 2
        seen += [i.id for i in result.items]
        pages += 1
        cursor = result.next_cursor
        if cursor is None:
            break
    assert pages == 2
    assert len(seen) == len(set(seen)) == 4
    assert seen == [i.id for i in run(*fx).items]  # same order as one big page


def test_summary_describes_whole_filtered_set_not_page(fx):
    result = run(*fx, limit=1)
    assert len(result.items) == 1 and result.next_cursor is not None
    s = result.summary
    assert (s.total, s.bullish, s.bearish, s.neutral) == (4, 1, 1, 1)  # d has no label: only in total
    assert [(c.symbol, c.count) for c in s.most_covered] == [("RELIANCE", 4), ("TCS", 1)]
    assert s.sources == ["Fixture Wire"]


def test_snippet_used(fx):
    item = run(*fx).items[0]
    assert "<" not in item.snippet and item.snippet.endswith("…")
    assert len(item.snippet) <= 201
    short = {i.url: i for i in run(*fx).items}[B]
    assert short.snippet == "Short plain text." == snippet("Short plain text.")


# ---- extras ------------------------------------------------------------------------------


def test_ties_order_by_id_ascending_and_page_across_them(tmp_path):
    urls = [f"https://news.example/t{n}" for n in range(5)]
    wh, uni, *_ = news_world(tmp_path, [article(url=u) for u in urls])
    ids = [i.id for i in run(wh, uni).items]
    assert ids == sorted(ids)  # same time, so by id ascending
    seen, cursor = [], None
    while True:
        result = run(wh, uni, limit=1, cursor=cursor)
        seen += [i.id for i in result.items]
        cursor = result.next_cursor
        if cursor is None:
            break
    assert seen == ids


def test_cursor_is_base64url_json_of_time_and_id(fx):
    first = run(*fx, limit=1)
    cursor = first.next_cursor
    assert cursor is not None
    padded = cursor + "=" * (-len(cursor) % 4)
    assert json.loads(base64.urlsafe_b64decode(padded)) == [first.items[0].published_at_ist, first.items[0].id]


@pytest.mark.parametrize(
    "cursor",
    [
        "not base64 !!",
        "éé",
        b64("not json"),
        b64("nope"),
        b64('"just a string"'),
        b64('{"a": 1}'),
        b64("[]"),
        b64('["2026-12-09T10:30:00+05:30"]'),
        b64('["2026-12-09T10:30:00+05:30", "id", "extra"]'),
        b64('["2026-12-09T10:30:00+05:30", 5]'),
        b64('[5, "id"]'),
        b64('["garbage", "id"]'),
        b64('["0001-01-01T00:00:00+05:30", "id"]'),
        b64('["3000-01-01T00:00:00+05:30", "id"]'),
        b64('["9999-12-31T23:59:59+05:30", "id"]'),
    ],
)
def test_bad_cursor_is_refused(fx, cursor):
    with pytest.raises(BadCursor):
        run(*fx, cursor=cursor)


def test_empty_cursor_is_the_first_page(fx):
    assert run(*fx, limit=2, cursor="") == run(*fx, limit=2)


def test_empty_source_symbols_and_sentiment_mean_no_filter(fx):
    assert len(run(*fx, source="", symbols=[""], sentiment="").items) == 4


@pytest.mark.parametrize(
    ("when", "accepted"),
    [
        ("1969-12-31T23:59:59Z", False),
        ("1970-01-01T00:00:00Z", True),
        ("2199-12-31T23:59:59Z", True),
        ("2200-01-01T00:00:00Z", False),
    ],
)
def test_supported_time_range_is_1970_inclusive_to_2200_exclusive(tmp_path, when, accepted):
    # As a cursor: a bad one is refused, a good one is a normal request.
    wh, uni, *_ = news_world(tmp_path / "cursor", [article(url=A)])
    with nullcontext() if accepted else pytest.raises(BadCursor):
        run(wh, uni, cursor=b64(json.dumps([when, "id"])))
    # As a data row: the article is kept or dropped.
    wh, uni, *_ = news_world(tmp_path / "row", [article(url=B, when=when)])
    kept = run(wh, uni, start=date(1900, 1, 1), end=date(2300, 1, 1)).items
    assert [i.url for i in kept] == ([B] if accepted else [])


def test_daily_14_ignores_window_but_honours_symbol_and_source(tmp_path):
    rows = [
        article(url=A, when="2026-12-09T09:00:00+05:30", label="Bullish"),
        article(ticker="TCS.NS", url=A, when="2026-12-09T09:00:00+05:30", label="Bullish"),
        article(url=B, when="2026-12-05T09:00:00+05:30", label="Bearish", source="Other Wire"),
        article(ticker="TCS.NS", url=C, when="2026-12-05T11:00:00+05:30", label="Neutral"),
        article(url=D, when="2026-11-28T09:00:00+05:30", label="Bullish"),
    ]
    wh, uni, *_ = news_world(tmp_path, rows)

    def days(result):
        return {d.date: (d.bullish, d.bearish, d.neutral) for d in result.summary.daily_14 if any((d.bullish, d.bearish, d.neutral))}

    everything = run(wh, uni, start=date(2026, 12, 9), end=date(2026, 12, 9))
    assert len(everything.items) == 1  # the window is one day...
    assert days(everything) == {  # ...but the chart still shows the other days
        "2026-11-28": (1, 0, 0),
        "2026-12-05": (0, 1, 1),
        "2026-12-09": (1, 0, 0),
    }
    assert [d.date for d in everything.summary.daily_14] == [
        (date(2026, 12, 9) - timedelta(days=n)).isoformat() for n in range(13, -1, -1)
    ]

    assert days(run(wh, uni, symbols=["TCS"], start=date(2026, 12, 9))) == {
        "2026-12-05": (0, 0, 1),
        "2026-12-09": (1, 0, 0),
    }
    assert days(run(wh, uni, source="Other Wire")) == {"2026-12-05": (0, 1, 0)}
    assert days(run(wh, uni, sentiment="bullish")) == {"2026-11-28": (1, 0, 0), "2026-12-09": (1, 0, 0)}


def test_daily_14_has_14_zero_filled_days_oldest_first_ending_at_to(fx):
    result = run(*fx, end=date(2026, 12, 20))
    days = result.summary.daily_14
    assert len(days) == 14
    assert days[0].date == "2026-12-07" and days[-1].date == "2026-12-20"
    assert all((d.bullish, d.bearish, d.neutral) == (0, 0, 0) for d in days[-10:])
    assert result.items == []  # the window 12-14..12-20 has no news, but the chart is still 14 days
    assert result.summary.total == 0


def test_sources_ignores_source_filter_but_honours_window_symbols_and_sentiment(tmp_path):
    rows = [
        article(url=A, source="Wire One"),
        article(url=B, source="Wire Two"),
        article(url=C, source="Old Wire", when="2026-11-01T10:00:00+05:30"),
        article(ticker="TCS.NS", url=D, source="Tcs Wire"),
        article(url="https://news.example/e", source="Bear Wire", label="Bearish"),
    ]
    wh, uni, *_ = news_world(tmp_path, rows)
    picked = run(wh, uni, source="Wire One")
    assert [i.url for i in picked.items] == [A]
    assert picked.summary.sources == ["Bear Wire", "Tcs Wire", "Wire One", "Wire Two"]  # sorted; no Old Wire (outside window)
    assert picked.summary.total == 1
    assert run(wh, uni, symbols=["TCS"], source="Wire One").summary.sources == ["Tcs Wire"]
    assert run(wh, uni, sentiment="bearish", source="Wire One").summary.sources == ["Bear Wire"]


def test_every_time_ends_plus_0530_and_is_whole_seconds(tmp_path):
    rows = [
        article(url=A, when="2026-12-09T05:00:00+00:00"),  # stored in UTC
        article(url=B, when="2026-12-09T10:30:00.123456+05:30"),  # with microseconds
        article(url=C, when="2026-12-08T10:30:00+05:30"),
        article(url=D, when="2026-12-08T23:30:00-05:00"),  # US Eastern -> next IST day
    ]
    wh, uni, *_ = news_world(tmp_path, rows)
    items = {i.url: i for i in run(wh, uni).items}
    assert all(i.published_at_ist.endswith("+05:30") for i in items.values())
    assert items[A].published_at_ist == "2026-12-09T10:30:00+05:30"
    assert items[B].published_at_ist == "2026-12-09T10:30:00+05:30"
    assert items[D].published_at_ist == "2026-12-09T10:00:00+05:30"
    only_9th = run(wh, uni, start=date(2026, 12, 9), end=date(2026, 12, 9))
    assert {i.url for i in only_9th.items} == {A, B, D}  # the IST date decides the day


def test_headline_entities_unescaped_and_whitespace_collapsed(tmp_path):
    wh, uni, *_ = news_world(tmp_path, [article(headline="  Tata &amp; Sons\n  rise &#39;fast&#39;  ")])
    assert run(wh, uni).items[0].headline == "Tata & Sons rise 'fast'"


def test_untracked_only_article_is_excluded_and_untracked_symbols_dropped(tmp_path):
    rows = [
        article(ticker="WIPRO.NS", url=A),
        article(ticker="NOTINUNIVERSE.NS", url=B),
        article(ticker="WIPRO.NS", url=C),
        article(ticker="TCS.NS", url=C),
        article(url=D, when="2026-12-08T10:00:00+05:30"),
    ]
    wh, uni, *_ = news_world(tmp_path, rows)
    result = run(wh, uni)
    assert [(i.url, i.symbols) for i in result.items] == [(C, ["TCS"]), (D, ["RELIANCE"])]
    assert result.summary.total == 2
    assert run(wh, uni, symbols=["WIPRO"]).items == []


def test_as_of_ignores_filters_and_untracked_rows(tmp_path):
    rows = [
        article(url=A, when="2026-12-05T10:00:00+05:30"),
        article(ticker="WIPRO.NS", url=B, when="2026-12-08T10:00:00+05:30"),
    ]
    wh, uni, *_ = news_world(tmp_path, rows)
    assert run(wh, uni, symbols=["TCS"]).as_of == "2026-12-05"
    assert run(wh, uni, start=date(2026, 1, 1), end=date(2026, 1, 2)).as_of == "2026-12-05"


def test_from_after_to_is_empty(fx):
    result = run(*fx, start=date(2026, 12, 9), end=date(2026, 12, 1))
    assert result.items == [] and result.next_cursor is None
    assert result.summary.total == 0
    assert result.as_of == "2026-12-09"


def test_rows_with_bad_time_or_blank_url_are_dropped(tmp_path):
    rows = [
        article(url=A, when="not a time"),
        article(url=B, when=None),
        article(url=None),
        article(url="   "),
        article(url=C),
    ]
    wh, uni, *_ = news_world(tmp_path, rows)
    assert [i.url for i in run(wh, uni).items] == [C]


def test_first_row_by_ticker_supplies_the_fields(tmp_path):
    rows = [
        article(ticker="TCS.NS", url=A, headline="From TCS", label="Bearish", compound=-0.2),
        article(ticker="INFY.NS", url=A, headline="From INFY", label="Bullish", compound=0.9),
    ]
    wh, uni, *_ = news_world(tmp_path, rows)
    item = run(wh, uni).items[0]
    assert item.symbols == ["INFY", "TCS"]
    assert (item.headline, item.sentiment_label, item.sentiment_compound) == ("From INFY", "bullish", 0.9)


def test_compound_rounded_and_null_stays_null(tmp_path):
    rows = [article(url=A, compound=0.123456789), article(url=B, compound=None, label=None)]
    wh, uni, *_ = news_world(tmp_path, rows)
    by_url = {i.url: i for i in run(wh, uni).items}
    assert by_url[A].sentiment_compound == 0.1235
    assert by_url[B].sentiment_compound is None and by_url[B].sentiment_label is None


def test_most_covered_top_5_ties_by_symbol(tmp_path):
    tickers = ["TCS.NS", "RELIANCE.NS", "INFY.NS"]
    rows = [article(ticker=t, url=f"https://news.example/{n}") for n, t in enumerate(tickers)]
    wh, uni, *_ = news_world(tmp_path, rows)
    assert [(c.symbol, c.count) for c in run(wh, uni).summary.most_covered] == [("INFY", 1), ("RELIANCE", 1), ("TCS", 1)]


def test_empty_or_missing_table_gives_empty_response(tmp_path):
    wh, uni, *_ = news_world(tmp_path, [])
    result = run(wh, uni)
    assert (result.items, result.as_of, result.next_cursor) == ([], None, None)
    assert result.summary.total == 0 and result.summary.sources == [] and len(result.summary.daily_14) == 14

    bare = Warehouse(tmp_path / "nothing-here")
    assert run(bare, uni).as_of is None


@pytest.mark.parametrize(
    "rows",
    [
        [article(ticker="WIPRO.NS", url=A), article(ticker="NOTINUNIVERSE.NS", url=B)],  # all untracked
        [article(url=None), article(url=""), article(url="   ")],  # all blank urls
        [article(url=A, when=None), article(url=B, when="junk")],  # no usable time
    ],
    ids=["all-untracked", "all-blank-url", "all-bad-time"],
)
def test_no_row_surviving_the_filters_is_an_empty_feed_not_an_error(tmp_path, rows):
    wh, uni, *_ = news_world(tmp_path, rows)
    assert_empty_feed(run(wh, uni))


def test_times_outside_the_supported_range_are_dropped_not_an_error(tmp_path):
    rows = [
        article(url=A, when="0001-01-01T00:00:00+05:30"),
        article(url=B, when="3000-01-01T00:00:00+05:30"),
        article(url=C, when="1800-01-01T00:00:00+05:30"),  # its IST offset would not be +05:30
        article(url=D),
    ]
    wh, uni, *_ = news_world(tmp_path / "mixed", rows)
    feed = run(wh, uni, start=date(2026, 12, 1))
    assert [i.url for i in feed.items] == [D]
    assert feed.as_of == "2026-12-09"
    bad_wh, bad_uni, *_ = news_world(tmp_path / "bad", rows[:3])
    assert_empty_feed(run(bad_wh, bad_uni))


# ---- the answer's shape -------------------------------------------------------------------


def test_feed_has_the_contract_shape(fx):
    symbols = ["reliance", " tcs", ""]
    body = run(*fx, symbols=symbols, limit=2).model_dump(mode="json")
    assert set(body) == {"as_of", "source", "items", "next_cursor", "summary"}
    assert body["source"] == "silver_news" and body["as_of"] == "2026-12-09"
    assert len(body["items"]) == 2 and body["next_cursor"]
    assert set(body["items"][0]) == {
        "id", "published_at_ist", "source", "headline", "url", "snippet", "symbols", "sentiment_label", "sentiment_compound",
    }  # fmt: skip
    follow = run(*fx, symbols=symbols, limit=2, cursor=body["next_cursor"])
    assert len(follow.items) == 2 and follow.next_cursor is None


def test_unknown_symbol_is_an_empty_feed(fx):
    feed = run(*fx, symbols=["NOSUCH"])
    assert feed.items == [] and feed.summary.total == 0


def test_from_and_to_and_source(fx):
    day = date(2026, 12, 8)
    assert [i.url for i in run(*fx, start=day, end=day).items] == [B]
    assert run(*fx, source="fixture wire").items == []  # exact match
    assert len(run(*fx, source="Fixture Wire").items) == 4


# ---- the article index is built once per table version ----------------------------------


def test_twenty_thousand_rows_are_indexed_once_and_rebuilt_when_the_table_moves(tmp_path, monkeypatch):
    tickers = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "WIPRO.NS"]
    rows = [
        article(
            tickers[k % 4],
            url=f"https://news.example/{k // 2}",  # pairs of rows share a URL: ~10k articles
            when=f"2026-12-{1 + k % 9:02d}T{k % 24:02d}:{k % 60:02d}:00+05:30",
            headline=f"Headline &amp; {k}",
            content="<p>" + "word " * 60 + "</p>",
        )
        for k in range(20_000)
    ]
    wh, uni, wh_root, _ = news_world(tmp_path, rows)
    wh.recheck_s = 0.0
    builds: list[int] = []
    real = news._build_articles
    monkeypatch.setattr(news, "_build_articles", lambda frame, symbol_of: builds.append(1) or real(frame, symbol_of))

    first = run(wh, uni, limit=100)
    assert first.summary.total > 0 and len(builds) == 1
    started = time.perf_counter()
    second = run(wh, uni, limit=100, symbols=["TCS"])
    assert time.perf_counter() - started < 1.0
    assert run(wh, uni, limit=100) == first
    assert len(builds) == 1

    _write(wh_root, "silver_news", [article(url=A)], NEWS_SCHEMA)  # a new table version
    assert [i.url for i in run(wh, uni).items] == [A]
    assert len(builds) == 2
    assert second.summary.total > 0
