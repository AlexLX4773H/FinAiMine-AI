import math
from datetime import date

import pandas as pd
import pytest

from core.calc import (
    cagr_pct,
    dated,
    excess_pts,
    num,
    pct,
    round_or_none,
    rupees_text,
    snippet,
    spark,
    window_return_pct,
)
from core.universe import symbol_of
from core.warehouse import Warehouse


@pytest.fixture
def warehouse(wh_root) -> Warehouse:
    return Warehouse(wh_root)


def _stock_closes(warehouse: Warehouse, ticker: str) -> pd.Series:
    df = warehouse.table("gold_stock_features")
    return dated(df[df["ticker"] == ticker], "close")


@pytest.fixture
def reliance(warehouse) -> pd.Series:
    return _stock_closes(warehouse, "RELIANCE.NS")


@pytest.fixture
def fund_120716(warehouse) -> pd.Series:
    df = warehouse.table("silver_mutual_funds")
    return dated(df[df["scheme_code"] == "120716"], "nav")


def test_dated_is_indexed_by_date_ascending_and_keeps_nan(warehouse):
    s = _stock_closes(warehouse, "INFY.NS")
    assert isinstance(s.index[0], date)
    assert list(s.index) == sorted(s.index)
    assert s.index[-1] == date(2026, 12, 9)
    assert math.isnan(s.iloc[-1])


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"days": 1}, 1.25),
        ({"days": 7}, 22.34375),
        ({"months": 1}, 46.8125),
        ({"months": 12}, 83.515625),
    ],
)
def test_window_return_pct_reliance(reliance, kwargs, expected):
    assert window_return_pct(reliance, **kwargs) == pytest.approx(expected, abs=1e-9)


def test_window_return_none_when_history_too_short(reliance):
    assert window_return_pct(reliance.iloc[-10:], months=1) is None


def test_window_return_none_when_last_value_missing(warehouse):
    infy = _stock_closes(warehouse, "INFY.NS")
    assert window_return_pct(infy, days=1) is None


def test_window_return_uses_last_non_nan_on_or_before_start():
    s = pd.Series(
        [100.0, float("nan"), 110.0],
        index=[date(2026, 1, 1), date(2026, 1, 8), date(2026, 1, 15)],
    )
    # start = 2026-01-08 is NaN, so the last real value before it (100.0) is used
    assert window_return_pct(s, days=7) == pytest.approx(10.0)


def test_window_return_none_when_start_not_positive():
    s = pd.Series([0.0, 5.0], index=[date(2026, 1, 1), date(2026, 1, 8)])
    assert window_return_pct(s, days=7) is None


def test_cagr_3y(fund_120716):
    assert cagr_pct(fund_120716, 3) == pytest.approx(10.0, abs=1e-9)


def test_cagr_none_when_history_too_short(fund_120716):
    assert cagr_pct(fund_120716, 5) is None


def test_cagr_none_when_end_not_positive():
    s = pd.Series([100.0, -5.0], index=[date(2025, 1, 1), date(2026, 1, 1)])
    assert cagr_pct(s, 1) is None


def test_snippet_strips_tags_and_cuts_on_word(warehouse):
    news = warehouse.table("silver_news")
    content = news[news["url"] == "https://news.example/a"]["content"].iloc[0]
    assert "<p>" in content and len(content) == 600
    out = snippet(content)
    assert len(out) <= 201
    assert out.endswith("…")
    assert "<" not in out
    assert out[:-1].rstrip() == out[:-1]  # cut on a word boundary, no trailing space


def test_snippet_short_text_unchanged_and_whitespace_collapsed():
    assert snippet("<b>Hello</b>\n  world") == "Hello world"
    assert snippet(None) == ""


def test_num_nan_is_none():
    assert num(float("nan")) is None
    assert num(None) is None
    assert num(float("inf")) is None
    assert num(float("-inf")) is None
    assert num(pd.NA) is None
    assert num(3) == 3.0
    assert isinstance(num(3), float)


def test_pct_multiplies_by_100_and_passes_missing():
    assert pct(0.0125) == pytest.approx(1.25)
    assert pct(float("nan")) is None
    assert pct(None) is None


def test_excess_pts():
    assert excess_pts(5.5, 2.0) == pytest.approx(3.5)
    assert excess_pts(None, 2.0) is None
    assert excess_pts(5.5, None) is None


def test_spark_returns_last_n_with_none_for_nan(warehouse):
    infy = _stock_closes(warehouse, "INFY.NS")
    out = spark(infy)
    assert len(out) == 30
    assert out[-1] is None
    assert out[0] == 1500.0
    assert len(spark(infy.iloc[:5])) == 5


def test_symbol_of():
    assert symbol_of("RELIANCE.NS") == "RELIANCE"
    assert symbol_of("M&M.NS") == "M&M"


def test_round_or_none():
    assert round_or_none(1.23456, 2) == 1.23
    assert round_or_none(float("nan"), 2) is None
    assert round_or_none(None, 2) is None


@pytest.mark.parametrize(
    ("amount", "shown"),
    [
        (8944998154240.0, "₹8,94,500 crore"),
        (4403067617280.0, "₹4,40,307 crore"),
        (1.23456789e14, "₹1,23,45,679 crore"),
        (1e10, "₹1,000 crore"),
        (9_999_999_999, "₹1,000 crore"),
        (9_876_500_000, "₹987.65 crore"),
        (1e7, "₹1.00 crore"),
        (4_550_000, "₹45,50,000"),
        (950, "₹950"),
        (0, "₹0"),
        (-2.5e11, "-₹25,000 crore"),
        (None, None),
        (math.nan, None),
        (math.inf, None),
    ],
)
def test_rupees_text(amount, shown):
    assert rupees_text(amount) == shown


def test_snippet_decodes_entities_after_stripping_tags():
    assert snippet("<p>AT&amp;T &amp; M&amp;M&#39;s&nbsp;x</p>") == "AT&T & M&M's x"
    # unescaping must not turn escaped markup into a real tag that is then kept or stripped
    assert snippet("&lt;b&gt;bold&lt;/b&gt;") == "<b>bold</b>"
