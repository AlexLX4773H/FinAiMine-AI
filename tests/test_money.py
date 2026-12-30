"""Money text in the screen's currency, and the exchange rate it uses."""

import math
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from deltalake import write_deltalake

from core.calc import rupees_text
from core.markets import IN, US
from core.money import FxRate, fx_on, money_text
from core.warehouse import TABLES, Warehouse

FX = FxRate(rate=93.637, date=date(2026, 12, 24))
FX_SCHEMA = pa.schema([("rate_date", pa.string()), ("base", pa.string()), ("quote", pa.string()), ("rate", pa.float64())])
FRIDAY = date(2026, 12, 18)


def write_rates(root, rates: list[tuple], market=IN) -> None:
    rows = [(day, *(rest if len(rest) == 3 else ("USD", "INR", *rest))) for day, *rest in rates]
    table = pa.Table.from_pandas(pd.DataFrame(rows, columns=FX_SCHEMA.names), schema=FX_SCHEMA, preserve_index=False)
    write_deltalake(str(root / (market.db_prefix + TABLES["silver_fx_rates"])), table, mode="overwrite")


@pytest.mark.parametrize(
    "amount, native, screen, fx, text",
    [
        (1423.28, "IN", "US", FX, "$15.20 (₹1,423.28)"),
        (340, "US", "IN", FX, "₹31,836.58 ($340.00)"),
        (8944998154240, "IN", "US", FX, "$95.53 billion (₹8,94,500 crore)"),
        (340, "US", "US", FX, "$340.00"),
        (340, "US", "IN", None, "$340.00"),
        (1423.28, "IN", "US", None, "₹1,423.28"),
        (None, "IN", "US", FX, None),
        (None, "US", "US", None, None),
        # billions of dollars become crore
        (3.52e12, "US", "IN", FX, "₹3,29,60,224 crore ($3.52 trillion)"),
        (95.53e9, "US", "IN", FX, "₹8,94,514 crore ($95.53 billion)"),
        (0, "US", "IN", FX, "₹0.00 ($0.00)"),
        (-15.2, "US", "IN", FX, "-₹1,423.28 (-$15.20)"),
        (-2_000_000, "US", "US", None, "-$2.00 million"),
    ],
)
def test_money_text(amount, native, screen, fx, text):
    assert money_text(amount, native, screen, fx) == text


@pytest.mark.parametrize(
    "amount, text",
    [
        (0, "$0.00"),
        (0.05, "$0.05"),
        (1234.56, "$1,234.56"),
        (999_999.99, "$999,999.99"),
        (999_999.996, "$1.00 million"),  # rounds up into the next unit
        (1_000_000, "$1.00 million"),
        (12_345_678, "$12.35 million"),
        (999_990_000, "$999.99 million"),
        (999_999_999, "$1.00 billion"),
        (1e9, "$1.00 billion"),
        (999_990_000_000, "$999.99 billion"),
        (999_999_999_999, "$1.00 trillion"),
        (1e12, "$1.00 trillion"),
        (3.52e12, "$3.52 trillion"),
        (1.2345e15, "$1,234.50 trillion"),
        (-999_999_999, "-$1.00 billion"),
        (-0.001, "$0.00"),  # nothing is left to be negative
    ],
)
def test_dollar_units(amount, text):
    assert money_text(amount, "US", "US", None) == text


@pytest.mark.parametrize(
    "amount, text",
    [
        (0.5, "₹0.50"),
        (999.999, "₹1,000.00"),
        (123456.789, "₹1,23,456.79"),
        (99_99_999.99, "₹99,99,999.99"),
        (99_99_999.996, "₹1.00 crore"),
        (1e7, "₹1.00 crore"),
        (999.99e7, "₹999.99 crore"),
        (999.996e7, "₹1,000 crore"),
        (8944998154240, "₹8,94,500 crore"),
        (-123456.789, "-₹1,23,456.79"),
    ],
)
def test_rupee_units(amount, text):
    assert money_text(amount, "IN", "IN", None) == text


@pytest.mark.parametrize("amount", [math.nan, math.inf, -math.inf, "340", b"340", "", True, pd.NA, pd.NaT, [340]])
def test_what_is_not_an_amount_has_no_text(amount):
    assert money_text(amount, "US", "IN", FX) is None


@pytest.mark.parametrize("amount", [np.float64(340), np.int64(340), Decimal("340")])
def test_number_types_from_the_tables_are_amounts(amount):
    assert money_text(amount, "US", "US", None) == "$340.00"


def test_rupees_text_is_unchanged():
    values = [8944998154240, 1e10, 999.996e7, 1e7, 9_999_999.6, 1423.28, 0, -1423.28, -5e7, None, "x"]
    assert [rupees_text(v) for v in values] == [
        "₹8,94,500 crore", "₹1,000 crore", "₹1,000 crore", "₹1.00 crore", "₹1,00,00,000", "₹1,423", "₹0", "-₹1,423",
        "-₹5.00 crore", None, None,
    ]  # fmt: skip


def test_a_day_without_a_rate_uses_the_last_one_before_it(tmp_path):
    write_rates(tmp_path, [("2026-12-21", 95.0), (FRIDAY.isoformat(), 93.637), ("2026-12-17", 92.0)])
    wh = Warehouse(tmp_path)
    friday = FxRate(rate=93.637, date=FRIDAY)
    assert fx_on(wh, FRIDAY) == friday
    assert fx_on(wh, FRIDAY + timedelta(days=1)) == friday  # a Saturday
    assert fx_on(wh, FRIDAY + timedelta(days=2)) == friday  # never Monday's
    assert fx_on(wh, date(2026, 12, 21)).rate == 95.0
    assert fx_on(wh, date(2026, 12, 16)) is None


def test_a_rate_more_than_seven_days_older_is_not_used(tmp_path):
    write_rates(tmp_path, [(FRIDAY.isoformat(), 93.637)])
    wh = Warehouse(tmp_path)
    assert fx_on(wh, FRIDAY + timedelta(days=7)).date == FRIDAY
    assert fx_on(wh, FRIDAY + timedelta(days=8)) is None


@pytest.mark.parametrize("bad", [None, 0.0, -93.0, math.nan, math.inf])
def test_an_unusable_rate_is_skipped(tmp_path, bad):
    write_rates(tmp_path, [("2026-12-17", 92.0), (FRIDAY.isoformat(), bad)])
    assert fx_on(Warehouse(tmp_path), FRIDAY) == FxRate(rate=92.0, date=date(2026, 12, 17))


def test_only_rupees_for_a_dollar_with_a_date_count(tmp_path):
    write_rates(tmp_path, [
        ("2026-12-15", 92.0), ("2026-12-16", "EUR", "INR", 104.0), ("2026-12-17", "USD", "EUR", 0.9), ("soon", 1.0),
        (None, 2.0),
    ])  # fmt: skip
    assert fx_on(Warehouse(tmp_path), FRIDAY) == FxRate(rate=92.0, date=date(2026, 12, 15))


def test_the_rate_comes_from_the_screens_own_table(tmp_path):
    write_rates(tmp_path, [(FRIDAY.isoformat(), 93.0)], IN)
    us = Warehouse(tmp_path, market=US)
    assert fx_on(us, FRIDAY) is None
    write_rates(tmp_path, [(FRIDAY.isoformat(), 94.0)], US)
    assert fx_on(Warehouse(tmp_path, market=US), FRIDAY).rate == 94.0
    assert fx_on(Warehouse(tmp_path), FRIDAY).rate == 93.0


def test_a_new_rate_is_seen_once_the_table_moves(tmp_path):
    wh = Warehouse(tmp_path, recheck_s=0.0)
    assert fx_on(wh, FRIDAY) is None
    write_rates(tmp_path, [(FRIDAY.isoformat(), 93.637)])
    assert fx_on(wh, FRIDAY).rate == 93.637
