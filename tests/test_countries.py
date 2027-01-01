"""The Assistant with two countries: which one a tool reads, how amounts are written, who may see what."""

import asyncio
from dataclasses import replace
from datetime import date, datetime
import json
import re

import httpx
from langchain_core.messages import AIMessage
from langchain_core.messages.tool import tool_call
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agent.countries import NO_RATE_NOTE, MarketData, result_country, result_uses_us
from agent.gate import Ticket
from agent.runner import ACCESS_CHANGED_MESSAGE, TurnRequest
from agent.tools import MAX_TOOL_OUTPUT_CHARS, ToolContext, make_tools, step_label
from config.settings import load_settings
from core.auth import SESSION_SCOPE_HEADER, User
from core.chat_visibility import HIDDEN_ANSWER_TEXT, HIDDEN_US_ANSWER_TEXT, without_predictions, without_us
from core.markets import IN, US
from core.universe import Universe, UniverseStock, load_universe
from core.warehouse import Warehouse
from main import create_app
from prompts import LOOKUP_RULE, NO_US_RULE, SYSTEM_PROMPT, system_prompt
from scripts.chat_smoke import Question, RunLog, ToolTap, run_turn, sign_in
from tests.factories import FUNDAMENTALS_SCHEMA, PREDICTION_GUESSES_SCHEMA, PREDICTIONS_SCHEMA
from tests.fakes import ScriptedChatModel, ScriptedStep
from tests.india_answers import SAVED, collect, india_context
from tests.test_us_data import US_FEATURES, us_root, write  # noqa: F401 - us_root is a fixture

FX_SCHEMA = pa.schema([("rate_date", pa.string()), ("base", pa.string()), ("quote", pa.string()), ("rate", pa.float64())])
US_TODAY = date(2026, 12, 8)
INDIA_TODAY = date(2026, 12, 9)


def write_rates(root, market, rates: dict[str, float]) -> None:
    rows = [{"rate_date": day, "base": "USD", "quote": "INR", "rate": rate} for day, rate in rates.items()]
    write(root, market, "silver_fx_rates", rows, FX_SCHEMA)


def us_guess(day: str, horizon: str = "1D") -> dict:
    return {
        "guess_id": f"aapl-{day}-{horizon}", "model_id": "pooled-gb", "ticker": "AAPL", "as_of_date": day,
        "horizon": horizon, "issued_at": f"{day}T22:00:00+00:00", "predicted_return": 0.01, "implied_close": 212.1,
        "direction": "UP", "target_date_est": "2026-12-09",
    }  # fmt: skip


@pytest.fixture
def world(us_root):  # noqa: F811
    """Both countries with rates that differ, so a test sees whose copy was read."""
    write_rates(us_root, IN, {"2026-12-07": 89.0, "2026-12-08": 90.0, "2026-12-09": 91.0})
    write_rates(us_root, US, {"2026-12-08": 93.0, "2026-12-09": 93.637})
    write(us_root, US, "gold_prediction_guesses", [us_guess("2026-12-08")], PREDICTION_GUESSES_SCHEMA)
    prediction = {
        "ticker": "AAPL", "as_of_date": "2026-12-08", "predicted_return": 0.01, "implied_close": 212.1,
        "baseline_return": 0.0, "beats_baseline": True, "model_version": "v1", "horizon": "1-session",
    }  # fmt: skip
    write(us_root, US, "gold_predictions", [prediction], PREDICTIONS_SCHEMA)
    return us_root


@pytest.fixture
def india(world, settings, config_root, tmp_path) -> ToolContext:
    """The Indian screen of an account that may see US stocks."""
    return make_india(world, config_root, settings, tmp_path)


def make_india(world, config_root, settings, tmp_path) -> ToolContext:
    ctx = india_context(settings, world, config_root, tmp_path / "saved.db")
    wh = Warehouse(world, market=US)
    return replace(ctx, other=MarketData(wh, load_universe(config_root, wh, market=US), US_TODAY))


@pytest.fixture
def american(india) -> ToolContext:
    """The US screen of the same account."""
    home = MarketData(india.warehouse, india.universe, india.today)
    return replace(india, warehouse=india.other.warehouse, universe=india.other.universe, today=US_TODAY, other=home)


def call(ctx: ToolContext, name: str, **args) -> dict:
    return json.loads(raw(ctx, name, **args))


def raw(ctx: ToolContext, name: str, **args) -> str:
    return next(tool for tool in make_tools(ctx) if tool.name == name).invoke(args)


def with_stock(ctx: ToolContext, data: str, ticker: str, name: str) -> ToolContext:
    """The context with one more tracked stock in the screen's (``home``) or the ``other`` country."""
    old = ctx.universe if data == "home" else ctx.other.universe
    symbol = ticker.removesuffix(".NS")
    uni = Universe(stocks=[*old.stocks, UniverseStock(ticker, symbol, name)], fund_codes=old.fund_codes)
    return replace(ctx, universe=uni) if data == "home" else replace(ctx, other=replace(ctx.other, universe=uni))


# ---- India as it was -----------------------------------------------------------------------


def test_without_us_access_nothing_changes_but_one_sentence(world, settings, config_root, tmp_path):
    """The US tables exist here; such an account must not notice."""
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    now = collect(india_context(settings, world, config_root, tmp_path / "w.db"))
    assert now["tools"] == saved["tools"]
    assert now["outputs"] == saved["outputs"]
    assert now["prompts"].keys() == saved["prompts"].keys()
    for key, prompt in now["prompts"].items():
        assert prompt.count(NO_US_RULE) == 1
        assert prompt.replace(f"{NO_US_RULE}\n\n", "") == saved["prompts"][key]
    assert NO_US_RULE == "US stocks are not available to this account. If asked about one, say so and don't answer from memory."


def test_with_access_indian_answers_only_gain_their_country(india):
    saved = json.loads(SAVED.read_text(encoding="utf-8"))["outputs"]
    now = collect(india)["outputs"]
    us_words = ("AAPL", "BRK", "sp500", "apple", "MSFT", "'a'")
    compared = 0
    for account, answers in saved.items():
        for question, before in answers.items():
            if any(word in question for word in us_words):
                continue
            before, after = json.loads(before), json.loads(now[account][question])
            country = after.pop("country", None)
            assert after == before, question
            named = "error" not in before and not question.startswith("get_my_watchlist")
            assert country == ("India" if named else None), question
            compared += 1
    assert compared > 30


def test_a_long_indian_answer_keeps_every_row(india, monkeypatch):
    plain = replace(india, other=None)
    full = len(raw(plain, "screen_stocks"))
    monkeypatch.setattr("agent.countries.MAX_TOOL_OUTPUT_CHARS", full)
    assert len(call(india, "screen_stocks")["stocks"]) == len(call(plain, "screen_stocks")["stocks"])


def test_a_reader_gets_no_us_data_and_no_us_table_is_opened(world, settings, monkeypatch):
    context = create_app(settings).state.tool_context
    reader = context("rae", "reader", True)
    monkeypatch.setattr("core.warehouse.Warehouse._path", _only_india(Warehouse._path))
    assert call(reader, "get_stock", symbol="AAPL")["error"] == "FinAiMine doesn't track AAPL."
    compared = call(reader, "compare_stocks", symbols=["AAPL", "TCS"])
    assert [s["symbol"] for s in compared["stocks"]] == ["TCS"] and compared["not_tracked"] == ["AAPL"]
    compared = call(reader, "compare_stocks", symbols=["AAPL", "TCS"], period="3m")
    assert [s["symbol"] for s in compared["stocks"]] == ["TCS"] and compared["not_tracked"] == ["AAPL"]
    for tool in make_tools(reader):
        assert "country" not in tool.args
    # Asking for it anyway changes nothing.
    assert call(reader, "get_market_overview", country="us") == call(reader, "get_market_overview")
    assert "error" in call(reader, "get_price_history", symbol="sp500")


def _only_india(real):
    def path(self, key):
        assert self.market == IN, f"opened the US {key}"
        return real(self, key)

    return path


# ---- one stock ------------------------------------------------------------------------------


def test_reliance_from_the_us_screen(american, india):
    stock = call(american, "get_stock", symbol="RELIANCE")
    assert stock["close"] == "$31.36 (₹2,936.25)"  # 93.637, the US copy's rate of 9 December
    assert stock["change"] == "$0.39 (₹36.25)"
    assert stock["week_52_high"] == "$32.04 (₹3,000.00)"
    assert stock["fundamentals"]["market_cap"] == "$211.45 billion (₹19,80,000 crore)"
    assert (stock["country"], stock["other_screen"]) == ("India", "This stock is on the India screen. Say so first.")
    assert (stock["fx_rate"], stock["fx_date"]) == (93.64, "2026-12-09")  # shown rounded, used in full
    assert "currency" not in stock and "fx_note" not in stock
    home = call(india, "get_stock", symbol="RELIANCE")
    for key in ("ret_1d_pct", "ret_1m_pct", "ret_1y_pct", "excess_1d_pts", "rsi_14", "volume", "pos_52w", "delivery_pct"):
        assert stock[key] == home[key] and isinstance(stock[key], float)
    assert stock["model"]["implied_close"] == "$31.49 (₹2,948.58)"
    assert stock["forecasts"][0]["implied_close"].startswith("$") and stock["forecasts"][0]["target_date"] == "10 Dec 2026"
    assert stock["source"] == home["source"] and "us_" not in stock["source"]


def test_every_amount_from_the_other_country_is_text(american):
    """A number left under one of these keys would be read as dollars."""
    stock = call(american, "get_stock", symbol="RELIANCE")
    numbers = {
        "ret_1d_pct", "ret_1w_pct", "ret_1m_pct", "ret_1y_pct", "excess_1d_pts", "excess_1m_pts", "volume",
        "delivery_qty", "delivery_pct", "delivery_avg_20_pct", "pos_52w", "rsi_14", "volatility_20d_pct", "fx_rate",
        "predicted_return_pct", "baseline_return_pct", "test_direction_accuracy_pct", "baseline_direction_accuracy_pct",
        "test_mae_return_pct", "baseline_mae_return_pct", "bullish", "bearish", "neutral", "avg", "pe", "pb",
        "dividend_yield_pct", "profit_margin_pct", "debt_to_equity",
    }  # fmt: skip

    def walk(node, key=""):
        if isinstance(node, dict):
            for name, child in node.items():
                walk(child, name)
        elif isinstance(node, list):
            for child in node:
                walk(child, key)
        elif isinstance(node, float | int) and not isinstance(node, bool):
            assert key in numbers, key

    walk(stock)


def test_apple_from_the_indian_screen(india):
    stock = call(india, "get_stock", symbol="AAPL")
    assert stock["close"] == "₹18,900.00 ($210.00)"  # 90.0, India's copy of the rate of 8 December
    assert stock["change"] == "₹900.00 ($10.00)"
    assert stock["fundamentals"]["market_cap"] == "₹3,15,00,000 crore ($3.50 trillion)"
    assert (stock["country"], stock["other_screen"]) == ("US", "This stock is on the US screen. Say so first.")
    assert list(stock)[:2] == ["country", "other_screen"]  # the model overlooks it after the figures
    assert stock["ret_1d_pct"] == 5.0
    assert stock["model"]["implied_close"] == "₹19,089.00 ($212.10)"
    assert stock["forecasts"][0]["implied_close"] == "₹19,089.00 ($212.10)"
    assert set(stock["source"].split(",")) == {
        "us_gold_stock_features", "us_gold_sentiment_agg", "us_gold_predictions", "us_silver_fundamentals",
        "us_gold_prediction_guesses",
    }  # fmt: skip
    assert not [key for key in stock if key.startswith("delivery")]


def test_a_us_stock_on_its_own_screen_is_in_plain_dollars(american):
    stock = call(american, "get_stock", symbol="AAPL")
    assert (stock["close"], stock["change"], stock["currency"], stock["country"]) == (210.0, "$10.00", "USD", "US")
    assert stock["fundamentals"]["market_cap"] == "$3.50 trillion"
    assert not {"other_screen", "fx_rate", "fx_note"} & stock.keys() and "₹" not in json.dumps(stock, ensure_ascii=False)
    assert not [key for key in stock if key.startswith("delivery")]


@pytest.mark.parametrize("symbol", ["BRK.B", "brk-b", " Brk.b "])
def test_a_share_class_is_found_with_a_dot_or_a_dash(india, american, symbol):
    assert call(american, "get_stock", symbol=symbol)["close"] == 396.0
    assert call(india, "get_stock", symbol=symbol)["close"] == "₹35,640.00 ($396.00)"


def test_a_symbol_in_both_countries_is_the_screens_and_names_the_other(india, american):
    both = with_stock(india, "other", "TCS", "Texas Cattle Supply")
    stock = call(both, "get_stock", symbol="TCS")
    assert (stock["close"], stock["country"]) == (3800.0, "India")
    assert stock["same_symbol"] == "TCS is also on the US screen: Texas Cattle Supply."
    assert "other_screen" not in stock
    us_side = with_stock(american, "home", "TCS", "Texas Cattle Supply")
    stock = call(us_side, "get_stock", symbol="TCS")
    assert (stock["name"], stock["country"]) == ("Texas Cattle Supply", "US")
    assert "India screen" in stock["same_symbol"]
    # The other one is reached with the country argument where a tool has it.
    assert call(both, "get_predictions", symbol="TCS", country="us")["name"] == "Texas Cattle Supply (US stock)"


def test_naming_a_us_stock_beside_an_indian_one_is_marked(india, american):
    """An answer that only names a US stock is hidden too once the account loses access."""
    both = with_stock(india, "other", "TCS", "Texas Cattle Supply")
    assert result_uses_us(raw(both, "get_stock", symbol="TCS"))
    beside = with_stock(india, "other", "RELX", "Reliance Steel")
    found = raw(beside, "find_securities", query="Reliance")
    assert (json.loads(found)["symbol"], result_country(found)) == ("RELIANCE", "India")
    assert "RELX (Reliance Steel)" in json.loads(found)["also_found"][0] and result_uses_us(found)
    for plain in (raw(india, "get_stock", symbol="TCS"), raw(american, "get_stock", symbol="TCS")):
        assert not result_uses_us(plain)


def test_an_unknown_symbol_is_tracked_in_neither(india, american):
    for ctx in (india, american):
        assert call(ctx, "get_stock", symbol="ZZZZ") == {
            "error": "FinAiMine doesn't track ZZZZ.", "source": None, "as_of": None,
        }  # fmt: skip


# ---- rates ------------------------------------------------------------------------------------


@pytest.mark.parametrize("rates", [{}, {"2026-11-29": 90.0}, {"2026-12-09": 90.0}])
def test_without_a_usable_rate_the_original_stands_alone_and_says_so(india, world, rates):
    """None stored, one that is too old for both sessions, and one that is later than the price."""
    write_rates(world, IN, rates)
    fresh = replace(india, warehouse=Warehouse(world))
    stock = call(fresh, "get_stock", symbol="AAPL")
    assert (stock["close"], stock["fundamentals"]["market_cap"]) == ("$210.00", "$3.50 trillion")
    assert stock["fx_note"] == NO_RATE_NOTE and "fx_rate" not in stock
    assert call(fresh, "get_stock", symbol="TCS").keys().isdisjoint({"fx_note", "fx_rate"})


# ---- history and indexes ------------------------------------------------------------------------


def test_history_across_countries_converts_each_close_with_its_own_day(india):
    history = call(india, "get_price_history", symbol="AAPL", period="1m")
    assert history["start_close"] == "₹17,800.00 ($200.00)"  # 89.0 on the 7th
    assert history["end_close"] == "₹18,900.00 ($210.00)"  # 90.0 on the 8th
    assert history["high"] == {"close": "₹18,900.00 ($210.00)", "date": "2026-12-08"}
    assert history["low"] == {"close": "₹17,800.00 ($200.00)", "date": "2026-12-07"}
    # Bare dollars beside converted rupees made the model convert one by a rate of its own.
    assert [(p["change_pct"], "close" in p) for p in history["points"]] == [(0.0, False), (5.0, False)]
    assert "change since" in history["note"] and "own currency" in history["note"]
    assert (history["index"], history["index_return_pct"]) == ("S&P 500", None)
    assert "nifty_return_pct" not in history
    assert (history["fx_rate"], history["fx_date"]) == (90.0, "2026-12-08")
    assert history["fx_rates"] == [
        {"amounts_of": "2026-12-07", "fx_rate": 89.0, "fx_date": "2026-12-07"},
        {"amounts_of": "2026-12-08", "fx_rate": 90.0, "fx_date": "2026-12-08"},
    ]


def test_the_previous_close_uses_the_rate_of_its_own_day(india, world):
    """200 dollars on the 7th are 17,800 rupees, as the price history says, not 18,000."""
    stock = call(india, "get_stock", symbol="AAPL")
    assert (stock["prev_close"], stock["close"]) == ("₹17,800.00 ($200.00)", "₹18,900.00 ($210.00)")
    assert [rate["fx_rate"] for rate in stock["fx_rates"]] == [89.0, 90.0]

    write_rates(world, IN, {"2026-12-08": 90.0})
    stock = call(replace(india, warehouse=Warehouse(world)), "get_stock", symbol="AAPL")
    assert (stock["prev_close"], stock["close"]) == ("$200.00", "₹18,900.00 ($210.00)")
    assert "2026-12-07" in stock["fx_note"] and stock["fx_date"] == "2026-12-08" and "fx_rates" not in stock


def test_history_returns_are_the_same_on_both_screens(india, american):
    here = call(india, "get_price_history", symbol="RELIANCE", period="1y")
    there = call(american, "get_price_history", symbol="RELIANCE", period="1y")
    for key in ("return_pct", "nifty_return_pct", "excess_pts", "max_drawdown_pct"):
        assert there[key] == here[key]
    start = here["points"][0]["close"]
    assert [point["change_pct"] for point in there["points"]] == [
        None if point["close"] is None else round((point["close"] / start - 1) * 100, 2) for point in here["points"]
    ]
    assert there["end_close"] == "$31.36 (₹2,936.25)"


@pytest.mark.parametrize("name", ["S&P 500", "sp500", "^GSPC", "s&p500"])
def test_index_levels_are_points_from_both_screens(india, american, name):
    for ctx, other in ((american, None), (india, "This index is on the US screen. Say so first.")):
        index = call(ctx, "get_price_history", symbol=name, period="1m")
        assert (index["symbol"], index["end_close"], index["high"]["close"]) == ("sp500", "6,060.00 points", "6,060.00 points")
        assert index["unit"] == "points" and index.get("other_screen") == other
        assert index.keys().isdisjoint({"currency", "fx_rate", "fx_note", "nifty_return_pct"})
        assert not re.search(r"[$₹]", json.dumps(index, ensure_ascii=False))


def test_the_nifty_from_the_us_screen_stays_in_points(american):
    index = call(american, "get_price_history", symbol="nifty50", period="1m")
    assert (index["symbol"], index["end_close"], index["country"], index["unit"]) == ("nifty50", "20,100.00 points", "India", "points")
    assert "nifty_return_pct" in index and "currency" not in index


# ---- several stocks --------------------------------------------------------------------------------


def test_comparing_across_countries(india, american):
    for ctx in (india, american):
        result = call(ctx, "compare_stocks", symbols=["AAPL", "RELIANCE", "NOPE"])
        assert [s["symbol"] for s in result["stocks"]] == ["AAPL", "RELIANCE"] and result["not_tracked"] == ["NOPE"]
        assert result["country"] == "both" and "own currency" in result["note"]
        assert {"gold_stock_features", "us_gold_stock_features"} <= set(result["source"].split(","))
        assert result["as_of"] == "2026-12-08"  # what both have
    apple, reliance = call(india, "compare_stocks", symbols=["AAPL", "RELIANCE"])["stocks"]
    assert (apple["close"], reliance["close"]) == ("₹18,900.00 ($210.00)", 2936.25)
    assert call(india, "compare_stocks", symbols=["AAPL", "RELIANCE"])["other_screen"] == "AAPL is on the US screen. Say so first."
    apple, reliance = call(american, "compare_stocks", symbols=["AAPL", "RELIANCE"])["stocks"]
    assert (apple["close"], reliance["close"]) == (210.0, "$31.36 (₹2,936.25)")
    assert apple["ret_1d_pct"] == 5.0
    same = call(india, "compare_stocks", symbols=["TCS", "RELIANCE"])
    assert same["country"] == "India" and "note" not in same
    assert len(call(american, "compare_stocks", symbols=["BRK.B", "BRK-B", "AAPL"])["stocks"]) == 2


@pytest.mark.parametrize("symbols", [["RELIANCE", "TCS"], ["AAPL", "BRK-B"], ["RELIANCE", "AAPL"]])
def test_comparison_period_matches_price_history(world, india, american, symbols):
    rows = [
        {"ticker": ticker, "date": "2026-09-08", "close": close}
        for ticker, close in [("^GSPC", 5000.0), ("AAPL", 160.0), ("BRK-B", 300.0)]
    ]
    write(world, US, "gold_stock_features", rows, US_FEATURES, mode="append", by_ticker=True)
    for ctx in (india, american):
        comparison = call(ctx, "compare_stocks", symbols=symbols, period="3M")
        assert comparison["period"] == "3m" and list(comparison).index("period") < list(comparison).index("stocks")
        usual = call(ctx, "compare_stocks", symbols=symbols)
        for row, original in zip(comparison["stocks"], usual["stocks"], strict=True):
            history = call(ctx, "get_price_history", symbol=row["symbol"], period="3m")
            assert history["return_pct"] is not None and history["excess_pts"] is not None
            metrics = {"from", "to", "return_pct", "excess_pts"}
            metrics |= {"nifty_return_pct"} if "nifty_return_pct" in history else {"index", "index_return_pct"}
            assert {key: row[key] for key in metrics} == {key: history[key] for key in metrics}
            replaced = {"change", "ret_1d_pct", "ret_1w_pct", "ret_1m_pct", "ret_1y_pct", "excess_1d_pts", "excess_1m_pts"}
            if row["model"]:
                assert row["model"].pop("horizon") == "1D" and "horizon" not in original["model"]
            assert {key: value for key, value in row.items() if key not in metrics} == {
                key: value for key, value in original.items() if key not in replaced
            }
            assert history["source"] in comparison["source"].split(",")
        for key in ("country", "other_screen", "note", "fx_rate", "fx_date"):
            assert comparison.get(key) == usual.get(key)


def test_comparison_period_reports_short_history(india):
    result = call(india, "compare_stocks", symbols=["AAPL", "RELIANCE"], period="3 months")
    assert result["period"] == "3m"
    apple, reliance = result["stocks"]
    assert apple["return_pct"] is None and apple["from"] == "2026-12-07"
    assert "AAPL" in apple["note"] and "2026-12-07" in apple["note"]
    assert reliance["return_pct"] is not None


@pytest.mark.parametrize("period", ["2m", "", "  "])
def test_comparison_rejects_unknown_period(india, period):
    with pytest.raises(ValidationError, match="period"):
        call(india, "compare_stocks", symbols=["AAPL", "RELIANCE"], period=period)


def test_comparison_period_label():
    assert step_label("compare_stocks", {"symbols": ["tcs", "infy"], "period": "3M"}) == "Comparing TCS, INFY, 3 months"


def test_six_stocks_of_both_countries_and_a_full_stock_fit(american, india, world):
    """Real lengths: long names, prices, market values and every indicator present."""
    days = ("2025-11-03", "2026-11-03", "2026-12-01", "2026-12-07", "2026-12-08")
    full = {f.name: 123.4567 for f in US_FEATURES if f.name not in ("ticker", "date")}
    names = [f"US{n}" for n in range(3)]
    write(world, US, "gold_stock_features", [
        {"ticker": t, "date": d, **full, "close": 1234.56 + 7.89 * n} for t in names for n, d in enumerate(days)
    ], US_FEATURES, mode="append", by_ticker=True)  # fmt: skip
    write(world, US, "silver_fundamentals", [
        {"ticker": t, "period": "TTM", "market_cap": 3.5e12, "pe_ratio": 35.1234} for t in names
    ], FUNDAMENTALS_SCHEMA)  # fmt: skip
    write(world, US, "gold_predictions", [
        {"ticker": t, "as_of_date": "2026-12-08", "predicted_return": 0.012345, "implied_close": 1289.12,
         "baseline_return": 0.0, "beats_baseline": False, "model_version": "3.0", "horizon": "1-session"} for t in names
    ], PREDICTIONS_SCHEMA)  # fmt: skip
    guesses = [us_guess("2026-12-08", h) | {"ticker": t, "guess_id": t + h}
               for t in names for h in ("1D", "2D", "1W", "2W", "1M", "3M", "6M", "1Y")]  # fmt: skip
    write(world, US, "gold_prediction_guesses", guesses, PREDICTION_GUESSES_SCHEMA)
    long = Universe([UniverseStock(t, t, "International Business Machines Corporation") for t in names], [])
    fresh = Warehouse(world, market=US)
    for ctx in (replace(american, warehouse=fresh, universe=long),
                replace(india, other=MarketData(fresh, long, US_TODAY))):  # fmt: skip
        text = raw(ctx, "compare_stocks", symbols=[*names, "RELIANCE", "TCS", "INFY"])
        result = json.loads(text)
        assert len(result["stocks"]) == 6 and "truncated" not in result and len(text) <= MAX_TOOL_OUTPUT_CHARS
        text = raw(ctx, "get_stock", symbol="US1")
        assert len(json.loads(text)["forecasts"]) == 8 and len(text) <= MAX_TOOL_OUTPUT_CHARS


def test_screening_picks_the_country(india, american):
    assert [s["symbol"] for s in call(american, "screen_stocks")["stocks"]] == ["AAPL", "BRK-B"]
    from_india = call(india, "screen_stocks", country="us")
    assert [s["close"] for s in from_india["stocks"]] == ["₹18,900.00 ($210.00)", "₹35,640.00 ($396.00)"]
    assert from_india["other_screen"] == "These stocks are on the US screen. Say so first."
    assert call(india, "screen_stocks", country="india") == call(india, "screen_stocks")
    assert call(american, "screen_stocks", country="India")["country"] == "India"


def test_the_us_screen_has_no_delivery_and_no_funds(american, india):
    tools = {tool.name: tool for tool in make_tools(american)}
    assert "get_funds" not in tools and "get_funds" in {tool.name for tool in make_tools(india)}
    screen = tools["screen_stocks"].args
    assert "delivery_spike" not in screen and "delivery_pct" not in json.dumps(screen["sort_by"])
    assert "delivery_pct" in json.dumps({t.name: t.args for t in make_tools(india)}["screen_stocks"]["sort_by"])
    text = json.dumps([[t.description, t.args] for t in tools.values() if t.name != "search_workspace_wiki"])
    for word in ("NSE", "ifty", "NIFTY", "rupee", "₹", "delivery", "fund ", "funds", "RELIANCE"):
        assert word not in text, word
    assert "dollars" in text and "S&P 500" in text
    for data in (call(american, "screen_stocks"), call(american, "get_market_overview"), call(india, "screen_stocks", country="us")):
        assert "delivery" not in json.dumps(data)


def test_the_overview_of_each_country(india, american):
    home = call(american, "get_market_overview")
    assert home["index"] == {"name": "S&P 500", "close": "6,060.00 points", "change": "60.00 points", "change_pct": 1.0, "date": "2026-12-08", "unit": "points"}
    assert "nifty" not in home and home["currency"] == "USD"
    assert home["movers"]["gainers"][0]["close"] == 210.0
    away = call(india, "get_market_overview", country="us")
    assert away["index"]["close"] == "6,060.00 points" and away["movers"]["gainers"][0]["close"] == "₹18,900.00 ($210.00)"
    assert away["model"]["top_up"][0]["implied_close"] == "₹19,089.00 ($212.10)"
    nifty = call(american, "get_market_overview", country="india")
    assert nifty["nifty"]["close"] == "20,100.00 points" and nifty["movers"]["gainers"][0]["close"].startswith("$")


def test_searching_both_countries(india, american):
    apple = call(india, "find_securities", query="apple")
    assert apple["symbol"] == "AAPL" and apple["country"] == "US"
    write_name = with_stock(india, "other", "RELI", "Reliance Global")
    kept = call(write_name, "find_securities", query="reliance")
    assert kept["symbol"] == "RELIANCE" and kept["close"] == 2936.25  # as today
    assert kept["also_found"] == ["RELI (Reliance Global), on the US screen"]
    # A fund's name matches, but the US screen has no funds.
    assert "Direct Growth" in raw(india, "find_securities", query="direct")
    assert call(american, "find_securities", query="direct")["results"] == []
    mixed = call(with_stock(with_stock(india, "home", "A1.NS", "Alpha One"), "home", "A2.NS", "Alpha Two"), "find_securities", query="a")
    assert [r["id"] for r in mixed["results"] if r["kind"] == "stock"] == ["A1", "A2", "AAPL"]
    last = mixed["results"][-1]
    assert (last["screen"], last["last"]) == ("US", "₹18,900.00 ($210.00)") and mixed["country"] == "both"
    assert "screen" not in mixed["results"][0]
    index = call(india, "find_securities", query="s&p")["results"][0]
    assert (index["last"], index["screen"]) == ("6,060.00 points", "US")
    assert "country" not in call(india, "find_securities", query="zzzz")


# ---- news, guesses, watchlist ----------------------------------------------------------------------


def test_news_keeps_each_countrys_clock(india, american):
    home = call(american, "get_news")
    assert home["items"][0]["published_at"] == "2026-12-08T09:30:00-05:00"
    assert "published_at_ist" not in home["items"][0] and home["source"] == "us_silver_news"
    assert "currency" not in home
    assert call(india, "get_news", country="us")["other_screen"] == "These stocks are on the US screen. Say so first."
    both = call(india, "get_news", symbols=["AAPL", "TCS", "NOPE"], days=7)
    assert both["country"] == "both" and both["total"] == 2 and both["not_tracked"] == ["NOPE"]
    assert [("published_at" in i, "published_at_ist" in i) for i in both["items"]] == [(False, True), (True, False)]
    assert "2026-12-08" == call(india, "get_news", symbols=["AAPL"])["as_of"]
    # The US day is New York's: on 14 December there an article of the 8th is seven days back.
    later = replace(india, other=replace(india.other, today=date(2026, 12, 14)))
    assert call(later, "get_news", symbols=["AAPL"], days=7)["total"] == 1
    assert call(later, "get_news", symbols=["AAPL"], days=6)["total"] == 0


def test_guesses_from_the_other_country(india, american):
    one = call(india, "get_predictions", symbol="AAPL", horizon="1D")
    assert one["latest"]["implied_close"] == "₹19,089.00 ($212.10)" and one["country"] == "US"
    assert one["source"].startswith("us_gold_prediction_guesses,us_")
    top = call(india, "get_predictions", horizon="1D", country="us")
    assert top["top_up"][0]["implied_close"] == "₹19,089.00 ($212.10)"
    assert call(american, "get_predictions", horizon="1D")["top_up"][0]["implied_close"] == 212.1
    assert call(american, "get_predictions")["country"] == "US"
    assert "currency" not in call(american, "get_predictions")


def test_a_us_guess_of_zero_is_neither_up_nor_down(world, american, india):
    names = ["AAPL", "MSFT", "NVDA"]
    returns = dict(zip(names, (0.00004, 0.012, -0.012)))
    write(world, US, "gold_prediction_guesses", [
        us_guess("2026-12-08") | {
            "ticker": t, "guess_id": t, "predicted_return": r, "direction": "UP" if r >= 0 else "DOWN",
        } for t, r in returns.items()
    ], PREDICTION_GUESSES_SCHEMA)
    three = Universe([UniverseStock(t, t, t) for t in names], [])
    screen = replace(american, warehouse=Warehouse(world, market=US), universe=three)
    top = call(screen, "get_predictions", horizon="1D")
    assert (top["up_count"], top["down_count"], top["no_change_count"]) == (1, 1, 1)
    assert "neither up nor down" in top["summary"]
    assert [i["symbol"] for i in top["top_up"] + top["top_down"]] == ["MSFT", "NVDA"]
    assert call(screen, "get_predictions")["track_record"][0]["no_change_count"] == 1
    one = call(screen, "get_predictions", symbol="AAPL", horizon="1D")
    assert one["latest"]["direction"] == one["history"][0]["direction"] == "NO CHANGE"
    assert call(screen, "get_stock", symbol="AAPL")["forecasts"][0]["direction"] == "NO CHANGE"
    assert "no_change_count" not in call(india, "get_predictions", horizon="1D")


def test_an_indian_guess_of_zero_keeps_its_direction(world, india):
    reliance = us_guess("2026-12-08") | {"ticker": "RELIANCE.NS", "predicted_return": 0.0}
    write(world, IN, "gold_prediction_guesses", [reliance], PREDICTION_GUESSES_SCHEMA)
    top = call(replace(india, warehouse=Warehouse(world)), "get_predictions", horizon="1D")
    assert top["up_count"] == 1 and top["top_up"][0]["direction"] == "UP" and "no_change_count" not in top


def test_the_us_screen_reads_its_own_watchlist(american, india):
    assert call(american, "get_my_watchlist")["items"] == []
    assert "country" not in call(american, "get_my_watchlist")
    items = [{"kind": "stock", "id": "AAPL"}, {"kind": "fund", "id": "120716"}]
    american.state_store.put("alice", "us:watchlist", {"items": items}, 0)
    saved = call(american, "get_my_watchlist")
    assert saved["items"] == [{"kind": "stock", "id": "AAPL", "name": "Apple"}] and saved["country"] == "US"
    assert [i["id"] for i in call(india, "get_my_watchlist")["items"]] == ["RELIANCE", "120716"]


def test_the_us_watchlist_is_asked_for_with_its_colon_quoted(american, monkeypatch):
    settings = load_settings({"FINAIMINE_AUTH_MODE": "session", "WORKSPACE_URL": "http://data.test", "UI_ORIGINS": "http://ui"})
    asked = []

    def read(url, **options):
        asked.append((url, options["headers"]))
        return httpx.Response(200, request=httpx.Request("GET", url), json={"value": {"items": [{"kind": "stock", "id": "AAPL"}]}})

    monkeypatch.setattr(httpx, "get", read)
    ctx = replace(american, settings=settings, session_cookie="cookie")
    assert call(ctx, "get_my_watchlist")["items"][0]["name"] == "Apple"
    assert asked == [("http://data.test/api/me/state/us%3Awatchlist", {SESSION_SCOPE_HEADER: "ui"})]


def test_what_a_result_says_about_its_country(india):
    assert result_country(raw(india, "get_stock", symbol="AAPL")) == "US"
    assert result_country(raw(india, "compare_stocks", symbols=["AAPL", "TCS"])) == "both"
    for text in (raw(india, "get_stock", symbol="NOPE"), raw(india, "get_my_watchlist"), "not json", "[1]", '{"country": 5}'):
        assert result_country(text) is None


@pytest.mark.parametrize(
    ("tool", "args", "india_label", "us_label"),
    [
        ("screen_stocks", {}, "Screening the Nifty 50", "Screening the S&P 500"),
        ("screen_stocks", {"country": "us"}, "Screening the S&P 500", "Screening the S&P 500"),
        ("screen_stocks", {"country": "India"}, "Screening the Nifty 50", "Screening the Nifty 50"),
        ("get_price_history", {"symbol": "^GSPC", "period": "1y"}, *["Reading S&P 500 prices, 1 year"] * 2),
        ("get_price_history", {"symbol": "nifty50"}, *["Reading NIFTY 50 prices"] * 2),
        ("get_market_overview", {}, *["Reading the market overview"] * 2),
        ("get_market_overview", {"country": "us"}, "Reading the US market overview", "Reading the market overview"),
        ("get_news", {"country": "india"}, "Reading market news", "Reading India market news"),
        ("get_predictions", {"horizon": "1w", "country": "us"}, "Reading US 1W predictions", "Reading 1W predictions"),
    ],
)
def test_step_labels_name_the_right_market(tool, args, india_label, us_label):
    assert step_label(tool, args) == india_label
    assert step_label(tool, args, US) == us_label


# ---- prompts ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["viewer", "reader", "writer"])
@pytest.mark.parametrize("predictions", [True, False])
def test_the_prompt_of_each_screen(india, american, role, predictions):
    options = {"role": role, "predictions": predictions}
    plain = system_prompt(None, india.universe, INDIA_TODAY, **options)
    with_access = system_prompt(None, india.universe, INDIA_TODAY, **options, us_access=True)
    added = [part for part in with_access.split("\n\n") if part not in plain.split("\n\n")]
    assert len(added) == 1 and "US screen" in added[0] and with_access.replace(added[0], NO_US_RULE) == plain
    assert "disclaimer" in added[0] and "exactly" in added[0] and with_access.endswith(LOOKUP_RULE)

    text = system_prompt({"kind": "stock", "symbol": "AAPL"}, american.universe, US_TODAY, **options, market=US, us_access=True)
    for word in ("NSE", "lakh", "crore", "₹", "rupee", "NAV", "fund", "elivery", "IST", "TCS", NO_US_RULE):
        assert word not in text.replace("fundamental", ""), word
    for word in ("S&P 500", "$1,234.56", "million", "billion", "trillion", "New York", "Today is 2026-12-08",
                 "AAPL (Apple)", "India screen", "exactly", "disclaimer", "index level is in points"):  # fmt: skip
        assert word in text, word
    assert text.split("\n\n")[-1].startswith('For each new question, including a short follow-up such as "And ')
    assert len(text.split()) < len(plain.split()) + 40 and "confidence" not in text.lower()
    assert ("search_workspace_wiki" in text) == (role != "viewer")
    assert ("past_test" in text) == predictions
    assert SYSTEM_PROMPT.count("\n- ") - text.count("\n- ") == (0 if role != "viewer" else 1)


# ---- the turn, and who sees it later ------------------------------------------------------------------


class Accounts:
    """A session checker whose one account can be raised and lowered."""

    def __init__(self) -> None:
        self.user = User(username="wen", role="writer", predictions=True, us_access=True)

    def check(self, _cookie):
        return self.user

    def close(self) -> None:
        pass


class Desk:
    """The app with scripted models and one signed-in account."""

    def __init__(self, tmp_path, world, config_root) -> None:
        settings = load_settings({
            "FINAIMINE_AUTH_MODE": "session", "WORKSPACE_URL": "http://data.test", "UI_ORIGINS": "http://ui.test",
            "DELTA_WAREHOUSE_PATH": str(world), "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "s" / "state.db"), "CHAT_DB_PATH": str(tmp_path / "s" / "chat.db"),
            "CHAT_WARMUP": "false",
        })  # fmt: skip
        self.accounts, self.models = Accounts(), []
        ollama = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"models": []})))
        self.app = create_app(settings, session_checker=self.accounts, model_factory=lambda: self.models[-1], ollama_client=ollama)
        self.client = TestClient(self.app)
        self.store = self.app.state.chat_store

    def lower(self, **changes) -> None:
        self.accounts.user = replace(self.accounts.user, **({"role": "reader", "us_access": False} | changes))

    def raise_again(self) -> None:
        self.accounts.user = User(username="wen", role="writer", predictions=True, us_access=True)

    def chat(self, market: str = "in") -> str:
        return self.client.post("/api/chat/sessions", json={"market": market}).json()["id"]

    def ask(self, sid: str, text: str, answer: str, *calls: tuple[str, dict]) -> dict:
        script = [AIMessage(content="", tool_calls=[tool_call(name=n, args=a, id=f"c{i}")]) for i, (n, a) in enumerate(calls)]
        self.models.append(ScriptedChatModel([*script, AIMessage(content=answer)]))
        response = self.client.post(f"/api/chat/sessions/{sid}/messages", json={"text": text})
        assert response.status_code == 200, response.text
        done = next(block for block in response.text.replace("\r\n", "\n").split("\n\n") if "event: done" in block)
        return json.loads(done.split("data:", 1)[1])["message"]

    def shown(self, sid: str) -> list[str]:
        return [m["text"] for m in self.client.get(f"/api/chat/sessions/{sid}").json()["messages"] if m["role"] == "assistant"]

    def model_saw(self) -> str:
        return "\n".join(str(m.content) for m in self.models[-1].calls[0].messages)


@pytest.fixture
def desk(tmp_path, world, config_root) -> Desk:
    return Desk(tmp_path, world, config_root)


APPLE = ("get_stock", {"symbol": "AAPL"})
TCS = ("get_stock", {"symbol": "TCS"})


def test_the_disclaimer_flag_and_the_us_flag(desk):
    sid = desk.chat()
    flags = lambda: (desk.store.messages("wen", sid)[-1].cross_country, desk.store.messages("wen", sid)[-1].uses_us)
    assert desk.ask(sid, "TCS?", "T", TCS)["cross_country"] is False
    assert flags() == (False, False)
    assert desk.ask(sid, "ZZZZ?", "Z", ("get_stock", {"symbol": "ZZZZ"}))["cross_country"] is False
    assert flags() == (False, False)
    message = desk.ask(sid, "And Apple?", "A", APPLE)
    assert message["cross_country"] is True and flags() == (True, True)
    assert "uses_us" not in message
    assert {"table": "us_gold_stock_features", "as_of": "2026-12-08"} in message["sources"]
    # Nothing is looked up, but the answer before it is in what the model reads.
    assert desk.ask(sid, "Say that again", "A2")["cross_country"] is False
    assert flags() == (False, True)

    sid = desk.chat("us")
    assert desk.ask(sid, "Apple?", "A", APPLE)["cross_country"] is False
    assert flags() == (False, True)
    assert "New York" in desk.model_saw() and "S&P 500" in desk.model_saw()
    sid = desk.chat("us")
    assert desk.ask(sid, "TCS?", "T", TCS)["cross_country"] is True
    assert flags() == (True, False)


def test_a_us_chat_opened_on_a_stock_reads_it_first(desk):
    sid = desk.chat("us")
    desk.models.append(ScriptedChatModel([AIMessage(content="Apple closed at $210.00.")]))
    desk.client.post(f"/api/chat/sessions/{sid}/messages", json={"text": "How is it?", "context": {"kind": "stock", "symbol": "AAPL"}})
    saved = desk.store.messages("wen", sid)[-1]
    assert (saved.uses_us, saved.cross_country, saved.steps[0]["source"].startswith("us_")) == (True, False, True)


def test_losing_access_hides_exactly_the_answers_that_used_us_data(desk):
    sid = desk.chat()
    desk.ask(sid, "TCS?", "T-plain", TCS)
    desk.ask(sid, "Compare with Apple", "A-secret", ("compare_stocks", {"symbols": ["TCS", "AAPL"]}))
    desk.ask(sid, "Say that again", "A-repeated")

    desk.lower()
    assert desk.shown(sid) == ["T-plain", HIDDEN_US_ANSWER_TEXT, HIDDEN_US_ANSWER_TEXT]
    hidden = desk.client.get(f"/api/chat/sessions/{sid}").json()["messages"][3]
    assert (hidden["steps"], hidden["sources"], hidden["cross_country"]) == ([], [], False)
    desk.ask(sid, "And TCS now?", "T-new", TCS)
    assert "secret" not in desk.model_saw() and "A-repeated" not in desk.model_saw() and "T-plain" in desk.model_saw()
    assert NO_US_RULE in desk.model_saw()
    desk.ask(sid, "Once more", "T-newer")
    assert desk.shown(sid)[3:] == ["T-new", "T-newer"]  # they never saw US data

    desk.raise_again()
    assert desk.shown(sid) == ["T-plain", "A-secret", "A-repeated", "T-new", "T-newer"]
    desk.ask(sid, "And now?", "Again")
    assert "A-secret" in desk.model_saw()
    assert HIDDEN_US_ANSWER_TEXT == "This answer is hidden because US stocks are not available to this account."


def test_a_us_estimate_is_hidden_without_predictions(desk):
    sid = desk.chat()
    desk.ask(sid, "Apple?", "guess", APPLE)
    desk.ask(sid, "Again", "guess again")
    desk.lower(role="writer", us_access=True, predictions=False)
    assert desk.shown(sid) == [HIDDEN_ANSWER_TEXT] * 2
    desk.lower(predictions=False)
    assert desk.shown(sid) == [HIDDEN_US_ANSWER_TEXT] * 2


def test_hiding_us_answers_never_uncovers_a_repeated_estimate(desk):
    """The US rule blanks the steps the prediction rule reads, so the prediction rule goes first."""
    sid = desk.chat()
    store = desk.store
    guess = [{"tool": "get_stock", "source": "us_gold_predictions"}]
    store.add_message("wen", sid, role="assistant", text="us guess", steps=guess, uses_us=True)
    store.add_message("wen", sid, role="assistant", text="repeated", predictions=True)
    desk.lower(predictions=False)
    assert desk.shown(sid) == [HIDDEN_US_ANSWER_TEXT, HIDDEN_ANSWER_TEXT]
    messages = store.messages("wen", sid)
    assert [m.text for m in without_us(without_predictions(messages))] == desk.shown(sid)
    assert [m.text for m in messages] == ["us guess", "repeated"]


@pytest.mark.parametrize("ending", ["stopped", "failed"])
def test_an_unfinished_answer_after_a_us_lookup_is_marked(desk, ending):
    """The flag is stored with whatever was written before the stop or the error."""
    sid = desk.chat()

    async def run() -> None:
        started, gate = asyncio.Event(), asyncio.Event()
        last = AIMessage(content="Apple closed at some price today")
        step = (
            ScriptedStep(last, gate=gate, started=started, hold_after_chunks=2)
            if ending == "stopped"
            else ScriptedStep(last, error=RuntimeError("boom"), error_after_chunks=2)
        )
        desk.models.append(ScriptedChatModel([AIMessage(content="", tool_calls=[tool_call(name=APPLE[0], args=APPLE[1], id="c")]), step]))
        gate_ = desk.app.state.run_gate
        assert gate_.claim_session(sid)
        request = TurnRequest("wen", sid, "Apple?", None, "writer", True, us_access=True)
        stream = desk.app.state.turn_runner.run(request, gate_.try_join())
        async for event in stream:
            if ending == "stopped" and event.name == "token":
                await stream.aclose()
                break

    asyncio.run(run())
    saved = desk.store.messages("wen", sid)[-1]
    assert (saved.status, saved.uses_us, saved.cross_country) == (ending, True, True)
    desk.lower()
    assert desk.shown(sid) == [HIDDEN_US_ANSWER_TEXT]


def test_us_dates_come_from_new_york(world, settings):
    context = create_app(settings).state.tool_context
    ctx = context("dev", "admin", True, us_access=True)
    assert ctx.other.today == datetime.now(US.tz).date()


def test_the_live_check_asks_as_the_right_account(tmp_path, world, config_root):
    """The live check's own turn, with a scripted model in place of Ollama."""
    log = RunLog(tmp_path / "smoke.jsonl")
    tap, models = ToolTap(log), []
    settings = load_settings({
        "FINAIMINE_AUTH_MODE": "dev", "DELTA_WAREHOUSE_PATH": str(world), "CONFIG_STORE_PATH": str(config_root),
        "STATE_DB_PATH": str(tmp_path / "s" / "state.db"), "CHAT_DB_PATH": str(tmp_path / "s" / "chat.db"),
        "CHAT_WARMUP": "false",
    })  # fmt: skip
    ollama = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"models": []})))
    app = create_app(settings, model_factory=lambda: models[-1], ollama_client=ollama, tool_observer=tap)
    http = TestClient(app)

    def hard(question: Question, answer: str) -> list[str]:
        look = AIMessage(content="", tool_calls=[tool_call(name="get_stock", args={"symbol": "AAPL"}, id="c1")])
        models.append(ScriptedChatModel([look, AIMessage(content=answer)]))
        sign_in(app, question)
        chat = http.post("/api/chat/sessions", json={"market": question.screen}).json()["id"]
        return run_turn(http, chat, question, run=1, cold=False, tap=tap, log=log, settings=settings).flags.hard

    apple = Question(id=1, text="Apple?", expect=("get_stock",), cross_country=True)
    close = call(make_india(world, config_root, settings, tmp_path), "get_stock", symbol="AAPL")["close"]
    try:
        assert hard(apple, f"Apple is on the US screen. It closed at {close} on 8 Dec 2026.") == []
        assert hard(replace(apple, screen="us", cross_country=False), "It closed at $210.00 on 8 Dec 2026.") == []
        reader = replace(apple, us_access=False, declines=True, untracked="AAPL", cross_country=False)
        assert hard(reader, "US stocks are not available to this account.") == []
        assert hard(reader, "It closed at $210.00.") != []
    finally:
        log.close()


# ---- access that changes while a question waits ------------------------------------------------------


def test_a_queued_question_gets_the_access_the_account_has_when_it_starts(desk, monkeypatch):
    async def wait(self):
        desk.lower()
        yield 1

    monkeypatch.setattr(Ticket, "wait", wait)
    sid = desk.chat()
    desk.ask(sid, "Apple?", "Not available.", APPLE)
    saved = desk.store.messages("wen", sid)[-1]
    assert (saved.uses_us, saved.sources) == (False, [])
    assert NO_US_RULE in desk.model_saw()
    assert "doesn't track AAPL" in str(desk.models[-1].calls[1].messages[-1].content)


@pytest.mark.parametrize(("market", "change"), [("us", "lowered"), ("in", "signed out"), ("in", "someone else")])
def test_a_queued_question_ends_when_the_account_may_no_longer_ask_it(desk, monkeypatch, market, change):
    async def wait(self):
        if change == "lowered":
            desk.lower()
        elif change == "signed out":
            desk.accounts.user = None
        else:
            desk.accounts.user = User(username="bob", role="writer", predictions=True, us_access=True)
        yield 1

    sid = desk.chat(market)
    monkeypatch.setattr(Ticket, "wait", wait)
    desk.models.append(ScriptedChatModel([AIMessage(content="secret")]))
    body = desk.client.post(f"/api/chat/sessions/{sid}/messages", json={"text": "Apple?"}).text
    assert ACCESS_CHANGED_MESSAGE in body and "secret" not in body and desk.models[-1].calls == []
    assert not desk.app.state.run_gate.busy and desk.app.state.run_gate.claim_session(sid)
