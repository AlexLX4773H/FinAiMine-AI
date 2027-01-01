import ast
from dataclasses import replace
import hashlib
import json
from datetime import date
from pathlib import Path

import httpx
import pytest

import api.routes_chat as routes_chat
import agent.tools as tools_mod
from agent.countries import dumps
from agent.tools import (
    MAX_TOOL_OUTPUT_CHARS,
    ToolContext,
    _shown_estimate,
    make_tools,
    result_provenance,
    step_label,
)
from api.schemas import ModelOut
from config.settings import load_settings
from core.calc import rupees_text
from core.funds import build_fund_detail, build_funds_response
from core.market import build_market_overview
from core.state_store import StateStore
from core.stock_rows import build_detail, build_stocks_response
from core.universe import load_universe
from core.warehouse import Warehouse
from tests.factories import (
    NEWS_SCHEMA,
    _write,
    make_news_rows,
)
from tests.test_stocks import custom_world

TODAY = date(2026, 12, 9)
READER_TOOLS_SHA256 = "55b0c56deb61c01901ebd3d0997f77e034a1bb67d6be91ddeef8cd82b0f33f04"
FORBIDDEN_PREDICTION_TERMS = (
    "predicted_return",
    "implied_close",
    "beats_baseline",
    "baseline_return",
    "direction_accuracy",
    "gold_predictions",
    "gold_prediction_guesses",
    "gold_prediction_outcomes",
    "gold_prediction_backtests",
    "past_test",
    "always guessing up",
    "get_predictions",
    '"forecasts"',
)


def _by_name(ctx: ToolContext) -> dict:
    return {t.name: t for t in make_tools(ctx)}


def _call(ctx: ToolContext, name: str, args: dict | None = None) -> tuple[str, dict]:
    tool = _by_name(ctx)[name]
    raw = tool.invoke(args or {})
    return raw, json.loads(raw)


def test_make_tools_names_and_order(ctx):
    names = [t.name for t in make_tools(ctx)]
    assert names == [
        "find_securities",
        "get_stock",
        "get_price_history",
        "compare_stocks",
        "screen_stocks",
        "get_market_overview",
        "get_predictions",
        "get_news",
        "get_funds",
        "get_my_watchlist",
        "search_workspace_wiki",
    ]


def test_every_tool_result_has_source_and_as_of(ctx):
    ctx.state_store.put(
        "alice",
        "watchlist",
        {"items": [{"kind": "stock", "id": "RELIANCE"}, {"kind": "fund", "id": "120716"}]},
        0,
    )
    invocations = [
        ("find_securities", {"query": "rel"}),
        ("get_stock", {"symbol": "RELIANCE"}),
        ("get_price_history", {"symbol": "RELIANCE", "period": "1y"}),
        ("compare_stocks", {"symbols": ["RELIANCE", "TCS"]}),
        ("screen_stocks", {"sort_by": "ret_1d_pct", "order": "desc"}),
        ("get_market_overview", {}),
        ("get_predictions", {"symbol": "RELIANCE"}),
        ("get_news", {"symbols": ["RELIANCE"]}),
        ("get_funds", {}),
        ("get_my_watchlist", {}),
        ("search_workspace_wiki", {"query": "source catalogue"}),
    ]
    for name, args in invocations:
        raw, data = _call(ctx, name, args)
        assert isinstance(data, dict), name
        assert "source" in data and data["source"], name
        assert "as_of" in data, name
        assert result_provenance(raw) == (data["source"], data["as_of"])

    assert result_provenance("not json") == (None, None)
    assert result_provenance("[1, 2, 3]") == (None, None)
    assert result_provenance('{"error": "missing", "source": null, "as_of": null}') == (None, None)


def test_a_search_that_finds_one_stock_returns_its_details(ctx):
    raw, _ = _call(ctx, "find_securities", {"query": "Reliance Industries"})
    assert raw == _call(ctx, "get_stock", {"symbol": "RELIANCE"})[0]

    _, several = _call(ctx, "find_securities", {"query": "nifty"})
    assert "get_stock" in several["note"] and several["results"]
    _, none = _call(ctx, "find_securities", {"query": "zzzz"})
    assert none["results"] == [] and "note" not in none


def test_get_stock_matches_the_stock_page(ctx):
    detail = build_detail(ctx.warehouse, ctx.universe, ctx.settings, "RELIANCE")
    assert detail is not None
    row = next(
        r for r in build_stocks_response(ctx.warehouse, ctx.universe, ctx.settings).stocks if r.symbol == "RELIANCE"
    )
    _, data = _call(ctx, "get_stock", {"symbol": "reliance.ns"})

    assert detail.fundamentals is not None
    fundamentals = detail.fundamentals.model_dump()
    fundamentals.update({key: rupees_text(fundamentals[key]) for key in ("market_cap", "revenue", "net_income")})
    assert fundamentals["market_cap"] == "₹19,80,000 crore"

    expected = {
        "source": f"{detail.source},gold_prediction_guesses",
        "as_of": detail.as_of,
        "symbol": detail.symbol,
        "ticker": detail.ticker,
        "name": detail.name,
        "date": detail.quote.date,
        "close": detail.quote.close,
        "change": "₹36.25",
        "ret_1d_pct": detail.quote.change_pct,
        "excess_1d_pts": detail.quote.excess_1d_pts,
        "prev_close": detail.quote.prev_close,
        "open": detail.quote.open,
        "high": detail.quote.high,
        "low": detail.quote.low,
        "volume": detail.quote.volume,
        "delivery_qty": detail.quote.delivery_qty,
        "delivery_pct": detail.quote.delivery_pct,
        "delivery_avg_20_pct": detail.quote.delivery_avg_20_pct,
        "delivery_spike": detail.quote.delivery_spike,
        "week_52_high": detail.quote.week_52_high,
        "week_52_low": detail.quote.week_52_low,
        "pos_52w": detail.quote.pos_52w,
        "rsi_14": detail.technicals.rsi_14,
        "macd": detail.technicals.macd,
        "macd_signal": detail.technicals.macd_signal,
        "macd_hist": detail.technicals.macd_hist,
        "sma_20": detail.technicals.sma_20,
        "sma_50": detail.technicals.sma_50,
        "sma_200": detail.technicals.sma_200,
        "atr_14": detail.technicals.atr_14,
        "model": detail.model.model_dump() if detail.model is not None else None,
        "fundamentals": fundamentals,
        "ret_1w_pct": row.ret_1w_pct,
        "ret_1m_pct": row.ret_1m_pct,
        "ret_1y_pct": row.ret_1y_pct,
        "excess_1m_pts": row.excess_1m_pts,
        "volatility_20d_pct": row.volatility_20d_pct,
        "above_sma_200": row.above_sma_200,
        "sentiment_7d": row.sentiment_7d.model_dump(),
    }
    for key, value in json.loads(dumps(expected)).items():  # percentages as they are shown
        assert data[key] == value, f"mismatch on {key}"

    # Verify a stock with missing fundamentals/indicators also matches
    tcs_detail = build_detail(ctx.warehouse, ctx.universe, ctx.settings, "TCS")
    assert tcs_detail is not None
    _, tcs_data = _call(ctx, "get_stock", {"symbol": "TCS"})
    assert tcs_data["fundamentals"] is None and tcs_data["rsi_14"] is None
    assert tcs_data["model"] == json.loads(dumps(tcs_detail.model.model_dump()))


def test_a_move_says_its_unit_and_percentages_are_short(ctx):
    """The model wrote ₹0.30 as 0.3%, and 0.0561 as 0.56%."""
    _, data = _call(ctx, "get_stock", {"symbol": "RELIANCE"})
    assert data["change"] == "₹36.25"
    _, rows = _call(ctx, "screen_stocks", {})
    assert {row["symbol"]: row["change"] for row in rows["stocks"]}["RELIANCE"] == "₹36.25"
    _, overview = _call(ctx, "get_market_overview", {})
    assert overview["nifty"]["change"] == "100.00 points"
    assert json.loads(dumps({"ret_1d_pct": 0.0561, "rows": [{"excess_pts": -0.0244, "rsi_14": 40.4512}], "x_pct": -0.001})) == {
        "ret_1d_pct": 0.06, "rows": [{"excess_pts": -0.02, "rsi_14": 40.4512}], "x_pct": 0.0,
    }


def test_an_index_level_says_it_is_in_points(ctx):
    """The model wrote a bare 25275.5 as ₹25,275.5."""
    _, overview = _call(ctx, "get_market_overview", {})
    assert overview["nifty"]["close"] == "20,100.00 points"
    _, found = _call(ctx, "find_securities", {"query": "nifty"})
    assert found["results"][0]["last"] == "20,100.00 points"
    _, history = _call(ctx, "get_price_history", {"symbol": "nifty50", "period": "1y"})
    levels = [history["start_close"], history["end_close"], history["high"]["close"], history["low"]["close"]]
    levels += [point["close"] for point in history["points"]]
    assert all(level.endswith(" points") for level in levels)
    _, stock = _call(ctx, "get_price_history", {"symbol": "RELIANCE", "period": "1y"})
    assert stock["points"][-1]["close"] == stock["end_close"] == 2936.25


def test_missing_value_is_null_not_zero(ctx):
    _, infy = _call(ctx, "get_stock", {"symbol": "INFY"})
    assert infy["close"] is None
    assert infy["change"] is None
    assert infy["ret_1d_pct"] is None
    assert infy["ret_1w_pct"] is None
    assert infy["ret_1m_pct"] is None
    assert infy["ret_1y_pct"] is None
    assert infy["date"] is None
    assert infy["rsi_14"] is None
    assert infy["above_sma_200"] is None
    assert infy["fundamentals"] is None
    assert infy["model"] is None

    _, hdfc = _call(ctx, "get_stock", {"symbol": "HDFCBANK"})
    assert hdfc["close"] is None and hdfc["ret_1d_pct"] is None and hdfc["delivery_spike"] is False


def test_untracked_symbol_is_a_tool_answer_not_an_exception(ctx):
    for raw_input, expected_x in [("AAPL", "AAPL"), ("reliance industries", "RELIANCE INDUSTRIES"), ("WIPRO", "WIPRO")]:
        raw, data = _call(ctx, "get_stock", {"symbol": raw_input})
        assert data == {"error": f"FinAiMine doesn't track {expected_x}.", "source": None, "as_of": None}
        assert result_provenance(raw) == (None, None)

        _, hist = _call(ctx, "get_price_history", {"symbol": raw_input, "period": "1y"})
        assert hist == {"error": f"FinAiMine doesn't track {expected_x}.", "source": None, "as_of": None}

    _, fund_err = _call(ctx, "get_funds", {"codes": ["999999"]})
    assert fund_err == {"error": "FinAiMine doesn't track 999999.", "source": None, "as_of": None}


def test_price_history_ytd_and_1y_windows(ctx):
    _, ytd = _call(ctx, "get_price_history", {"symbol": "RELIANCE", "period": "ytd"})
    assert ytd["symbol"] == "RELIANCE"
    assert ytd["period"] == "ytd"
    assert ytd["from"] == "2026-01-01"
    assert ytd["to"] == "2026-12-09"
    assert ytd["start_close"] == 2000.0
    assert ytd["end_close"] == 2936.25
    assert ytd["return_pct"] == round((2936.25 / 2000.0 - 1) * 100, 2)
    assert ytd["nifty_return_pct"] == 0.5
    assert ytd["excess_pts"] == round((2936.25 / 2000.0 - 1) * 100 - 0.5, 2)
    assert ytd["high"] == {"close": 2936.25, "date": "2026-12-09"}
    assert ytd["low"] == {"close": 2000.0, "date": "2026-01-01"}
    assert ytd["max_drawdown_pct"] == 0.0
    assert len(ytd["points"]) <= 24
    assert ytd["points"][0] == {"date": "2026-01-01", "close": 2000.0}
    assert ytd["points"][-1] == {"date": "2026-12-09", "close": 2936.25}

    _, one_y = _call(ctx, "get_price_history", {"symbol": "RELIANCE", "period": "1y"})
    assert one_y["from"] == "2025-12-09"
    assert one_y["to"] == "2026-12-09"
    assert one_y["start_close"] == 1600.0
    assert one_y["end_close"] == 2936.25
    assert one_y["return_pct"] == round((2936.25 / 1600.0 - 1) * 100, 2)
    assert one_y["nifty_return_pct"] == 0.5
    assert one_y["excess_pts"] == round((2936.25 / 1600.0 - 1) * 100 - 0.5, 2)
    assert len(one_y["points"]) <= 24
    assert one_y["points"][0] == {"date": "2025-12-09", "close": 1600.0}
    assert one_y["points"][-1] == {"date": "2026-12-09", "close": 2936.25}

    _, nifty_1y = _call(ctx, "get_price_history", {"symbol": "nifty50", "period": "1y"})
    assert nifty_1y["symbol"] == "nifty50"
    assert nifty_1y["start_close"] == "20,000.00 points" and nifty_1y["end_close"] == "20,100.00 points"
    assert nifty_1y["return_pct"] == 0.5

    # History starts 2023-09-01, so 5y and 10y windows cannot be satisfied -> null return
    _, five_y = _call(ctx, "get_price_history", {"symbol": "RELIANCE", "period": "5y"})
    assert five_y["return_pct"] is None and five_y["excess_pts"] is None
    _, ten_y = _call(ctx, "get_price_history", {"symbol": "RELIANCE", "period": "10y"})
    assert ten_y["period"] == "10y" and ten_y["return_pct"] is None and ten_y["excess_pts"] is None
    assert "does not cover the full 10y window" in ten_y["note"]


def test_price_history_ytd_uses_last_session_on_or_before_jan_1_and_drawdown(tmp_path):
    features = [
        {"ticker": "^NSEI", "date": "2022-12-30", "close": 18000.0},
        {"ticker": "^NSEI", "date": "2023-01-02", "close": 18180.0},
        {"ticker": "^NSEI", "date": "2023-06-15", "close": 18900.0},
        {"ticker": "RELIANCE.NS", "date": "2022-12-30", "close": 100.0},
        {"ticker": "RELIANCE.NS", "date": "2023-01-02", "close": 120.0},
        {"ticker": "RELIANCE.NS", "date": "2023-03-15", "close": 90.0},
        {"ticker": "RELIANCE.NS", "date": "2023-06-15", "close": 110.0},
    ]
    settings, wh, uni = custom_world(tmp_path, ["RELIANCE.NS"], features)
    store = StateStore(tmp_path / "state.db")
    local_ctx = ToolContext(
        warehouse=wh,
        universe=uni,
        settings=settings,
        state_store=store,
        username="alice",
        today=date(2023, 6, 15),
        role="reader",
        predictions=True,
    )
    _, ytd = _call(local_ctx, "get_price_history", {"symbol": "RELIANCE", "period": "ytd"})
    assert ytd["from"] == "2022-12-30"
    assert ytd["start_close"] == 100.0
    assert ytd["end_close"] == 110.0
    assert ytd["return_pct"] == 10.0
    assert ytd["nifty_return_pct"] == 5.0
    assert ytd["excess_pts"] == 5.0
    assert ytd["max_drawdown_pct"] == -25.0  # 120 -> 90


def test_screen_excludes_nulls_from_the_sort(ctx):
    _, desc = _call(ctx, "screen_stocks", {"sort_by": "ret_1d_pct", "order": "desc"})
    assert [s["symbol"] for s in desc["stocks"]] == ["RELIANCE", "TCS"]
    assert desc["excluded_missing"] == 2

    _, asc = _call(ctx, "screen_stocks", {"sort_by": "ret_1d_pct", "order": "asc"})
    assert [s["symbol"] for s in asc["stocks"]] == ["TCS", "RELIANCE"]
    assert asc["excluded_missing"] == 2

    _, by_rsi = _call(ctx, "screen_stocks", {"sort_by": "rsi_14", "order": "desc"})
    assert [s["symbol"] for s in by_rsi["stocks"]] == ["RELIANCE"]
    assert by_rsi["excluded_missing"] == 3


def test_no_dollar_no_confidence_no_us_defaults(ctx):
    source_text = Path(tools_mod.__file__).read_text(encoding="utf-8")
    assert "$" not in source_text
    assert "confidence" not in source_text.lower()
    assert "yfinance" not in source_text.lower()
    assert "AAPL" not in source_text and "MSFT" not in source_text

    ctx.state_store.put("alice", "watchlist", {"items": [{"kind": "stock", "id": "RELIANCE"}]}, 0)
    outputs = [
        _call(ctx, "find_securities", {"query": "rel"})[0],
        _call(ctx, "get_stock", {"symbol": "RELIANCE"})[0],
        _call(ctx, "get_price_history", {"symbol": "RELIANCE", "period": "1y"})[0],
        _call(ctx, "compare_stocks", {"symbols": ["RELIANCE", "TCS"]})[0],
        _call(ctx, "screen_stocks", {"sort_by": "ret_1d_pct"})[0],
        _call(ctx, "get_market_overview", {})[0],
        _call(ctx, "get_news", {"symbols": ["RELIANCE"]})[0],
        _call(ctx, "get_funds", {})[0],
        _call(ctx, "get_my_watchlist", {})[0],
    ]
    for raw in outputs:
        assert "$" not in raw
        assert "confidence" not in raw.lower()
        assert "yfinance" not in raw.lower()
        assert "AAPL" not in raw and "MSFT" not in raw

    # Untracked errors may name the caller's symbol, but still carry no $, confidence, yfinance, or MSFT.
    for bad in ("AAPL", "reliance industries"):
        err_raw = _call(ctx, "get_stock", {"symbol": bad})[0]
        assert "$" not in err_raw
        assert "confidence" not in err_raw.lower()
        assert "yfinance" not in err_raw.lower()
        assert "MSFT" not in err_raw


def test_watchlist_tool_reads_only_this_user(ctx):
    ctx.state_store.put(
        "alice",
        "watchlist",
        {
            "items": [
                {"kind": "stock", "id": "RELIANCE"},
                {"kind": "fund", "id": "120716"},
                {"kind": "stock", "id": "WIPRO"},
                {"kind": "fund", "id": "100000"},
            ]
        },
        0,
    )
    _, alice_wl = _call(ctx, "get_my_watchlist")
    assert alice_wl["items"] == [
        {"kind": "stock", "id": "RELIANCE", "name": "Reliance Industries"},
        {"kind": "fund", "id": "120716", "name": "UTI Nifty 50 Index Fund - Direct Growth"},
        {"kind": "stock", "id": "WIPRO", "name": None},
        {"kind": "fund", "id": "100000", "name": None},
    ]

    bob_ctx = ToolContext(
        warehouse=ctx.warehouse,
        universe=ctx.universe,
        settings=ctx.settings,
        state_store=ctx.state_store,
        username="bob",
        today=ctx.today,
        role="reader",
        predictions=True,
    )
    _, bob_wl = _call(bob_ctx, "get_my_watchlist")
    assert bob_wl["items"] == []
    assert bob_wl["note"] == "No watchlist saved yet."


@pytest.mark.parametrize(
    "bad_value",
    [
        "not-a-dict",
        123,
        [],
        {},
        {"items": "not-a-list"},
        {"items": ["bad-item", {"kind": "other", "id": "X"}, {"kind": "stock", "id": 99}]},
    ],
)
def test_watchlist_tool_survives_a_malformed_value(ctx, tmp_path, bad_value):
    store = StateStore(tmp_path / "malformed.db")
    store.put("alice", "watchlist", bad_value, 0)
    bad_ctx = ToolContext(
        warehouse=ctx.warehouse,
        universe=ctx.universe,
        settings=ctx.settings,
        state_store=store,
        username="alice",
        today=ctx.today,
        role="reader",
        predictions=True,
    )
    _, data = _call(bad_ctx, "get_my_watchlist")
    assert data["items"] == []
    assert data["note"] == "No watchlist saved yet."


def _bulk_news_ctx(wh_root, config_root, tmp_path, *, headline_pad: int) -> ToolContext:
    _write(wh_root, "silver_news", make_news_rows(200, headline_pad=headline_pad), NEWS_SCHEMA, ["ticker"])
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "dev",
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
            "CHAT_DB_PATH": str(tmp_path / "chat.db"),
            "CHAT_WARMUP": "false",
        }
    )
    wh = Warehouse(wh_root)
    uni = load_universe(config_root, wh)
    store = StateStore(tmp_path / "user_state.db")
    return ToolContext(
        warehouse=wh,
        universe=uni,
        settings=settings,
        state_store=store,
        username="alice",
        today=TODAY,
        role="reader",
        predictions=True,
    )


def test_output_is_capped_and_marked_truncated(wh_root, config_root, tmp_path):
    news_ctx = _bulk_news_ctx(wh_root, config_root, tmp_path, headline_pad=14)
    raw, data = _call(news_ctx, "get_news", {"days": 30, "limit": 10})
    assert len(raw) <= MAX_TOOL_OUTPUT_CHARS
    assert data["truncated"] is True
    assert data["total"] == 200
    assert 0 < len(data["items"]) < 10  # items were dropped by the 6000-character cap


def test_get_news_clamps_limit_to_10(wh_root, config_root, tmp_path):
    news_ctx = _bulk_news_ctx(wh_root, config_root, tmp_path, headline_pad=0)
    raw, data = _call(news_ctx, "get_news", {"days": 30, "limit": 200})
    assert len(raw) <= MAX_TOOL_OUTPUT_CHARS
    assert data["truncated"] is True
    assert data["total"] == 200
    assert len(data["items"]) == 10


def test_step_label_copy():
    assert step_label("get_stock", {"symbol": "reliance"}) == "Reading RELIANCE"
    assert step_label("get_price_history", {"symbol": "TCS", "period": "1y"}) == "Reading TCS prices, 1 year"
    assert step_label("get_price_history", {"symbol": "RELIANCE", "period": "ytd"}) == "Reading RELIANCE prices, year to date"
    assert step_label("get_price_history", {"symbol": "nifty50", "period": "6m"}) == "Reading NIFTY 50 prices, 6 months"
    assert step_label("get_price_history", {"symbol": "TCS", "period": "10y"}) == "Reading TCS prices, 10 years"
    assert step_label("find_securities", {"query": "hdfc"}) == 'Looking up "hdfc"'
    assert step_label("compare_stocks", {"symbols": ["reliance", "tcs"]}) == "Comparing RELIANCE, TCS"
    assert step_label("screen_stocks", {"sort_by": "ret_1d_pct"}) == "Screening the Nifty 50"
    assert step_label("get_market_overview", {}) == "Reading the market overview"
    assert step_label("get_news", {"symbols": ["reliance"]}) == "Reading news for RELIANCE"
    assert step_label("get_funds", {}) == "Reading funds"
    assert step_label("get_my_watchlist", {}) == "Reading your watchlist"


def test_compare_overview_funds_and_search_match_builders(ctx):
    _, cmp_data = _call(ctx, "compare_stocks", {"symbols": ["RELIANCE", "TCS"]})
    assert [s["symbol"] for s in cmp_data["stocks"]] == ["RELIANCE", "TCS"]
    assert all("baseline_return_pct" in s["model"] and "beats_baseline" in s["model"] for s in cmp_data["stocks"])

    ov = build_market_overview(ctx.warehouse, ctx.universe, ctx.settings)
    _, ov_data = _call(ctx, "get_market_overview")
    assert ov_data["as_of"] == ov.as_of
    assert ov_data["breadth"] == ov.breadth.model_dump()
    assert ov_data["nifty"]["close"] == f"{ov.nifty.close:,.2f} points"
    assert all(
        "baseline_return_pct" in item and "beats_baseline" in item
        for item in ov_data["model"]["top_up"] + ov_data["model"]["top_down"]
    )

    funds_resp = build_funds_response(ctx.warehouse, ctx.universe)
    _, funds_data = _call(ctx, "get_funds")
    assert funds_data["as_of"] == funds_resp.as_of
    assert [f["code"] for f in funds_data["funds"]] == [f.code for f in funds_resp.funds]
    detail_120716 = build_fund_detail(ctx.warehouse, ctx.universe, "120716")
    assert detail_120716 is not None
    assert next(f for f in funds_data["funds"] if f["code"] == "120716")["nav"] == detail_120716.fund.nav

    _, search_data = _call(ctx, "find_securities", {"query": "nifty"})
    assert search_data["results"][0]["id"] == "nifty50"
    assert search_data["source"] and search_data["as_of"]


def test_no_inline_imports_in_tools():
    for module in (tools_mod, routes_chat):
        source = Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        top_ids = {id(node) for node in tree.body}
        nested_imports = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom)) and id(node) not in top_ids
        ]
        assert nested_imports == [], module.__name__


def test_price_history_null_latest_close_and_empty_history(ctx):
    _, infy = _call(ctx, "get_price_history", {"symbol": "INFY", "period": "1y"})
    assert infy["end_close"] is None
    assert infy["return_pct"] is None
    assert infy["excess_pts"] is None
    assert infy["points"][-1] == {"date": "2026-12-09", "close": None}

    _, hdfc = _call(ctx, "get_price_history", {"symbol": "HDFCBANK", "period": "1y"})
    assert hdfc["from"] is None and hdfc["to"] is None
    assert hdfc["end_close"] is None and hdfc["return_pct"] is None
    assert hdfc["high"] is None and hdfc["low"] is None and hdfc["max_drawdown_pct"] is None
    assert hdfc["points"] == []


def test_screen_filters_and_compare_and_news_and_funds_edge_cases(ctx):
    _, spikes = _call(
        ctx,
        "screen_stocks",
        {"sort_by": "ret_1d_pct", "delivery_spike": True, "rsi_min": 60.0, "rsi_max": 70.0, "above_sma_200": True},
    )
    assert [s["symbol"] for s in spikes["stocks"]] == ["RELIANCE"]

    _, mixed_cmp = _call(ctx, "compare_stocks", {"symbols": ["RELIANCE", "AAPL", "TCS"]})
    assert [s["symbol"] for s in mixed_cmp["stocks"]] == ["RELIANCE", "TCS"]
    assert mixed_cmp["not_tracked"] == ["AAPL"]

    _, short_cmp = _call(ctx, "compare_stocks", {"symbols": ["RELIANCE"]})
    assert "error" in short_cmp and short_cmp["source"] is None

    _, news_bear = _call(ctx, "get_news", {"symbols": ["RELIANCE", "AAPL"], "sentiment": "bearish", "days": 7})
    assert news_bear["total"] == 1
    assert news_bear["not_tracked"] == ["AAPL"]
    assert news_bear["items"][0]["sentiment_label"] == "bearish"

    _, news_err = _call(ctx, "get_news", {"symbols": ["AAPL"]})
    assert news_err == {"error": "FinAiMine doesn't track AAPL.", "source": None, "as_of": None}

    _, one_fund = _call(ctx, "get_funds", {"codes": [" 120716 ", "100000"]})
    assert [f["code"] for f in one_fund["funds"]] == ["120716"]
    assert one_fund["not_tracked"] == ["100000"]

    assert step_label("get_news", {}) == "Reading market news"
    assert step_label("get_funds", {"codes": ["120716"]}) == "Reading funds (120716)"
    assert step_label("unknown_tool", {}) == "Running unknown_tool"


def test_market_overview_omits_top_estimate_when_model_is_missing(ctx, monkeypatch):
    real_build_detail = tools_mod.build_detail

    def detail_without_model(wh, uni, settings, symbol):
        detail = real_build_detail(wh, uni, settings, symbol)
        if symbol == "RELIANCE" and detail is not None:
            return detail.model_copy(update={"model": None})
        if symbol == "TCS":
            return None
        return detail

    monkeypatch.setattr(tools_mod, "build_detail", detail_without_model)
    _, ov_data = _call(ctx, "get_market_overview")
    assert ov_data["model"]["top_up"] == []
    assert ov_data["model"]["top_down"] == []


def test_session_watchlist_uses_data_and_never_falls_back_to_stale_preferences(ctx, monkeypatch):
    session_settings = replace(ctx.settings, auth_mode="session", workspace_url="http://workspace.test:8090")
    ctx = replace(ctx, settings=session_settings, session_cookie="private-cookie")
    assert "private-cookie" not in repr(ctx)
    ctx.state_store.put("alice", "watchlist", {"items": [{"kind": "stock", "id": "WIPRO"}]}, 0)

    def read(url, **kwargs):
        assert url == f"{ctx.settings.workspace_url}/api/me/state/watchlist"
        assert kwargs["cookies"] == {"finaimine_ui_session": "private-cookie"}
        assert kwargs["headers"] == {"X-FinAiMine-Session-Scope": "ui"}
        assert kwargs["follow_redirects"] is False
        return httpx.Response(200, request=httpx.Request("GET", "http://data"),
                              json={"value": {"items": [{"kind": "stock", "id": "RELIANCE"}]}})

    monkeypatch.setattr(httpx, "get", read)
    assert _call(ctx, "get_my_watchlist")[1]["items"][0]["id"] == "RELIANCE"

    def redirect(*args, **kwargs):
        return httpx.Response(302, request=httpx.Request("GET", "http://data"), headers={"Location": "/login"})

    monkeypatch.setattr(httpx, "get", redirect)
    assert "error" in _call(ctx, "get_my_watchlist")[1]

    def offline(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", offline)
    assert "error" in _call(ctx, "get_my_watchlist")[1]

    # Missing session cookie in session mode must fail closed, never fall back to local state_store.
    no_cookie_ctx = replace(ctx, session_cookie=None)
    assert "error" in _call(no_cookie_ctx, "get_my_watchlist")[1]


def test_tool_context_requires_role_and_predictions(ctx):
    with pytest.raises(TypeError):
        ToolContext(
            warehouse=ctx.warehouse,
            universe=ctx.universe,
            settings=ctx.settings,
            state_store=ctx.state_store,
            username="alice",
            today=TODAY,
        )  # type: ignore[call-arg]


@pytest.mark.parametrize("role", ["reader", "writer", "contributor", "admin"])
def test_reader_and_above_tools_match_the_saved_schema(ctx, role):
    tools = make_tools(replace(ctx, role=role, predictions=True))
    payload = json.dumps(
        [
            {
                "name": t.name,
                "description": t.description,
                "args_schema": t.args_schema.model_json_schema() if t.args_schema else None,
            }
            for t in tools
        ],
        sort_keys=True,
        ensure_ascii=False,
    )
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == READER_TOOLS_SHA256, role


def _assert_no_model_key(value: object, tool_name: str) -> None:
    if isinstance(value, dict):
        assert "model" not in value, f"Found 'model' key in {tool_name}"
        for item in value.values():
            _assert_no_model_key(item, tool_name)
    elif isinstance(value, list):
        for item in value:
            _assert_no_model_key(item, tool_name)


def test_viewer_runs_every_registered_tool_without_predictions_or_wiki(ctx):
    ctx.state_store.put(
        "alice",
        "watchlist",
        {"items": [{"kind": "stock", "id": "RELIANCE"}, {"kind": "fund", "id": "120716"}]},
        0,
    )
    invocations = {
        "find_securities": {"query": "rel"},
        "get_stock": {"symbol": "RELIANCE"},
        "get_price_history": {"symbol": "RELIANCE", "period": "1y"},
        "compare_stocks": {"symbols": ["RELIANCE", "TCS"]},
        "screen_stocks": {"sort_by": "ret_1d_pct", "order": "desc"},
        "get_market_overview": {},
        "get_news": {"symbols": ["RELIANCE"]},
        "get_funds": {},
        "get_my_watchlist": {},
    }

    # Viewer without predictions: no wiki tool, no model estimate in descriptions, no prediction fields in outputs.
    viewer_ctx = replace(ctx, role="viewer", predictions=False)
    viewer_tools = make_tools(viewer_ctx)
    viewer_names = [t.name for t in viewer_tools]
    assert "search_workspace_wiki" not in viewer_names
    assert "get_predictions" not in viewer_names
    assert set(viewer_names) == set(invocations)
    for t in viewer_tools:
        desc = t.description.lower()
        assert "model estimate" not in desc, t.name
        assert "model summary" not in desc, t.name
        assert "prediction" not in desc, t.name
        assert "wiki" not in desc, t.name

    viewer_raw_outputs: list[str] = []
    for t in viewer_tools:
        raw = t.invoke(invocations[t.name])
        viewer_raw_outputs.append(raw)
        data = json.loads(raw)
        _assert_no_model_key(data, t.name)
        assert "forecasts" not in data, t.name
        src, _ = result_provenance(raw)
        assert src is None or "gold_prediction" not in src, t.name
    # Also exercise get_stock on TCS (negative beating prediction in fixture).
    tcs_raw, tcs_data = _call(viewer_ctx, "get_stock", {"symbol": "TCS"})
    viewer_raw_outputs.append(tcs_raw)
    _assert_no_model_key(tcs_data, "get_stock(TCS)")
    assert "forecasts" not in tcs_data

    combined_viewer = "\n".join(viewer_raw_outputs)
    for term in FORBIDDEN_PREDICTION_TERMS:
        assert term not in combined_viewer, f"Viewer tool output leaked {term!r}"

    # Control: reader running the same tools (plus get_predictions) DOES get every forbidden term.
    reader_ctx = replace(ctx, role="reader", predictions=True)
    reader_by_name = _by_name(reader_ctx)
    assert "search_workspace_wiki" in reader_by_name
    assert "get_predictions" in reader_by_name
    reader_raw_outputs = [reader_by_name[name].invoke(args) for name, args in invocations.items()]
    reader_raw_outputs.append(reader_by_name["get_predictions"].invoke({}))
    reader_raw_outputs.append(reader_by_name["get_predictions"].name)
    combined_reader = "\n".join(reader_raw_outputs)
    for term in FORBIDDEN_PREDICTION_TERMS:
        assert term in combined_reader, f"Control reader output missing {term!r}"


def test_viewer_with_predictions_enabled_still_has_no_wiki_tool(ctx):
    tools = make_tools(replace(ctx, role="viewer", predictions=True))
    names = [t.name for t in tools]
    assert "search_workspace_wiki" not in names
    assert "get_predictions" in names
    assert len(names) == 10
    by_name = {t.name: t for t in tools}
    stock_raw = by_name["get_stock"].invoke({"symbol": "RELIANCE"})
    assert "gold_predictions" in stock_raw
    assert "gold_prediction_guesses" in stock_raw
    assert json.loads(stock_raw)["model"]["beats_baseline"] is True


def test_reader_with_predictions_disabled_keeps_wiki_tool_but_hides_predictions(ctx):
    tools = make_tools(replace(ctx, role="reader", predictions=False))
    names = [t.name for t in tools]
    assert "search_workspace_wiki" in names
    assert "get_predictions" not in names
    assert len(names) == 10
    by_name = {t.name: t for t in tools}
    assert "model estimate" not in by_name["get_stock"].description.lower()
    stock_raw = by_name["get_stock"].invoke({"symbol": "RELIANCE"})
    for term in FORBIDDEN_PREDICTION_TERMS:
        assert term not in stock_raw
    _assert_no_model_key(json.loads(stock_raw), "get_stock")


def test_a_tiny_estimate_is_given_as_a_percent_with_two_decimals():
    """TCS, 31 Dec 2026: 0.0296 percent was read as a fraction and told as 2.96%."""
    model = ModelOut(
        as_of_date="2026-12-30", predicted_return_pct=0.0296, implied_close=2433.12, baseline_return_pct=0.0004,
        beats_baseline=False, test_direction_accuracy_pct=51.2345, baseline_direction_accuracy_pct=None,
        test_mae_return_pct=1.2345, baseline_mae_return_pct=1.0, model_version="v1", horizon="1-session", train_end_date=None,
    )  # fmt: skip
    shown = _shown_estimate(model)
    assert (shown.predicted_return_pct, shown.baseline_return_pct) == (0.03, 0.0)
    assert (shown.test_direction_accuracy_pct, shown.baseline_direction_accuracy_pct) == (51.23, None)
    assert (shown.implied_close, model.predicted_return_pct) == (2433.12, 0.0296)
    assert _shown_estimate(None) is None
