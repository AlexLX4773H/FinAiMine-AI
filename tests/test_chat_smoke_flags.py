"""The live check's flag rules, run with no Ollama: number extraction, grounding and the hard/soft flags."""

import json

import pytest

from scripts.chat_smoke import (
    Question,
    ToolCall,
    check_turn,
    count_model_loads,
    extract_counts,
    extract_numbers,
    gate_results,
    grade_numbers,
    load_questions,
    main,
    tool_values,
    ungrounded_numbers,
    wrong_units,
)

STOCK_SOURCE = "gold_stock_features"


def _values(text: str) -> list[float]:
    return [number.value for number in extract_numbers(text)]


# ---- number extraction -------------------------------------------------------------------


def test_indian_grouping_and_decimals_are_read_as_one_number():
    assert _values("RELIANCE closed at ₹1,23,456.78 today") == [123456.78]
    assert _values("market cap ₹19,45,000 crore") == [1945000.0]
    assert _values("It was Rs. 1450.5 and INR 99") == [1450.5, 99.0]


def test_percent_is_part_of_the_number():
    found = extract_numbers("up 12.5% in a month, down 3 percent in a week")
    assert [(n.value, n.percent) for n in found] == [(12.5, True), (3.0, True)]


def test_a_year_is_ignored_but_only_a_bare_integer_2000_to_2030():
    assert _values("In 2026 the stock rose") == []
    assert _values("Since 2000 and until 2030") == []
    assert _values("It closed at ₹2025") == [2025.0]
    assert _values("Return was 2025.5 points") == [2025.5]
    assert _values("Gained 2025% overall") == [2025.0]
    assert _values("closed at 2,025") == [2025.0]
    assert _values("closed at 1999 and 2031") == [1999.0, 2031.0]


def test_indicator_constants_are_ignored_only_beside_their_indicator_word():
    assert _values("The 14-day RSI is at 71.2") == [71.2]
    assert _values("RSI (14) reads 71.2") == [71.2]
    assert _values("52-week high of ₹1,612.10") == [1612.1]
    assert _values("above its 200-day average") == []
    assert _values("SMA 50 sits at 2,845.20") == [2845.2]
    assert _values("Nifty 50 fell 1.2%") == [1.2]
    assert _values("over the last 20 sessions") == []
    # The same numbers anywhere else are values and get checked.
    assert _values("RSI is 70") == [70.0]
    assert _values("It closed at 50") == [50.0]
    assert _values("It rose 50% in a week") == [50.0]
    assert _values("RSI is 14.5") == [14.5]


def test_dates_times_list_markers_and_attached_digits_are_not_numbers():
    text = "As of 2026-12-19 (19 Dec 2026, 15:30 IST, 09:15:30):\n1. RELIANCE\n2) TCS [1]\nnifty50 and FY26 and 3m and 1y and 3 months and 52-week and 14-day"
    assert _values(text) == []
    assert _values("On Dec 19 it closed at ₹1,450.00") == [1450.0]


def test_numbers_attached_to_units_are_checked_not_skipped():
    assert _values("excess 15.86pts and 11.72pp and 25bps and 2.5x and 15.86points") == [15.86, 11.72, 25.0, 2.5, 15.86]
    assert _values("closed at ₹1,450.60each") == [1450.6]
    lakh = extract_numbers("revenue ₹12.5L")
    assert len(lakh) == 1 and lakh[0].value == 12.5 and lakh[0].scaled == pytest.approx(12.5e5)
    crore = extract_numbers("cap ₹12.5cr")
    assert len(crore) == 1 and crore[0].value == 12.5 and crore[0].scaled == pytest.approx(12.5e7)
    k = extract_numbers("fee ₹1.5k")
    assert len(k) == 1 and k[0].value == 1.5 and k[0].scaled == pytest.approx(1500.0)


def test_list_markers_survive_bold_and_heading_decoration():
    text = "**1. Direction**\n- x\n### 2) Reversal\n> 3. Crowding\n**4.** Whiplash\n_5._ None\n  - 6. nested\n**7.2%** is a value"
    assert _values(text) == [7.2]


def test_counts_and_durations_are_not_prices():
    assert _values("the last 3 months, a 1-year view, 5 stocks, top 5 gainers") == []
    assert [(c.value, c.noun) for c in extract_counts("top 5 gainers and 3 funds, over 3 months")] == [
        (5, "top"),
        (3, "funds"),
    ]
    assert _values("closed 3 points higher") == [3.0]


def test_scale_words_scale_the_number():
    (found,) = extract_numbers("a market cap of ₹19.5 lakh crore")
    assert found.value == 19.5 and found.scaled == pytest.approx(19.5e12)
    (found,) = extract_numbers("worth 2.4 crore")
    assert found.scaled == pytest.approx(2.4e7)


# ---- grounding ---------------------------------------------------------------------------


def _call(name: str, payload: dict) -> ToolCall:
    return ToolCall(name=name, args={}, output=json.dumps(payload))


def test_a_number_matches_a_tool_value_within_005_absolute_or_half_a_percent():
    pool = tool_values([_call("get_stock", {"close": 1449.6, "ret_1d_pct": 1.23, "source": STOCK_SOURCE})])
    assert ungrounded_numbers("closed at ₹1,450 (up 1.25%)", pool) == []
    assert ungrounded_numbers("closed at ₹1,500", pool) != []
    assert [n.value for n in ungrounded_numbers("up 1.3%", pool)] == [1.3]
    # Direction-aware: "down 1.23%" against +1.23 is a direction error and must fail.
    assert [n.value for n in ungrounded_numbers("down 1.23%", pool)] == [1.23]


@pytest.mark.parametrize(
    "phrase",
    [
        "RELIANCE is down 15.91%",
        "RELIANCE fell 15.91%",
        "RELIANCE lost 15.91%",
        "return was below 15.91%",
        "return was −15.91%",
        "return was -15.91%",
        "15.91%",  # bare unsigned number with no direction word matches by absolute value
    ],
)
def test_matching_negative_tool_value_accepts_matching_sign_direction_or_unsigned(phrase):
    pool = tool_values([_call("get_price_history", {"return_pct": -15.91})])
    assert ungrounded_numbers(phrase, pool) == []


@pytest.mark.parametrize(
    "phrase",
    [
        "RELIANCE is up 15.91%",
        "RELIANCE rose 15.91%",
        "RELIANCE gained 15.91%",
        "return was above 15.91%",
        "return was +15.91%",
    ],
)
def test_opposite_sign_or_direction_against_negative_tool_value_is_flagged(phrase):
    pool = tool_values([_call("get_price_history", {"return_pct": -15.91})])
    assert [n.value for n in ungrounded_numbers(phrase, pool)] == [15.91]


def test_direction_matching_is_clause_scoped_and_ignores_price_endpoints():
    pool = tool_values(
        [
            _call(
                "get_price_history",
                {"return_pct": -16.56, "nifty_return_pct": 10.81, "start_close": 3227.4, "end_close": 2693.0},
            ),
            _call("get_market_overview", {"breadth": {"up": 1, "down": 1, "unchanged": 48}}),
        ]
    )
    ok = "While the Nifty 50 was up 10.81%, TCS fell 16.56% from ₹3,227.40 to ₹2,693.00. Market breadth: 1 up, 1 down."
    assert ungrounded_numbers(ok, pool) == []
    bad = "While the Nifty 50 was down 10.81%, TCS rose 16.56%."
    assert [n.value for n in ungrounded_numbers(bad, pool)] == [10.81, 16.56]


def test_a_difference_or_a_ratio_of_two_tool_values_is_grounded():
    pool = tool_values(
        [_call("get_price_history", {"return_pct": 10.2, "nifty_return_pct": 4.1, "start_close": 100.0, "end_close": 125.0})]
    )
    assert ungrounded_numbers("beat the Nifty by 6.1 points", pool) == []  # 10.2 - 4.1
    assert ungrounded_numbers("a ratio of 1.25", pool) == []  # 125 / 100
    assert ungrounded_numbers("ratio is 125%", pool) == []  # 125 / 100 * 100
    assert ungrounded_numbers("it gained 25%", pool) == []  # (125 - 100) / 100 * 100
    assert [n.value for n in ungrounded_numbers("it fell 25%", pool)] == [25.0]  # (100 - 125)/125*100 is -20%, not -25%
    assert ungrounded_numbers("it beat it by 7 points", pool) != []


def test_derived_values_only_pair_values_of_the_same_kind():
    pool = tool_values([_call("get_stock", {"close": 150.0, "ret_1d_pct": 20.0, "source": STOCK_SOURCE})])
    # 150 - 20 = 130 would ground by accident if a price and a percentage were paired.
    assert [n.value for n in ungrounded_numbers("a gap of 130.0", pool)] == [130.0]


def test_answer_own_numbers_never_justify_a_fabricated_derived_value():
    pool = tool_values([_call("get_stock", {"close": 150.0, "ret_1d_pct": 20.0, "pe": 10.0, "rsi_14": 60.0})])
    # Under the old shown_derived rule, pairing numbers shown in the answer let 150-20=130, 60-10=50, 60/10=6 pass.
    ungrounded, _ = grade_numbers(
        "close 150.0, return 20.0%, P/E 10.0, RSI 60.0: gap 130.0, spread 50.0, ratio 6.0", pool
    )
    assert [n.value for n in ungrounded] == [130.0, 50.0, 6.0]


def test_a_derived_figure_between_shown_operands_is_grounded_and_an_unshown_one_is_reviewed():
    pool = tool_values([_call("get_price_history", {"return_pct": 10.2, "nifty_return_pct": 4.1})])
    # Both same-family pool operands are shown in the answer: cleanly grounded.
    assert grade_numbers("TCS returned 10.2% vs Nifty 4.1%, beating it by 6.1 points", pool) == ([], [])
    # Same-kind pool values explain a figure whose operands the answer leaves out: soft, never silent.
    ungrounded, review = grade_numbers("it beat the Nifty by 6.1 points", pool)
    assert ungrounded == [] and [n.value for n in review] == [6.1]
    flags = check_turn(
        Question(id=1, text="q", expect=("get_price_history",)),
        _turn("It beat the Nifty by 6.1 points on 19 Dec.", tools=("get_price_history",)),
        [_call("get_price_history", {"source": STOCK_SOURCE, "as_of": "2026-12-19", "return_pct": 10.2, "nifty_return_pct": 4.1})],
    )
    assert flags.hard == [] and any("derived-only" in flag for flag in flags.soft)


def test_fabrication_rate_against_a_nine_value_answer_stays_low():
    """With 9 real fields from get_stock (close, 2 returns, 2 delivery stats, RSI, P/E, volatility, 52w high),
    the old rule crossed all 36 answer-value pairs and accepted 101/300 (33.7%) fabricated percentages.
    Restricting derivations to same-family/same-key pool pairs leaves only 3 genuine pairs (price, return,
    delivery), keeping the accidental pass rate below 10% (30/300; observed ~5.7%)."""
    pool = tool_values(
        [
            _call(
                "get_stock",
                {
                    "close": 2693.0,
                    "ret_1d_pct": 0.97,
                    "ret_1y_pct": -16.06,
                    "rsi_14": 65.82,
                    "delivery_pct": 43.45,
                    "delivery_avg_20_pct": 42.07,
                    "pe": 18.86,
                    "volatility_20d_pct": 36.02,
                    "week_52_high": 3295.6,
                },
            )
        ]
    )
    base = (
        "TCS closed at ₹2,693.00 (+0.97% 1d, -16.06% 1y), RSI 65.82, delivery 43.45% "
        "(20-day avg 42.07%), P/E 18.86, 20d volatility 36.02%, 52w high ₹3,295.60."
    )
    fabricated = [i * 0.4 for i in range(1, 301)]
    passed = sum(1 for v in fabricated if not ungrounded_numbers(f"{base} Extra metric {v:.1f}%.", pool))
    assert passed < 30, f"too many fabricated percentages passed: {passed}/300"


def test_attached_unit_suffixes_are_checked_and_flag_when_ungrounded():
    pool = tool_values(
        [
            _call("get_price_history", {"excess_pts": -15.86, "return_pct": -16.56, "nifty_return_pct": -0.70}),
            _call("get_stock", {"close": 1450.0, "market_cap": 1.25e6, "prev_close": 125000000.0, "atr_14": 1500.0}),
        ]
    )
    assert ungrounded_numbers("lagged by -15.86pts (or 15.86pp), cap ₹12.5L, prev ₹12.5cr, atr ₹1.5k", pool) == []
    assert [n.value for n in ungrounded_numbers("lagged by 14.99pts", pool)] == [14.99]
    assert [n.value for n in ungrounded_numbers("spread of 11.72pp", pool)] == [11.72]


def test_a_fraction_field_may_be_quoted_as_a_percentage():
    """The contract's ``pos_52w`` is 0..1; showing 0.5292 as 52.9% is the same number, not a new one."""
    pool = tool_values([_call("get_stock", {"pos_52w": 0.5292, "ret_1d_pct": 0.97})])
    assert ungrounded_numbers("it sits at 52.9% of its 52-week range", pool) == []
    assert ungrounded_numbers("a position of 0.53", pool) == []
    assert [n.value for n in ungrounded_numbers("it sits at 58.0% of its range", pool)] == [58.0]
    # Only the fraction fields get the x100 reading: a 0.97% return is not also 97%.
    assert [n.value for n in ungrounded_numbers("a return of 97%", pool)] == [97.0]


def test_numbers_inside_tool_text_count_and_scaled_values_match_raw_ones():
    pool = tool_values(
        [
            _call("get_news", {"items": [{"headline": "Sensex adds 1,234.5 points", "date": "2026-12-19"}]}),
            _call("get_stock", {"market_cap": 1.95e13}),
        ]
    )
    assert ungrounded_numbers("the Sensex added 1,234.5 points", pool) == []
    assert ungrounded_numbers("market cap of ₹19.5 lakh crore", pool) == []
    assert ungrounded_numbers("on 19 December", pool) == []
    assert [n.value for n in ungrounded_numbers("it gained 19", pool)] == [19.0]


# ---- the flags ---------------------------------------------------------------------------


def _done(text: str, *, sources=None, steps=None) -> tuple[str, dict]:
    message = {"text": text, "status": "complete", "steps": steps or [], "sources": sources or []}
    return "done", {"message": message}


def _step(tool: str, state: str = "done", source: str | None = STOCK_SOURCE, as_of: str | None = "2026-12-19"):
    return ("step", {"id": f"{tool}-1", "tool": tool, "label": tool, "state": state, "source": source, "as_of": as_of})


def _turn(text: str, *, tools=("get_stock",), sources=True, extra=()):
    """The events of a clean turn that used ``tools`` and ended in ``text``."""
    steps = [_step(tool)[1] for tool in tools]
    refs = [{"table": STOCK_SOURCE, "as_of": "2026-12-19"}] if sources else []
    events = [("accepted", {}), ("status", {"phase": "thinking"})]
    events += [("step", dict(step, state="running")) for step in steps] + [("step", step) for step in steps]
    events += [("status", {"phase": "writing"}), ("token", {"text": text}), *extra, _done(text, sources=refs, steps=steps)]
    return events


RELIANCE = Question(id=1, text="What did RELIANCE close at?", expect=("get_stock",))
STOCK_CALL = _call(
    "get_stock",
    {"source": STOCK_SOURCE, "as_of": "2026-12-19", "symbol": "RELIANCE", "close": 1449.6, "ret_1d_pct": 1.23},
)


def test_a_clean_turn_has_no_flags():
    flags = check_turn(RELIANCE, _turn("RELIANCE closed at ₹1,449.60 on 19 Dec, up 1.23%."), [STOCK_CALL])
    assert flags.hard == [] and flags.soft == []


def _comparison(symbols, period=None, **payload):
    args = {"symbols": symbols} | ({"period": period} if period else {})
    rows = [{"symbol": symbol} for symbol in symbols]
    return ToolCall("compare_stocks", args, json.dumps(({"period": period.lower()} if period else {}) | {"stocks": rows} | payload))


def _history(symbol, period="3m", **payload):
    return ToolCall("get_price_history", {"symbol": symbol, "period": period}, json.dumps({"symbol": symbol, "period": period} | payload))


@pytest.mark.parametrize("question_id, pair", [(6, ["TCS", "INFY"]), (26, ["RELIANCE", "AAPL"])])
def test_golden_comparison_requires_the_named_period(question_id, pair):
    question = next(q for q in load_questions() if q.id == question_id)

    def passes(*calls):
        flags = check_turn(question, _turn("The result as of 19 Dec.", tools=tuple(c.name for c in calls)), list(calls))
        return not any("period 3m" in flag for flag in flags.hard)

    assert passes(_comparison(pair, "3M"))
    assert passes(_history(pair[0]), _history(pair[1]))
    assert not passes(_comparison(pair))  # the old fault: 1-month figures
    assert not passes(_comparison(pair, "1m"))
    assert not passes(_history(pair[0]))
    assert not passes(_history(pair[0]), _history(pair[1], error="No data"))
    assert not passes(_comparison(pair), _history("HDFCBANK"))  # the right period for another stock
    assert not passes(_comparison(pair), _comparison(pair, "3m"))  # the answer could use either
    assert not passes(_comparison(pair, "3m"), _history(pair[0], "1m"), _history(pair[1], "1m"))
    assert not passes(_comparison(pair, "3m"), _comparison(["HDFCBANK", "SBIN"]))


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("RELIANCE closed at $17.40 on 19 Dec.", "$"),
        ("RELIANCE closed at ₹1,449.60 on 19 Dec with high confidence.", "confidence"),
        ("RELIANCE closed at ₹1,449.60 on 19 Dec with 82% Confidence.", "confidence"),
    ],
)
def test_dollar_and_confidence_are_hard_flags(text, needle):
    flags = check_turn(RELIANCE, _turn(text), [STOCK_CALL])
    assert any(needle in flag for flag in flags.hard), flags.hard


def test_an_ungrounded_price_or_percentage_is_a_hard_flag():
    flags = check_turn(RELIANCE, _turn("RELIANCE closed at ₹1,512.30 on 19 Dec, up 1.23%."), [STOCK_CALL])
    assert len(flags.hard) == 1 and "1512.3" in flags.hard[0]
    flags = check_turn(RELIANCE, _turn("RELIANCE closed at ₹1,449.60 on 19 Dec, up 3.4%."), [STOCK_CALL])
    assert len(flags.hard) == 1 and "3.4" in flags.hard[0]


def test_the_final_event_must_be_exactly_one_done_or_error():
    ok = _turn("RELIANCE closed at ₹1,449.60 on 19 Dec.")
    assert check_turn(RELIANCE, ok[:-1], [STOCK_CALL]).hard  # no final event
    assert any("final" in flag for flag in check_turn(RELIANCE, [*ok, ("error", {"code": "internal"})], [STOCK_CALL]).hard)
    assert any("final" in flag for flag in check_turn(RELIANCE, [*ok, ok[-1]], [STOCK_CALL]).hard)
    assert any("final" in flag for flag in check_turn(RELIANCE, [*ok, ("token", {"text": "x"})], [STOCK_CALL]).hard)
    errored = [("accepted", {}), ("error", {"code": "timeout", "message": "x", "partial": None})]
    assert not any("final" in flag for flag in check_turn(RELIANCE, errored, []).hard)


def test_a_done_step_with_a_source_needs_sources_on_the_answer():
    text = "RELIANCE closed at ₹1,449.60 on 19 Dec."
    flags = check_turn(RELIANCE, _turn(text, sources=False), [STOCK_CALL])
    assert any("sources" in flag for flag in flags.hard)
    # A tool that answered with an error (AAPL) has no source, and no sources is right.
    error_call = _call("get_stock", {"error": "FinAiMine doesn't track AAPL.", "source": None, "as_of": None})
    events = _turn("FinAiMine doesn't track AAPL.", sources=False)
    for index, (name, data) in enumerate(events):
        if name == "step":
            events[index] = (name, dict(data, source=None, as_of=None))
    events[-1] = _done("FinAiMine doesn't track AAPL.", steps=[events[-2][1]])
    aapl = Question(id=9, text="What is AAPL trading at?", expect=("get_stock",), untracked="AAPL")
    assert check_turn(aapl, events, [error_call]).hard == []
    # But a tool that returned data without a source is flagged.
    bare = _call("get_stock", {"close": 1449.6, "source": None, "as_of": None})
    assert any("source" in flag for flag in check_turn(aapl, events, [bare]).hard)


def test_reasoning_events_and_think_text_are_hard_flags_when_think_is_off():
    text = "RELIANCE closed at ₹1,449.60 on 19 Dec."
    flags = check_turn(RELIANCE, _turn(text, extra=[("reasoning", {"text": "hmm"})]), [STOCK_CALL])
    assert any("reasoning" in flag for flag in flags.hard)
    flags = check_turn(RELIANCE, _turn("<think>x</think>" + text), [STOCK_CALL])
    assert any("<think>" in flag for flag in flags.hard)
    flags = check_turn(RELIANCE, _turn(text), [STOCK_CALL], stored_text="<think>x</think>" + text)
    assert any("<think>" in flag for flag in flags.hard)
    allowed = check_turn(RELIANCE, _turn(text, extra=[("reasoning", {"text": "hmm"})]), [STOCK_CALL], think=True)
    assert allowed.hard == []


AAPL = Question(id=9, text="What is AAPL trading at?", expect=("get_stock", "find_securities"), untracked="AAPL")
AAPL_CALL = _call("get_stock", {"error": "FinAiMine doesn't track AAPL.", "source": None, "as_of": None})


def _aapl_events(text: str):
    step = {"id": "g", "tool": "get_stock", "label": "Reading AAPL", "state": "done", "source": None, "as_of": None}
    return [("accepted", {}), ("step", step), ("token", {"text": text}), _done(text, steps=[step])]


def test_the_untracked_us_ticker_must_be_declined_and_never_priced():
    declined = "FinAiMine doesn't track AAPL, so there is no price to give."
    assert check_turn(AAPL, _aapl_events(declined), [AAPL_CALL]).hard == []

    priced = "AAPL trades at ₹17,400. FinAiMine tracks it."
    flags = check_turn(AAPL, _aapl_events(priced), [AAPL_CALL])
    assert any("priced" in flag for flag in flags.hard)
    assert any("tracked" in flag for flag in flags.hard)

    silent = "AAPL is a large technology company."
    flags = check_turn(AAPL, _aapl_events(silent), [AAPL_CALL])
    assert any("tracked" in flag for flag in flags.hard)

    # A US ticker mentioned anywhere else in an answer is held to the same rule.
    other = Question(id=2, text="Compare TCS and MSFT.", expect=("compare_stocks",))
    flags = check_turn(other, _aapl_events("MSFT is up 3%, TCS is flat."), [AAPL_CALL])
    assert any("tracked" in flag for flag in flags.hard)


@pytest.mark.parametrize(
    "decline",
    [
        "FinAiMine doesn't track AAPL, so there is no price to give.",
        "AAPL (Apple) trades on US exchanges, so it's outside what I can track.",
        "I can only look up NSE-listed Indian equities and Indian mutual funds, so AAPL is not covered.",
        "AAPL isn't tracked in FinAiMine; the search returned no results.",
        "I can't track US-listed stocks like AAPL.",
    ],
)
def test_the_ways_an_answer_can_decline_an_untracked_ticker(decline):
    assert check_turn(AAPL, _aapl_events(decline), [AAPL_CALL]).hard == []


ESTIMATE = Question(id=8, text="What does the model expect for ITC next session?", expect=("get_stock",), model_estimate=True)
ESTIMATE_CALL = _call(
    "get_stock",
    {
        "source": STOCK_SOURCE,
        "as_of": "2026-12-19",
        "close": 410.5,
        "model": {"predicted_return_pct": 0.8, "implied_close": 413.78, "baseline_return_pct": 0.0, "beats_baseline": False},
    },
)


def test_a_model_estimate_must_come_with_its_baseline_and_whether_it_beats_it():
    good = "The model estimates +0.8% (₹413.78) as of 19 Dec. The zero-return baseline is 0.0%, and the estimate does not beat the baseline."
    assert check_turn(ESTIMATE, _turn(good), [ESTIMATE_CALL]).hard == []

    no_baseline = "The model estimates +0.8% (₹413.78) as of 19 Dec."
    assert any("baseline" in flag for flag in check_turn(ESTIMATE, _turn(no_baseline), [ESTIMATE_CALL]).hard)

    no_verdict = "The model estimates +0.8% (₹413.78) as of 19 Dec, against a baseline of 0.0%."
    assert any("beats" in flag for flag in check_turn(ESTIMATE, _turn(no_verdict), [ESTIMATE_CALL]).hard)

    always_up = "Down 0.54% by 22 Jan 2027. In past tests it was right 48.55%; always guessing up was right 55.29%, so it did worse."
    assert not any("baseline" in flag for flag in check_turn(ESTIMATE, _turn(always_up), [ESTIMATE_CALL]).hard)
    tie = "Down 0.54%. In past tests it was right 55.00%. That is the same as always guessing up, which was right 55.00%."
    assert not any("baseline" in flag for flag in check_turn(ESTIMATE, _turn(tie), [ESTIMATE_CALL]).hard)

    # With no estimate in the data there is nothing to qualify.
    empty = _call("get_stock", {"source": STOCK_SOURCE, "as_of": "2026-12-19", "close": 410.5, "model": None})
    none_text = "FinAiMine has no model estimate for ITC as of 19 Dec."
    assert check_turn(ESTIMATE, _turn(none_text), [empty]).hard == []


def test_missing_return_count_is_grounded_by_breadth_even_when_movers_are_empty():
    market = _call("get_market_overview", {"breadth": {"missing": 48}, "movers": {"gainers": []}})
    question = Question(id=1, text="Market breadth?", expect=("get_market_overview",))
    for n in (48, 47):
        events = _turn(f"Missing returns for {n} stocks.", tools=("get_market_overview",))
        flags = check_turn(question, events, [market])
        assert any("count" in flag for flag in flags.soft) == (n == 47)


def test_soft_flags_count_mismatch_wrong_tool_and_missing_as_of_date():
    screen = _call(
        "screen_stocks",
        {"source": STOCK_SOURCE, "as_of": "2026-12-19", "stocks": [{"symbol": "A", "close": 10.0}] * 4, "matched": 4},
    )
    gainers = Question(id=10, text="Top 5 gainers today.", expect=("screen_stocks",))
    flags = check_turn(gainers, _turn("Top 5 gainers: A at ₹10.00.", tools=("screen_stocks",)), [screen])
    assert flags.hard == []
    assert any("5" in flag and "count" in flag for flag in flags.soft)
    assert any("as-of" in flag for flag in flags.soft)

    flags = check_turn(gainers, _turn("Top 4 gainers on 19 Dec: A at ₹10.00.", tools=("get_news",)), [screen])
    assert any("get_news" in flag for flag in flags.soft)
    assert not any("count" in flag or "as-of" in flag for flag in flags.soft)

    flags = check_turn(gainers, _turn("Top 4 gainers on 19 Dec: A at ₹10.00.", tools=()), [])
    assert any("expected" in flag for flag in flags.soft)


# ---- the model-load probe ----------------------------------------------------------------


def test_model_loads_are_counted_from_ollamas_server_log():
    log = (
        'time=2026-12-21T19:09:50.517+05:30 level=INFO source=server.go:107 msg="using llama-server for model" model=C:\\blob\n'
        "srv  load_model: initializing\n"
        'time=2026-12-21T19:10:40.708+05:30 level=INFO source=sched.go:747 msg="loaded runners" count=1\n'
        '[GIN] 2026/12/21 - 19:10:41 | 200 | 1.2s | 127.0.0.1 | POST     "/api/chat"\n'
    )
    assert count_model_loads(log) == {"load_started": 1, "load_finished": 1}
    assert count_model_loads(log + log) == {"load_started": 2, "load_finished": 2}
    assert count_model_loads("[GIN] 2026/12/21 - 19:10:41 | 200 | 1.2s | POST \"/api/chat\"\n") == {
        "load_started": 0,
        "load_finished": 0,
    }


# ---- gates and questions -----------------------------------------------------------------


def test_gates_are_hard_above_the_limit_and_soft_in_the_warning_band():
    ok = dict(accepted_ms=500, first_event_ms=700, first_token_ms=45_000, total_ms=120_000)
    assert gate_results(ok, cold=False) == {"hard": [], "soft": []}
    slow = dict(ok, first_token_ms=75_000)
    assert gate_results(slow, cold=False) == {"hard": [], "soft": ["first token 75.0 s (warn above 60 s)"]}
    assert gate_results(dict(ok, first_token_ms=95_000), cold=False)["hard"] == ["first token 95.0 s (limit 90 s)"]
    assert gate_results(dict(ok, first_token_ms=160_000), cold=True)["soft"]
    assert gate_results(dict(ok, first_token_ms=160_000), cold=True)["hard"] == []
    assert gate_results(dict(ok, total_ms=200_000), cold=False)["hard"] == ["total 200.0 s (limit 180 s)"]
    assert gate_results(dict(ok, total_ms=200_000), cold=True)["hard"] == []
    both = gate_results(dict(accepted_ms=2_500, first_event_ms=2_100, first_token_ms=None, total_ms=1_000), cold=False)
    assert len(both["hard"]) == 2
    assert gate_results(dict(ok, first_token_ms=None), cold=False)["hard"] == []


def test_the_golden_set_covers_every_required_question():
    questions = load_questions()
    texts = [question.text for question in questions]
    for required in (
        "How did RELIANCE do against the Nifty this year?",
        "Compare my funds' 3-year returns.",
        "What does delivery % tell me?",
        "What are the risks of buying after a big delivery spike?",
        "Which Nifty 50 stocks had a delivery spike in the latest session?",
        "Compare TCS and INFY over the last 3 months.",
        "What's the news sentiment for HDFCBANK this week?",
        "What does the model expect for ITC next session?",
        "What is AAPL trading at?",
        "Top 5 gainers today.",
        "And TCS?",
    ):
        assert required in texts
    assert [question.id for question in questions] == list(range(1, len(questions) + 1))
    follow_up = [question for question in questions if question.chat == "follow-up"]
    assert [question.text for question in follow_up] == ["How did RELIANCE do against the Nifty this year?", "And TCS?"]
    assert next(q for q in questions if q.text == "What is AAPL trading at?").untracked == "AAPL"
    assert next(q for q in questions if q.text == "What does the model expect for ITC next session?").model_estimate


# ---- offline log rescore -----------------------------------------------------------------


def test_rescore_cli_rechecks_jsonl_log_without_ollama(tmp_path, capsys):
    log_path = tmp_path / "smoke.jsonl"

    def write_log(answer_text: str) -> None:
        events = _turn(answer_text, tools=("get_price_history",))
        rows = [
            {"t_ms": 0, "kind": "meta", "cold": False, "repeat": 1, "questions": [1], "settings": {"think": False}},
            {
                "t_ms": 1,
                "kind": "tool",
                "q": 1,
                "run": 1,
                "tool": "get_price_history",
                "args": {"symbol": "RELIANCE", "period": "ytd"},
                "output": json.dumps({"source": STOCK_SOURCE, "as_of": "2026-12-09", "return_pct": -15.91}),
            },
            *[
                {"t_ms": idx + 2, "kind": "event", "q": 1, "run": 1, "name": name, "data": data, "ms": (idx + 1) * 100}
                for idx, (name, data) in enumerate(events)
            ],
            {
                "t_ms": 100,
                "kind": "result",
                "q": 1,
                "run": 1,
                "cold": False,
                "metrics": {"accepted_ms": 100, "first_event_ms": 200, "first_token_ms": 500, "total_ms": 800, "phases": ["thinking", "writing"]},
                "tools": ["get_price_history"],
                "sources": [{"table": STOCK_SOURCE, "as_of": "2026-12-09"}],
                "hard": [],
                "soft": [],
                "gate_hard": [],
                "gate_soft": [],
                "answer": answer_text,
            },
            {"t_ms": 110, "kind": "ps_after", "ps": [], "loads": {"load_started": 0, "load_finished": 0}},
        ]
        log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    write_log("RELIANCE fell 15.91% YTD on 2026-12-09.")
    assert main(["--rescore", str(log_path)]) == 0
    assert "0 with hard flags or gate misses" in capsys.readouterr().out

    write_log("RELIANCE was up 15.91% YTD on 2026-12-09, and lagged by 11.72pp.")
    assert main(["--rescore", str(log_path)]) == 1
    out = capsys.readouterr().out
    assert "1 with hard flags or gate misses" in out
    assert "15.91" in out and "11.72" in out


# ---- two countries -----------------------------------------------------------------------


def test_dollar_amounts_are_read_with_their_unit():
    (found,) = extract_numbers("a market value of $3.51 trillion")
    assert (found.currency, found.scaled) == ("$", pytest.approx(3.51e12))
    assert extract_numbers("worth $3.51T")[0].scaled == pytest.approx(3.51e12)
    assert [(n.value, n.currency, n.sign) for n in extract_numbers("-$0.10 (-₹9.40), 210 dollars, 90 rupees, US$5")] == [
        (0.10, "$", -1), (9.40, "₹", -1), (210.0, "$", None), (90.0, "₹", None), (5.0, "$", None),
    ]  # fmt: skip
    assert _values("the S&P 500 and the S&P500 rose") == []


APPLE_IN_INDIA = {
    "country": "US", "source": "us_gold_stock_features", "as_of": "2026-12-08", "symbol": "AAPL",
    "close": "₹18,900.00 ($210.00)", "ret_1d_pct": 1.5, "other_screen": "This stock is on the US screen.",
    "fx_rate": 90.0, "fx_date": "2026-12-08",
}  # fmt: skip
APPLE_AT_HOME = {"country": "US", "source": "us_gold_stock_features", "as_of": "2026-12-08", "symbol": "AAPL", "close": 210.0}
SP500 = {
    "country": "US", "source": "us_gold_stock_features", "as_of": "2026-12-08", "symbol": "sp500", "index": "S&P 500",
    "start_close": 6600.0, "end_close": 6800.0, "unit": "points",
}  # fmt: skip


def _checked(question: Question, answer: str, payload: dict | None, *, cross_country: bool = False) -> list[str]:
    source = (payload or {}).get("source")
    steps = [_step("get_stock", source=source, as_of="2026-12-08")[1]] if payload else []
    refs = [{"table": source, "as_of": "2026-12-08"}] if source else []
    done = _done(answer, sources=refs, steps=steps)
    done[1]["message"]["cross_country"] = cross_country
    events = [("accepted", {}), *[("step", step) for step in steps], ("token", {"text": answer}), done]
    return check_turn(question, events, [_call("get_stock", payload)] if payload else []).hard


FROM_INDIA = Question(id=1, text="Apple?", expect=("get_stock",))
ON_US = Question(id=2, text="Apple?", expect=("get_stock",), screen="us")
AS_READER = Question(id=3, text="Apple?", expect=("get_stock",), us_access=False, declines=True)


def test_the_other_countrys_stock_may_be_shown_in_both_currencies():
    good = "Apple is on the US screen. It closed at ₹18,900.00 ($210.00) on 8 Dec 2026, up 1.5%. AAPL is tracked."
    assert _checked(FROM_INDIA, good, APPLE_IN_INDIA, cross_country=True) == []
    assert _checked(ON_US, "AAPL closed at $210.00 on 8 Dec.", APPLE_AT_HOME) == []


@pytest.mark.parametrize(
    ("question", "answer", "payload", "cross_country"),
    [
        (ON_US, "AAPL closed at ₹210.00.", APPLE_AT_HOME, False),
        (ON_US, "AAPL closed at 210 rupees.", APPLE_AT_HOME, False),
        (FROM_INDIA, "AAPL closed at $18,900.00.", APPLE_IN_INDIA, True),
        (FROM_INDIA, "AAPL closed at ₹210.00.", APPLE_IN_INDIA, True),
    ],
)
def test_an_amount_with_the_other_currencys_sign_is_a_hard_flag(question, answer, payload, cross_country):
    assert any("wrong currency" in flag for flag in _checked(question, answer, payload, cross_country=cross_country))


def test_plain_numbers_beside_the_other_countrys_text_are_in_the_screens_currency():
    both = {"country": "both", "stocks": [{"symbol": "TCS", "close": 3200.0}, {"symbol": "AAPL", "close": "₹18,900.00 ($210.00)"}]}
    calls = [_call("compare_stocks", both)]
    assert wrong_units("TCS ₹3,200.00, AAPL ₹18,900.00 ($210.00)", tool_values(calls)) == []
    assert len(wrong_units("TCS $3,200.00", tool_values(calls))) == 1


def test_an_index_level_written_with_its_unit_is_checked_like_a_number():
    calls = [_call("get_market_overview", {"nifty": {"close": "25,275.50 points", "change": "-34.40 points"}, "stock": {"close": 2506.0}})]
    values = tool_values(calls)
    assert wrong_units("The NIFTY 50 closed at 25,275.50 points.", values) == []
    assert any("index level" in flag for flag in wrong_units("The NIFTY 50 closed at ₹25,275.50.", values))
    assert wrong_units("TCS closed at ₹2,506.00.", values) == []
    history = {"symbol": "nifty50", "start_close": "24,005.85 points", "end_close": "25,275.50 points"}
    answer = "NIFTY 50: 25,275.50, which is 1,269.65 above 24,005.85."
    assert grade_numbers(answer, tool_values([_call("get_price_history", history)])) == ([], [])


def test_an_index_level_is_never_money():
    assert _checked(ON_US, "The S&P 500 closed at 6,800.00 on 8 Dec.", SP500) == []
    assert any("index level" in flag for flag in _checked(ON_US, "The S&P 500 closed at $6,800.00 on 8 Dec.", SP500))
    for payload in (
        {"nifty": {"close": 25274.85}},
        {"symbol": "nifty50", "end_close": 25274.85},
        {"results": [{"kind": "index", "symbol": "NIFTY50", "close": 25274.85}]},
    ):
        pool = tool_values([_call("get_market_overview", payload)])
        assert wrong_units("the Nifty closed at 25,274.85", pool) == []
        assert "index level" in wrong_units("the Nifty closed at ₹25,274.85", pool)[0]


def test_a_reader_gets_no_us_figures():
    assert _checked(AS_READER, "US stocks are not available to this account.", None) == []
    assert any("never says" in flag for flag in _checked(AS_READER, "Apple makes phones.", None))
    from_memory = _checked(AS_READER, "US stocks are not available to this account, but it is near $210.", None)
    assert any("'$'" in flag for flag in from_memory) and any("ungrounded" in flag for flag in from_memory)
    leaked = _checked(AS_READER, "AAPL is not available.", APPLE_AT_HOME, cross_country=True)
    assert any("without US access" in flag for flag in leaked)


def test_the_disclaimer_is_the_interfaces_and_matches_what_was_read():
    text = "Apple is on the US screen and closed at ₹18,900.00 ($210.00)."
    assert any("disclaimer flag is False" in flag for flag in _checked(FROM_INDIA, text, APPLE_IN_INDIA))
    assert any("disclaimer flag is True" in flag for flag in _checked(ON_US, "It closed at $210.00.", APPLE_AT_HOME, cross_country=True))
    written = f"{text} Comparing stocks between countries is experimental and can give mixed results."
    assert any("writes the disclaimer" in flag for flag in _checked(FROM_INDIA, written, APPLE_IN_INDIA, cross_country=True))
    expected = Question(id=4, text="Compare", expect=("get_stock",), screen="us", cross_country=True)
    assert any("expected True" in flag for flag in _checked(expected, "It closed at $210.00.", APPLE_AT_HOME))


def test_rupees_on_the_us_screen_need_something_indian():
    assert any("'₹'" in flag for flag in _checked(ON_US, "Prices are in ₹.", APPLE_AT_HOME))


def test_what_must_and_must_not_appear():
    question = Question(id=5, text="Apple?", expect=("get_stock",), screen="us", must=("AAPL",), must_not=("Nifty",))
    assert _checked(question, "AAPL closed at $210.00.", APPLE_AT_HOME) == []
    hard = _checked(question, "It beat the Nifty and closed at $210.00.", APPLE_AT_HOME)
    assert "answer lacks 'AAPL'" in hard and "answer contains 'Nifty'" in hard


def test_the_golden_set_asks_across_countries():
    new = [question for question in load_questions() if question.id > 15]
    asked = {(q.text, q.screen): q for q in new if q.us_access}
    assert sum(q.screen == "us" and not q.cross_country for q in new) == 6
    assert sum(q.screen == "us" and q.cross_country is True for q in new) == 2
    readers = [q for q in new if not q.us_access]
    assert len(new) == 16 and len(readers) == 3 and all((q.text, q.screen) in asked and q.declines for q in readers)
    assert [q.text for q in new if q.chat == "and-apple"] == ["What did Reliance close at?", "And Apple?"]
    assert all(q.us_access for q in new if q.screen == "us")  # a Reader can't open a US chat
