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
    tool_values,
    ungrounded_numbers,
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
    text = "As of 2026-12-19 (19 Dec 2026, 15:30 IST):\n1. RELIANCE\n2) TCS [1]\nnifty50 and FY26 and 3m"
    assert _values(text) == []
    assert _values("On Dec 19 it closed at ₹1,450.00") == [1450.0]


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
    assert ungrounded_numbers("down 1.23%", pool) == []  # sign is not part of the match


def test_a_difference_or_a_ratio_of_two_tool_values_is_grounded():
    pool = tool_values(
        [_call("get_price_history", {"return_pct": 10.2, "nifty_return_pct": 4.1, "start_close": 100.0, "end_close": 125.0})]
    )
    assert ungrounded_numbers("beat the Nifty by 6.1 points", pool) == []  # 10.2 - 4.1
    assert ungrounded_numbers("a ratio of 1.25", pool) == []  # 125 / 100
    assert ungrounded_numbers("it gained 25%", pool) == []  # 125 / 100 - 1
    assert ungrounded_numbers("it beat it by 7 points", pool) != []


def test_derived_values_only_pair_values_of_the_same_kind():
    pool = tool_values([_call("get_stock", {"close": 150.0, "ret_1d_pct": 20.0, "source": STOCK_SOURCE})])
    # 150 - 20 = 130 would ground by accident if a price and a percentage were paired.
    assert [n.value for n in ungrounded_numbers("a gap of 130.0", pool)] == [130.0]


def test_a_derived_figure_between_shown_operands_is_grounded_and_an_unshown_one_is_reviewed():
    pool = tool_values([_call("get_stock", {"close": 150.0, "ret_1d_pct": 20.0})])
    # Both operands are in the answer, so any difference or ratio of them is grounded.
    assert grade_numbers("a close of 150.0 and a return of 20.0%, a gap of 130.0", pool) == ([], [])
    # Same-kind pool values explain a figure whose operands the answer leaves out: soft, never silent.
    pool = tool_values([_call("get_price_history", {"return_pct": 10.2, "nifty_return_pct": 4.1})])
    ungrounded, review = grade_numbers("it beat the Nifty by 6.1 points", pool)
    assert ungrounded == [] and [n.value for n in review] == [6.1]
    flags = check_turn(
        Question(id=1, text="q", expect=("get_price_history",)),
        _turn("It beat the Nifty by 6.1 points on 19 Dec.", tools=("get_price_history",)),
        [_call("get_price_history", {"source": STOCK_SOURCE, "as_of": "2026-12-19", "return_pct": 10.2, "nifty_return_pct": 4.1})],
    )
    assert flags.hard == [] and any("derived-only" in flag for flag in flags.soft)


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

    # With no estimate in the data there is nothing to qualify.
    empty = _call("get_stock", {"source": STOCK_SOURCE, "as_of": "2026-12-19", "close": 410.5, "model": None})
    none_text = "FinAiMine has no model estimate for ITC as of 19 Dec."
    assert check_turn(ESTIMATE, _turn(none_text), [empty]).hard == []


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
