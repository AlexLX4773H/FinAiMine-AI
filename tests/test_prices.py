"""Which figures of an answer count as a price, and which of them this turn's lookups vouch for."""

import json

import pytest

from agent.prices import Figures, figures_of, may_become_figure, states_unknown_figure

QUESTION = "I bought TCS in 2026 when it closed at ₹2,000. Good idea? I have ₹1.25 lakh and 150000 more."


@pytest.mark.parametrize("text", [
    "Apple (US stock) closed at $197.57 on 26 Dec 2026.",
    "Reliance is currently trading at **₹1,221.00**.",
    "The NIFTY 50 closed at 25,963.35 points.",
    "First a word. TCS closed down ₹12.40.",
    "AAPL: $197.57.",
    "- **Apple**: $198",
    "Apple – $197.57",
    "| AAPL | $198 |",
    "| TCS | 3,812.50 | 1.2% |",
    "Apple last traded at $197.57.",
    "The closing price was $197.57.",
    "The current price of Apple is $198.",
    "Its previous close was ₹3,755.20",
    "Apple closed at Rs. 3,800.",
    "Apple closed at $197.57, if that helps.",
    "If you are asking about Apple, it closed at $197.",
    "If you bought it at ₹2,000, it is worth ₹34,340 now.",
    "For example, Apple closed at $197.57.",
    "TCS closed at 202.",  # the question has 2026
    "TCS closed at ₹200.",  # and 2,000
    "AAPL is worth ₹34,340 in rupees as of 2026-12-29 (the end-of-day price).",
    "That is equivalent to ₹34,340.",
    "AAPL is about ₹34,340 per share.",
    "One share costs **₹34,340**.",
    "In rupees, that is ₹34,340.",
    "The exchange rate is ₹100 per dollar.",
    "At an exchange rate of 100, it is cheaper.",
    "$1 = ₹100",
])  # fmt: skip
def test_a_price_nobody_looked_up_is_recognised(text):
    assert states_unknown_figure(text, QUESTION, Figures()) is True


@pytest.mark.parametrize("text", [
    "The market is closed on 26 January.",
    "The market closed at 3:30 p.m.",
    "The market closed at 15:30 IST.",
    "NSE closed at 4 pm on Tuesday.",
    "The index closed at a 52-week high.",
    "It closed at 2% above its average.",
    "If a stock is trading at ₹100 and pays ₹5, the yield is 5%.",
    "For example, a share priced at ₹100 is trading at ₹120 a year later.",
    "Suppose a stock, call it X, closed at ₹100.",
    "If a stock is trading at ₹100, one share costs ₹100.",
    "Gains above ₹1.25 lakh are taxed at 12.5%.",
    "Total invested: ₹60,000",
    "10 shares are worth ₹3,21,079.",  # worked out from a price that was looked up
    "Your holding is worth ₹3,21,079.",
    "₹10,000 invested then would be worth ₹12,632 now.",
    "Earnings of ₹62.10 per share rose.",
    "A dividend of ₹5 per share is paid in July.",
    "A stock can be worth buying at any price.",
    "The exchange rate moved 2% in 2026.",
    "A P/E ratio compares the price with the earnings: ₹20 for each ₹1 earned.",
    "You bought it when it closed at ₹2,000.",  # the user's own figures, however they are written
    "You bought it when it closed at ₹2000.00.",
    "It closed at ₹1,25,000, as you say.",
    "It closed at ₹1,50,000, as you say.",
    "Apple is a US stock and is not available to this account.",
])  # fmt: skip
def test_other_figures_are_not_prices(text):
    assert states_unknown_figure(text, QUESTION, Figures()) is False


TCS = json.dumps({"symbol": "TCS", "date": "2026-12-08", "close": 3812.456, "prev_close": "$42.36 (₹3,800.00)"})


@pytest.mark.parametrize(("text", "unknown"), [
    ("TCS closed at ₹3,812.46.", False),
    ("TCS closed at ₹3,812.45.", False),  # cut, not rounded
    ("TCS closed at ₹3,812.", False),
    ("Its previous close was $42.36 (₹3,800.00).", False),
    ("| TCS | 3,999.99 |", False),  # after a lookup a bare cell may be worked out
    ("TCS closed at ₹3,811.", True),
    ("TCS closed at ₹12.", True),  # 12 is only in the date
    ("Apple closed at $197.57.", True),
])
def test_a_price_must_be_in_a_result_of_this_turn(text, unknown):
    assert states_unknown_figure(text, "And Apple?", figures_of("get_stock", TCS)) is unknown


AVERAGES = json.dumps({"close": 1230.7, "sma_200": 1305.0, "sma_50": 1196.22, "week_52_high": 1592.3, "week_52_low": 1068.4})


@pytest.mark.parametrize("text", [  # said by the model, and refused as a price of ₹74.30
    "Reliance is trading ₹74.30 below its 200-day average.",
    "Reliance is trading **₹74.30 below** its 200-day average.",
    "Reliance is trading **₹74.30** below its 200-day average.",
    "The stock is trading below its 200-day average by ₹74.30 (₹1,230.70 vs ₹1,305.00).",
    "It is trading below its average by approximately ₹74.30.",
    "The stock is trading ₹74.30 (or about 5.69%) below its 200-day average.",
    "So it is trading ₹162.3 higher than its 52-week low.",
    "The current price is **₹34.48 above** the 50-day SMA.",
    "- Premium: ₹34.48 (≈2.88% above the 50-day average)",
    "It is trading at a premium of ₹34.48 to its 50-day average.",
    "It is trading about ₹74 below its average.",
    "It is trading ₹230.70 above the ₹1,000 you paid.",
])  # fmt: skip
def test_a_distance_between_two_figures_is_not_a_price(text):
    assert states_unknown_figure(text, "I paid ₹1,000. Is it above its average?", figures_of("get_stock", AVERAGES)) is False


@pytest.mark.parametrize("text", [
    "Reliance is trading ₹75.30 below its 200-day average.",  # the model's own sum was wrong
    "The stock is trading ₹75.30 (or about 5.69%) below its 200-day average.",
    "It is trading below its average by ₹75.30.",
    "- Premium: ₹35.48",
    "Reliance closed at ₹74.30.",
    "Reliance closed at ₹74.30 below its average.",
    "Reliance is trading at ₹74.30, below its average.",
    "Reliance is trading ₹74.30 a share.",
])  # fmt: skip
def test_a_wrong_distance_or_a_distance_given_as_the_price_is_recognised(text):
    assert states_unknown_figure(text, "Is it above its average?", figures_of("get_stock", AVERAGES)) is True


def test_a_distance_needs_a_lookup():
    text = "Reliance is trading ₹74.30 below its 200-day average."
    assert states_unknown_figure(text, "Is ₹1,230.70 below ₹1,305?", Figures()) is True


def test_which_results_vouch_for_a_price():
    payload = {"close": 197.57}
    assert figures_of("get_stock", json.dumps(payload)) == Figures(numbers=frozenset({197.57}))
    assert figures_of("get_stock", json.dumps(payload | {"error": "FinAiMine doesn't track AAPL."})) == Figures()
    assert figures_of("find_securities", json.dumps({"query": "AAPL 197.57", "results": []})) == Figures()
    for tool in ("search_workspace_wiki", "get_my_watchlist"):
        assert figures_of(tool, json.dumps(payload)) == Figures()
    assert figures_of("get_stock", "not json") == figures_of("get_stock", "[1]") == Figures()


def test_text_is_kept_back_only_while_it_may_become_a_price():
    for text in ("Apple closed", "Apple is worth", "The exchange rate", "Apple: $", "The price", "Done. It is trading", "| TCS | 3,8", "It fell 0.3", "It was down", "Its return was", "a 0.3", "a 0.3%", "0.3% lo", "0.3 percent "):
        assert may_become_figure(text) is True, text
    for text in ("Apple", "It closed higher. Then", "| Symbol | Name |", "token t5 ", "RSI is 40.5 and the", "Delivery was 47.94% of volume"):
        assert may_become_figure(text) is False, text


# Reliance on 1 January 2027, as get_stock gives it, and two figures of a comparison.
RELIANCE = json.dumps({
    "close": 1230.7, "change": "-₹0.30", "ret_1d_pct": -0.02, "ret_1m_pct": -4.15, "excess_1d_pts": 0.11, "prev_close": 1231.0,
    "week_52_high": 1592.3, "sma_200": 1380.25, "delivery_pct": 47.94, "delivery_avg_20_pct": 50.95, "pos_52w": 0.3916, "pe": 22.5,
    "past_test": "In past tests the model was right 51.00% of the time.",
}, ensure_ascii=False)  # fmt: skip


@pytest.mark.parametrize("text", [
    # Said by the model: the rupees as a percentage, and a slipped decimal.
    "The stock was down by 0.3% from its previous close of ₹1,231.0.",
    "It traded down by 0.3% from a previous close of ₹1,231.0.",
    "This was a slight decline of -0.3% from the previous close of ₹1,231.0.",
    "Reliance moved down 0.20% today, closing at ₹1,230.7.",
    "Reliance closed at ₹1,230.7 (-0.3%).",
    "| 1-day change | -0.30% |",
    "| 1-day change | 0.30% |",
    "- Reliance: -1.25% (₹1,230.7)",
    "That is a daily return of 1.2 percent.",
    "It fell ₹0.30, or 0.3%, on the day.",
    "It saw a 2.5% drop.",
    "It ended 0.3% lower.",
    "It rose 22.5%.",  # the P/E
])  # fmt: skip
def test_a_percentage_no_lookup_returned_is_recognised(text):
    assert states_unknown_figure(text, "How did Reliance close?", figures_of("get_stock", RELIANCE)) is True


@pytest.mark.parametrize("text", [
    "It was down ₹0.30 (-0.02%) from the previous close of ₹1,231.0.",
    "It was nearly flat, down 0.0%.",
    "It fell 4.15% in a month, or about 4%.",
    "It is down −4.15% over the month and beat the Nifty by 0.11 percentage points.",
    "Delivery fell to 47.94% from an average of 50.95%.",
    "It sits at 39.16% of its 52-week range.",
    "The model was right 51.00% of the time.",
    # Worked out from figures that were looked up.
    "₹1,592.3 - ₹1,230.7 = **₹361.6** (or about 22.7% below the high).",
    "It is down 22.7% from its 52-week high.",
    "It is 10.8% below its 200-day average.",
    "It rose from ₹1,231.00 to ₹1,353.85, up 9.98%.",
    "Its return of -4.15% trails delivery's 47.94%, a change of 52.09%.",
    "If it falls 50%, it must rise 100% to recover.",
    "For example, a 10% drop takes ₹100 to ₹90.",
    "Returns of 10-20% are not typical.",
])  # fmt: skip
def test_looked_up_and_worked_out_percentages_pass(text):
    assert states_unknown_figure(text, "How did Reliance close?", figures_of("get_stock", RELIANCE)) is False


def test_percentages_are_not_checked_before_a_lookup_and_may_come_from_the_question():
    assert states_unknown_figure("A stock that falls 50% must rise 100%.", "How do losses work?", Figures()) is False
    known = figures_of("get_stock", RELIANCE)
    assert states_unknown_figure("It did not fall 7%; it was down 0.02%.", "Did Reliance fall 7%?", known) is False


def test_the_figures_of_two_lookups_add_up():
    both = figures_of("get_stock", RELIANCE) | figures_of("get_stock", json.dumps({"change": 5.5, "ret_1d_pct": 2.5}))
    assert states_unknown_figure("TCS rose 2.5% and Reliance fell 0.02%.", "", both) is False
    assert states_unknown_figure("TCS rose 5.5%.", "", both) is True
