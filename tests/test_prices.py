"""Which figures of an answer count as a price, and which of them this turn's lookups vouch for."""

import json

import pytest

from agent.prices import figures_of, may_become_price, states_unknown_price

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
    assert states_unknown_price(text, QUESTION, set()) is True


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
    assert states_unknown_price(text, QUESTION, set()) is False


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
    assert states_unknown_price(text, "And Apple?", figures_of("get_stock", TCS)) is unknown


def test_which_results_vouch_for_a_price():
    payload = {"close": 197.57}
    assert figures_of("get_stock", json.dumps(payload)) == {197.57}
    assert figures_of("get_stock", json.dumps(payload | {"error": "FinAiMine doesn't track AAPL."})) == set()
    assert figures_of("find_securities", json.dumps({"query": "AAPL 197.57", "results": []})) == set()
    for tool in ("search_workspace_wiki", "get_my_watchlist"):
        assert figures_of(tool, json.dumps(payload)) == set()
    assert figures_of("get_stock", "not json") == figures_of("get_stock", "[1]") == set()


def test_text_is_kept_back_only_while_it_may_become_a_price():
    for text in ("Apple closed", "Apple is worth", "The exchange rate", "Apple: $", "The price", "Done. It is trading", "| TCS | 3,8"):
        assert may_become_price(text) is True, text
    for text in ("Apple", "It closed higher. Then", "| Symbol | Name |"):
        assert may_become_price(text) is False, text
