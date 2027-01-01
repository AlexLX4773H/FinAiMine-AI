"""Which country a tool result is from, and its amounts as the screen shows them.

A question is asked on one country's screen. The tools can also read the other country's data when the
account may see it. The model never converts money: an amount from the other country reaches it as finished
text in the screen's currency with the original in brackets. Index levels are points, so they stay numbers.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
import json
from typing import Any

from core.calc import rupees_text
from core.forecasts import SHOWN_DP
from core.markets import IN, US, Market, MarketId
from core.money import FxRate, fx_on, money_text
from core.stock_rows import normalise_symbol
from core.universe import Universe, UniverseStock
from core.warehouse import Warehouse

MAX_TOOL_OUTPUT_CHARS = 6000
BOTH = "both"
COUNTRY_NAMES: dict[MarketId, str] = {"IN": "India", "US": "US"}
NO_RATE_NOTE = "No exchange rate is stored for this day, so amounts are in their own currency."

_INDEX_ALIASES: dict[str, MarketId] = {
    **dict.fromkeys(("nifty50", "nifty 50", "^nsei"), IN.id),
    **dict.fromkeys(("s&p 500", "s&p500", "sp500", "sp 500", "^gspc"), US.id),
}


@dataclass(frozen=True)
class MarketData:
    """One country's tables and tracked stocks, and today's date there. ``warehouse.market`` says which country."""

    warehouse: Warehouse
    universe: Universe
    today: date

    @property
    def market(self) -> Market:
        return self.warehouse.market


# The tools are described in India's words. On the US screen these stand in for them.
_US_WORDS: tuple[tuple[str, str], ...] = (
    ("NSE stocks, mutual funds, and NIFTY 50", "US stocks and the S&P 500"),
    ("an NSE stock symbol (e.g. RELIANCE)", "a US stock symbol (e.g. AAPL)"),
    ("an NSE symbol or 'nifty50'", "a US symbol or 'sp500'"),
    ("NSE", "US"),
    ("NIFTY 50", "S&P 500"),
    ("Nifty 50", "S&P 500"),
    ("rupees", "dollars"),
    ("delivery, ", ""),
    ("delivery spikes, ", ""),
    ("delivery_spike, ", ""),
    ("stocks and mutual funds with", "stocks with"),
)
_COUNTRY_HINTS: dict[MarketId, str] = {
    "IN": " For US stocks pass country 'us'; otherwise leave country out.",
    "US": " For Indian stocks pass country 'india'; otherwise leave country out.",
}


def describe(text: str, screen: Market, *, choice: bool = False) -> str:
    """A tool's description in the screen's words. ``choice`` explains its ``country`` argument."""
    if screen == US:
        for indian, american in _US_WORDS:
            text = text.replace(indian, american)
    return text + _COUNTRY_HINTS[screen.id] if choice else text


def index_of(raw: object) -> MarketId | None:
    """The country whose index goes by this name, or None."""
    return _INDEX_ALIASES.get(str(raw or "").strip().lower())


def source_names(market: Market, source: str) -> str:
    """The tables as the user sees them: ``us_gold_stock_features`` for a US one."""
    return ",".join(market.db_prefix + table for table in source.split(","))


def _short_percents(value: Any, key: str = "") -> Any:
    """``value`` with its percentages at two decimals: the model wrote 0.0561 as 0.56%."""
    if isinstance(value, dict):
        return {name: _short_percents(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [_short_percents(item, key) for item in value]
    if isinstance(value, float) and key.endswith(("_pct", "_pts")):
        return round(value, SHOWN_DP) + 0.0  # never -0.0
    return value


def dumps(payload: dict[str, Any]) -> str:
    return json.dumps(_short_percents(payload), ensure_ascii=False, allow_nan=False)


def serialise(payload: dict[str, Any], list_targets: Sequence[tuple[dict[str, Any], str]] = ()) -> str:
    """Serialise ``payload`` to JSON, trimming list targets to stay within ``MAX_TOOL_OUTPUT_CHARS``."""
    encoded = dumps(payload)
    if len(encoded) <= MAX_TOOL_OUTPUT_CHARS:
        return encoded
    if list_targets:
        payload["truncated"] = True
        while len(dumps(payload)) > MAX_TOOL_OUTPUT_CHARS:
            non_empty = [
                (container, key)
                for container, key in list_targets
                if isinstance(container.get(key), list) and container[key]
            ]
            if not non_empty:
                break
            container, key = max(non_empty, key=lambda pair: len(pair[0][pair[1]]))
            container[key].pop()
        encoded = dumps(payload)
    return encoded


def _tracked(data: MarketData, raw: str) -> UniverseStock | None:
    wanted = normalise_symbol(raw)
    names = {wanted, wanted.replace(".", "-")} if data.market == US else {wanted}  # BRK.B is listed as BRK-B
    return next((stock for stock in data.universe.stocks if stock.symbol in names), None)


def points_text(level: float | None) -> str | None:
    """An index level or move as text: the model wrote a bare one with a currency."""
    return None if level is None else f"{level:,.2f} points"


class Result:
    """One tool result in the making: finds its stocks, writes its amounts and says which country it is from.

    With no ``other`` country and an Indian screen, nothing about countries is added.
    """

    def __init__(self, screen: MarketData, other: MarketData | None) -> None:
        self._screen = screen
        self._other = other
        self._tagged = other is not None or screen.market == US
        self._rates: dict[str | None, FxRate | None] = {}
        self._same_symbol: list[str] = []
        self._mentioned: set[MarketId] = set()

    # ---- where to look -----------------------------------------------------------------

    @property
    def countries(self) -> list[MarketData]:
        """The screen's country, then the other one if this account may see it."""
        return [self._screen] if self._other is None else [self._screen, self._other]

    def chosen(self, country: str | None) -> MarketData:
        """The country named by a tool's ``country`` argument; the screen's without one."""
        return next((data for data in self.countries if self.name(data).lower() == country), self._screen)

    def find(self, raw: str, country: str | None = None) -> tuple[MarketData, UniverseStock] | None:
        """The tracked stock with this symbol: the chosen country's, else the other's."""
        first = self.chosen(country)
        ordered = [first, *(data for data in self.countries if data is not first)]
        hits = [(data, stock) for data in ordered if (stock := _tracked(data, raw)) is not None]
        if not hits:
            return None
        for data, stock in hits[1:]:
            self.mention(data)
            note = f"{stock.symbol} is also on the {self.name(data)} screen: {stock.name}."
            if note not in self._same_symbol:
                self._same_symbol.append(note)
        return hits[0]

    def mention(self, data: MarketData) -> None:
        """Remember that the result names a stock of this country besides the ones it is about."""
        self._mentioned.add(data.market.id)

    @staticmethod
    def name(data: MarketData) -> str:
        return COUNTRY_NAMES[data.market.id]

    def is_foreign(self, data: MarketData) -> bool:
        return data.market != self._screen.market

    def stock_name(self, data: MarketData, name: str) -> str:
        """The company's name, saying which country it is from when it isn't the screen's: the model copies names."""
        return f"{name} ({'Indian' if data.market == IN else 'US'} stock)" if self.is_foreign(data) else name

    # ---- amounts -----------------------------------------------------------------------

    def _rate(self, day: str | None) -> FxRate | None:
        if day not in self._rates:
            self._rates[day] = None if day is None else fx_on(self._screen.warehouse, date.fromisoformat(day))
        return self._rates[day]

    def price(self, data: MarketData, amount: float | None, day: str | None) -> float | str | None:
        """A price of ``day``: a number in the screen's own currency, or converted text from the other country."""
        if amount is None or not self.is_foreign(data):
            return amount
        return money_text(amount, data.market.id, self._screen.market.id, self._rate(day))

    def change(self, data: MarketData, amount: float | None, day: str | None) -> str | None:
        """A price's move as text with its currency: the model wrote a bare -0.3 as 0.3%."""
        if self.is_foreign(data):
            return self.price(data, amount, day)
        return money_text(amount, data.market.id, data.market.id, None)

    def large(self, data: MarketData, amount: float | None, day: str | None) -> str | None:
        """A market value or yearly figure as text; ``day`` is the country's latest session."""
        if self.is_foreign(data):
            return self.price(data, amount, day)
        return rupees_text(amount) if data.market == IN else money_text(amount, US.id, US.id, None)

    # ---- the finished text -------------------------------------------------------------

    def text(
        self,
        payload: dict[str, Any],
        trim: Sequence[tuple[dict[str, Any], str]] = (),
        *,
        found: Sequence[MarketData],
        subject: str | None = "These stocks are",
        money: bool = True,
    ) -> str:
        """The payload as JSON, with the country of the data in ``found`` and how its amounts were written.

        ``subject`` begins the sentence that names the other screen; None when the payload marks its rows
        itself. ``money`` is False when the payload has no amounts. ``trim`` names the lists to shorten when it is too long.
        """
        if not self._tagged or not found:
            return serialise(payload, trim)
        ids = {data.market.id for data in found}
        # First in the result: a small model overlooks what follows sixty figures.
        lead: dict[str, Any] = {"country": BOTH if len(ids) > 1 else COUNTRY_NAMES[next(iter(ids))]}
        tags: dict[str, Any] = {}
        if money and self._screen.market == US and US.id in ids:
            tags["currency"] = US.currency
        foreign = next((data for data in found if self.is_foreign(data)), None)
        if foreign is not None and subject is not None:
            lead["other_screen"] = f"{subject} on the {self.name(foreign)} screen. Say so first."
        used = [rate for rate in self._rates.values() if rate is not None]
        if used:
            latest = max(used, key=lambda rate: rate.date)
            tags.update({"fx_rate": round(latest.rate, 2), "fx_date": latest.date.isoformat()})
        if len(set(used)) > 1:
            tags["fx_rates"] = [
                {"amounts_of": day, "fx_rate": round(rate.rate, 2), "fx_date": rate.date.isoformat()}
                for day, rate in sorted((day, rate) for day, rate in self._rates.items() if day and rate)
            ]
        missing = sorted(day or "an unknown day" for day, rate in self._rates.items() if rate is None)
        if missing and used:
            tags["fx_note"] = f"No exchange rate is stored for {', '.join(missing)}: those amounts are in their own currency."
        elif missing:
            tags["fx_note"] = NO_RATE_NOTE
        if self._same_symbol:
            tags["same_symbol"] = " ".join(self._same_symbol)
        if US.id in self._mentioned - ids:
            tags["uses_us"] = True
        payload.update(tags)
        # The lead is left out of the size, so that it never costs an Indian answer one of its rows.
        serialise(payload, trim)
        return dumps({**lead, **payload})


def result_country(tool_output: str) -> str | None:
    """The ``country`` of a tool's JSON output: ``India``, ``US``, ``both``, or None when it names none."""
    try:
        parsed = json.loads(tool_output)
    except (TypeError, ValueError):
        return None
    country = parsed.get("country") if isinstance(parsed, dict) else None
    return country if country in (*COUNTRY_NAMES.values(), BOTH) else None


def result_uses_us(tool_output: str) -> bool:
    """True when a tool's JSON output marks itself ``uses_us``: a wiki result, or one that only names a US stock."""
    try:
        parsed = json.loads(tool_output)
    except (TypeError, ValueError):
        return False
    return isinstance(parsed, dict) and parsed.get("uses_us") is True
