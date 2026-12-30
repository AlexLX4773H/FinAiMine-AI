"""Country profiles for the Assistant, matching the Data service's market IDs."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping
from zoneinfo import ZoneInfo

MarketId = Literal["IN", "US"]


@dataclass(frozen=True)
class Market:
    id: MarketId
    query: str
    label: str
    currency: str
    tz: ZoneInfo
    index_ticker: str
    index_name: str
    db_prefix: str
    config_subdir: str


IN = Market("IN", "in", "India", "INR", ZoneInfo("Asia/Kolkata"), "^NSEI", "Nifty 50", "", "")
US = Market("US", "us", "United States", "USD", ZoneInfo("America/New_York"), "^GSPC", "S&P 500", "us_", "us")
MARKETS: Mapping[MarketId, Market] = MappingProxyType({"IN": IN, "US": US})
