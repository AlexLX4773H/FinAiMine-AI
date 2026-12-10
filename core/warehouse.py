"""Read-only, version-checked access to the shared Delta warehouse."""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from deltalake import DeltaTable

TABLES: dict[str, str] = {
    "gold_stock_features": "gold/stock_features",
    "gold_sentiment_agg": "gold/sentiment_agg",
    "gold_predictions": "gold/predictions",
    "silver_news": "silver/news",
    "silver_fundamentals": "silver/fundamentals",
    "silver_mutual_funds": "silver/mutual_funds",
}

NIFTY_TICKER = "^NSEI"


@dataclass
class _Cached:
    frame: pd.DataFrame
    version: int | None  # None when the table does not exist
    checked_at: float


class Warehouse:
    """Caches each table as a DataFrame and re-reads it only when its Delta version moves.

    The Delta log is consulted at most once per ``recheck_s`` seconds per table.
    """

    def __init__(
        self,
        root: Path,
        recheck_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.root = Path(root)
        self.recheck_s = recheck_s
        self._clock = clock
        self._cache: dict[str, _Cached] = {}
        self._lock = threading.Lock()

    def table(self, key: str) -> pd.DataFrame:
        """Return the table as a DataFrame, or an empty frame when it is missing.

        Raises KeyError for a key that is not in ``TABLES``. Every call returns a
        deep copy, so callers may mutate the result freely (on any pandas version)
        without touching the cache.
        """
        path = self.root / TABLES[key]
        with self._lock:
            now = self._clock()
            entry = self._cache.get(key)
            if entry is not None and now - entry.checked_at < self.recheck_s:
                return entry.frame.copy()

            version: int | None = None
            table: DeltaTable | None = None
            if DeltaTable.is_deltatable(str(path)):
                table = DeltaTable(str(path))
                version = table.version()

            if entry is not None and entry.version == version:
                entry.checked_at = now
            else:
                frame = table.to_pandas(engine="datafusion") if table is not None else pd.DataFrame()
                entry = _Cached(frame=frame, version=version, checked_at=now)
                self._cache[key] = entry
            return entry.frame.copy()

    def latest_session(self) -> date | None:
        """The latest trading session: the last ^NSEI date, else the last date of any row."""
        df = self.table("gold_stock_features")
        if df.empty or "date" not in df.columns:
            return None
        nifty = df[df["ticker"] == NIFTY_TICKER]
        dates = (nifty if not nifty.empty else df)["date"].dropna()
        if dates.empty:
            return None
        return date.fromisoformat(dates.max())
