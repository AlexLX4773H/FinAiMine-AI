"""Read-only, version-checked access to the shared Delta warehouse."""

import threading
import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
from deltalake import DeltaTable

TABLES: dict[str, str] = {
    "gold_stock_features": "gold/stock_features",
    "gold_sentiment_agg": "gold/sentiment_agg",
    "gold_predictions": "gold/predictions",
    "gold_prediction_guesses": "gold/prediction_guesses",
    "gold_prediction_outcomes": "gold/prediction_outcomes",
    "gold_prediction_backtests": "gold/prediction_backtests",
    "silver_news": "silver/news",
    "silver_fundamentals": "silver/fundamentals",
    "silver_mutual_funds": "silver/mutual_funds",
}

NIFTY_TICKER = "^NSEI"

T = TypeVar("T")


@dataclass
class _Cached:
    frame: pd.DataFrame
    version: int | None  # None when the table does not exist
    checked_at: float


@dataclass(frozen=True)
class _Memo:
    token: Hashable
    value: Any


class Warehouse:
    """Caches each table as a DataFrame and re-reads it only when its Delta version moves.

    The Delta log is consulted at most once per ``recheck_s`` seconds per table. Values derived
    from the tables (``derived``, ``memo``) are cached beside them, one entry per name, and rebuilt
    when what they were built from changes. A cached value is shared by every caller: treat it as
    immutable.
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
        self._memos: dict[Hashable, _Memo] = {}
        self._lock = threading.Lock()

    def table(self, key: str) -> pd.DataFrame:
        """Return the table as a DataFrame, or an empty frame when it is missing.

        Raises KeyError for a key that is not in ``TABLES``. Every call returns a
        deep copy, so callers may mutate the result freely (on any pandas version)
        without touching the cache.
        """
        return self._entry(key).frame.copy()

    def _entry(self, key: str) -> _Cached:
        """The table's cache entry, re-read if its Delta version moved. The entry's frame is shared: never mutate it."""
        path = self.root / TABLES[key]
        with self._lock:
            now = self._clock()
            entry = self._cache.get(key)
            if entry is not None and now - entry.checked_at < self.recheck_s:
                return entry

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
            return entry

    def memo(self, name: Hashable, token: Hashable, build: Callable[[], T]) -> T:
        """``build()``, cached under ``name`` until it is asked for with a different ``token``.

        One entry per name: a new token replaces the old value. The lock is never held while
        building, so two first callers may both build; the last write wins and both are correct.
        The value is shared by every caller and must not be mutated.
        """
        with self._lock:
            hit = self._memos.get(name)
        if hit is not None and hit.token == token:
            return hit.value
        value = build()
        with self._lock:
            self._memos[name] = _Memo(token=token, value=value)
        return value

    def derived(
        self, keys: tuple[str, ...], name: str, builder: Callable[..., T], extra: Hashable = ()
    ) -> T:
        """``builder(*frames)`` over the tables ``keys``, cached until any of their versions (or ``extra``) changes.

        The builder gets copies of the tables, so it may mutate them; what it returns is shared.
        The versions in the token are those of the very frames the builder is given.
        """
        entries = [self._entry(key) for key in keys]
        token = (tuple(entry.version for entry in entries), extra)
        return self.memo((keys, name), token, lambda: builder(*(entry.frame.copy() for entry in entries)))
