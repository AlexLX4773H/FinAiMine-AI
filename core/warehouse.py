"""Read-only, version-checked access to one country's tables in the shared Delta warehouse."""

import ctypes
import inspect
import sys
import threading
import time
from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
import pyarrow as pa
from deltalake import DeltaTable
from pyarrow.dataset import Dataset, Expression, ParquetFileFragment, ParquetFragmentScanOptions, Scanner, field
from pyarrow.fs import LocalFileSystem, SubTreeFileSystem
from pyarrow.parquet import ParquetFile, filters_to_expression

from core.markets import IN, Market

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
    "silver_fx_rates": "silver/fx_rates",
}

# The columns this service uses. ``table`` reads these and no others.
HISTORY = (
    "ticker", "date", "open", "high", "low", "close", "volume", "delivery_pct", "delivery_spike", "avg_sentiment",
    "news_count",
)  # fmt: skip
COLUMNS: dict[str, tuple[str, ...]] = {
    "gold_stock_features": HISTORY + (
        "delivery_qty", "week_52_high", "week_52_low", "dist_52w", "volatility_20d", "rsi_14", "macd", "macd_signal",
        "macd_hist", "sma_20", "sma_50", "sma_200", "atr_14",
    ),
    "gold_sentiment_agg": (
        "ticker", "date", "avg_sentiment", "news_count", "bullish_count", "bearish_count", "neutral_count",
    ),
    "gold_predictions": (
        "ticker", "as_of_date", "_predicted_at", "predicted_return", "baseline_return", "implied_close",
        "beats_baseline", "model_version", "horizon", "test_direction_accuracy", "baseline_direction_accuracy",
        "test_mae_return", "baseline_mae_return", "train_end_date",
    ),
    "gold_prediction_guesses": (
        "guess_id", "model_id", "ticker", "horizon", "as_of_date", "issued_at", "target_date_est", "direction",
        "predicted_return", "implied_close",
    ),
    "gold_prediction_outcomes": ("guess_id", "target_date", "realized_return", "counted", "right", "reason"),
    "gold_prediction_backtests": ("model_id", "horizon", "right_pct", "always_up_pct", "created_at"),
    "silver_news": (
        "ticker", "headline", "source", "url", "published_at_local", "published_at_ist", "content", "sentiment_label",
        "sentiment_compound",
    ),
    "silver_fundamentals": (
        "ticker", "period", "revenue", "net_income", "eps", "pe_ratio", "market_cap", "debt_to_equity", "pb_ratio",
        "dividend_yield", "profit_margin",
    ),
    "silver_mutual_funds": ("scheme_code", "scheme_name", "date", "nav"),
    "silver_fx_rates": ("rate_date", "base", "quote", "rate"),
}  # fmt: skip

BATCH_ROWS = 16384
_BUFFER = 256 * 1024
_STREAM = ParquetFragmentScanOptions(pre_buffer=False, use_buffered_stream=True, buffer_size=_BUFFER)
# Older supported Arrow releases lack the option to discard parquet metadata.
_SCAN_OPTIONS = {"cache_metadata": False} if "cache_metadata" in inspect.signature(Dataset.scanner).parameters else {}

T = TypeVar("T")


@dataclass
class _Cached:
    table: DeltaTable | None
    version: int | None  # None when the table does not exist
    checked_at: float


@dataclass(frozen=True)
class _Memo:
    token: Hashable
    value: Any


@dataclass(frozen=True)
class FeatureHistory:
    """The price history (``HISTORY`` columns) and a reader for every column of the rows with these raw dates."""

    rows: pd.DataFrame
    current: Callable[[list], pd.DataFrame]


def release_build_memory() -> None:
    """Give freed pages back to the system: Arrow's decoder buffers and, on glibc, NumPy's and pandas' arenas."""
    pa.default_memory_pool().release_unused()
    if sys.platform == "linux":
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(ctypes.c_size_t(0))


class Warehouse:
    """One country's Delta tables, and the values built from them.

    The Delta log is consulted at most once per ``recheck_s`` seconds per table. A table's rows are
    never kept: only its version is, beside the values derived from it (``derived``, ``memo``), one
    entry per name, rebuilt when what they were built from changes. A cached value is shared by
    every caller: treat it as immutable.

    ``table`` loads a whole table. For one that grows every day, ``pin`` its version and read it
    with ``batches`` and ``rows``.
    """

    def __init__(
        self,
        root: Path,
        market: Market = IN,
        recheck_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.root = Path(root)
        self.market = market
        self.recheck_s = recheck_s
        self._clock = clock
        self._pinned = False
        self._datasets: dict[str, Dataset] = {}  # of a pinned view, whose files can't change
        self._cache: dict[str, _Cached] = {}
        self._memos: dict[Hashable, _Memo] = {}
        self._lock = threading.Lock()
        self._build_locks: dict[Hashable, threading.Lock] = {}
        self._table_locks = {key: threading.Lock() for key in TABLES}

    # ---- versions ----------------------------------------------------------------------

    def _path(self, key: str) -> Path:
        return self.root / (self.market.db_prefix + TABLES[key])

    def _entry(self, key: str) -> _Cached:
        """The table's current version, looked up again once it is ``recheck_s`` old."""
        if self._pinned:
            return self._cache[key]
        path = str(self._path(key))
        with self._table_locks[key]:
            now = self._clock()
            entry = self._cache.get(key)
            if entry is not None and now - entry.checked_at < self.recheck_s:
                return entry
            table = DeltaTable(path) if DeltaTable.is_deltatable(path) else None
            version = None if table is None else table.version()
            if entry is not None and entry.version == version:
                entry.checked_at = now
            else:
                entry = self._cache[key] = _Cached(table=table, version=version, checked_at=now)
            return entry

    def versions(self, keys: tuple[str, ...]) -> tuple[int | None, ...]:
        """The versions of these tables, for a ``memo`` token."""
        return tuple(self._entry(key).version for key in keys)

    def pin(self, keys: tuple[str, ...]) -> "Warehouse":
        """A view of these tables that stays on the versions they have now, however long it is used."""
        view = Warehouse(self.root, self.market)
        view._cache = {key: self._entry(key) for key in keys}
        view._pinned = True
        return view

    # ---- reading -----------------------------------------------------------------------

    def table(self, key: str) -> pd.DataFrame:
        """The table's ``COLUMNS``, or an empty frame when it is missing. The caller owns the frame.

        Raises KeyError for a key that is not in ``TABLES``.
        """
        return _read(key, self._entry(key))

    def columns(self, key: str) -> tuple[str, ...]:
        """The names of the columns the table has; none when it is missing."""
        table = self._entry(key).table
        return () if table is None else tuple(f.name for f in table.schema().fields)

    def _dataset(self, key: str, table: DeltaTable) -> Dataset:
        # Arrow's own local streams, so that a small buffer refill doesn't go through Python.
        dataset = self._datasets.get(key)
        if dataset is None:
            files = SubTreeFileSystem(self._path(key).resolve().as_posix(), LocalFileSystem())
            dataset = table.to_pyarrow_dataset(filesystem=files)
            if self._pinned:  # listing a table of 500 folders takes longer than reading a page of it
                self._datasets[key] = dataset
        return dataset

    @staticmethod
    def _fragments(dataset: Dataset, predicate: Expression | None = None) -> Iterator[ParquetFileFragment]:
        """The files that can hold matching rows. Copies, so a kept dataset doesn't collect the metadata of files read."""
        for fragment in dataset.get_fragments(filter=predicate):
            yield dataset.format.make_fragment(fragment.path, fragment.filesystem, fragment.partition_expression)

    def rows(self, key: str, columns: tuple[str, ...], filters: list[tuple]) -> pd.DataFrame:
        """The matching rows, read one row group at a time. ``filters`` is Arrow's ``[(column, op, value), ...]``."""
        entry = self._entry(key)
        if entry.table is None:
            return pd.DataFrame()
        dataset = self._dataset(key, entry.table)
        projection = [c for c in columns if c in dataset.schema.names]
        predicate = filters_to_expression(filters)
        pieces = []
        for fragment in self._fragments(dataset, predicate):
            for group in fragment.split_by_row_group():
                found = group.scanner(
                    schema=dataset.schema, columns=projection, filter=predicate, batch_size=BATCH_ROWS,
                    fragment_scan_options=_STREAM, fragment_readahead=1, batch_readahead=1, use_threads=False,
                    **_SCAN_OPTIONS,
                ).to_table()  # fmt: skip
                if len(found):
                    pieces.append(found)
        if not pieces:
            return dataset.schema.empty_table().select(projection).to_pandas()
        return pa.concat_tables(pieces).to_pandas(split_blocks=True, use_threads=False)

    def batches(self, key: str, columns: tuple[str, ...]) -> Iterator[pd.DataFrame]:
        """Every row in the table's order, at most ``BATCH_ROWS`` at a time. Nothing when the table is missing."""
        entry = self._entry(key)
        if entry.table is None:
            return
        dataset = self._dataset(key, entry.table)
        projection = [c for c in columns if c in dataset.schema.names]
        for fragment in self._fragments(dataset):
            # A dataset scanner may decode a whole row group ahead of its consumer, so a file is
            # streamed directly. Arrow handles those that lack a column: the partition's own, or one
            # added to the table later.
            with ParquetFile(
                fragment.path, filesystem=dataset.filesystem, pre_buffer=False, buffer_size=_BUFFER
            ) as parquet:
                schema = parquet.schema_arrow
                if all(c in schema.names and schema.field(c).type == dataset.schema.field(c).type for c in projection):
                    batches = parquet.iter_batches(columns=projection, batch_size=BATCH_ROWS, use_threads=False)
                else:
                    batches = fragment.to_batches(
                        schema=dataset.schema, columns=projection, batch_size=BATCH_ROWS, use_threads=False
                    )
                for batch in batches:
                    if len(batch):
                        yield batch.to_pandas(split_blocks=True, use_threads=False)

    # ---- derived values ----------------------------------------------------------------

    def memo(self, name: Hashable, token: Hashable, build: Callable[[], T]) -> T:
        """``build()``, cached under ``name`` until it is asked for with a different ``token``.

        One entry per name: a new token replaces the old value. One build at a time per name: the
        others wait for it and share its value. No other lock is held while building, so a builder
        may read the warehouse. The value is shared by every caller and must not be mutated.
        """
        with self._lock:
            lock = self._build_locks.setdefault(name, threading.Lock())
        with lock:
            hit = self._memos.get(name)
            if hit is None or hit.token != token:
                hit = self._memos[name] = _Memo(token=token, value=build())
            return hit.value

    def derived(
        self,
        keys: tuple[str, ...],
        name: str,
        builder: Callable[..., T],
        extra: Hashable = (),
        *,
        feature_history: bool = False,
    ) -> T:
        """``builder(*frames)`` over the tables ``keys``, cached until any of their versions (or ``extra``) changes.

        The builder owns the frames, so it may mutate them; what it returns is shared. The versions
        in the token are those of the very frames the builder is given. With ``feature_history`` it
        gets a ``FeatureHistory`` for ``gold_stock_features``.
        """
        entries = [self._entry(key) for key in keys]
        token = (tuple(entry.version for entry in entries), extra)

        def build() -> T:
            return builder(
                *(
                    _feature_history(entry) if feature_history and key == "gold_stock_features" else _read(key, entry)
                    for key, entry in zip(keys, entries)
                )
            )

        return self.memo((keys, name), token, build)


def _feature_history(entry: _Cached) -> FeatureHistory:
    """Both reads use the same version."""
    key = "gold_stock_features"
    return FeatureHistory(_read(key, entry, HISTORY), lambda dates: _read(key, entry, dates=dates))


def _read(
    key: str, entry: _Cached, projection: tuple[str, ...] | None = None, dates: list | None = None
) -> pd.DataFrame:
    if entry.table is None:
        return pd.DataFrame()
    dataset = entry.table.to_pyarrow_dataset()
    columns = [c for c in (projection or COLUMNS[key]) if c in dataset.schema.names]
    scanner = dataset.scanner(
        columns=columns, filter=None if dates is None else field("date").isin(dates), fragment_readahead=1,
        batch_readahead=1, use_threads=False, **_SCAN_OPTIONS,
    )  # fmt: skip
    if key == "gold_stock_features" and dates is None:
        frame = _features(scanner)
    else:
        frame = scanner.to_table().to_pandas(split_blocks=True, use_threads=False)
    if "ticker" in frame:
        frame["ticker"] = frame["ticker"].astype("category")
    return frame


def _features(scanner: Scanner) -> pd.DataFrame:
    """The price history, streamed into its final arrays so Arrow's and pandas' copies never exist together.

    Texts are shared between rows. Columns that are neither text nor double are left to Arrow.
    """
    schema = scanner.projected_schema
    size = scanner.count_rows()
    numbers = {f.name: np.empty(size, dtype=np.float64) for f in schema if pa.types.is_float64(f.type)}
    texts = {f.name: np.empty(size, dtype=object) for f in schema if pa.types.is_string(f.type)}
    other = [name for name in schema.names if name not in numbers and name not in texts]
    shared: dict[str | None, str | None] = {}
    rest = []
    start = 0
    for batch in scanner.to_batches():
        end = start + len(batch)
        for name, values in numbers.items():
            values[start:end] = batch.column(name).to_numpy(zero_copy_only=False)
        for name, values in texts.items():
            values[start:end] = [shared.setdefault(v, v) for v in batch.column(name).to_pylist()]
        if other:
            rest.append(batch.select(other))
        start = end
    data: dict[str, Any] = {**texts, **numbers}
    if other:
        table = pa.Table.from_batches(rest, schema=pa.schema([schema.field(name) for name in other]))
        data.update(table.to_pandas(split_blocks=True, use_threads=False).items())
    return pd.DataFrame(data, columns=schema.names, copy=False)
