"""Multi-horizon prediction forecasts, history, rankings, and track record.

Reads ``gold_prediction_guesses``, ``gold_prediction_outcomes``, and ``gold_prediction_backtests``
and mirrors FinAiMine-Data's counting rules for the default model. The first two grow by thousands
of rows a day, so they are read in pieces and reduced to the counts and each period's newest guesses.
Missing values stay ``None`` (never 0). No confidence or probability percentages are emitted.

What a tool returns is worded for a small local model: dates are written out, percentages have two
decimals and the past-test comparison is a finished phrase, because it gets those conversions wrong.
"""

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd

from core.calc import num, pct, round_or_none, round_price
from core.markets import IN
from core.universe import Universe
from core.warehouse import COLUMNS, Warehouse, release_build_memory

DEFAULT_MODEL_ID = "pooled-gb"

GUESSES_TABLE = "gold_prediction_guesses"
OUTCOMES_TABLE = "gold_prediction_outcomes"
BACKTESTS_TABLE = "gold_prediction_backtests"
PREDICTION_TABLES = (GUESSES_TABLE, OUTCOMES_TABLE, BACKTESTS_TABLE)
PREDICTIONS_SOURCE = ",".join(PREDICTION_TABLES)

HISTORY_LIMIT = 10
TOP_LIMIT = 5
SHOWN_DP = 2
REDUCE_ROWS = 100_000  # guesses held as text at a time while the table is read

HorizonId = Literal["1D", "2D", "1W", "2W", "1M", "3M", "6M", "1Y"]
# Writes a guess's implied close for the reader, given the day the guess was made.
WritePrice = Callable[[float | None, str], object]


@dataclass(frozen=True)
class HorizonSpec:
    id: HorizonId
    sessions: int
    experimental: bool = False


HORIZONS: tuple[HorizonSpec, ...] = (
    HorizonSpec("1D", 1, False),
    HorizonSpec("2D", 2, False),
    HorizonSpec("1W", 5, False),
    HorizonSpec("2W", 10, False),
    HorizonSpec("1M", 21, False),
    HorizonSpec("3M", 63, False),
    HorizonSpec("6M", 126, True),
    HorizonSpec("1Y", 252, True),
)
HORIZON_BY_ID: dict[str, HorizonSpec] = {h.id: h for h in HORIZONS}
HORIZON_IDS: tuple[str, ...] = tuple(h.id for h in HORIZONS)

_REQUIRED_GUESS_COLS = frozenset(
    {"guess_id", "model_id", "ticker", "horizon", "as_of_date", "predicted_return"}
)
_SERIES = ["ticker", "horizon"]
# What an outcome says about its guess, as bits.
_SCORED, _DONE, _RIGHT = 1, 2, 4


@dataclass(frozen=True)
class LiveRecord:
    counted: int
    right: int
    right_pct: float | None
    pending: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "counted": self.counted,
            "right": self.right,
            "right_pct": self.right_pct,
            "pending": self.pending,
        }


@dataclass(frozen=True, slots=True)  # tens of thousands are kept
class _GuessEntry:
    ticker: str
    horizon: str
    as_of_date: str
    target_date_est: str | None
    direction: str
    predicted_return: float | None
    implied_close: float | None
    scored: bool
    counted: bool | None
    right: bool | None
    out_target_date: str | None
    realized_return: float | None
    reason: str | None


@dataclass(frozen=True, eq=False)
class ForecastSnapshot:
    has_guesses: bool
    as_of: str | None
    latest_by_ticker: Mapping[str, Mapping[str, _GuessEntry]]
    latest_by_horizon: Mapping[str, Mapping[str, _GuessEntry]]
    history_by_ticker_horizon: Mapping[tuple[str, str], tuple[_GuessEntry, ...]]
    horizon_live: Mapping[str, LiveRecord]
    stock_horizon_live: Mapping[tuple[str, str], LiveRecord]
    past_tests: Mapping[str, str]


_EMPTY_LIVE = LiveRecord(counted=0, right=0, right_pct=None, pending=0)


def add_weekdays(iso_date: str, sessions: int) -> str:
    """Advance ``sessions`` Mon-Fri weekdays from ``iso_date`` to estimate a trading date."""
    d = date.fromisoformat(str(iso_date)[:10])
    remaining = max(0, int(sessions))
    while remaining > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            remaining -= 1
    return d.isoformat()


def _opt_text(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _opt_bool(value: object) -> bool | None:
    if value is None or pd.isna(value):
        return None
    return bool(value)


def _bool_series(values: pd.Series) -> pd.Series:
    """Nullable boolean series regardless of reader dtype."""
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.astype("boolean")
    return values.map(_opt_bool).astype("boolean")


def _direction_series(raw_dir: pd.Series, pred_ret: pd.Series) -> pd.Series:
    upper = raw_dir.fillna("").astype(str).str.strip().str.upper()
    is_up = upper.isin(("UP", "BULLISH"))
    is_down = upper.isin(("DOWN", "BEARISH"))
    fallback_up = pred_ret.notna() & (pred_ret >= 0.0)
    return pd.Series(
        np.where(is_up, "UP", np.where(is_down, "DOWN", np.where(fallback_up, "UP", "DOWN"))),
        index=raw_dir.index,
        dtype=object,
    )


def _optional_col(frame: pd.DataFrame, name: str) -> pd.Series:
    if name in frame.columns:
        return frame[name]
    return pd.Series(np.full(len(frame), None, dtype=object), index=frame.index, dtype=object)


def _iso_col(values: pd.Series) -> pd.Series:
    """``YYYY-MM-DD`` text, or None where the value is missing or not a date."""
    days = pd.to_datetime(values.astype(str).str.slice(0, 10), format="%Y-%m-%d", errors="coerce")
    return days.dt.strftime("%Y-%m-%d").astype(object).where(days.notna(), None)


def _make_live_record(counted: int, right: int, pending: int) -> LiveRecord:
    return LiveRecord(
        counted=counted,
        right=right,
        right_pct=round(right / counted * 100.0, SHOWN_DP) if counted else None,
        pending=pending,
    )


def _target_date_for(entry: _GuessEntry, sessions: int) -> str:
    if entry.out_target_date is not None:
        return entry.out_target_date
    if entry.target_date_est is not None:
        return entry.target_date_est
    return add_weekdays(entry.as_of_date, sessions)


def _show_date(iso_date: str) -> str:
    """``2027-01-22`` as ``22 Jan 2027``."""
    d = date.fromisoformat(iso_date)
    return f"{d.day} {d:%b %Y}"


def _show_pct(ratio: float | None) -> float | None:
    return round_or_none(pct(ratio), SHOWN_DP)


def _no_change(wh: Warehouse, entry: "_GuessEntry") -> bool:
    """A US guess shown as 0.00%: the model sees no difference from the stock's usual move, so it is no guess up or
    down, though the table files it as one. India's answers keep the filed direction, as its dashboard does."""
    return wh.market != IN and _show_pct(entry.predicted_return) == 0


def _shown_direction(wh: Warehouse, entry: "_GuessEntry") -> str:
    return "NO CHANGE" if _no_change(wh, entry) else entry.direction


def _past_test_text(right_pct: float | None, always_up_pct: float | None) -> str | None:
    if right_pct is None or always_up_pct is None:
        return None
    right, always_up = round(right_pct, SHOWN_DP), round(always_up_pct, SHOWN_DP)
    verdict = "better than" if right > always_up else "worse than" if right < always_up else "the same as"
    return (
        f"In past tests on all stocks, the model was right {right:.2f}% of the time. That is {verdict} "
        f"always guessing up, which was right {always_up:.2f}% of the time."
    )


def _past_tests_map(backtests: pd.DataFrame) -> dict[str, str]:
    if backtests.empty or not {"model_id", "horizon"}.issubset(backtests.columns):
        return {}
    sub = backtests[backtests["model_id"].astype(str) == DEFAULT_MODEL_ID]
    if sub.empty:
        return {}
    if "created_at" in sub.columns:
        sub = sub.sort_values("created_at", kind="mergesort", na_position="first")
    latest = sub.drop_duplicates(subset=["horizon"], keep="last")
    out: dict[str, str] = {}
    for row in latest.to_dict(orient="records"):
        text = _past_test_text(num(row.get("right_pct")), num(row.get("always_up_pct")))
        if text is not None:
            out[str(row["horizon"])] = text
    return out


_HEX_ID = re.compile("[0-9a-f]{32}").fullmatch


def _id_keys(ids: pd.Series) -> np.ndarray:
    """Guess ids as sortable bytes: 17 for a usual one, which is 32 hex digits.

    Any other id keeps its text. The first byte tells the two apart, and the last is never zero,
    because NumPy drops trailing zeros.
    """
    texts = map(str, ids.to_numpy(dtype=object))  # iterating the Series itself is ten times slower
    return np.array(
        [b"H" + bytes.fromhex(text) + b"!" if _HEX_ID(text) else b"S" + text.encode() + b"!" for text in texts],
        dtype="S",
    )


def _normalise_guesses(frame: pd.DataFrame) -> pd.DataFrame:
    """The columns the snapshot needs. A guess without a usable date can't be placed in time, so it is left out."""
    returns = pd.to_numeric(frame["predicted_return"], errors="coerce").astype(float)
    guesses = pd.DataFrame(
        {
            "guess_id": frame["guess_id"].astype(str),
            "ticker": frame["ticker"].astype(str).str.upper(),
            "horizon": frame["horizon"].astype(str),
            "as_of_date": _iso_col(frame["as_of_date"]),
            "_issued_sort": _optional_col(frame, "issued_at").fillna("").astype(str),
            "target_date_est": _iso_col(_optional_col(frame, "target_date_est")),
            "_direction": _direction_series(_optional_col(frame, "direction"), returns),
            "_pred_ret": returns,
            "_implied_close": pd.to_numeric(_optional_col(frame, "implied_close"), errors="coerce").astype(float),
        }
    )
    return guesses[guesses["as_of_date"].notna()]


def _newest(guesses: pd.DataFrame) -> pd.DataFrame:
    """Each series' newest ``HISTORY_LIMIT`` guesses, newest first, ordered as FinAiMine-Data orders them."""
    ordered = guesses.sort_values(["as_of_date", "_issued_sort", "guess_id"], ascending=False)
    return ordered.groupby(_SERIES, sort=False).head(HISTORY_LIMIT)


def _pieces(batches: Iterable[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    """The default model's guesses, about ``REDUCE_ROWS`` at a time."""
    held: list[pd.DataFrame] = []
    for batch in batches:
        held.append(batch[batch["model_id"].astype(str) == DEFAULT_MODEL_ID])
        if sum(map(len, held)) >= REDUCE_ROWS:
            yield pd.concat(held, ignore_index=True)
            held = []
    if any(map(len, held)):
        yield pd.concat(held, ignore_index=True)


def _apply_outcomes(
    batches: Iterable[pd.DataFrame], ids: np.ndarray, shown: np.ndarray
) -> tuple[np.ndarray, dict[bytes, tuple[str | None, float | None, bool | None, bool | None, str | None]]]:
    """Each guess's outcome bits, in the order of the sorted ``ids``, and the outcomes of the ``shown`` ones.

    A guess with several outcomes keeps the table's last.
    """
    status = np.zeros(len(ids), dtype=np.uint8)
    details = {}
    for batch in batches:
        keys = _id_keys(batch["guess_id"])
        at = np.minimum(np.searchsorted(ids, keys), len(ids) - 1)
        known = ids[at] == keys
        batch, keys, at = batch[known], keys[known], at[known]
        counted = _bool_series(_optional_col(batch, "counted"))
        right = _bool_series(_optional_col(batch, "right"))
        done = (counted.fillna(False) & right.notna()).to_numpy(dtype=bool)
        is_right = done & right.fillna(False).to_numpy(dtype=bool)
        status[at] = _SCORED + _DONE * done + _RIGHT * is_right  # for a repeated id, NumPy keeps the last value
        wanted = shown[at]
        if wanted.any():
            rows = batch[wanted]
            details.update(
                zip(
                    keys[wanted].tolist(),
                    zip(
                        _iso_col(_optional_col(rows, "target_date")),
                        map(num, _optional_col(rows, "realized_return")),
                        map(_opt_bool, counted[wanted]),
                        map(_opt_bool, right[wanted]),
                        map(_opt_text, _optional_col(rows, "reason")),
                    ),
                )
            )
    return status, details


def _build_snapshot(
    guess_batches: Iterable[pd.DataFrame],
    outcome_batches: Iterable[pd.DataFrame],
    backtests: pd.DataFrame,
) -> ForecastSnapshot:
    """The snapshot of these tables. Of all but the newest guesses only an id and a series code are held."""
    codes: dict[tuple[str, str], int] = {}
    key_parts: list[np.ndarray] = []
    code_parts: list[np.ndarray] = []
    newest = pd.DataFrame()
    has_guesses = False
    as_of: str | None = None
    for piece in _pieces(guess_batches):
        has_guesses = True
        guesses = _normalise_guesses(piece)
        if guesses.empty:
            continue
        key_parts.append(_id_keys(guesses["guess_id"]))
        series = guesses.groupby(_SERIES, sort=False)
        numbers = np.array([codes.setdefault(key, len(codes)) for key in series.size().index], dtype=np.int32)
        code_parts.append(numbers[series.ngroup().to_numpy()])
        as_of = max(filter(None, (as_of, guesses["as_of_date"].max())))
        newest = _newest(pd.concat([newest, guesses], ignore_index=True))

    counts = np.zeros((3, len(codes)), dtype=np.int64)
    latest_by_ticker: dict[str, dict[str, _GuessEntry]] = {}
    latest_by_horizon: dict[str, dict[str, _GuessEntry]] = {}
    history: dict[tuple[str, str], list[_GuessEntry]] = {}
    if codes:
        ids, position = np.unique(np.concatenate(key_parts), return_inverse=True)
        series_code = np.concatenate(code_parts)
        del key_parts, code_parts
        newest_keys = _id_keys(newest["guess_id"])
        shown = np.zeros(len(ids), dtype=bool)
        shown[np.searchsorted(ids, newest_keys)] = True
        status, details = _apply_outcomes(outcome_batches, ids, shown)
        of_guess = status[position]
        for row, matches in enumerate((of_guess & _DONE > 0, of_guess & _RIGHT > 0, of_guess == 0)):
            counts[row] = np.bincount(series_code[matches], minlength=len(codes))

        texts: dict[str, str] = {}  # each date once
        seen: set[tuple[str, str]] = set()
        for key, row in zip(newest_keys.tolist(), newest.itertuples(index=False, name=None)):
            _, ticker, horizon, as_of_date, _, target, direction, predicted, implied = row
            series_key = (ticker, horizon)
            is_latest = series_key not in seen
            seen.add(series_key)
            predicted = num(predicted)
            if predicted is None:  # shown nowhere, and an older guess doesn't take its place as the latest
                continue
            out_target, realized, counted, right, reason = details.get(key, (None,) * 5)
            entry = _GuessEntry(
                ticker=ticker,
                horizon=horizon,
                as_of_date=texts.setdefault(as_of_date, as_of_date),
                target_date_est=None if _opt_text(target) is None else texts.setdefault(target, target),
                direction=direction,
                predicted_return=predicted,
                implied_close=num(implied),
                scored=key in details,
                counted=counted,
                right=right,
                out_target_date=_opt_text(out_target),
                realized_return=realized,
                reason=reason,
            )
            history.setdefault(series_key, []).append(entry)
            if is_latest:
                latest_by_ticker.setdefault(ticker, {})[horizon] = entry
                latest_by_horizon.setdefault(horizon, {})[ticker] = entry

    by_horizon: dict[str, np.ndarray] = {}
    for (_, horizon), code in codes.items():
        by_horizon[horizon] = by_horizon.get(horizon, 0) + counts[:, code]
    return ForecastSnapshot(
        has_guesses=has_guesses,
        as_of=as_of,
        latest_by_ticker=latest_by_ticker,
        latest_by_horizon=latest_by_horizon,
        history_by_ticker_horizon={key: tuple(entries) for key, entries in history.items()},
        horizon_live={horizon: _make_live_record(*map(int, total)) for horizon, total in by_horizon.items()},
        stock_horizon_live={key: _make_live_record(*map(int, counts[:, code])) for key, code in codes.items()},
        past_tests=_past_tests_map(backtests),
    )


def load_forecast_snapshot(wh: Warehouse) -> ForecastSnapshot:
    """Return the cached default-model forecast snapshot for ``wh``."""
    tables = wh.pin(PREDICTION_TABLES)

    def build() -> ForecastSnapshot:
        usable = _REQUIRED_GUESS_COLS.issubset(tables.columns(GUESSES_TABLE))
        scored = "guess_id" in tables.columns(OUTCOMES_TABLE)
        snap = _build_snapshot(
            tables.batches(GUESSES_TABLE, COLUMNS[GUESSES_TABLE]) if usable else (),
            tables.batches(OUTCOMES_TABLE, COLUMNS[OUTCOMES_TABLE]) if scored else (),
            tables.table(BACKTESTS_TABLE),
        )
        release_build_memory()
        return snap

    return wh.memo("forecast_snapshot", tables.versions(PREDICTION_TABLES), build)


def _as_number(price: float | None, _day: str) -> object:
    return price


def _forecast_item(
    wh: Warehouse, snap: ForecastSnapshot, entry: _GuessEntry, spec: HorizonSpec, write: WritePrice
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "horizon": spec.id,
        "direction": _shown_direction(wh, entry),
        "predicted_return_pct": _show_pct(entry.predicted_return),
        "implied_close": write(round_price(entry.implied_close), entry.as_of_date),
        "as_of_date": _show_date(entry.as_of_date),
        "target_date": _show_date(_target_date_for(entry, spec.sessions)),
        "past_test": snap.past_tests.get(spec.id),
    }
    if spec.experimental:
        item["experimental"] = True
    return item


def _result_label(entry: _GuessEntry) -> str:
    if not entry.scored:
        return "waiting"
    if not entry.counted:
        return "not counted"
    return "right" if entry.right else "wrong"


def forecasts_for(wh: Warehouse, ticker: str, write: WritePrice = _as_number) -> list[dict[str, Any]]:
    """Latest compact forecast per horizon (1D..1Y) for the default model and one ticker."""
    snap = load_forecast_snapshot(wh)
    by_horizon = snap.latest_by_ticker.get(ticker.upper())
    if not by_horizon:
        return []
    out: list[dict[str, Any]] = []
    for spec in HORIZONS:
        entry = by_horizon.get(spec.id)
        if entry is not None:
            out.append(_forecast_item(wh, snap, entry, spec, write))
    return out


def stock_forecasts_with_record(
    wh: Warehouse, ticker: str, write: WritePrice = _as_number
) -> tuple[str | None, list[dict[str, Any]], list[str], bool]:
    """Latest forecast per horizon plus this stock's own live record for each period."""
    snap = load_forecast_snapshot(wh)
    upper = ticker.upper()
    by_horizon = snap.latest_by_ticker.get(upper, {})
    items: list[dict[str, Any]] = []
    missing: list[str] = []
    as_ofs: list[str] = []
    for spec in HORIZONS:
        entry = by_horizon.get(spec.id)
        if entry is None:
            missing.append(spec.id)
            continue
        as_ofs.append(entry.as_of_date)
        live = snap.stock_horizon_live.get((upper, spec.id), _EMPTY_LIVE)
        item = _forecast_item(wh, snap, entry, spec, write)
        item["live"] = live.as_dict()
        items.append(item)
    return max(as_ofs, default=None), items, missing, snap.has_guesses


def stock_history(
    wh: Warehouse, ticker: str, horizon: str, write: WritePrice = _as_number
) -> tuple[str | None, dict[str, Any] | None, list[dict[str, Any]], dict[str, Any], bool]:
    """One stock's latest guess, up to 10 recent guesses, and live record for ``horizon``."""
    snap = load_forecast_snapshot(wh)
    upper = ticker.upper()
    hid = horizon.upper()
    spec = HORIZON_BY_ID[hid]
    live = snap.stock_horizon_live.get((upper, hid), _EMPTY_LIVE).as_dict()
    entries = snap.history_by_ticker_horizon.get((upper, hid), ())
    latest_entry = snap.latest_by_ticker.get(upper, {}).get(hid)
    latest = _forecast_item(wh, snap, latest_entry, spec, write) if latest_entry is not None else None
    history: list[dict[str, Any]] = []
    for entry in entries:
        result = _result_label(entry)
        item: dict[str, Any] = {
            "as_of_date": _show_date(entry.as_of_date),
            "target_date": _show_date(_target_date_for(entry, spec.sessions)),
            "direction": _shown_direction(wh, entry),
            "predicted_return_pct": _show_pct(entry.predicted_return),
            "realized_return_pct": _show_pct(entry.realized_return) if entry.scored else None,
            "result": result,
        }
        if result == "not counted" and entry.reason:
            item["reason"] = entry.reason
        history.append(item)
    as_of = latest_entry.as_of_date if latest_entry is not None else None
    return as_of, latest, history, live, snap.has_guesses


def track_record(wh: Warehouse) -> list[dict[str, Any]]:
    """All-stocks live and past-test track record for every horizon (1D..1Y)."""
    snap = load_forecast_snapshot(wh)
    records: list[dict[str, Any]] = []
    for spec in HORIZONS:
        live = snap.horizon_live.get(spec.id, _EMPTY_LIVE)
        record: dict[str, Any] = {
            "horizon": spec.id,
            "live": live.as_dict(),
            "past_test": snap.past_tests.get(spec.id),
        }
        if spec.experimental:
            record["experimental"] = True
        records.append(record)
    return records


def _guesses_for_horizon(wh: Warehouse, uni: Universe, horizon: str) -> list[tuple[str, str, _GuessEntry]]:
    """Symbol, name and latest guess of every enabled stock that has one for ``horizon``."""
    by_ticker = load_forecast_snapshot(wh).latest_by_horizon.get(horizon.upper(), {})
    entries = ((stock, by_ticker.get(stock.ticker.upper())) for stock in sorted(uni.stocks, key=lambda s: s.symbol))
    return [(s.symbol, s.name, e) for s, e in entries if e is not None and e.predicted_return is not None]


def no_change_count(wh: Warehouse, uni: Universe, horizon: str) -> int:
    """How many stocks are in neither count of ``strongest_for_horizon`` (always 0 for India)."""
    return sum(_no_change(wh, entry) for _, _, entry in _guesses_for_horizon(wh, uni, horizon))


def strongest_for_horizon(
    wh: Warehouse, uni: Universe, horizon: str, write: WritePrice = _as_number
) -> tuple[str | None, int | None, int | None, list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Counts and top 5 up/down guesses over enabled stocks for ``horizon``."""
    snap = load_forecast_snapshot(wh)
    hid = horizon.upper()
    spec = HORIZON_BY_ID[hid]
    if not snap.has_guesses:
        return None, None, None, [], [], False

    rows = _guesses_for_horizon(wh, uni, hid)
    as_of = max((entry.as_of_date for _, _, entry in rows), default=None)
    rows = [row for row in rows if not _no_change(wh, row[2])]
    ups = [(sym, name, entry) for sym, name, entry in rows if entry.direction == "UP"]
    downs = [(sym, name, entry) for sym, name, entry in rows if entry.direction == "DOWN"]
    ups.sort(key=lambda item: (-(item[2].predicted_return or 0.0), item[0]))
    downs.sort(key=lambda item: (item[2].predicted_return or 0.0, item[0]))

    def _pack(item: tuple[str, str, _GuessEntry]) -> dict[str, Any]:
        sym, name, entry = item
        return {
            "symbol": sym,
            "name": name,
            "direction": _shown_direction(wh, entry),
            "predicted_return_pct": _show_pct(entry.predicted_return),
            "implied_close": write(round_price(entry.implied_close), entry.as_of_date),
            "as_of_date": _show_date(entry.as_of_date),
            "target_date": _show_date(_target_date_for(entry, spec.sessions)),
        }

    return as_of, len(ups), len(downs), [_pack(x) for x in ups[:TOP_LIMIT]], [_pack(x) for x in downs[:TOP_LIMIT]], True
