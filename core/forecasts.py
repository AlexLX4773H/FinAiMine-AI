"""Multi-horizon prediction forecasts, history, rankings, and track record.

Reads ``gold_prediction_guesses``, ``gold_prediction_outcomes``, and ``gold_prediction_backtests``
through ``Warehouse.derived`` and mirrors FinAiMine-Data's counting rules for the default model.
Missing values stay ``None`` (never 0). No confidence or probability percentages are emitted.

What a tool returns is worded for a small local model: dates are written out, percentages have two
decimals and the past-test comparison is a finished phrase, because it gets those conversions wrong.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd

from core.calc import num, pct, round_or_none, round_price
from core.universe import Universe
from core.warehouse import Warehouse

DEFAULT_MODEL_ID = "pooled-gb"

GUESSES_TABLE = "gold_prediction_guesses"
OUTCOMES_TABLE = "gold_prediction_outcomes"
BACKTESTS_TABLE = "gold_prediction_backtests"
PREDICTION_TABLES = (GUESSES_TABLE, OUTCOMES_TABLE, BACKTESTS_TABLE)
PREDICTIONS_SOURCE = ",".join(PREDICTION_TABLES)

HISTORY_LIMIT = 10
TOP_LIMIT = 5
SHOWN_DP = 2

HorizonId = Literal["1D", "2D", "1W", "2W", "1M", "3M", "6M", "1Y"]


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
_GUESS_ROW_COLS = (
    "guess_id",
    "ticker",
    "horizon",
    "as_of_date",
    "target_date_est",
    "_direction",
    "_pred_ret",
    "_implied_close",
    "_scored",
    "_counted",
    "_right",
    "_out_target_date",
    "_realized_return",
    "_reason",
)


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


@dataclass(frozen=True)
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


def _to_entry(row: tuple[Any, ...]) -> _GuessEntry:
    (
        _guess_id,
        ticker,
        horizon,
        as_of_date,
        target_date_est,
        direction,
        pred_ret,
        implied_close,
        scored,
        counted,
        right,
        out_target_date,
        realized_return,
        reason,
    ) = row
    return _GuessEntry(
        ticker=str(ticker),
        horizon=str(horizon),
        as_of_date=str(as_of_date)[:10],
        target_date_est=_opt_text(target_date_est)[:10] if _opt_text(target_date_est) else None,
        direction=str(direction),
        predicted_return=num(pred_ret),
        implied_close=num(implied_close),
        scored=bool(scored),
        counted=_opt_bool(counted),
        right=_opt_bool(right),
        out_target_date=_opt_text(out_target_date)[:10] if _opt_text(out_target_date) else None,
        realized_return=num(realized_return),
        reason=_opt_text(reason),
    )


def _show_date(iso_date: str) -> str:
    """``2027-01-22`` as ``22 Jan 2027``."""
    d = date.fromisoformat(iso_date)
    return f"{d.day} {d:%b %Y}"


def _show_pct(ratio: float | None) -> float | None:
    return round_or_none(pct(ratio), SHOWN_DP)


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


def _prepare_outcomes(outcomes: pd.DataFrame) -> pd.DataFrame:
    if outcomes.empty or "guess_id" not in outcomes.columns:
        return pd.DataFrame(columns=["guess_id"])
    prepared = pd.DataFrame(
        {
            "guess_id": outcomes["guess_id"].astype(str),
            "_out_target_date": _iso_col(_optional_col(outcomes, "target_date")),
            "_realized_return": pd.to_numeric(
                _optional_col(outcomes, "realized_return"), errors="coerce"
            ).astype(float),
            "_counted": _bool_series(_optional_col(outcomes, "counted")),
            "_right": _bool_series(_optional_col(outcomes, "right")),
            "_reason": _optional_col(outcomes, "reason"),
        }
    )
    return prepared.drop_duplicates(subset=["guess_id"], keep="last")


def _build_snapshot(
    guesses: pd.DataFrame,
    outcomes: pd.DataFrame,
    backtests: pd.DataFrame,
) -> ForecastSnapshot:
    past_tests = _past_tests_map(backtests)
    if guesses.empty or not _REQUIRED_GUESS_COLS.issubset(guesses.columns):
        return ForecastSnapshot(
            has_guesses=False,
            as_of=None,
            latest_by_ticker={},
            latest_by_horizon={},
            history_by_ticker_horizon={},
            horizon_live={},
            stock_horizon_live={},
            past_tests=past_tests,
        )

    sub = guesses[guesses["model_id"].astype(str) == DEFAULT_MODEL_ID]
    if sub.empty:
        return ForecastSnapshot(
            has_guesses=False,
            as_of=None,
            latest_by_ticker={},
            latest_by_horizon={},
            history_by_ticker_horizon={},
            horizon_live={},
            stock_horizon_live={},
            past_tests=past_tests,
        )

    pred_ret = pd.to_numeric(sub["predicted_return"], errors="coerce").astype(float)
    raw_dir = _optional_col(sub, "direction")
    raw_issued = _optional_col(sub, "issued_at")

    g = pd.DataFrame(
        {
            "guess_id": sub["guess_id"].astype(str),
            "ticker": sub["ticker"].astype(str).str.upper(),
            "horizon": sub["horizon"].astype(str),
            "as_of_date": _iso_col(sub["as_of_date"]),
            "_issued_sort": raw_issued.fillna("").astype(str),
            "target_date_est": _iso_col(_optional_col(sub, "target_date_est")),
            "_direction": _direction_series(raw_dir, pred_ret),
            "_pred_ret": pred_ret,
            "_implied_close": pd.to_numeric(
                _optional_col(sub, "implied_close"), errors="coerce"
            ).astype(float),
        }
    )

    # A guess without a usable date can't be placed in time, so it is left out rather than shown.
    g = g[g["as_of_date"].notna()].reset_index(drop=True)
    as_of_values = g["as_of_date"]
    as_of = str(as_of_values.max())[:10] if not as_of_values.empty else None

    out_df = _prepare_outcomes(outcomes)
    if out_df.empty:
        g["_scored"] = False
        g["_out_target_date"] = None
        g["_realized_return"] = np.nan
        g["_counted"] = pd.Series(pd.NA, index=g.index, dtype="boolean")
        g["_right"] = pd.Series(pd.NA, index=g.index, dtype="boolean")
        g["_reason"] = None
    else:
        scored_ids = set(out_df["guess_id"].tolist())
        g["_scored"] = g["guess_id"].isin(scored_ids)
        g = g.merge(out_df, on="guess_id", how="left")
        g["_counted"] = g["_counted"].astype("boolean")
        g["_right"] = g["_right"].astype("boolean")

    # Vectorised live scoring sums matching FinAiMine-Data's _live_score rules.
    done = g["_counted"].fillna(False).to_numpy(dtype=bool) & g["_right"].notna().to_numpy(dtype=bool)
    is_right = done & g["_right"].fillna(False).to_numpy(dtype=bool)
    is_pending = ~g["_scored"].to_numpy(dtype=bool)
    score_cols = pd.DataFrame(
        {
            "ticker": g["ticker"],
            "horizon": g["horizon"],
            "_done": done.astype(np.int64),
            "_is_right": is_right.astype(np.int64),
            "_is_pending": is_pending.astype(np.int64),
        }
    )

    horizon_live: dict[str, LiveRecord] = {}
    h_agg = score_cols.groupby("horizon", sort=False)[["_done", "_is_right", "_is_pending"]].sum()
    for hid, done_n, right_n, pending_n in h_agg.itertuples(name=None):
        horizon_live[str(hid)] = _make_live_record(int(done_n), int(right_n), int(pending_n))

    stock_horizon_live: dict[tuple[str, str], LiveRecord] = {}
    sh_agg = score_cols.groupby(["ticker", "horizon"], sort=False)[
        ["_done", "_is_right", "_is_pending"]
    ].sum()
    for (ticker, hid), done_n, right_n, pending_n in sh_agg.itertuples(name=None):
        stock_horizon_live[(str(ticker), str(hid))] = _make_live_record(
            int(done_n), int(right_n), int(pending_n)
        )

    # Sort once newest-first: mirrors FinAiMine-Data's _sort_guesses_newest_first.
    ordered = g.sort_values(
        ["as_of_date", "_issued_sort", "guess_id"],
        ascending=[False, False, False],
    )

    # Latest row per (ticker, horizon); skip if newest row has non-finite predicted_return.
    latest_df = ordered.drop_duplicates(subset=["ticker", "horizon"], keep="first")
    latest_by_ticker: dict[str, dict[str, _GuessEntry]] = {}
    latest_by_horizon: dict[str, dict[str, _GuessEntry]] = {}
    for row in latest_df.loc[:, _GUESS_ROW_COLS].itertuples(index=False, name=None):
        entry = _to_entry(row)
        if entry.predicted_return is None:
            continue
        latest_by_ticker.setdefault(entry.ticker, {})[entry.horizon] = entry
        latest_by_horizon.setdefault(entry.horizon, {})[entry.ticker] = entry

    # Keep only the newest HISTORY_LIMIT guesses per (ticker, horizon) for fast lookups.
    hist_df = ordered.groupby(["ticker", "horizon"], sort=False).head(HISTORY_LIMIT)
    history_map: dict[tuple[str, str], list[_GuessEntry]] = {}
    for row in hist_df.loc[:, _GUESS_ROW_COLS].itertuples(index=False, name=None):
        entry = _to_entry(row)
        if entry.predicted_return is None:
            continue
        history_map.setdefault((entry.ticker, entry.horizon), []).append(entry)
    history_by_ticker_horizon = {key: tuple(entries) for key, entries in history_map.items()}

    return ForecastSnapshot(
        has_guesses=True,
        as_of=as_of,
        latest_by_ticker=latest_by_ticker,
        latest_by_horizon=latest_by_horizon,
        history_by_ticker_horizon=history_by_ticker_horizon,
        horizon_live=horizon_live,
        stock_horizon_live=stock_horizon_live,
        past_tests=past_tests,
    )


def load_forecast_snapshot(wh: Warehouse) -> ForecastSnapshot:
    """Return the cached default-model forecast snapshot for ``wh``."""
    return wh.derived(PREDICTION_TABLES, "forecast_snapshot", _build_snapshot)


def _forecast_item(snap: ForecastSnapshot, entry: _GuessEntry, spec: HorizonSpec) -> dict[str, Any]:
    item: dict[str, Any] = {
        "horizon": spec.id,
        "direction": entry.direction,
        "predicted_return_pct": _show_pct(entry.predicted_return),
        "implied_close": round_price(entry.implied_close),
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


def forecasts_for(wh: Warehouse, ticker: str) -> list[dict[str, Any]]:
    """Latest compact forecast per horizon (1D..1Y) for the default model and one ticker."""
    snap = load_forecast_snapshot(wh)
    by_horizon = snap.latest_by_ticker.get(ticker.upper())
    if not by_horizon:
        return []
    out: list[dict[str, Any]] = []
    for spec in HORIZONS:
        entry = by_horizon.get(spec.id)
        if entry is not None:
            out.append(_forecast_item(snap, entry, spec))
    return out


def stock_forecasts_with_record(
    wh: Warehouse, ticker: str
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
        item = _forecast_item(snap, entry, spec)
        item["live"] = live.as_dict()
        items.append(item)
    return max(as_ofs, default=None), items, missing, snap.has_guesses


def stock_history(
    wh: Warehouse, ticker: str, horizon: str
) -> tuple[str | None, dict[str, Any] | None, list[dict[str, Any]], dict[str, Any], bool]:
    """One stock's latest guess, up to 10 recent guesses, and live record for ``horizon``."""
    snap = load_forecast_snapshot(wh)
    upper = ticker.upper()
    hid = horizon.upper()
    spec = HORIZON_BY_ID[hid]
    live = snap.stock_horizon_live.get((upper, hid), _EMPTY_LIVE).as_dict()
    entries = snap.history_by_ticker_horizon.get((upper, hid), ())
    latest_entry = snap.latest_by_ticker.get(upper, {}).get(hid)
    latest = _forecast_item(snap, latest_entry, spec) if latest_entry is not None else None
    history: list[dict[str, Any]] = []
    for entry in entries:
        result = _result_label(entry)
        item: dict[str, Any] = {
            "as_of_date": _show_date(entry.as_of_date),
            "target_date": _show_date(_target_date_for(entry, spec.sessions)),
            "direction": entry.direction,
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


def strongest_for_horizon(
    wh: Warehouse, uni: Universe, horizon: str
) -> tuple[str | None, int | None, int | None, list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Counts and top 5 up/down guesses over enabled stocks for ``horizon``."""
    snap = load_forecast_snapshot(wh)
    hid = horizon.upper()
    spec = HORIZON_BY_ID[hid]
    if not snap.has_guesses:
        return None, None, None, [], [], False

    by_ticker = snap.latest_by_horizon.get(hid, {})
    rows: list[tuple[str, str, _GuessEntry]] = []
    for stock in sorted(uni.stocks, key=lambda s: s.symbol):
        entry = by_ticker.get(stock.ticker.upper())
        if entry is not None and entry.predicted_return is not None:
            rows.append((stock.symbol, stock.name, entry))

    as_of = max((entry.as_of_date for _, _, entry in rows), default=None)
    ups = [(sym, name, entry) for sym, name, entry in rows if entry.direction == "UP"]
    downs = [(sym, name, entry) for sym, name, entry in rows if entry.direction == "DOWN"]
    ups.sort(key=lambda item: (-(item[2].predicted_return or 0.0), item[0]))
    downs.sort(key=lambda item: (item[2].predicted_return or 0.0, item[0]))

    def _pack(item: tuple[str, str, _GuessEntry]) -> dict[str, Any]:
        sym, name, entry = item
        return {
            "symbol": sym,
            "name": name,
            "direction": entry.direction,
            "predicted_return_pct": _show_pct(entry.predicted_return),
            "implied_close": round_price(entry.implied_close),
            "as_of_date": _show_date(entry.as_of_date),
            "target_date": _show_date(_target_date_for(entry, spec.sessions)),
        }

    return as_of, len(ups), len(downs), [_pack(x) for x in ups[:TOP_LIMIT]], [_pack(x) for x in downs[:TOP_LIMIT]], True
