"""Fund rows, fund detail and NAV history, built from ``silver_mutual_funds`` and nothing else.

A fund's series is its own NAV dates: funds have no market calendar, so nothing is aligned to
the stock sessions. Dates are normalised to ISO and the last row per date wins. A null NAV
stays a null point: a latest NAV that is null gives a null NAV and null returns, never an
older value. Numbers are rounded here, at the response boundary: NAVs to 4 dp, percents to 4 dp.
Missing is ``None``, never 0.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

import pandas as pd

from api.schemas import FundDetail, FundNav, FundReturns, FundRow, FundsResponse, NavPoint
from core.calc import (
    cagr_pct,
    dated,
    iso_dates,
    num,
    prev_value,
    round_or_none,
    round_value,
    spark_30,
    window_return_pct,
)
from core.universe import Universe
from core.warehouse import Warehouse

FUNDS_SOURCE = "silver_mutual_funds"

NAV_DP = 4  # NAVs

_FUND_COLUMNS = ["scheme_code", "date", "nav"]


def _round_nav(x: object) -> float | None:
    return round_or_none(x, NAV_DP)


def _empty_series() -> pd.Series:
    return pd.Series(dtype=float, index=pd.Index([], dtype=object))


def _fund_frames(wh: Warehouse) -> Mapping[str, pd.DataFrame]:
    """The NAV rows of every scheme, by code; built again only when ``silver_mutual_funds`` moves. Shared: never mutate."""
    return wh.derived((FUNDS_SOURCE,), "fund_frames", _build_fund_frames)


def _build_fund_frames(frame: pd.DataFrame) -> Mapping[str, pd.DataFrame]:
    """ISO dates, one row per date (the last wins), oldest first, by scheme code."""
    if frame.empty or any(c not in frame.columns for c in _FUND_COLUMNS):
        return MappingProxyType({})
    frame = iso_dates(frame).dropna(subset=["scheme_code", "date"])
    frame = frame.assign(scheme_code=frame["scheme_code"].astype(str))
    frame = frame.drop_duplicates(["scheme_code", "date"], keep="last").sort_values("date", kind="stable")
    return MappingProxyType({code: group for code, group in frame.groupby("scheme_code")})


def _series(frame: pd.DataFrame | None) -> pd.Series:
    """NAV by ``datetime.date``, ascending; an empty float series when the scheme has no rows."""
    return _empty_series() if frame is None or frame.empty else dated(frame, "nav")


def fund_series(wh: Warehouse, code: str) -> pd.Series:
    """The scheme's NAV by date (``datetime.date``), oldest first, one per date; empty if it has none."""
    return _series(_fund_frames(wh).get(code))


@dataclass(frozen=True)
class _Scheme:
    """One scheme as the response builders need it, built once per request."""

    code: str
    name: str
    series: pd.Series  # NAV by date


def _scheme(frames: Mapping[str, pd.DataFrame], code: str) -> _Scheme:
    frame = frames.get(code)
    return _Scheme(code=code, name=_name(code, frame), series=_series(frame))


def _name(code: str, frame: pd.DataFrame | None) -> str:
    """The scheme's latest ``scheme_name``, or its code when it has none."""
    if frame is not None and "scheme_name" in frame.columns:
        names = frame["scheme_name"].dropna().astype(str).str.strip()
        names = names[names != ""]
        if not names.empty:
            return str(names.iloc[-1])
    return code


def _latest_date(series: pd.Series) -> str | None:
    """The date of the scheme's latest row, even if its NAV is null (what the data is as of)."""
    return None if series.empty else series.index[-1].isoformat()


def _ret_1d(series: pd.Series) -> float | None:
    """Percent change from the previous non-null NAV row to the latest NAV."""
    nav = num(series.iloc[-1]) if len(series) else None
    prev = prev_value(series)
    if nav is None or prev is None or prev <= 0:
        return None
    return num((nav / prev - 1) * 100)


def _since_start(series: pd.Series) -> float | None:
    """Percent change from the first non-null NAV to the latest; None unless there are two NAVs to compare."""
    known = series.dropna()
    end = num(series.iloc[-1]) if len(series) else None
    if end is None or len(known) < 2:
        return None
    start = num(known.iloc[0])
    if start is None or start <= 0:
        return None
    return num((end / start - 1) * 100)


def _row(scheme: _Scheme) -> FundRow:
    series = scheme.series
    nav = num(series.iloc[-1]) if len(series) else None
    return FundRow(
        code=scheme.code,
        name=scheme.name,
        nav=_round_nav(nav),
        nav_date=None if nav is None else _latest_date(series),
        ret_1d_pct=round_value(_ret_1d(series)),
        ret_1m_pct=round_value(window_return_pct(series, months=1)),
        ret_6m_pct=round_value(window_return_pct(series, months=6)),
        ret_1y_pct=round_value(window_return_pct(series, months=12)),
        cagr_3y_pct=round_value(cagr_pct(series, 3)),
        spark_30=[_round_nav(v) for v in spark_30(series)],
    )


def build_funds_response(wh: Warehouse, uni: Universe) -> FundsResponse:
    """The ``GET /api/funds`` body: enabled schemes sorted by name; ``as_of`` is the latest NAV date among them."""
    frames = _fund_frames(wh)
    schemes = [_scheme(frames, code) for code in uni.fund_codes]
    rows = sorted((_row(x) for x in schemes), key=lambda r: (r.name.casefold(), r.code))
    dates = [d for d in (_latest_date(x.series) for x in schemes) if d is not None]
    return FundsResponse(as_of=max(dates, default=None), source=FUNDS_SOURCE, funds=rows)


def build_fund_detail(wh: Warehouse, uni: Universe, code: str) -> FundDetail | None:
    """The scheme's row and returns table, or None when it is not an enabled fund."""
    if code not in uni.fund_codes:
        return None
    scheme = _scheme(_fund_frames(wh), code)
    series = scheme.series
    return FundDetail(
        as_of=_latest_date(series),
        source=FUNDS_SOURCE,
        fund=_row(scheme),
        returns=FundReturns(
            ret_1m_pct=round_value(window_return_pct(series, months=1)),
            ret_3m_pct=round_value(window_return_pct(series, months=3)),
            ret_6m_pct=round_value(window_return_pct(series, months=6)),
            ret_1y_pct=round_value(window_return_pct(series, months=12)),
            cagr_3y_pct=round_value(cagr_pct(series, 3)),
            cagr_5y_pct=round_value(cagr_pct(series, 5)),
            since_start_pct=round_value(_since_start(series)),
        ),
        history_start=None if series.empty else series.index[0].isoformat(),
        history_points=len(series),
    )


def build_fund_nav(wh: Warehouse, uni: Universe, code: str, start: date | None, end: date | None) -> FundNav | None:
    """The scheme's own NAV rows (``start..end`` inclusive, oldest first), or None when it is not an enabled fund.

    ``as_of`` is the scheme's latest NAV date, whatever range was asked for.
    """
    if code not in uni.fund_codes:
        return None
    series = fund_series(wh, code)
    window = series[
        [(start is None or day >= start) and (end is None or day <= end) for day in series.index]
    ]
    return FundNav(
        as_of=_latest_date(series),
        source=FUNDS_SOURCE,
        code=code,
        points=[NavPoint(date=day.isoformat(), nav=_round_nav(nav)) for day, nav in window.items()],
    )
