import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from config.settings import load_settings
from api.schemas import FundRow
from core import funds
from core.funds import FUNDS_SOURCE, build_fund_detail, build_fund_nav, build_funds_response, fund_series
from core.universe import Universe, load_universe
from core.warehouse import Warehouse
from main import create_app
from tests.factories import MUTUAL_FUNDS_SCHEMA, _write


class _NobodySignedIn:
    def check(self, cookie):
        return None


def fund_world(tmp_path, fund_rows: list[dict], codes: list[str]):
    """A warehouse holding only ``fund_rows`` and a universe enabling ``codes``; returns (client, warehouse)."""
    wh_root, config_root = tmp_path / "wh", tmp_path / "cfg"
    _write(wh_root, "silver_mutual_funds", fund_rows, MUTUAL_FUNDS_SCHEMA)
    config_root.mkdir()
    universe = {"mutual_funds": [{"scheme_code": c, "enabled": True} for c in codes]}
    (config_root / "universe.json").write_text(json.dumps(universe), encoding="utf-8")
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "dev",
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state.db"),
            "CHAT_DB_PATH": str(tmp_path / "chat.db"),
            "CHAT_WARMUP": "false",
        }
    )
    return TestClient(create_app(settings)), Warehouse(wh_root)


def fund_row(wh: Warehouse, code: str) -> FundRow:
    """The scheme's ``/api/funds`` row, with only ``code`` enabled."""
    return build_funds_response(wh, Universe(stocks=[], fund_codes=[code])).funds[0]


def nav_row(day: str, nav: float | None, code: str = "1", name: str = "Fund One") -> dict:
    return {"scheme_code": code, "scheme_name": name, "nav": nav, "date": day}


def test_funds_list_enabled_sorted_by_name(client):
    response = client.get("/api/funds")
    assert response.status_code == 200
    body = response.json()
    assert body["as_of"] == "2026-12-08"
    assert body["source"] == FUNDS_SOURCE == "silver_mutual_funds"
    assert [f["name"] for f in body["funds"]] == [
        "Short History Fund - Direct Growth",
        "UTI Nifty 50 Index Fund - Direct Growth",
    ]
    assert [f["code"] for f in body["funds"]] == ["119551", "120716"]  # 100000 is disabled
    assert all(len(f["spark_30"]) == 30 for f in body["funds"])


def test_fund_row_values_120716(client):
    fund = next(f for f in client.get("/api/funds").json()["funds"] if f["code"] == "120716")
    assert fund["name"] == "UTI Nifty 50 Index Fund - Direct Growth"
    assert fund["nav"] == 133.1
    assert fund["nav_date"] == "2026-12-08"
    assert fund["cagr_3y_pct"] == pytest.approx(10.0, abs=1e-3)
    assert fund["ret_1d_pct"] == 0.0  # NAV is flat in the last two rows: a real zero, not a missing value
    assert fund["ret_1m_pct"] == 0.0 and fund["ret_6m_pct"] == 0.0 and fund["ret_1y_pct"] == 0.0
    assert fund["spark_30"] == [133.1] * 30


def test_cagr_3y_null_when_history_short(client):
    fund = next(f for f in client.get("/api/funds").json()["funds"] if f["code"] == "119551")
    assert fund["cagr_3y_pct"] is None
    assert fund["ret_1y_pct"] is None  # history starts 2026-01-02, after 2025-12-08
    assert fund["ret_1m_pct"] == 0.0
    assert fund["nav"] == 10.0


def test_fund_detail_returns_and_history_start(client):
    response = client.get("/api/funds/120716")
    assert response.status_code == 200
    body = response.json()
    assert body["as_of"] == "2026-12-08"
    assert body["source"] == "silver_mutual_funds"
    assert body["fund"]["code"] == "120716" and body["fund"]["nav"] == 133.1
    assert body["history_start"] == "2021-12-10"
    assert body["history_points"] == len(pd.bdate_range("2021-12-10", "2026-12-08"))
    returns = body["returns"]
    assert set(returns) == {
        "ret_1m_pct", "ret_3m_pct", "ret_6m_pct", "ret_1y_pct", "cagr_3y_pct", "cagr_5y_pct", "since_start_pct",
    }  # fmt: skip
    assert returns["cagr_5y_pct"] is None  # history starts after 2021-12-08, the 5-year boundary
    assert returns["cagr_3y_pct"] == pytest.approx(10.0, abs=1e-3)
    assert returns["since_start_pct"] == pytest.approx(33.1)
    assert returns["ret_1y_pct"] == 0.0


def test_nav_range(client):
    body = client.get("/api/funds/120716/nav", params={"from": "2023-12-07", "to": "2023-12-11"}).json()
    assert body["code"] == "120716"
    assert body["as_of"] == "2026-12-08"  # the fund's latest NAV date, not the range end
    assert body["source"] == "silver_mutual_funds"
    assert body["points"] == [
        {"date": "2023-12-07", "nav": 100.0},
        {"date": "2023-12-08", "nav": 100.0},
        {"date": "2023-12-11", "nav": 133.1},
    ]  # both bounds inclusive, oldest first


def test_nav_without_range_is_the_whole_history(client):
    points = client.get("/api/funds/119551/nav").json()["points"]
    assert points[0]["date"] == "2026-01-02" and points[-1]["date"] == "2026-12-08"
    assert len(points) == len(pd.bdate_range("2026-01-02", "2026-12-08"))


def test_nav_from_after_to_is_empty(client):
    response = client.get("/api/funds/120716/nav", params={"from": "2026-12-08", "to": "2026-12-01"})
    assert response.status_code == 200
    assert response.json()["points"] == []


def test_nav_bounds_are_dates(client):
    assert client.get("/api/funds/120716/nav", params={"from": "garbage"}).status_code == 422


def test_unknown_fund_404(client):
    for path in ["/api/funds/999999", "/api/funds/999999/nav"]:
        response = client.get(path)
        assert response.status_code == 404
        assert response.json() == {"detail": "FinAiMine doesn't track 999999."}


def test_disabled_fund_404(client):
    for path in ["/api/funds/100000", "/api/funds/100000/nav"]:
        response = client.get(path)
        assert response.status_code == 404
        assert response.json() == {"detail": "FinAiMine doesn't track 100000."}


@pytest.mark.parametrize("path", ["/api/funds", "/api/funds/120716", "/api/funds/120716/nav"])
def test_fund_routes_require_login(wh_root, config_root, tmp_path, path):
    settings = load_settings(
        {
            "FINAIMINE_AUTH_MODE": "session",
            "WORKSPACE_URL": "http://workspace.test:8090",
            "UI_ORIGINS": "http://casaos.local:5173",
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
            "CHAT_DB_PATH": str(tmp_path / "chat.db"),
            "CHAT_WARMUP": "false",
        }
    )
    response = TestClient(create_app(settings, session_checker=_NobodySignedIn())).get(path)
    assert response.status_code == 401
    assert response.json() == {"detail": "login required"}


def test_enabled_fund_without_rows_is_listed_with_nulls(tmp_path):
    client, _ = fund_world(tmp_path, [nav_row("2026-12-08", 10.0)], ["1", "555"])
    body = client.get("/api/funds").json()
    empty = next(f for f in body["funds"] if f["code"] == "555")
    assert empty == {
        "code": "555", "name": "555", "nav": None, "nav_date": None,
        "ret_1d_pct": None, "ret_1m_pct": None, "ret_6m_pct": None, "ret_1y_pct": None,
        "cagr_3y_pct": None, "spark_30": [None] * 30,
    }  # fmt: skip
    assert body["as_of"] == "2026-12-08"  # the fund with data decides it

    detail = client.get("/api/funds/555")
    assert detail.status_code == 200
    assert detail.json() == {
        "as_of": None, "source": "silver_mutual_funds", "fund": empty,
        "returns": {
            "ret_1m_pct": None, "ret_3m_pct": None, "ret_6m_pct": None, "ret_1y_pct": None,
            "cagr_3y_pct": None, "cagr_5y_pct": None, "since_start_pct": None,
        },
        "history_start": None, "history_points": 0,
    }  # fmt: skip
    nav = client.get("/api/funds/555/nav").json()
    assert nav == {"as_of": None, "source": "silver_mutual_funds", "code": "555", "points": []}


def test_no_fund_rows_at_all(tmp_path):
    client, _ = fund_world(tmp_path, [], ["555"])
    body = client.get("/api/funds").json()
    assert body["as_of"] is None
    assert [f["code"] for f in body["funds"]] == ["555"]


def test_ret_1d_compares_with_previous_non_null_nav(tmp_path):
    rows = [nav_row("2026-12-04", 100.0), nav_row("2026-12-05", None), nav_row("2026-12-08", 110.0)]
    _, wh = fund_world(tmp_path, rows, ["1"])
    row = fund_row(wh, "1")
    assert row.ret_1d_pct == 10.0
    assert row.nav == 110.0 and row.nav_date == "2026-12-08"
    assert row.spark_30[-3:] == [100.0, None, 110.0]
    assert row.spark_30[:27] == [None] * 27


def test_null_latest_nav_gives_null_figures_not_an_older_value(tmp_path):
    rows = [nav_row("2026-12-04", 100.0), nav_row("2026-12-08", None)]
    client, wh = fund_world(tmp_path, rows, ["1"])
    row = fund_row(wh, "1")
    assert row.nav is None and row.nav_date is None
    assert row.ret_1d_pct is None and row.ret_1m_pct is None
    detail = client.get("/api/funds/1").json()
    assert detail["returns"]["since_start_pct"] is None
    assert detail["history_points"] == 2
    # as_of is the date of the latest row even though its NAV is null; nav_date stays null
    assert detail["as_of"] == "2026-12-08"
    assert detail["fund"]["nav_date"] is None
    listing = client.get("/api/funds").json()
    assert listing["as_of"] == "2026-12-08"
    assert listing["funds"][0]["nav_date"] is None


def test_since_start_uses_first_non_null_nav(tmp_path):
    rows = [nav_row("2026-12-03", None), nav_row("2026-12-04", 50.0), nav_row("2026-12-08", 60.0)]
    client, _ = fund_world(tmp_path, rows, ["1"])
    detail = client.get("/api/funds/1").json()
    assert detail["returns"]["since_start_pct"] == 20.0
    assert detail["history_start"] == "2026-12-03"
    assert detail["history_points"] == 3


def test_since_start_is_null_with_a_single_nav(tmp_path):
    client, _ = fund_world(tmp_path, [nav_row("2026-12-08", 60.0)], ["1"])
    assert client.get("/api/funds/1").json()["returns"]["since_start_pct"] is None


def test_dates_are_normalised_and_the_last_row_per_date_wins(tmp_path):
    rows = [
        nav_row("2026-12-04 00:00:00", 100.0),
        nav_row("2026-12-04", 101.0),
        nav_row("2026-12-08T00:00:00", 110.0),
        nav_row("garbage", 999.0),
    ]
    client, wh = fund_world(tmp_path, rows, ["1"])
    assert fund_series(wh, "1").tolist() == [101.0, 110.0]
    points = client.get("/api/funds/1/nav").json()["points"]
    assert points == [{"date": "2026-12-04", "nav": 101.0}, {"date": "2026-12-08", "nav": 110.0}]


def test_nav_is_rounded_to_4dp_and_name_is_the_latest(tmp_path):
    rows = [nav_row("2026-12-04", 10.123456, name="Old Name"), nav_row("2026-12-08", 10.987654, name="New Name")]
    client, _ = fund_world(tmp_path, rows, ["1"])
    fund = client.get("/api/funds").json()["funds"][0]
    assert fund["name"] == "New Name"
    assert fund["nav"] == 10.9877
    assert fund["ret_1d_pct"] == round((10.987654 / 10.123456 - 1) * 100, 4)
    assert fund["spark_30"][-2:] == [10.1235, 10.9877]


def test_scheme_codes_are_strings(tmp_path):
    _, wh = fund_world(tmp_path, [nav_row("2026-12-08", 10.0, code="007")], ["007"])
    assert fund_series(wh, "007").tolist() == [10.0]
    assert fund_series(wh, "7").empty


def test_fund_series_is_indexed_by_date(wh_root):
    series = fund_series(Warehouse(wh_root), "120716")
    assert series.index[0].isoformat() == "2021-12-10" and series.index[-1].isoformat() == "2026-12-08"
    assert series.loc[pd.Timestamp("2023-12-11").date()] == 133.1
    assert fund_series(Warehouse(wh_root), "nope").empty


def test_fund_row_for_a_code_with_no_rows(wh_root, config_root):
    wh = Warehouse(wh_root)
    assert load_universe(config_root, wh).fund_codes == ["119551", "120716"]
    row = fund_row(wh, "424242")
    assert row.name == "424242" and row.nav is None and row.spark_30 == [None] * 30


def test_name_falls_back_to_an_older_name_when_the_latest_is_null_or_blank(tmp_path):
    rows = [
        nav_row("2026-12-03", 10.0, name="Real Name"),
        nav_row("2026-12-04", 10.0, name=None),
        nav_row("2026-12-08", 10.0, name="   "),
    ]
    _, wh = fund_world(tmp_path, rows, ["1"])
    assert fund_row(wh, "1").name == "Real Name"


def test_name_is_the_code_when_no_row_has_a_name(tmp_path):
    rows = [nav_row("2026-12-04", 10.0, name=None), nav_row("2026-12-08", 10.0, name="")]
    _, wh = fund_world(tmp_path, rows, ["1"])
    assert fund_row(wh, "1").name == "1"


def test_list_sorts_names_case_insensitively(tmp_path):
    rows = [
        nav_row("2026-12-08", 10.0, code="1", name="banana Fund"),
        nav_row("2026-12-08", 10.0, code="2", name="Cherry Fund"),
        nav_row("2026-12-08", 10.0, code="3", name="Apple Fund"),
        nav_row("2026-12-08", 10.0, code="4", name="apple fund"),
    ]
    client, _ = fund_world(tmp_path, rows, ["1", "2", "3", "4"])
    codes = [f["code"] for f in client.get("/api/funds").json()["funds"]]
    assert codes == ["3", "4", "1", "2"]  # case-insensitive by name, then by code


def test_fund_frames_are_built_once_per_table_version(monkeypatch, tmp_path):
    _, _ = fund_world(tmp_path, [nav_row("2026-12-04", 100.0), nav_row("2026-12-08", 110.0)], ["1"])
    wh = Warehouse(tmp_path / "wh", recheck_s=0.0)
    uni = Universe(stocks=[], fund_codes=["1"])
    calls: list[int] = []
    real = funds._build_fund_frames
    monkeypatch.setattr(funds, "_build_fund_frames", lambda frame: calls.append(1) or real(frame))

    first = build_funds_response(wh, uni)
    build_fund_detail(wh, uni, "1")
    build_fund_nav(wh, uni, "1", None, None)
    assert build_funds_response(wh, uni) == first
    assert len(calls) == 1

    _write(tmp_path / "wh", "silver_mutual_funds", [nav_row("2026-12-09", 121.0)], MUTUAL_FUNDS_SCHEMA)  # a new version
    assert build_funds_response(wh, uni).funds[0].nav == 121.0
    assert len(calls) == 2
