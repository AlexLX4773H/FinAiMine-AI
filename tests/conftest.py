from datetime import date

import pytest
from fastapi.testclient import TestClient

from agent.tools import ToolContext
from config.settings import Settings, load_settings
from core.state_store import StateStore
from core.universe import load_universe
from core.warehouse import Warehouse
from main import create_app
from tests.factories import make_config_store, make_warehouse
from tests.reads import Reads

TODAY = date(2026, 12, 9)


@pytest.fixture
def wh_root(tmp_path):
    root = tmp_path / "warehouse"
    make_warehouse(root)
    return root


@pytest.fixture
def config_root(tmp_path):
    root = tmp_path / "config_store"
    make_config_store(root)
    return root


@pytest.fixture
def settings(tmp_path, wh_root, config_root) -> Settings:
    return load_settings(
        {
            "FINAIMINE_AUTH_MODE": "dev",
            "DELTA_WAREHOUSE_PATH": str(wh_root),
            "CONFIG_STORE_PATH": str(config_root),
            "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
            "CHAT_DB_PATH": str(tmp_path / "state" / "chat.db"),
            "CHAT_WARMUP": "false",
        }
    )


@pytest.fixture
def client(settings) -> TestClient:
    return TestClient(create_app(settings))


@pytest.fixture
def reads(settings) -> Reads:
    return Reads(settings)


@pytest.fixture
def ctx(settings, wh_root, config_root, tmp_path) -> ToolContext:
    wh = Warehouse(wh_root)
    uni = load_universe(config_root, wh)
    store = StateStore(tmp_path / "user_state.db")
    return ToolContext(
        warehouse=wh,
        universe=uni,
        settings=settings,
        state_store=store,
        username="alice",
        today=TODAY,
        role="reader",
        predictions=True,
    )
