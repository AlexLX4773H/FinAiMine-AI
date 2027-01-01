import pytest
from fastapi.testclient import TestClient

from config.settings import Settings, load_settings
from main import create_app
from tests.factories import make_config_store, make_warehouse
from tests.reads import Reads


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
