import pytest
from fastapi.testclient import TestClient

from config.settings import load_settings
from main import create_app

DEV = {"FINAIMINE_AUTH_MODE": "dev"}


def test_defaults_in_dev_mode():
    settings = load_settings(DEV)
    assert settings.auth_mode == "dev"
    assert settings.delivery_spike_ratio == 1.5
    assert settings.ui_origins == ()


def test_session_mode_requires_workspace_url():
    with pytest.raises(ValueError, match="WORKSPACE_URL"):
        load_settings({})


def test_ui_origins_parsed_and_trailing_slash_dropped():
    settings = load_settings({**DEV, "UI_ORIGINS": "http://casaos.local:5173/, https://x.example"})
    assert settings.ui_origins == ("http://casaos.local:5173", "https://x.example")


def test_ui_origin_with_path_rejected():
    with pytest.raises(ValueError, match="UI_ORIGINS"):
        load_settings({**DEV, "UI_ORIGINS": "http://a:1/app"})


def test_bad_auth_mode_rejected():
    with pytest.raises(ValueError, match="FINAIMINE_AUTH_MODE"):
        load_settings({"FINAIMINE_AUTH_MODE": "open"})


def test_health_is_public(tmp_path):
    client = TestClient(create_app(load_settings({**DEV, "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db")})))
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}
