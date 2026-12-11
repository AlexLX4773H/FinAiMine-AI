import logging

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


@pytest.mark.parametrize(
    ("raw", "origin"),
    [
        ("http://CasaOS.local:3000", "http://casaos.local:3000"),
        ("HTTPS://X.Example", "https://x.example"),
        ("https://x:443", "https://x"),
        ("http://x:80/", "http://x"),
        ("http://x:443", "http://x:443"),
        ("https://x:80", "https://x:80"),
        ("http://[::1]:5173", "http://[::1]:5173"),
    ],
)
def test_ui_origins_are_normalised_as_browsers_send_them(raw, origin):
    assert load_settings({**DEV, "UI_ORIGINS": raw}).ui_origins == (origin,)


@pytest.mark.parametrize("raw", ["http://u:p@x", "http://u@x:3000", "ftp://x", "http://", "http://x:port", "x.example"])
def test_bad_ui_origin_errors_name_the_variable(raw):
    with pytest.raises(ValueError, match="UI_ORIGINS"):
        load_settings({**DEV, "UI_ORIGINS": raw})


@pytest.mark.parametrize("raw", ["nan", "0", "-1", "inf", "abc"])
def test_delivery_spike_ratio_must_be_a_finite_number_above_0(raw):
    with pytest.raises(ValueError, match="DELIVERY_SPIKE_RATIO"):
        load_settings({**DEV, "DELIVERY_SPIKE_RATIO": raw})


def test_delivery_spike_ratio_is_read():
    assert load_settings({**DEV, "DELIVERY_SPIKE_RATIO": "1.25"}).delivery_spike_ratio == 1.25


def test_session_mode_without_ui_origins_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="config.settings"):
        load_settings({"WORKSPACE_URL": "http://workspace.test"})
    assert "UI_ORIGINS is empty" in caplog.text


def test_session_mode_with_ui_origins_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="config.settings"):
        load_settings({"WORKSPACE_URL": "http://workspace.test", "UI_ORIGINS": "http://ui.test"})
        load_settings(DEV)  # dev mode: no UI_ORIGINS warning
    assert "UI_ORIGINS" not in caplog.text


def test_bad_auth_mode_rejected():
    with pytest.raises(ValueError, match="FINAIMINE_AUTH_MODE"):
        load_settings({"FINAIMINE_AUTH_MODE": "open"})


def test_health_is_public(tmp_path):
    client = TestClient(create_app(load_settings({**DEV, "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db")})))
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_dev_mode_warns_at_startup(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="FinAiMine-AI"):
        create_app(load_settings({**DEV, "STATE_DB_PATH": str(tmp_path / "state.db")}))
    assert "everyone is signed in as admin" in caplog.text


def test_session_mode_does_not_warn_about_dev_mode(tmp_path, caplog):
    env = {"WORKSPACE_URL": "http://workspace.test", "UI_ORIGINS": "http://ui.test", "STATE_DB_PATH": str(tmp_path / "s.db")}
    with caplog.at_level(logging.WARNING, logger="FinAiMine-AI"):
        create_app(load_settings(env))
    assert "everyone is signed in" not in caplog.text


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [
        ("GET", "/api/me", 200),
        ("GET", "/api/me/state/prefs", 200),
        ("GET", "/api/me/state/BAD KEY", 400),
        ("PUT", "/api/me/state/prefs", 415),
        ("GET", "/api/me/nothing-here", 404),
    ],
)
def test_me_responses_are_private_and_never_stored(client, method, path, status):
    response = client.request(method, path)
    assert response.status_code == status
    assert response.headers["cache-control"] == "private, no-store"


def test_other_responses_keep_their_caching(client):
    assert "cache-control" not in client.get("/api/stocks").headers
    assert "cache-control" not in client.get("/api/media").headers  # a lookalike prefix is not /api/me
