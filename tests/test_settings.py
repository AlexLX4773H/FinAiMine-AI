from dataclasses import fields
import logging

import pytest
from fastapi.testclient import TestClient

from config.settings import BASE_DIR, load_settings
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


def chat_paths(tmp_path) -> dict[str, str]:
    """Where an app built in these tests keeps its databases: never the repo's own state/ folder."""
    return {
        "STATE_DB_PATH": str(tmp_path / "state" / "user_state.db"),
        "CHAT_DB_PATH": str(tmp_path / "state" / "chat.db"),
    }


def test_health_is_public(tmp_path):
    client = TestClient(create_app(load_settings({**DEV, **chat_paths(tmp_path)})))
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_dev_mode_warns_at_startup(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="FinAiMine-AI"):
        create_app(load_settings({**DEV, **chat_paths(tmp_path)}))
    assert "everyone is signed in as admin" in caplog.text


def test_session_mode_does_not_warn_about_dev_mode(tmp_path, caplog):
    env = {"WORKSPACE_URL": "http://workspace.test", "UI_ORIGINS": "http://ui.test", **chat_paths(tmp_path)}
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


def test_chat_defaults():
    settings = load_settings(DEV)
    assert settings.llm_provider == "ollama"
    assert settings.ollama_url == "http://localhost:11434"
    assert settings.ollama_model == "qwen3.5:9b"
    assert settings.ollama_keep_alive == "30m"
    assert settings.ollama_num_ctx == 16384
    assert settings.ollama_think is False
    assert settings.chat_db_path.name == "chat.db"
    assert settings.chat_db_path == (BASE_DIR / "state" / "chat.db").resolve()
    assert settings.chat_idle_timeout_s == 180
    assert settings.chat_run_timeout_s == 600
    assert settings.chat_max_concurrent_runs == 1
    assert settings.chat_max_queue == 8
    assert settings.chat_warmup is True
    assert settings.openai_api_key == ""
    assert settings.openai_model == ""


def test_openai_provider_is_reserved():
    with pytest.raises(ValueError, match=r"^LLM_PROVIDER=openai is not implemented yet$"):
        load_settings({**DEV, "LLM_PROVIDER": "openai"})


@pytest.mark.parametrize("provider", ["groq", "", "anthropic"])
def test_unknown_provider_is_refused(provider):
    with pytest.raises(ValueError, match="ollama"):
        load_settings({**DEV, "LLM_PROVIDER": provider})


def test_openai_key_is_read_but_unused():
    settings = load_settings({**DEV, "OPENAI_API_KEY": "sk-test", "OPENAI_MODEL": "gpt-5"})
    assert settings.openai_api_key == "sk-test"
    assert settings.openai_model == "gpt-5"
    for folder in ("agent", "api"):
        for py_file in (BASE_DIR / folder).rglob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            assert "openai_api_key" not in source, f"{py_file} references openai_api_key"
            assert "OPENAI_API_KEY" not in source, f"{py_file} references OPENAI_API_KEY"


@pytest.mark.parametrize(
    ("var", "raw"),
    [
        ("CHAT_MAX_CONCURRENT_RUNS", "0"),
        ("CHAT_MAX_CONCURRENT_RUNS", "-2"),
        ("CHAT_MAX_CONCURRENT_RUNS", "1.5"),
        ("CHAT_MAX_QUEUE", "-1"),
        ("CHAT_MAX_QUEUE", "abc"),
        ("CHAT_RUN_TIMEOUT_S", "abc"),
        ("CHAT_RUN_TIMEOUT_S", "0"),
        ("CHAT_RUN_TIMEOUT_S", "nan"),
        ("CHAT_IDLE_TIMEOUT_S", "0"),
        ("CHAT_IDLE_TIMEOUT_S", "-5"),
        ("CHAT_IDLE_TIMEOUT_S", "inf"),
        ("OLLAMA_NUM_CTX", "0"),
        ("OLLAMA_NUM_CTX", "-10"),
        ("OLLAMA_NUM_CTX", "abc"),
    ],
)
def test_bad_chat_numbers_are_refused(var, raw):
    with pytest.raises(ValueError, match=var):
        load_settings({**DEV, var: raw})


def test_chat_max_queue_allows_zero():
    assert load_settings({**DEV, "CHAT_MAX_QUEUE": "0"}).chat_max_queue == 0


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        ("1", True),
        ("yes", True),
        (" Yes ", True),
        ("false", False),
        ("FALSE", False),
        ("0", False),
        ("no", False),
        ("", False),
        ("   ", False),
    ],
)
def test_think_flag_parses_true_false(raw, expected):
    assert load_settings({**DEV, "OLLAMA_THINK": raw}).ollama_think is expected


@pytest.mark.parametrize("raw", ["maybe", "2", "on", "off"])
def test_think_flag_rejects_invalid_values(raw):
    with pytest.raises(ValueError, match="OLLAMA_THINK"):
        load_settings({**DEV, "OLLAMA_THINK": raw})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("true", True),
        ("1", True),
        ("yes", True),
        ("false", False),
        ("0", False),
        ("no", False),
        ("", False),
    ],
)
def test_warmup_flag_parses_true_false(raw, expected):
    assert load_settings({**DEV, "CHAT_WARMUP": raw}).chat_warmup is expected


def test_warmup_flag_rejects_invalid_values():
    with pytest.raises(ValueError, match="CHAT_WARMUP"):
        load_settings({**DEV, "CHAT_WARMUP": "maybe"})


def test_chat_db_path_resolves_like_state_db_path(tmp_path):
    custom = tmp_path / "custom" / "chat.db"
    assert load_settings({**DEV, "CHAT_DB_PATH": str(custom)}).chat_db_path == custom
    relative = load_settings({**DEV, "CHAT_DB_PATH": "data/chat.db"}).chat_db_path
    assert relative == (BASE_DIR / "data" / "chat.db").resolve()


def test_settings_repr_hides_api_keys():
    secrets = {
        "OPENAI_API_KEY": "dummy-openai-secret-123",
        "GROQ_API_KEY": "dummy-groq-secret-456",
        "GEMINI_API_KEY": "dummy-gemini-secret-789",
    }
    settings = load_settings({**DEV, **secrets})
    assert settings.openai_api_key == "dummy-openai-secret-123"
    assert settings.groq_api_key == "dummy-groq-secret-456"
    assert settings.gemini_api_key == "dummy-gemini-secret-789"

    rendered = repr(settings)
    for secret in secrets.values():
        assert secret not in rendered
    for field_info in fields(settings):
        if any(word in field_info.name for word in ("key", "secret", "token", "password")):
            assert field_info.repr is False, field_info.name


@pytest.mark.parametrize("model", ["qwen3.5", "qwen3.5:latest", "qwen3.5:9b"])
def test_ollama_aliases_pin_9b(model):
    assert load_settings({**DEV, "OLLAMA_MODEL": model}).ollama_model == "qwen3.5:9b"


@pytest.mark.parametrize("model", ["qwen3.8", "qwen3.8:latest", "qwen3.8:27b", "qwen3.5:27b", ""])
def test_reject_other_models(model):
    with pytest.raises(ValueError, match="OLLAMA_MODEL must be qwen3.5:9b"):
        load_settings({**DEV, "OLLAMA_MODEL": model})
