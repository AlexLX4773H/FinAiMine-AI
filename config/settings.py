"""
FinAiMine-AI — Settings & Configuration
"""

import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PORTS = {"http": 80, "https": 443}
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration for the platform API."""

    host: str
    port: int
    warehouse_path: Path
    config_store_path: Path
    workspace_url: str
    ui_origins: tuple[str, ...]
    auth_mode: Literal["session", "dev"]
    delivery_spike_ratio: float
    state_db_path: Path
    llm_provider: Literal["ollama"]
    ollama_url: str
    ollama_model: str
    ollama_keep_alive: str
    ollama_num_ctx: int
    ollama_think: bool
    chat_db_path: Path
    chat_idle_timeout_s: float
    chat_run_timeout_s: float
    chat_max_concurrent_runs: int
    chat_max_queue: int
    chat_viewer_daily_limit: int  # questions a Viewer may ask in a day; 0 = no limit
    chat_warmup: bool
    openai_api_key: str = field(repr=False)
    openai_model: str
    groq_api_key: str = field(repr=False)
    gemini_api_key: str = field(repr=False)


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def _origin(item: str) -> str:
    """One ``UI_ORIGINS`` entry as a browser sends it: lower-case scheme and host, no default port."""
    shape = f"UI_ORIGINS entry {item!r} must look like http(s)://host[:port] with no path"
    parsed = urlparse(item)
    scheme = parsed.scheme.lower()
    valid = (
        scheme in DEFAULT_PORTS
        and bool(parsed.netloc)
        and parsed.path in ("", "/")
        and not parsed.params
        and not parsed.query
        and not parsed.fragment
    )
    if not valid:
        raise ValueError(shape)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"UI_ORIGINS entry {item!r} must not contain a user name or password")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError(shape) from None
    host = parsed.hostname
    if not host:
        raise ValueError(shape)
    if ":" in host:  # IPv6
        host = f"[{host}]"
    return f"{scheme}://{host}" if port is None or port == DEFAULT_PORTS[scheme] else f"{scheme}://{host}:{port}"


def _parse_ui_origins(raw: str) -> tuple[str, ...]:
    return tuple(_origin(item.strip()) for item in raw.split(",") if item.strip())


def _parse_positive_float(raw: str, name: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number above 0, got {raw!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a number above 0, got {raw!r}")
    return value


def _parse_positive_int(raw: str, name: str, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    requirement = "an integer >= 0" if allow_zero else "a positive integer"
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be {requirement}, got {raw!r}") from None
    if value < minimum:
        raise ValueError(f"{name} must be {requirement}, got {raw!r}")
    return value


def _parse_bool(raw: str, name: str) -> bool:
    cleaned = raw.strip().lower()
    if cleaned in ("true", "1", "yes"):
        return True
    if cleaned in ("false", "0", "no", ""):
        return False
    raise ValueError(f"{name} must be true/false, got {raw!r}")


def _parse_llm_provider(raw: str) -> Literal["ollama"]:
    provider = raw.strip().lower()
    if provider == "ollama":
        return "ollama"
    if provider == "openai":
        raise ValueError("LLM_PROVIDER=openai is not implemented yet")
    raise ValueError(f"LLM_PROVIDER must be 'ollama', got {raw!r}")


def _parse_ollama_model(raw: str) -> str:
    # Map legacy Qwen3.5 aliases to the explicit size, even if latest changes.
    if raw.strip() not in {"qwen3.5", "qwen3.5:latest", "qwen3.5:9b"}:
        raise ValueError("OLLAMA_MODEL must be qwen3.5:9b")
    return "qwen3.5:9b"


def load_settings(env: Mapping[str, str] = os.environ) -> Settings:
    """Build Settings from an environment mapping, validating as it goes."""
    auth_mode = env.get("FINAIMINE_AUTH_MODE", "session").strip()
    if auth_mode not in ("session", "dev"):
        raise ValueError(f"FINAIMINE_AUTH_MODE must be 'session' or 'dev', got {auth_mode!r}")

    workspace_url = env.get("WORKSPACE_URL", "").strip().rstrip("/")
    if auth_mode == "session" and not workspace_url:
        raise ValueError("WORKSPACE_URL is required when FINAIMINE_AUTH_MODE is 'session'")

    ui_origins = _parse_ui_origins(env.get("UI_ORIGINS", ""))
    if auth_mode == "session" and not ui_origins:
        logger.warning(
            "UI_ORIGINS is empty: only same-origin browser requests will be allowed. "
            "Set it to the UI's exact origin (scheme://host:port) unless the UI is served from this same origin."
        )

    return Settings(
        host=env.get("HOST", "0.0.0.0"),
        port=int(env.get("PORT", "8000")),
        warehouse_path=_resolve_path(env.get("DELTA_WAREHOUSE_PATH", "../FinAiMine-Data/delta_warehouse")),
        config_store_path=_resolve_path(env.get("CONFIG_STORE_PATH", "../FinAiMine-Data/config_store")),
        workspace_url=workspace_url,
        ui_origins=ui_origins,
        auth_mode=auth_mode,
        delivery_spike_ratio=_parse_positive_float(env.get("DELIVERY_SPIKE_RATIO", "1.5"), "DELIVERY_SPIKE_RATIO"),
        state_db_path=_resolve_path(env.get("STATE_DB_PATH", "./state/user_state.db")),
        llm_provider=_parse_llm_provider(env.get("LLM_PROVIDER", "ollama")),
        ollama_url=env.get("OLLAMA_URL", "http://localhost:11434").strip().rstrip("/"),
        ollama_model=_parse_ollama_model(env.get("OLLAMA_MODEL", "qwen3.5:9b")),
        ollama_keep_alive=env.get("OLLAMA_KEEP_ALIVE", "30m").strip(),
        ollama_num_ctx=_parse_positive_int(env.get("OLLAMA_NUM_CTX", "16384"), "OLLAMA_NUM_CTX"),
        ollama_think=_parse_bool(env.get("OLLAMA_THINK", "false"), "OLLAMA_THINK"),
        chat_db_path=_resolve_path(env.get("CHAT_DB_PATH", "./state/chat.db")),
        chat_idle_timeout_s=_parse_positive_float(env.get("CHAT_IDLE_TIMEOUT_S", "180"), "CHAT_IDLE_TIMEOUT_S"),
        chat_run_timeout_s=_parse_positive_float(env.get("CHAT_RUN_TIMEOUT_S", "600"), "CHAT_RUN_TIMEOUT_S"),
        chat_max_concurrent_runs=_parse_positive_int(
            env.get("CHAT_MAX_CONCURRENT_RUNS", "1"), "CHAT_MAX_CONCURRENT_RUNS"
        ),
        chat_max_queue=_parse_positive_int(env.get("CHAT_MAX_QUEUE", "8"), "CHAT_MAX_QUEUE", allow_zero=True),
        chat_viewer_daily_limit=_parse_positive_int(
            env.get("CHAT_VIEWER_DAILY_LIMIT", "100"), "CHAT_VIEWER_DAILY_LIMIT", allow_zero=True
        ),
        chat_warmup=_parse_bool(env.get("CHAT_WARMUP", "true"), "CHAT_WARMUP"),
        openai_api_key=env.get("OPENAI_API_KEY", ""),
        openai_model=env.get("OPENAI_MODEL", ""),
        groq_api_key=env.get("GROQ_API_KEY", ""),
        gemini_api_key=env.get("GEMINI_API_KEY", ""),
    )
