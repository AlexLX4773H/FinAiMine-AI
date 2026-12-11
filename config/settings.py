"""
FinAiMine-AI — Settings & Configuration
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Ollama / LLM config read by the chat agent (agent/agent.py). Everything else comes from load_settings().
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")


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
    ollama_url: str
    ollama_model: str
    groq_api_key: str
    gemini_api_key: str


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def _parse_ui_origins(raw: str) -> tuple[str, ...]:
    origins = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        parsed = urlparse(item)
        valid = (
            parsed.scheme in ("http", "https")
            and bool(parsed.netloc)
            and parsed.path in ("", "/")
            and not parsed.params
            and not parsed.query
            and not parsed.fragment
        )
        if not valid:
            raise ValueError(
                f"UI_ORIGINS entry {item!r} must look like http(s)://host[:port] with no path"
            )
        origins.append(f"{parsed.scheme}://{parsed.netloc}")
    return tuple(origins)


def load_settings(env: Mapping[str, str] = os.environ) -> Settings:
    """Build Settings from an environment mapping, validating as it goes."""
    auth_mode = env.get("FINAIMINE_AUTH_MODE", "session").strip()
    if auth_mode not in ("session", "dev"):
        raise ValueError(f"FINAIMINE_AUTH_MODE must be 'session' or 'dev', got {auth_mode!r}")

    workspace_url = env.get("WORKSPACE_URL", "").strip().rstrip("/")
    if auth_mode == "session" and not workspace_url:
        raise ValueError("WORKSPACE_URL is required when FINAIMINE_AUTH_MODE is 'session'")

    return Settings(
        host=env.get("HOST", "0.0.0.0"),
        port=int(env.get("PORT", "8000")),
        warehouse_path=_resolve_path(env.get("DELTA_WAREHOUSE_PATH", "../FinAiMine-Data/delta_warehouse")),
        config_store_path=_resolve_path(env.get("CONFIG_STORE_PATH", "../FinAiMine-Data/config_store")),
        workspace_url=workspace_url,
        ui_origins=_parse_ui_origins(env.get("UI_ORIGINS", "")),
        auth_mode=auth_mode,
        delivery_spike_ratio=float(env.get("DELIVERY_SPIKE_RATIO", "1.5")),
        state_db_path=_resolve_path(env.get("STATE_DB_PATH", "./state/user_state.db")),
        ollama_url=env.get("OLLAMA_URL", "http://localhost:11434"),
        ollama_model=env.get("OLLAMA_MODEL", "qwen3:8b"),
        groq_api_key=env.get("GROQ_API_KEY", ""),
        gemini_api_key=env.get("GEMINI_API_KEY", ""),
    )
