"""
FinAiMine-AI — Settings & Configuration
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Server Config
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))

# Ollama / LLM Config
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Shared Delta Warehouse Path
warehouse_env = os.getenv("DELTA_WAREHOUSE_PATH", "../FinAiMine-Data/delta_warehouse")
if os.path.isabs(warehouse_env):
    DELTA_WAREHOUSE_PATH = Path(warehouse_env)
else:
    DELTA_WAREHOUSE_PATH = (BASE_DIR / warehouse_env).resolve()

# Table Paths
TABLE_PATHS = {
    # Bronze
    "bronze_prices": str(DELTA_WAREHOUSE_PATH / "bronze" / "prices"),
    "bronze_news": str(DELTA_WAREHOUSE_PATH / "bronze" / "news"),
    "bronze_fundamentals": str(DELTA_WAREHOUSE_PATH / "bronze" / "fundamentals"),
    "bronze_mutual_funds": str(DELTA_WAREHOUSE_PATH / "bronze" / "mutual_funds"),
    # Silver
    "silver_prices": str(DELTA_WAREHOUSE_PATH / "silver" / "prices"),
    "silver_news": str(DELTA_WAREHOUSE_PATH / "silver" / "news"),
    "silver_fundamentals": str(DELTA_WAREHOUSE_PATH / "silver" / "fundamentals"),
    "silver_mutual_funds": str(DELTA_WAREHOUSE_PATH / "silver" / "mutual_funds"),
    # Gold
    "gold_stock_features": str(DELTA_WAREHOUSE_PATH / "gold" / "stock_features"),
    "gold_sentiment_agg": str(DELTA_WAREHOUSE_PATH / "gold" / "sentiment_agg"),
    "gold_predictions": str(DELTA_WAREHOUSE_PATH / "gold" / "predictions"),
    "gold_portfolio_summary": str(DELTA_WAREHOUSE_PATH / "gold" / "portfolio_summary"),
}

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "SPY"]


def read_delta_table(table_name_or_path: str) -> pd.DataFrame:
    """
    Safely reads a Delta table from the shared warehouse.
    Supports either table name key (e.g. 'gold_stock_features') or raw path.
    """
    path_str = TABLE_PATHS.get(table_name_or_path, table_name_or_path)
    p = Path(path_str)
    if not p.exists() or not any(p.iterdir()):
        return pd.DataFrame()

    # Try deltalake native reader
    try:
        from deltalake import DeltaTable
        dt = DeltaTable(str(p))
        return dt.to_pandas()
    except Exception:
        pass

    # Try parquet files inside directory
    parquets = list(p.glob("**/*.parquet"))
    if parquets:
        try:
            dfs = [pd.read_parquet(f) for f in parquets if not f.name.startswith(".")]
            if dfs:
                return pd.concat(dfs, ignore_index=True)
        except Exception:
            pass

    # Try csv files inside directory
    csvs = list(p.glob("**/*.csv"))
    if csvs:
        try:
            dfs = [pd.read_csv(f) for f in csvs if not f.name.startswith(".")]
            if dfs:
                return pd.concat(dfs, ignore_index=True)
        except Exception:
            pass

    return pd.DataFrame()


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
