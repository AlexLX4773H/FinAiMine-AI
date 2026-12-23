"""Chat model factory and Ollama health / warm-up helpers."""

import asyncio
from dataclasses import dataclass
import logging

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from config.settings import Settings

logger = logging.getLogger(__name__)

STATUS_TIMEOUT_S = 2.0


@dataclass(frozen=True)
class ModelStatus:
    """Availability and memory residency status of the configured chat model."""

    provider: str
    model: str
    available: bool
    loaded: bool


def _normalise_model_name(name: str) -> str:
    """Treat an unqualified Ollama model name (no tag) as ``:latest``."""
    cleaned = name.strip()
    if not cleaned:
        return ""
    tail = cleaned.rsplit("/", 1)[-1]
    return cleaned if ":" in tail else f"{cleaned}:latest"


async def _fetch_endpoint_models(client: httpx.AsyncClient, endpoint: str) -> list[object] | None:
    """Fetch Ollama's ``models`` list at ``endpoint``, or ``None`` on any request or payload error."""
    try:
        response = await client.get(endpoint, timeout=STATUS_TIMEOUT_S)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        logger.debug("Ollama status check failed at %s: %s", endpoint, exc)
        return None

    if not isinstance(payload, dict):
        return None
    models = payload.get("models")
    if not isinstance(models, list):
        return None
    return models


def _contains_model(models: list[object], target_model: str) -> bool:
    """Return True if ``target_model`` appears in a valid Ollama ``models`` list."""
    if not target_model:
        return False
    for entry in models:
        if not isinstance(entry, dict):
            continue
        for key in ("name", "model"):
            raw = entry.get(key)
            if isinstance(raw, str) and _normalise_model_name(raw) == target_model:
                return True
    return False


def make_chat_model(settings: Settings, *, num_predict: int | None = None) -> BaseChatModel:
    """Build the configured chat model instance from ``settings``."""
    if settings.llm_provider != "ollama":
        raise ValueError(f"LLM_PROVIDER={settings.llm_provider} is not implemented yet")
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_url,
        temperature=0.2,
        keep_alive=settings.ollama_keep_alive,
        num_ctx=settings.ollama_num_ctx,
        num_predict=num_predict,
        reasoning=settings.ollama_think,
    )


async def model_status(settings: Settings, client: httpx.AsyncClient) -> ModelStatus:
    """Probe Ollama ``/api/tags`` and ``/api/ps`` with a 2 s timeout; never raises."""
    if settings.llm_provider != "ollama":
        return ModelStatus(
            provider=settings.llm_provider,
            model=settings.ollama_model,
            available=False,
            loaded=False,
        )
    base = settings.ollama_url.rstrip("/")
    target = _normalise_model_name(settings.ollama_model)
    tags_models, ps_models = await asyncio.gather(
        _fetch_endpoint_models(client, f"{base}/api/tags"),
        _fetch_endpoint_models(client, f"{base}/api/ps"),
    )
    if tags_models is None or ps_models is None:
        return ModelStatus(
            provider=settings.llm_provider,
            model=settings.ollama_model,
            available=False,
            loaded=False,
        )
    available = _contains_model(tags_models, target)
    loaded = available and _contains_model(ps_models, target)
    return ModelStatus(
        provider=settings.llm_provider,
        model=settings.ollama_model,
        available=available,
        loaded=loaded,
    )


async def warm_up(settings: Settings, client: httpx.AsyncClient) -> None:
    """Send an empty generate request so Ollama loads the configured model; logs and swallows errors.

    The request carries the chat model's ``num_ctx``: Ollama reloads a model whose context size differs,
    so a warm-up at its default size would load the model twice (and the 128k default needs far more memory).
    """
    if settings.llm_provider != "ollama":
        return
    base = settings.ollama_url.rstrip("/")
    try:
        response = await client.post(
            f"{base}/api/generate",
            json={
                "model": settings.ollama_model,
                "prompt": "",
                "keep_alive": settings.ollama_keep_alive,
                "options": {"num_ctx": settings.ollama_num_ctx},
            },
            timeout=settings.chat_idle_timeout_s,
        )
        response.raise_for_status()
    except Exception as exc:
        logger.warning("Ollama warm-up failed for %s: %s", settings.ollama_model, exc)
