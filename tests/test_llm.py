import asyncio
import json
import logging

import httpx
from langchain_ollama import ChatOllama

import config.settings as config_settings
from agent.llm import ModelStatus, make_chat_model, model_status, warm_up
from config.settings import BASE_DIR, load_settings

DEV = {"FINAIMINE_AUTH_MODE": "dev"}


def test_make_chat_model_uses_settings():
    settings = load_settings(
        {
            **DEV,
            "OLLAMA_URL": "http://ollama.local:11434/",
            "OLLAMA_MODEL": "qwen3:8b",
            "OLLAMA_KEEP_ALIVE": "15m",
            "OLLAMA_NUM_CTX": "8192",
            "OLLAMA_THINK": "true",
        }
    )
    model = make_chat_model(settings)
    assert isinstance(model, ChatOllama)
    assert model.model == "qwen3:8b"
    assert model.base_url == "http://ollama.local:11434"
    assert model.temperature == 0.2
    assert model.keep_alive == "15m"
    assert model.num_ctx == 8192
    assert model.reasoning is True

    default_model = make_chat_model(load_settings(DEV))
    assert isinstance(default_model, ChatOllama)
    assert default_model.model == "qwen3.8:latest"
    assert default_model.reasoning is False


def test_model_status_reads_tags_and_ps():
    seen_timeouts: list[object] = []

    def make_client(tags_models: list[dict], ps_models: list[dict]) -> httpx.AsyncClient:
        def handler(request: httpx.Request) -> httpx.Response:
            seen_timeouts.append(request.extensions.get("timeout"))
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": tags_models})
            if request.url.path == "/api/ps":
                return httpx.Response(200, json={"models": ps_models})
            return httpx.Response(404)

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    async def probe(settings, tags_models: list[dict], ps_models: list[dict]) -> ModelStatus:
        async with make_client(tags_models, ps_models) as client:
            return await model_status(settings, client)

    settings = load_settings(DEV)  # ollama_model="qwen3.8:latest"

    status = asyncio.run(probe(settings, [{"name": "qwen3.8:latest"}], [{"name": "qwen3.8:latest"}]))
    assert status == ModelStatus(provider="ollama", model="qwen3.8:latest", available=True, loaded=True)
    assert all(isinstance(t, dict) and t.get("read") == 2.0 for t in seen_timeouts)

    # Ollama omits :latest or settings omits :latest — treated as the same model
    status = asyncio.run(probe(settings, [{"name": "qwen3.8"}], []))
    assert status == ModelStatus(provider="ollama", model="qwen3.8:latest", available=True, loaded=False)

    no_tag_settings = load_settings({**DEV, "OLLAMA_MODEL": "qwen3.8"})
    status = asyncio.run(probe(no_tag_settings, [{"model": "qwen3.8:latest"}], [{"model": "qwen3.8:latest"}]))
    assert status == ModelStatus(provider="ollama", model="qwen3.8", available=True, loaded=True)

    # Different tag does not match
    status = asyncio.run(probe(settings, [{"name": "qwen3.8:q4_0"}], [{"name": "qwen3.8:q4_0"}]))
    assert status == ModelStatus(provider="ollama", model="qwen3.8:latest", available=False, loaded=False)


def test_model_status_never_raises():
    settings = load_settings(DEV)

    async def probe(handler) -> ModelStatus:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await model_status(settings, client)

    def boom_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal error")

    assert asyncio.run(probe(boom_500)) == ModelStatus(
        provider="ollama", model="qwen3.8:latest", available=False, loaded=False
    )

    def connect_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    assert asyncio.run(probe(connect_error)) == ModelStatus(
        provider="ollama", model="qwen3.8:latest", available=False, loaded=False
    )

    def bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not-json")

    assert asyncio.run(probe(bad_json)) == ModelStatus(
        provider="ollama", model="qwen3.8:latest", available=False, loaded=False
    )

    def wrong_shape(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": "unexpected"})

    assert asyncio.run(probe(wrong_shape)) == ModelStatus(
        provider="ollama", model="qwen3.8:latest", available=False, loaded=False
    )


def test_model_status_mixed_endpoint_failures_force_both_false():
    settings = load_settings(DEV)
    listed = {"models": [{"name": "qwen3.8:latest"}]}
    expected_down = ModelStatus(provider="ollama", model="qwen3.8:latest", available=False, loaded=False)

    async def probe(handler) -> ModelStatus:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await model_status(settings, client)

    def tags_ok_ps_500(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=listed)
        return httpx.Response(500, text="ps error")

    def tags_ok_ps_connect_error(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=listed)
        raise httpx.ConnectError("ps refused", request=request)

    def tags_ok_ps_bad_json(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=listed)
        return httpx.Response(200, content=b"{not-json")

    def ps_ok_tags_500(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json=listed)
        return httpx.Response(500, text="tags error")

    def ps_ok_tags_connect_error(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json=listed)
        raise httpx.ConnectError("tags refused", request=request)

    def ps_ok_tags_bad_json(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json=listed)
        return httpx.Response(200, content=b"{not-json")

    for handler in (
        tags_ok_ps_500,
        tags_ok_ps_connect_error,
        tags_ok_ps_bad_json,
        ps_ok_tags_500,
        ps_ok_tags_connect_error,
        ps_ok_tags_bad_json,
    ):
        assert asyncio.run(probe(handler)) == expected_down, handler.__name__


def test_warm_up_posts_generate_and_swallows_errors(caplog):
    settings = load_settings(DEV)
    recorded: list[tuple[str, bytes]] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        recorded.append((request.url.path, request.content))
        return httpx.Response(200, json={"done": True})

    async def run_warm(handler) -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await warm_up(settings, client)

    asyncio.run(run_warm(ok_handler))
    assert len(recorded) == 1
    assert recorded[0][0] == "/api/generate"
    assert b'"model":"qwen3.8:latest"' in recorded[0][1] or b'"model": "qwen3.8:latest"' in recorded[0][1]
    assert b'"prompt":""' in recorded[0][1] or b'"prompt": ""' in recorded[0][1]
    assert b'"keep_alive":"30m"' in recorded[0][1] or b'"keep_alive": "30m"' in recorded[0][1]

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    with caplog.at_level(logging.WARNING):
        asyncio.run(run_warm(fail_handler))
    assert caplog.records


def test_warm_up_loads_the_model_with_the_chat_context_size():
    """Ollama reloads a model whose context size differs, so a warm-up at its default size is a wasted load
    followed by a second one on the first question."""
    settings = load_settings({**DEV, "OLLAMA_NUM_CTX": "8192"})
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"done": True})

    async def run_warm() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await warm_up(settings, client)

    asyncio.run(run_warm())
    assert len(bodies) == 1
    assert bodies[0]["options"] == {"num_ctx": 8192}
    assert make_chat_model(settings).num_ctx == bodies[0]["options"]["num_ctx"]


def test_legacy_ollama_constants_and_langchain_meta_removed():
    assert not hasattr(config_settings, "OLLAMA_URL")
    assert not hasattr(config_settings, "OLLAMA_MODEL")
    reqs = [
        line.strip().split(">=")[0].split("==")[0].split("<")[0].strip().lower()
        for line in (BASE_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert "langchain" not in reqs
    assert "langchain-core" in reqs
    assert "langchain-ollama" in reqs
    assert "langgraph" in reqs
