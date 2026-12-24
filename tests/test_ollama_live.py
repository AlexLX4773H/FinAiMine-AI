"""One real turn against the local Ollama. Deselected by default; run with ``pytest -m ollama``."""

import asyncio
import os

import pytest

from agent.llm import model_status
from agent.runner import TurnRequest
from config.settings import load_settings
from main import create_app

pytestmark = pytest.mark.ollama

QUESTION = "What did RELIANCE close at?"


def _live_settings(tmp_path):
    """The owner's ``.env`` settings (the real warehouse and Ollama), dev auth, and scratch databases."""
    return load_settings(
        {
            **os.environ,
            "FINAIMINE_AUTH_MODE": "dev",
            "OLLAMA_THINK": "false",
            "CHAT_WARMUP": "false",
            "CHAT_DB_PATH": str(tmp_path / "chat.db"),
            "STATE_DB_PATH": str(tmp_path / "user_state.db"),
        }
    )


def test_one_turn_against_the_real_model_answers_after_a_done_step(tmp_path):
    settings = _live_settings(tmp_path)
    app = create_app(settings)
    runner = app.state.turn_runner
    gate = app.state.run_gate
    session = app.state.chat_store.create_session("dev", None)

    async def one_turn() -> list:
        try:
            async with asyncio.timeout(settings.chat_run_timeout_s + 120):
                status = await model_status(settings, app.state.ollama_client())
                assert status.available, "Ollama is not answering, or does not have the configured model"
                assert gate.claim_session(session.id)
                ticket = gate.try_join()
                assert ticket is not None
                request = TurnRequest(
                    username="dev",
                    session_id=session.id,
                    text=QUESTION,
                    context=None,
                    role="admin",
                    predictions=True,
                )
                return [event async for event in runner.run(request, ticket)]
        finally:
            await app.state.ollama_client().aclose()

    events = asyncio.run(one_turn())

    assert events[-1].name == "done", events[-1].data
    message = events[-1].data["message"]
    assert message["status"] == "complete"
    assert message["text"].strip()
    assert any(step["state"] == "done" for step in message["steps"])
    assert message["sources"]
    assert not any(event.name == "reasoning" for event in events)
    assert "<think>" not in message["text"]
