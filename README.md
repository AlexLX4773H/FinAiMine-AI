# FinAiMine-AI

> **FastAPI backend for the Fin AI Mine platform: Indian stocks and mutual funds from the shared Delta warehouse, plus a LangChain chat agent**

Part of the [Fin AI Mine](../plan.md) system. It serves the platform UI from the warehouse that FinAiMine-Data writes. Missing data is `null`, never a made-up number, and no route falls back to a live source.

---

## Endpoints

Every endpoint except `GET /api/health` needs a signed-in user. The contract for the endpoints, their query parameters and response shapes lives in the UI repo: [`FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-api-contract.md`](../FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-api-contract.md).

- `GET /api/health` (public)
- `GET /api/me`
- `GET /api/market/overview`
- `GET /api/stocks`, `GET /api/stocks/{symbol}`, `GET /api/stocks/{symbol}/history`
- `GET /api/index/nifty50/history`
- `GET /api/funds`, `GET /api/funds/{code}`, `GET /api/funds/{code}/nav`
- `GET /api/news`
- `GET /api/search`
- `GET /api/me/state/{key}`, `PUT /api/me/state/{key}`
- `GET /api/chat/status`, `GET`/`POST /api/chat/sessions`, `GET`/`PATCH`/`DELETE /api/chat/sessions/{id}`, and `POST /api/chat/sessions/{id}/messages` (answers as `text/event-stream`); the old `POST /api/chat`, `POST /api/stocks/{ticker}/chat` and `WebSocket /ws/chat` are removed

The old dashboard routes and the `/` status payload are gone, and no API route fetches from yfinance or invents a value. The chat agent is not part of that clean-up yet: its tools still default to US tickers (`AAPL`, `MSFT`) and keep their own yfinance fallbacks and placeholder values until the Assistant plan reworks them.

## Sign-in

Sign-in belongs to the workspace app (FinAiMine-Data's jobrunner). It sets the `finaimine_session` cookie, and this service forwards that cookie to the workspace's `GET /api/whoami` and caches the answer for 30 seconds. A missing or rejected cookie is a 401; an unreachable workspace is a 503. `FINAIMINE_AUTH_MODE=dev` skips the check and signs everyone in as an admin, for local work only.

## Configuration

Set these in `.env` (see `.env.example` for placeholders):

| Variable | Default | Notes |
|---|---|---|
| `DELTA_WAREHOUSE_PATH` | `../FinAiMine-Data/delta_warehouse` | |
| `CONFIG_STORE_PATH` | `../FinAiMine-Data/config_store` | holds `universe.json` |
| `FINAIMINE_AUTH_MODE` | `session` | `session` or `dev` |
| `WORKSPACE_URL` | none | required in session mode |
| `UI_ORIGINS` | none | comma-separated `http(s)://host[:port]`; scheme and host are lower-cased and a default port (`:80`, `:443`) is dropped |
| `DELIVERY_SPIKE_RATIO` | `1.5` | a finite number above 0 |
| `STATE_DB_PATH` | `./state/user_state.db` | persistent, writable, local storage (see Deploy) |
| `HOST`, `PORT` | `0.0.0.0`, `8000` | only used by `python main.py`; pass `--host` and `--port` to uvicorn |
| `OLLAMA_URL`, `OLLAMA_MODEL` | `http://localhost:11434`, `qwen3:8b` | chat agent |
| `GROQ_API_KEY`, `GEMINI_API_KEY` | empty | optional cloud LLM keys |

## Deploy

- **One host name.** Serve the UI, this API and the Data workspace under one host name (for example behind one reverse proxy, on different paths or ports). The workspace's `finaimine_session` cookie is scoped to its host, so with different host names the browser never sends it here and every request is a 401.
- **`UI_ORIGINS`** must list the UI's exact origin, `scheme://host:port` in lower case (a default `:80` or `:443` is left out). It drives CORS and the `Origin` check on every write (`PUT /api/me/state/{key}` and every chat write). In session mode the service logs a warning at startup when it is empty; that is only right when the UI is served from this service's own origin. Behind a TLS-terminating proxy the service sees its own requests as `http`, so a browser's `https://...` Origin never equals "this service's own origin" and is refused unless it is listed. Also start uvicorn with `--proxy-headers --forwarded-allow-ips=<proxy ip>` so it trusts the proxy's `X-Forwarded-Proto` and sees the real scheme.
- **Python 3.12** (the code needs at least 3.10).
- **`STATE_DB_PATH`** must point at persistent, writable, local storage, not a network share: saved UI state is a SQLite database in WAL mode.
- **Never use dev mode when deployed.** `FINAIMINE_AUTH_MODE=dev` signs everyone in as an admin and serves the API docs; the service logs a warning at startup when it is on.

## Getting started

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate # Linux/Mac
pip install -r requirements.txt
cp .env.example .env     # then fill it in
uvicorn main:create_app --factory --host 0.0.0.0 --port 8000
```

There is no module-level `app`, so always pass `--factory`. `HOST` and `PORT` from `.env` are only read by `python main.py`, so give uvicorn `--host` and `--port`. `python main.py` auto-reloads on code changes only in dev mode; in session mode it runs without reload. For local work without a workspace, start it with `FINAIMINE_AUTH_MODE=dev`; only then are the interactive API docs served at [http://localhost:8000/docs](http://localhost:8000/docs), because in session mode `/docs`, `/redoc` and `/openapi.json` would be public.

Run the tests with `python -m pytest -q` (install `requirements-dev.txt` first).

## Chat agent

A LangChain tool-calling agent on local Ollama (`qwen3:8b`), with seven tools: `query_stock_prices`, `query_news_sentiment`, `get_fundamentals`, `get_predictions`, `run_technical_analysis`, `search_news` and `compare_stocks`. The tools read the warehouse tables through the same `Warehouse` reader as the API. The agent is due for its own rework in the Assistant plan.

```bash
ollama pull qwen3:8b
ollama serve
```
