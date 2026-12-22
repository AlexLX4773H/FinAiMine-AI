# FinAiMine-AI

> **FastAPI backend for the Fin AI Mine platform: Indian NSE stocks and mutual funds from the shared Delta warehouse, plus a LangGraph chat agent**

Part of the [Fin AI Mine](../plan.md) system. It serves the platform UI from the warehouse that FinAiMine-Data writes. Missing data is `null`, never a made-up number, and no route or tool falls back to a live data source.

---

## Endpoints

Every endpoint except `GET /api/health` needs a signed-in user. The contract for all endpoints, query parameters, chat SSE stream events, and response shapes lives in the UI repo: [`FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-api-contract.md`](../FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-api-contract.md).

- `GET /api/health` (public)
- `GET /api/me`
- `GET /api/market/overview`
- `GET /api/stocks`, `GET /api/stocks/{symbol}`, `GET /api/stocks/{symbol}/history`
- `GET /api/index/nifty50/history`
- `GET /api/funds`, `GET /api/funds/{code}`, `GET /api/funds/{code}/nav`
- `GET /api/news`
- `GET /api/search`
- `GET /api/me/state/{key}`, `PUT /api/me/state/{key}`
- `GET /api/chat/status`, `GET`/`POST /api/chat/sessions`, `GET`/`PATCH`/`DELETE /api/chat/sessions/{id}`, and `POST /api/chat/sessions/{id}/messages` (answers as `text/event-stream`); the old `POST /api/chat`, `POST /api/stocks/{symbol}/chat` and `WebSocket /ws/chat` are removed

The old dashboard routes and the `/` status payload are gone. Both the API routes and the chat agent operate on NSE symbols and Indian rupees (`₹`) only, with no yfinance fallback and no live data source.

## Sign-in

Sign-in belongs to the workspace app (FinAiMine-Data's jobrunner). It sets the `finaimine_session` cookie, and this service forwards that cookie to the workspace's `GET /api/whoami` and caches the answer for 30 seconds. A missing or rejected cookie is a 401; an unreachable workspace is a 503. `FINAIMINE_AUTH_MODE=dev` skips the check and signs everyone in as an admin, for local work only.

## Configuration

Set these in `.env` for local runs (see [`.env.example`](.env.example)), or in `deploy/.env` for Docker (see [`deploy/.env.example`](deploy/.env.example)):

| Variable | Default | Notes |
|---|---|---|
| `DELTA_WAREHOUSE_PATH` | `../FinAiMine-Data/delta_warehouse` | `/data/delta_warehouse` inside the container |
| `CONFIG_STORE_PATH` | `../FinAiMine-Data/config_store` | holds `universe.json`; `/data/config` inside the container |
| `FINAIMINE_AUTH_MODE` | `session` | `session` or `dev` |
| `WORKSPACE_URL` | none | required in session mode (e.g. `http://finaimine-jobs:8090` in Docker) |
| `UI_ORIGINS` | none | comma-separated `http(s)://host[:port]`; scheme and host are lower-cased and a default port (`:80`, `:443`) is dropped |
| `DELIVERY_SPIKE_RATIO` | `1.5` | a finite number above 0 |
| `STATE_DB_PATH` | `./state/user_state.db` | persistent, writable, local storage (`/data/state/user_state.db` in Docker) |
| `CHAT_DB_PATH` | `./state/chat.db` | persistent, writable, local storage (`/data/state/chat.db` in Docker) |
| `HOST`, `PORT` | `0.0.0.0`, `8000` | only used by `python main.py`; pass `--host` and `--port` to uvicorn |
| `LLM_PROVIDER` | `ollama` | only `ollama` is supported; `openai` is reserved and raises at start-up |
| `OLLAMA_URL` | `http://localhost:11434` | in Docker: `http://host.docker.internal:11434` |
| `OLLAMA_MODEL` | `qwen3.5:latest` | Ollama model tag |
| `OLLAMA_KEEP_ALIVE` | `30m` | how long Ollama keeps the model loaded after a turn |
| `OLLAMA_NUM_CTX` | `16384` | context window per request |
| `OLLAMA_THINK` | `false` | `true` streams `reasoning` events; `false` strips `<think>…</think>` blocks |
| `CHAT_IDLE_TIMEOUT_S` | `180` | seconds without model output before ending the turn as `timeout` |
| `CHAT_RUN_TIMEOUT_S` | `600` | overall seconds cap from leaving the queue |
| `CHAT_MAX_CONCURRENT_RUNS` | `1` | concurrent model turns across the process |
| `CHAT_MAX_QUEUE` | `8` | max queued turns before returning `429` |
| `CHAT_WARMUP` | `true` | ask Ollama to load `OLLAMA_MODEL` at start-up |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | empty | reserved, not used |
| `GROQ_API_KEY`, `GEMINI_API_KEY` | empty | reserved, not used |

## Deploy

- **One host name.** Serve the UI, this API and the Data workspace under one host name (for example behind one reverse proxy, on different paths or ports). The workspace's `finaimine_session` cookie is scoped to its host, so with different host names the browser never sends it here and every request is a 401.
- **`UI_ORIGINS`** must list the UI's exact origin, `scheme://host:port` in lower case (a default `:80` or `:443` is left out). It drives CORS and the `Origin` check on every write (`PUT /api/me/state/{key}` and every chat write). In session mode the service logs a warning at startup when it is empty; that is only right when the UI is served from this service's own origin. Behind a TLS-terminating proxy the service sees its own requests as `http`, so a browser's `https://...` Origin never equals "this service's own origin" and is refused unless it is listed. Also start uvicorn with `--proxy-headers --forwarded-allow-ips=<proxy ip>` so it trusts the proxy's `X-Forwarded-Proto` and sees the real scheme.
- **Python 3.12** (the code needs at least 3.10).
- **Single worker (`--workers 1`).** The chat run queue and per-session locks live in one process; never run multiple workers.
- **`STATE_DB_PATH` and `CHAT_DB_PATH`** must point at persistent, writable, local storage (or a local Docker volume), not a network share: both databases use SQLite in WAL mode.
- **Never use dev mode when deployed.** `FINAIMINE_AUTH_MODE=dev` signs everyone in as an admin and serves the API docs; the service logs a warning at startup when it is on.

## Run in Docker

[`Dockerfile`](Dockerfile) builds the service on `python:3.12-slim-bookworm` as non-root user `app` (uid/gid `1000` by default) and runs `uvicorn main:create_app --factory --host 0.0.0.0 --port 8000 --workers 1 --proxy-headers`. [`deploy/docker-compose.yml`](deploy/docker-compose.yml) mounts the Delta warehouse and config store read-only, keeps `user_state.db` and `chat.db` in the `finaimine-ai-state` volume, joins the Data stack's `finaimine-net` network, and reaches host Ollama via `host.docker.internal`.

### Start order

1. **Ollama on the host:** ensure Ollama is running (`ollama serve`) with the configured model pulled (`ollama pull qwen3.5:latest`).
2. **FinAiMine-Data:** start the Data stack (`FinAiMine-Data/deploy/casaos`) first so the `finaimine-net` network, `finaimine_finaimine-warehouse` / `finaimine_finaimine-config` volumes, and `finaimine-jobs` (`http://finaimine-jobs:8090`) exist.
3. **FinAiMine-AI:** copy [`deploy/.env.example`](deploy/.env.example) to `deploy/.env`. Both `FINAIMINE_WAREHOUSE_DIR` and `FINAIMINE_CONFIG_DIR` are empty by default so Compose mounts the Data stack's external volumes; leave them empty for that setup, or set host directory paths (commented Windows and Linux examples are in the file) to bind-mount them instead. Use the same warehouse and config mounts as the Data stack. For example, if Data uses `C:/FinAiMine/delta_warehouse`, set that same `FINAIMINE_WAREHOUSE_DIR` in AI and set `DELTA_WAREHOUSE_PATH` to it for host runs. Compare the sources for `/data/delta_warehouse` with `docker inspect` if dates differ. Then start the container from `deploy/`:

   ```bash
   cd deploy
   cp .env.example .env   # Windows: copy .env.example .env — then edit deploy/.env
   docker compose up -d --build
   ```

4. **FinAiMine-UI:** start the UI container after the API is healthy.

Verify the container from the host:

```bash
curl -fsS http://localhost:8000/api/health
# {"status":"healthy"}
```

### One-time copy of an existing `state/user_state.db`

If you already have local saved UI state in `state/user_state.db`, stop any local dev server (so SQLite WAL changes are checkpointed) and copy it into the `finaimine-ai-state` volume once:

```bash
cd deploy
docker compose cp ../state/user_state.db finaimine-ai:/data/state/user_state.db
docker compose exec -u 0 finaimine-ai chown app:app /data/state/user_state.db
docker compose restart finaimine-ai
```

(`docker cp` on Windows Docker Desktop sets ownership to `root:root`, so `chown app:app` ensures the non-root container user can write to the database.)

## Getting started (local)

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate # Linux/Mac
pip install -r requirements.txt
cp .env.example .env     # then fill it in
uvicorn main:create_app --factory --host 0.0.0.0 --port 8000 --workers 1
```

There is no module-level `app`, so always pass `--factory`. `HOST` and `PORT` from `.env` are only read by `python main.py`, so give uvicorn `--host` and `--port`. `python main.py` auto-reloads on code changes only in dev mode; in session mode it runs without reload. For local work without a workspace, start it with `FINAIMINE_AUTH_MODE=dev`; only then are the interactive API docs served at [http://localhost:8000/docs](http://localhost:8000/docs), because in session mode `/docs`, `/redoc` and `/openapi.json` would be public.

Run the tests with `python -m pytest -q` (install `requirements-dev.txt` first; the `ollama`-marked live test is excluded by default).

## Chat agent

A LangGraph (`StateGraph`) tool-calling agent on local Ollama (`qwen3.5:latest`), serving session management and streamed `text/event-stream` turns per the [API contract](../FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-api-contract.md). It has nine tools backed by the shared `Warehouse` and per-user `StateStore`: `find_securities`, `get_stock`, `get_price_history`, `compare_stocks`, `screen_stocks`, `get_market_overview`, `get_news`, `get_funds`, and `get_my_watchlist`.

- **NSE and rupees only:** all stock symbols are NSE symbols (`RELIANCE`, `TCS`, index `nifty50`) and prices are in Indian rupees (`₹`). There is no live data source and no yfinance fallback; missing values stay `null` and are reported plainly.
- **Measured model speed:** from [`docs/superpowers/reports/2026-12-22-chat-smoke.md`](docs/superpowers/reports/2026-12-22-chat-smoke.md) on `qwen3.8:latest` (27B `Q4_K_M`, partly CPU-offloaded on a 10 GB RTX 3080):
  - Warm runs: first token `2.9–20.1 s`, total `21.6–158 s`.
  - Cold run: first token `33 s` (`33.4 s`), total `110 s` (`110.2 s`).
- **`OLLAMA_MODEL` trade-off:** the default Qwen3.5 9B ran fully on a 10 GB RTX 3080 at 16K context. Across 24 warm turns its median response took 3.34 s versus 69.00 s for Qwen3.8 27B. Both models triggered strict numerical checks.

```bash
ollama pull qwen3.5:latest
ollama serve
```
