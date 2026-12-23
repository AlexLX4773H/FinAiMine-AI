# FinAiMine-AI

FinAiMine-AI serves the [React dashboard](https://github.com/AlexLX4773H/FinAiMine-UI) and its streaming assistant. FastAPI reads the [Data workspace](https://github.com/AlexLX4773H/FinAiMine-Data)'s Delta tables, validates workspace sessions and stores each user's preferences and chats in SQLite. The API serves end-of-day data. It never fetches live quotes.

**Start here:** [Docker setup](#run-in-docker) · [Local development](#getting-started-local) · [API routes](#endpoints) · [Chat tools](#chat-agent)

## What you can do

- Browse market breadth, movers, stock and index histories, mutual fund NAVs, sentiment and news.
- Ask a question such as “Compare TCS and RELIANCE over three months.” LangGraph calls the relevant tools and streams progress, answer text and source references to the UI.
- Reopen, rename or delete chats. Keep watchlists and chart settings across sessions. Missing warehouse values remain null.

## Repository layout

| Path | Responsibility |
|---|---|
| `main.py`, `config/` | App factory, startup checks and environment settings |
| `api/` | Routes, request dependencies, response schemas and chat streams |
| `core/` | Delta reads, market calculations and SQLite stores |
| `agent/`, `prompts.py` | LangGraph workflow, tools, Ollama client, queue, stream handling and prompt rules |
| `scripts/`, `tests/` | Live question suite, integration tests and unit tests |
| `Dockerfile`, `deploy/` | API image, Compose project and deployment template |

## Endpoints

Every endpoint except `GET /api/health` needs a signed-in user. The contract for all endpoints, query parameters, chat SSE stream events, and response shapes lives in the UI repo: [`FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-api-contract.md`](https://github.com/AlexLX4773H/FinAiMine-UI/blob/main/docs/superpowers/specs/2026-12-10-platform-api-contract.md).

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
| `OLLAMA_MODEL` | `qwen3.5:9b` | Only Qwen3.5 9B is supported. The old Qwen3.5 aliases resolve to this exact tag. |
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

1. Start [FinAiMine-Data](https://github.com/AlexLX4773H/FinAiMine-Data#docker-quick-start) first. It creates `finaimine-net` and provides the login service. Run the incremental pipeline to populate the warehouse.
2. Start Ollama on the host. If it is not already running as an app or service, run `ollama serve` in a separate terminal. Install the exact tag with `ollama pull qwen3.5:9b`. No cloud API key is needed.
3. From this repo's root, create `deploy/.env` once using `cp deploy/.env.example deploy/.env` or PowerShell's `Copy-Item deploy/.env.example deploy/.env`. Preserve existing settings on upgrades.

| Setting in `deploy/.env` | Local Docker value |
|---|---|
| `FINAIMINE_WAREHOUSE_DIR`, `FINAIMINE_CONFIG_DIR` | Copy both values exactly from Data's `deploy/casaos/.env`. An empty value selects the corresponding shared Docker volume. |
| `WORKSPACE_URL` | `http://finaimine-jobs:8090` for container-to-container requests |
| `UI_ORIGINS` | `http://localhost:5173` for browser requests |
| `OLLAMA_URL` | `http://host.docker.internal:11434` |
| `OLLAMA_MODEL` | `qwen3.5:9b` for both warm-up and chat |

Build and run from the repo root. Use the same commands after changing code or deployment settings.

```sh
docker compose -f deploy/docker-compose.yml config --quiet
docker compose -f deploy/docker-compose.yml up -d --build --wait
docker compose -f deploy/docker-compose.yml ps
```

Open [API health](http://localhost:8000/api/health) and look for `{"status":"healthy"}`. Then start [FinAiMine-UI](https://github.com/AlexLX4773H/FinAiMine-UI#run-in-docker), sign in and open [chat status](http://localhost:8000/api/chat/status) in the same browser. Check the model name and `available` flag. A model can be available but unloaded until the next request.

### Operations and troubleshooting

- **Logs:** `docker compose -f deploy/docker-compose.yml logs --tail 100 finaimine-ai`. Use the same Compose file with `stop` and `start` to pause and resume.
- **Old market date:** compare the mount sources below. For each destination, the API and job runner must point to the same source. Correct `deploy/.env` and rerun Compose if they differ. The separate state volumes should stay separate.
- **Chat unavailable:** run `ollama list` on the host and verify the exact tag. The API container must be able to reach Ollama through the host gateway. On Linux, a loopback-only listener may require a Docker-reachable bind address. Restrict access to trusted clients.
- **Login loop:** check that the UI and workspace use the same browser hostname and that Data's `JOBRUNNER_RETURN_ORIGINS` matches the UI origin.

```sh
docker inspect finaimine-finaimine-jobs-1 finaimine-ai-finaimine-ai-1 --format '{{.Name}} {{range .Mounts}}{{println .Destination .Source}}{{end}}'
```

### One-time copy of an existing `state/user_state.db`

Use this only for a new deployment with an empty state volume. If you already have saved preferences in Docker, back up the volume and keep the existing database until you have a migration plan. This procedure transfers UI preferences only. Chat history lives separately in `chat.db`.

Stop the local API and the container before copying. From the repository root, make a consistent SQLite snapshot and copy it via a temporary container. The command refuses to overwrite an existing destination. Run it before the API's first start, after Data has created the network.

```bash
set -e
python -c "import sqlite3; src=sqlite3.connect('file:state/user_state.db?mode=ro', uri=True); src.backup(sqlite3.connect('state/user_state.snapshot.db'))"
cd deploy
docker compose build finaimine-ai
docker compose run --rm --no-deps -u 0 -v "$PWD/../state:/import:ro" --entrypoint sh finaimine-ai -ec 'test ! -e /data/state/user_state.db && install -o app -g app -m 600 /import/user_state.snapshot.db /data/state/user_state.db'
docker compose up -d --wait
```

## Getting started (local)

Use Python 3.12. From the repo root, run `python -m venv .venv`. Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Copy `.env.example` to `.env` once. For a local workspace set `WORKSPACE_URL=http://localhost:8090`. Set `DELTA_WAREHOUSE_PATH` and `CONFIG_STORE_PATH` to the directories visible to the host process. If Data uses named volumes, the container setup above shares them directly.

```sh
python -m pip install -r requirements.txt
uvicorn main:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

There is no module-level `app`, so always pass `--factory`. `HOST` and `PORT` from `.env` are only read by `python main.py`, so give uvicorn `--host` and `--port`. `python main.py` auto-reloads on code changes only in dev mode; in session mode it runs without reload. For local work without a workspace, start it with `FINAIMINE_AUTH_MODE=dev`; only then are the interactive API docs served at [http://localhost:8000/docs](http://localhost:8000/docs), because in session mode `/docs`, `/redoc` and `/openapi.json` would be public.

Run the tests with `python -m pytest -q` (install `requirements-dev.txt` first; the `ollama`-marked live test is excluded by default).

## Chat agent

A LangGraph (`StateGraph`) tool-calling agent on local Ollama (`qwen3.5:9b`), serving session management and streamed `text/event-stream` turns per the [API contract](https://github.com/AlexLX4773H/FinAiMine-UI/blob/main/docs/superpowers/specs/2026-12-10-platform-api-contract.md). It has nine tools backed by the shared `Warehouse` and per-user `StateStore`: `find_securities`, `get_stock`, `get_price_history`, `compare_stocks`, `screen_stocks`, `get_market_overview`, `get_news`, `get_funds`, and `get_my_watchlist`.

- **NSE and rupees only:** all stock symbols are NSE symbols (`RELIANCE`, `TCS`, index `nifty50`) and prices are in Indian rupees (`₹`). There is no live data source and no yfinance fallback; missing values stay `null` and are reported plainly.
- **GPU memory:** Qwen3.5 9B ran entirely on a 10 GB RTX 3080 at 16K context. Check `ollama ps` for `100% GPU` while the model is loaded. Available VRAM depends on other applications.
- **Upgrading:** Pull the explicit tag below before restarting the service. Chat and warm-up use the same tag and have no fallback model.

### Validate the assistant

With the development dependencies installed, a populated warehouse and Ollama running, use `python -m pytest -m ollama -q` for a live turn. Run `python scripts/chat_smoke.py --repeat 2` to check the question suite or `python scripts/chat_smoke.py --cold --only 1` to measure a cold start. The cold check unloads the model first. Raw output in `docs/superpowers/reports/` can contain tool data and should stay local.
