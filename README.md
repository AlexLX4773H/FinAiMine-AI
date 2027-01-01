# FinAiMine-AI

The assistant for FinAiMine, a self-hosted research platform for Indian stocks and mutual funds.

Ask "How has TCS done against the Nifty this year?" and it looks the figures up in your own warehouse before it answers. The language model runs on your hardware through [Ollama](https://ollama.com), so your questions stay on your network and there is no API bill.

It is a FastAPI service with a LangGraph agent, and it has no pages of its own. People use it through the other two repositories:

| Repository | How it connects | Default port |
|---|---|---|
| **FinAiMine-AI** (this one) | The chat service | 8000 |
| [FinAiMine-Data](https://github.com/AlexLX4773H/FinAiMine-Data) | Owns the accounts, the warehouse and the Wiki the assistant reads | 8090 |
| [FinAiMine-UI](https://github.com/AlexLX4773H/FinAiMine-UI) | The dashboard with the Assistant page | 5173 |

**Contents:** [What it can answer](#what-it-can-answer) · [How it works](#how-it-works) · [Before you start](#before-you-start) · [Windows](#deploy-on-windows) · [Linux](#deploy-on-linux) · [CasaOS](#deploy-on-casaos) · [Settings](#settings) · [Update](#update) · [Clean reset](#clean-reset)

## What it can answer

| Ask about | For example |
|---|---|
| **One stock** | "What's the RSI and delivery trend for Reliance?" |
| **Price history** | "How far did Infosys fall from its high this year?" |
| **Comparisons** | "Compare HDFC Bank, ICICI Bank and SBI" (2 to 6 stocks) |
| **Screening** | "Which stocks have delivery spikes and an RSI below 40?" |
| **The market** | "What moved today?" |
| **Model guesses** | "What's the 1-month guess for Reliance?" or "How often is the model right?" (when enabled for the account) |
| **News** | "Any bearish news on Tata Motors this week?" |
| **Mutual funds** | "Show three-year returns for the tracked funds" |
| **Your watchlist** | "How is my watchlist doing?" |
| **The platform itself** | "Which job fills the price table?" (reader and above; not available to viewers) |

It is told to follow a few rules:

- look figures up instead of recalling them, and give the date they are from
- say when a value isn't available, not guess
- show model guesses with their period, direction, target date, and how the model did in past tests against always guessing up (marking 6M and 1Y as experimental, and never giving a probability) when available to the account (viewers do not see model predictions unless enabled in Data)
- never recommend buying, selling or holding

It can't see portfolios uploaded to the dashboard. Those stay in FinAiMine-Data's own database and are never passed to the model.

Language models still make mistakes, so check anything important against the dashboard. Nothing here is financial advice.

## India and US screens

Each chat belongs to the country screen where it was started:

- **India screen:** answers for Indian stocks (Nifty 50), mutual funds, and the Nifty 50 index in rupees (₹, lakh/crore).
- **US screen:** answers for US stocks (S&P 500) and the S&P 500 index in US dollars ($, million/billion/trillion). Mutual funds and delivery figures are India-only.
- **US access:** only Reader+, Writer, Contributor and Admin accounts, as reported by FinAiMine-Data's `us_access` flag (if the flag is missing or not `true`, there is no US access) can open US chats or get US data and US wiki entries. Predictions follow each account's `predictions` flag in both countries.
- **Cross-country questions and disclaimer:** accounts with US access can ask about the other country from either screen. Amounts are converted into the screen's currency at the rate of their own day (with the original in brackets), and the interface shows: *"Comparing stocks between countries is experimental and can give mixed results."* Documentation-only wiki answers do not trigger that disclaimer. If an account loses `us_access`, earlier answers that used US data (including US wiki entries) are hidden and left out of the model's history.
- **Exchange rates:** USD/INR rates come from the screen country's `fx_rates` table (`silver/fx_rates` for India, `us_silver/fx_rates` for the US). A rate is used only when it is from the same day or up to seven days older; otherwise amounts stay in their original currency and the answer says it couldn't convert.
- **Wiki answers:** the dashboard Assistant prefers the current screen's country when a question names neither; the Data Assistant considers both countries for accounts with US access and labels excerpts by country when US entries are included.

## How it works

```mermaid
flowchart LR
    U["FinAiMine-UI"] -->|question| A["FinAiMine-AI :8000"]
    W["Data workspace"] -->|question| A
    A <-->|local model| O["Ollama :11434"]
    A -->|reads only| D[("Delta tables<br>and config")]
    A -->|sign-in and Wiki| J["FinAiMine-Data :8090"]
```

- **The warehouse is mounted read-only.** The assistant can't change your market data.
- **Data checks every sign-in**, so there are no separate accounts here. Roles (`viewer` < `reader` < `reader_plus` < `writer` < `contributor` < `admin`) and the `predictions` flag from `/ui/whoami` are enforced by this service on both HTTP routes and assistant tools. Every `viewer` (including self-registered accounts) keeps the dashboard assistant; `viewer` accounts cannot access the Wiki or workspace assistant. When predictions are turned off for an account, its older answers that used them are hidden too, and come back if predictions are turned on again.
- **Chats are private to each user** and are saved in a Docker volume.
- **Questions queue up.** One answer runs at a time by default, so a small GPU isn't overloaded. The account's access is checked again when a waiting question starts.
- **Viewers have limits.** A `viewer` can ask 100 questions a day, counted from midnight India time, and can have one question waiting in the queue at a time. Stopped and failed answers count; a refused question doesn't. Other roles have no limit.
- **Next questions are optional.** After an answer finishes, the dashboard can request three follow-ups with a JSON POST to `/api/chat/sessions/{id}/messages/{message_id}/suggestions`. They are saved with the answer. A new question anywhere cancels generation, and busy, stopped or failed turns return an empty list. Use `python scripts/chat_smoke.py --suggestions` to check follow-ups and reopening in the smoke test.
- **Prices are checked.** An answer that states a price, a converted amount or an exchange rate which no lookup for that question returned is refused, and the model is asked again. If part of it was already on the screen, a `rewrite` event replaces it.

The service starts without Data or Ollama. Chat needs both.

## Before you start

You need:

- Git and Docker with Compose v2 (`docker compose version` should print a version)
- [Ollama](https://ollama.com/download), on this machine or another one in your LAN. A GPU makes answers much quicker
- FinAiMine-Data, deployed first, with the full pipeline run at least once

Download the model on the machine that runs Ollama:

```bash
ollama pull qwen3.5:9b
```

This is the only supported model. The service won't start if `OLLAMA_MODEL` names a different one.

> [!WARNING]
> This service and Ollama use plain HTTP and are meant for a home or office network. Ollama has no login at all. **Never publish port 8000 or Ollama through a tunnel or router port forwarding.** If the dashboard is published over HTTPS (for example via Cloudflare Tunnel at `https://dashboard.example.com`), keep `WORKSPACE_URL` pointing to the internal Data address and add `https://dashboard.example.com` to `UI_ORIGINS`.

## Deploy on Windows

Use Docker Desktop with Linux containers. Run these in PowerShell:

```powershell
git clone https://github.com/AlexLX4773H/FinAiMine-AI.git
cd FinAiMine-AI
if (!(Test-Path deploy/.env)) { Copy-Item deploy/.env.example deploy/.env }

# With Data on this PC, set these two and leave the rest:
#   FINAIMINE_WAREHOUSE_DIR=C:/FinAiMine/delta_warehouse
#   FINAIMINE_CONFIG_DIR=C:/FinAiMine/config
Start-Process notepad.exe -ArgumentList deploy/.env -Wait

docker compose -f deploy/docker-compose.yml up -d --build --wait
Invoke-RestMethod http://localhost:8000/api/health
```

## Deploy on Linux

If your user isn't in the `docker` group, put `sudo` in front of each `docker` command.

```bash
git clone https://github.com/AlexLX4773H/FinAiMine-AI.git
cd FinAiMine-AI

# Use the same folder you chose for FinAiMine-Data
BASE=/srv/finaimine
SERVER_IP=192.168.1.50   # this machine's LAN IP
if [ ! -f deploy/.env ]; then
  sed -e "s|^FINAIMINE_WAREHOUSE_DIR=.*|FINAIMINE_WAREHOUSE_DIR=$BASE/delta_warehouse|" \
      -e "s|^FINAIMINE_CONFIG_DIR=.*|FINAIMINE_CONFIG_DIR=$BASE/config|" \
      -e "s|^UI_ORIGINS=.*|UI_ORIGINS=http://localhost:5173,http://$SERVER_IP:5173|" \
      deploy/.env.example > deploy/.env
fi

# Check the addresses. The defaults suit Data and Ollama on this machine.
nano deploy/.env

docker compose -f deploy/docker-compose.yml up -d --build --wait
curl -fsS http://localhost:8000/api/health
```

### Let containers reach Ollama on Linux

On Linux, Ollama listens only on `127.0.0.1`, which containers can't reach. If Ollama runs as the standard system service, open it up:

```bash
sudo mkdir -p /etc/systemd/system/ollama.service.d
printf '[Service]\nEnvironment="OLLAMA_HOST=0.0.0.0"\n' | sudo tee /etc/systemd/system/ollama.service.d/finaimine.conf
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

This also opens Ollama to your LAN. If you use `ufw`, you can limit it to Docker's usual address range:

```bash
sudo ufw allow from 172.16.0.0/12 to any port 11434 proto tcp
```

## Deploy on CasaOS

CasaOS can't build images, so both options start over SSH. Choose one. They use the same port and project name and can't run side by side.

Replace `192.168.1.50` with your server's address in everything below. If `docker` reports a permission error, put `sudo` in front of it.

A small home server will struggle to run the model. You can keep this service on CasaOS and run Ollama on a PC with a GPU: set `OLLAMA_URL` to that PC, such as `http://192.168.1.20:11434`, and make Ollama there listen on the LAN with `OLLAMA_HOST=0.0.0.0`.

```bash
sudo install -d -o "$(id -u)" -g "$(id -g)" /DATA/FinAiMine/src
cd /DATA/FinAiMine/src
git clone https://github.com/AlexLX4773H/FinAiMine-AI.git
cd FinAiMine-AI
```

### Option A: Docker Compose over SSH (recommended)

```bash
if [ ! -f deploy/.env ]; then
  sed -e "s|^FINAIMINE_WAREHOUSE_DIR=.*|FINAIMINE_WAREHOUSE_DIR=/DATA/FinAiMine/delta_warehouse|" \
      -e "s|^FINAIMINE_CONFIG_DIR=.*|FINAIMINE_CONFIG_DIR=/DATA/FinAiMine/config|" \
      -e "s|^UI_ORIGINS=.*|UI_ORIGINS=http://192.168.1.50:5173|" \
      deploy/.env.example > deploy/.env
fi

# Check OLLAMA_URL
nano deploy/.env

docker compose -f deploy/docker-compose.yml up -d --build --wait
curl -fsS http://localhost:8000/api/health
```

### Option B: Install from the CasaOS web UI

1. Build the image and create the folder for chat history:

   ```bash
   docker build -t finaimine-ai .
   sudo install -d -o 1000 -g 1000 /DATA/AppData/finaimine-ai
   ```

2. In CasaOS, choose **+ → Install a customized app → Import**.
3. Paste this with your own addresses, then install it:

   ```yaml
   name: finaimine-ai
   services:
     finaimine-ai:
       image: finaimine-ai
       pull_policy: never
       environment:
         FINAIMINE_AUTH_MODE: "session"
         WORKSPACE_URL: "http://192.168.1.50:8090"
         UI_ORIGINS: "http://192.168.1.50:5173"
         OLLAMA_URL: "http://192.168.1.20:11434"
         OLLAMA_MODEL: "qwen3.5:9b"
       ports: ["8000:8000"]
       volumes:
         - /DATA/FinAiMine/delta_warehouse:/data/delta_warehouse:ro
         - /DATA/FinAiMine/config:/data/config:ro
         - /DATA/AppData/finaimine-ai:/data/state
       restart: unless-stopped
   x-casaos:
     architectures: [amd64, arm64]
     main: finaimine-ai
     author: FinAiMine
     developer: FinAiMine
     category: Developer
     title: { en_us: FinAiMine Assistant }
     tagline: { en_us: Private chat over your own market data }
     icon: http://192.168.1.50:8090/static/logo.svg
     port_map: "8000"
     scheme: http
     index: /api/health
   ```

Opening the app from the CasaOS dashboard shows a short health message, because the chat itself is in FinAiMine-UI.

## Settings

Settings live in `deploy/.env`. After a change, run `docker compose -f deploy/docker-compose.yml up -d --wait`. With CasaOS option B, change them in the app's settings instead.

| Setting | Default | Meaning |
|---|---|---|
| `WORKSPACE_URL` | `http://host.docker.internal:8090` | Internal address of FinAiMine-Data for session checks (`/ui/whoami`). Never expose this port publicly |
| `UI_ORIGINS` | `http://localhost:5173` | Every dashboard origin people use, separated by commas (including any public HTTPS origin such as `https://dashboard.example.com`) |
| `FINAIMINE_WAREHOUSE_DIR` | Empty Docker volume | Data's Delta tables on this machine |
| `FINAIMINE_CONFIG_DIR` | `FinAiMine-shared/config` beside the repositories | Data's config folder on this machine |
| `OLLAMA_URL` | `http://host.docker.internal:11434` | Where Ollama runs |
| `OLLAMA_MODEL` | `qwen3.5:9b` | Leave as is. No other model is supported |
| `OLLAMA_THINK` | `false` | Lets the model reason before it answers. Slower |
| `OLLAMA_NUM_CTX` | `16384` | Context size. Lower it if the model runs out of memory |
| `OLLAMA_KEEP_ALIVE` | `30m` | How long the model stays loaded after an answer |
| `CHAT_MAX_CONCURRENT_RUNS` | `1` | Answers generated at the same time |
| `CHAT_MAX_QUEUE` | `8` | Questions that can wait across all users. `0` refuses new ones while an answer is running |
| `CHAT_IDLE_TIMEOUT_S`, `CHAT_RUN_TIMEOUT_S` | `180`, `600` | Seconds before an answer is stopped: with no progress, and in total |
| `CHAT_VIEWER_DAILY_LIMIT` | `100` | Questions a `viewer` may ask in a day, India time. `0` means no limit |
| `CHAT_WARMUP` | `true` | Warms up the model and now also prepares each country's cached market data in the background before the first question |
| `DELIVERY_SPIKE_RATIO` | `1.5` | A stock's delivery % counts as a spike at this multiple of its 20-session average. Use the same value in Data |
| `FINAIMINE_AUTH_MODE` | `session` | Keep this. `dev` signs everyone in as admin |

There is no secret key to set here. Data signs the login cookies, and this service asks Data to check them.

`host.docker.internal` means "the machine Docker runs on". Inside a container, `localhost` means the container itself, so don't use it here.

### Running on separate machines

Give each machine a static IP. This example uses `192.168.1.10` for Data, `.20` for AI and `.30` for the UI.

| On | File | Set |
|---|---|---|
| AI | `deploy/.env` | `WORKSPACE_URL=http://192.168.1.10:8090`<br>`UI_ORIGINS=http://192.168.1.30:5173` |
| Data | `deploy/casaos/.env` | `ASSISTANT_API_URL=http://192.168.1.20:8000` |
| UI | `deploy/.env` | `AI_URL=http://192.168.1.20:8000` |

The market tools read the Delta tables as files, so this machine also needs its own copy of them. Share Data's `delta_warehouse` and `config` folders as read-only, then copy them over after each pipeline run, when no job is writing.

On Windows, with `deploy/.env` pointing at `C:/FinAiMine`:

```powershell
foreach ($name in 'delta_warehouse','config') {
    robocopy "\\192.168.1.10\$name" "C:\FinAiMine\$name" /E /R:2 /W:2 /XJ
    if ($LASTEXITCODE -ge 8) { throw "Could not copy $name" }
}
docker compose -f deploy/docker-compose.yml up -d --force-recreate --wait
```

On Linux, with `deploy/.env` pointing at `/srv/finaimine`, when Data also runs on Linux with SSH:

```bash
BASE=/srv/finaimine
sudo install -d -o "$(id -u)" -g "$(id -g)" "$BASE"
rsync -a user@192.168.1.10:/srv/finaimine/{delta_warehouse,config} "$BASE"/
docker compose -f deploy/docker-compose.yml up -d --force-recreate --wait
```

### Sharing Data's Docker volumes

Only needed if Data runs on this machine and keeps its warehouse in a Docker volume, not a folder. Start Data first, set `WORKSPACE_URL=http://finaimine-jobs:8090`, leave `FINAIMINE_WAREHOUSE_DIR` empty, and add the second file to every `docker compose` command:

```bash
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.shared.yml up -d --build --wait
```

## Update

Chats and settings are kept.

Windows, Linux and CasaOS option A:

```bash
git pull
docker compose -f deploy/docker-compose.yml up -d --build --wait
```

CasaOS option B. The path is where CasaOS normally keeps imported apps:

```bash
git pull
docker build -t finaimine-ai .
sudo docker compose -f /var/lib/casaos/apps/finaimine-ai/docker-compose.yml up -d
```

## Clean reset

> [!CAUTION]
> This permanently deletes every user's chat history. Market data, accounts and watchlists belong to FinAiMine-Data and are not touched.

If you use the shared-volume setup, add `-f deploy/docker-compose.shared.yml` to each command.

**Windows**

```powershell
if ((Read-Host 'Type RESET to delete all chats') -eq 'RESET') {
    docker compose -f deploy/docker-compose.yml down --volumes --remove-orphans
    if ($LASTEXITCODE -ne 0) { throw 'Could not remove the AI containers and volumes' }
    docker compose -f deploy/docker-compose.yml up -d --build --wait
}
```

**Linux and CasaOS option A**

```bash
read -rp 'Type RESET to delete all chats: ' answer
if [ "$answer" = RESET ]; then
  docker compose -f deploy/docker-compose.yml down --volumes --remove-orphans &&
  docker compose -f deploy/docker-compose.yml up -d --build --wait
fi
```

**CasaOS option B:** uninstall the app in CasaOS, delete `/DATA/AppData/finaimine-ai`, then create the folder and import the app again.

To stop the service and keep the chats, for example before resetting Data, leave out `--volumes`:

```bash
docker compose -f deploy/docker-compose.yml down
```

If you upgraded from an older version that kept watchlists here, import them into Data before you reset. The steps are under **Upgrading an older Windows install** in the [Data README](https://github.com/AlexLX4773H/FinAiMine-Data#update).

## Troubleshooting

| Problem | What to check |
|---|---|
| The model is shown as unavailable | Run `ollama list` on the Ollama machine, then check `OLLAMA_URL` and `OLLAMA_MODEL`. On Linux, also check that [containers can reach Ollama](#let-containers-reach-ollama-on-linux) |
| Chat is refused although you're signed in | Add the exact dashboard address, including the port, to `UI_ORIGINS` |
| It says stocks aren't tracked or data isn't available | Check both folder settings, and that the pipeline has run. `docker compose -f deploy/docker-compose.yml exec finaimine-ai ls /data/delta_warehouse /data/config` should list files |
| The first answer is slow | The model is loading. Later answers are quicker while it stays loaded |
| Nobody can sign in | Check that Data is running and `WORKSPACE_URL` is right |

## Development

Use Python 3.12.

```bash
pip install -r requirements-dev.txt
cp .env.example .env     # point it at your warehouse and Data workspace
python -m pytest -q
python main.py
```
