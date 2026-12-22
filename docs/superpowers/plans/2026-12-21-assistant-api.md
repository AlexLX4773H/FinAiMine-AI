# FinAiMine Assistant API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Status: approved by the owner on 21 Dec 2026 (SQLite chat store, `qwen3.8:latest`). Building.**
> **Who does what (owner's instruction):** Gemini Hydrogen (`antigravity` / `gemini-4-hydrogen`, thought level `xhigh`) implements each task. Grok (`cursor` / `grok-4.7`) validates each task against the Validation section before the next starts. Claude orchestrates and keeps [`InProgress.md`](../../../../InProgress.md) current.

**Goal:** Replace the broken chat agent with a LangGraph agent on local Ollama (`qwen3.8:latest`) that answers from the warehouse through tools, streams its steps and answer over server-sent events, keeps per-user chat sessions in SQLite, and runs in its own container.

**Architecture:**
- **Store:** `core/chat_store.py` keeps sessions and messages in `chat.db` (stdlib `sqlite3`, WAL), the same pattern as `core/state_store.py`.
- **Agent:** `agent/` builds a LangGraph `StateGraph` (`agent` node ↔ `ToolNode`) over a `ChatOllama` model; tools wrap the existing `core/` builders, so answers see exactly what the pages show. A runner turns `graph.astream(stream_mode=["messages", "updates"])` into typed chat events, and handles the queue, stop, timeout, sources and saving.
- **API:** `api/routes_chat.py` serves the session routes and one `POST` that streams `text/event-stream` with FastAPI's native `EventSourceResponse`. The old `/api/chat`, `/api/stocks/{ticker}/chat` and `/ws/chat` go away.

**Tech Stack:** Python 3.12, FastAPI 0.166 (`fastapi.sse`), pydantic v2, LangGraph ≥ 1.3, langchain-core ≥ 1.9, langchain-ollama ≥ 1.2, `httpx`, stdlib `sqlite3`; pytest with `TestClient`.

**Spec:** [`../FinAiMine-UI/docs/superpowers/specs/2026-12-21-assistant-design.md`](../../../../FinAiMine-UI/docs/superpowers/specs/2026-12-21-assistant-design.md) (§7 is the API, §8 the agent, §10–§11 containers and settings). The platform [API contract](../../../../FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-api-contract.md) wins on any existing field name or rule.

**Branch:** `feat/assistant-api` from `main`, in place (no worktree: the work spans sibling repos). Nothing is pushed.

## Global Constraints

**Data honesty (unchanged platform rules)**
- Missing is `null`: never `0`, never `fillna(0)`, never `row.get(x, 0.0)`. No yfinance, no live source, no placeholder numbers anywhere in `agent/`.
- No "confidence %" in any tool output or prompt. A model estimate always travels with its baseline and `beats_baseline`.
- Prices in rupees; symbols are NSE symbols (`RELIANCE`), the index is `nifty50` / `NIFTY 50`. No US tickers or `$`.
- Every tool result is JSON with `source` (comma-separated table keys) and `as_of` (`YYYY-MM-DD` or `null`).

**Chat rules (design §7.2)**
- Text 1–4000 characters after trimming; title 1–80; history = last 10 messages, each cut to 2000 characters, each past assistant message followed by one `Steps: <label>; <label>` line; ≤ 4 tool rounds; idle timeout `CHAT_IDLE_TIMEOUT_S` (180) with no model output, overall `CHAT_RUN_TIMEOUT_S` (600) from admission.
- `status queued` carries `ahead` (≥ 1): waiting turns in front + 1 for the run in progress.
- With `OLLAMA_THINK=false`, `<think>…</think>` text never reaches a `token` event or the stored answer.
- One run per session (409 `This chat is already answering.`); `CHAT_MAX_CONCURRENT_RUNS` (1) at once; `CHAT_MAX_QUEUE` (8) waiting, then 429 `The assistant is busy. Try again in a minute.`
- Another user's session is indistinguishable from a missing one: 404 `No such chat.`
- The stream's last event is exactly one `done` or `error`. A disconnect cancels the run and stores the partial answer as `stopped`.
- Times in responses are ISO 8601 with `+05:30`; stored as UTC.

**Code rules**
- Imports at the top of every module; no inline imports (owner's rule). The old `agent/agent.py` broke this; nothing new may.
- `uvicorn main:create_app --factory --workers 1` (the queue and the per-session lock live in one process).
- Commit messages `type(scope): summary`, e.g. `feat(chat): …`.
- Never print, log or commit the contents of a real `.env`.

## Review Focus

1. **Ollama is down or the model name is wrong** when a user sends a question. Expect an `error` event `model_unavailable` with plain copy, the user message kept, a `failed` assistant message stored, and the session usable afterwards. Pinned in Task 5 (`test_model_unreachable_ends_with_model_unavailable_and_keeps_the_chat_usable`).
2. **The user closes the tab mid-answer.** Expect the model call cancelled, the queue slot freed, the partial answer stored as `stopped`, and the session lock released. Task 5 (`test_consumer_cancel_stores_stopped_partial_and_releases_everything`).
3. **The model asks for a symbol FinAiMine doesn't track** (`AAPL`, `reliance industries`). Expect the tool to answer `{"error": "FinAiMine doesn't track AAPL."}` (the step ends `done`, because the tool did answer), no live lookup, and an answer that says the stock isn't tracked. Task 3 (`test_untracked_symbol_is_a_tool_answer_not_an_exception`).
4. **The model returns malformed tool arguments or calls a tool that doesn't exist.** Expect a `failed` step and the run continuing to an answer, not a 500 or a hung stream. Task 4 (`test_bad_tool_call_becomes_a_failed_step_and_the_run_continues`).
5. **Two tabs send to the same chat at once.** Expect the second to get 409 before any stream starts, and no interleaved messages. Task 6 (`test_second_send_to_a_busy_chat_is_409`).

---

### Task 1: Settings, dependencies and the contract

**Files:**
- Modify: `config/settings.py`, `.env.example`, `requirements.txt`, `pytest.ini`, `tests/test_settings.py`
- Modify (orchestrator, not the implementer): the local git-ignored `.env`. See Step 6.
- Modify: `../FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-api-contract.md` (replace the "unchanged for now" chat section with design §7 and §7.1–§7.2 verbatim; commit it in the UI repo on `feat/assistant-ui` with `docs(contract): chat sessions and the streamed turn`)

**Interfaces:**
- Produces: `Settings` gains these fields (env var → field, default):

  | Env | Field | Type | Default |
  |---|---|---|---|
  | `LLM_PROVIDER` | `llm_provider` | `Literal["ollama"]` | `ollama` |
  | `OLLAMA_URL` | `ollama_url` | `str` | `http://localhost:11434` |
  | `OLLAMA_MODEL` | `ollama_model` | `str` | `qwen3.8:latest` |
  | `OLLAMA_KEEP_ALIVE` | `ollama_keep_alive` | `str` | `30m` |
  | `OLLAMA_NUM_CTX` | `ollama_num_ctx` | `int` | `16384` |
  | `OLLAMA_THINK` | `ollama_think` | `bool` | `False` |
  | `CHAT_DB_PATH` | `chat_db_path` | `Path` | `./state/chat.db` (resolved like `STATE_DB_PATH`) |
  | `CHAT_IDLE_TIMEOUT_S` | `chat_idle_timeout_s` | `float` | `180` |
  | `CHAT_RUN_TIMEOUT_S` | `chat_run_timeout_s` | `float` | `600` |
  | `CHAT_MAX_CONCURRENT_RUNS` | `chat_max_concurrent_runs` | `int` | `1` |
  | `CHAT_MAX_QUEUE` | `chat_max_queue` | `int` | `8` |
  | `CHAT_WARMUP` | `chat_warmup` | `bool` | `True` |
  | `OPENAI_API_KEY` | `openai_api_key` | `str` | `""` (reserved, unused) |
  | `OPENAI_MODEL` | `openai_model` | `str` | `""` (reserved, unused) |

- Keeps for now: the module-level `OLLAMA_URL` / `OLLAMA_MODEL` constants, because `agent/agent.py` still imports them. Task 3 deletes `agent/agent.py`; Task 4 deletes the constants.

- [ ] **Step 1: Write the failing tests** in `tests/test_settings.py`:
  - `test_chat_defaults`: `load_settings({"FINAIMINE_AUTH_MODE": "dev"})` gives `ollama_model == "qwen3.8:latest"`, `ollama_keep_alive == "30m"`, `ollama_num_ctx == 16384`, `ollama_think is False`, `chat_idle_timeout_s == 180`, `chat_run_timeout_s == 600`, `chat_max_concurrent_runs == 1`, `chat_max_queue == 8`, `chat_warmup is True`, `chat_db_path.name == "chat.db"`, `llm_provider == "ollama"`.
  - `test_openai_provider_is_reserved`: `LLM_PROVIDER=openai` raises `ValueError` whose message is `LLM_PROVIDER=openai is not implemented yet`.
  - `test_unknown_provider_is_refused`: `LLM_PROVIDER=groq` raises `ValueError` naming `ollama`.
  - `test_openai_key_is_read_but_unused`: `OPENAI_API_KEY=sk-test` lands in `openai_api_key`; `grep`-style assertion that no module under `agent/` or `api/` references `openai_api_key` (scan the source text).
  - `test_bad_chat_numbers_are_refused`: `CHAT_MAX_CONCURRENT_RUNS=0`, `CHAT_MAX_QUEUE=-1`, `CHAT_RUN_TIMEOUT_S=abc`, `CHAT_IDLE_TIMEOUT_S=0`, `OLLAMA_NUM_CTX=0` each raise `ValueError` naming the variable.
  - `test_think_flag_parses_true_false`: `true`/`1`/`yes` → `True`; `false`/`0`/`no`/empty → `False`; anything else raises.
- [ ] **Step 2: Run them and see them fail.** `python -m pytest tests/test_settings.py -q` → the new tests fail.
- [ ] **Step 3: Implement** the fields and their parsing in `load_settings`, following the file's existing validation style (one helper per kind: positive int, positive float, boolean).
- [ ] **Step 4: Dependencies.** In `requirements.txt` replace `langchain-ollama>=0.2.0` and `langchain-core>=0.3.0` with `langchain-ollama>=1.2,<2` and `langchain-core>=1.9,<2`, and add `langgraph>=1.3,<2`. **Remove nothing yet:** each removal happens in the task that deletes its last caller (`yfinance`, `vaderSentiment`, `requests` in Task 3; `langchain` in Task 4; `websockets` in Task 6), so every task leaves the suite green. In `pytest.ini` add `markers = ollama: needs a running Ollama with OLLAMA_MODEL` and `addopts = -m "not ollama"`. Update `.env.example` with every variable above (container values in comments: `OLLAMA_URL=http://host.docker.internal:11434`), and a comment that `OPENAI_*` are reserved for a later release and not read by any code path.
- [ ] **Step 5: Run the whole suite.** `python -m pytest -q` → all pass.
- [ ] **Step 6 (orchestrator):** in the real `.env`, without printing values: list key names only (`grep -o '^[A-Z_]*=' .env`), replace the `OLLAMA_MODEL=` line with `OLLAMA_MODEL=qwen3.8:latest` if present, and append any missing key from `.env.example` with its example value (`OPENAI_API_KEY=` and `OPENAI_MODEL=` empty). Record in `InProgress.md` which key names were added.
- [ ] **Step 7: Commit.** `git commit -m "feat(settings): chat, Ollama and reserved OpenAI settings"` (and the contract commit in the UI repo).

### Task 2: Chat store

**Files:**
- Create: `core/chat_store.py`, `tests/test_chat_store.py`

**Interfaces:**
- Produces (all records are frozen dataclasses; every method takes `username` and never touches another user's rows):

```python
ChatContext = dict  # {"kind": "stock", "symbol": "RELIANCE"} | {"kind": "watchlist"} | {"kind": "funds"}; validated by the API, stored as JSON

@dataclass(frozen=True)
class SessionRecord: id: str; username: str; title: str; context: ChatContext | None; created_at: datetime; updated_at: datetime; message_count: int

@dataclass(frozen=True)
class MessageRecord: id: str; session_id: str; seq: int; role: Literal["user", "assistant"]; text: str; status: Literal["complete", "stopped", "failed"]; steps: list[dict]; sources: list[dict]; context: ChatContext | None; created_at: datetime; elapsed_ms: int | None

DEFAULT_TITLE = "New chat"

class ChatStore:
    def __init__(self, path: Path) -> None
    def create_session(self, username: str, context: ChatContext | None) -> SessionRecord
    def list_sessions(self, username: str, limit: int, cursor: str | None) -> tuple[list[SessionRecord], str | None]
    def get_session(self, username: str, session_id: str) -> SessionRecord | None
    def rename_session(self, username: str, session_id: str, title: str) -> SessionRecord | None
    def delete_session(self, username: str, session_id: str) -> bool
    def add_message(self, username: str, session_id: str, *, role: str, text: str, status: str = "complete", steps: list[dict] = (), sources: list[dict] = (), context: ChatContext | None = None, elapsed_ms: int | None = None, message_id: str | None = None) -> MessageRecord
    def messages(self, username: str, session_id: str) -> list[MessageRecord]
    def set_title_if_default(self, username: str, session_id: str, title: str) -> bool
class BadCursor(ValueError): ...
```

- Schema: `chat_sessions(id TEXT PRIMARY KEY, username TEXT NOT NULL, title TEXT NOT NULL, context_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)` with an index on `(username, updated_at DESC, id DESC)`; `chat_messages(id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE, seq INTEGER NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL, status TEXT NOT NULL, steps_json TEXT NOT NULL, sources_json TEXT NOT NULL, context_json TEXT, created_at TEXT NOT NULL, elapsed_ms INTEGER, UNIQUE(session_id, seq))`. `PRAGMA foreign_keys=ON` on every connection, WAL once at start, `BEGIN IMMEDIATE` for writes, a new connection per call (as `StateStore`). Ids are `uuid4().hex`. A schema version in `PRAGMA user_version = 1`.
- The cursor is opaque URL-safe base64 of `updated_at|id`; a malformed one raises `BadCursor`.

- [ ] **Step 1: Write the failing tests:**
  - `test_create_then_get_round_trips` (title `New chat`, context kept, `message_count == 0`).
  - `test_users_never_see_each_others_sessions`: alice's session is `None` for bob in `get_session`, `rename_session`, `delete_session` (returns `False`), `messages` (returns `[]`) and `add_message` (raises `LookupError`); bob's list is empty.
  - `test_list_is_newest_first_and_pages_with_a_cursor`: 5 sessions, `limit=2` gives 3 pages with no repeats; adding a message to the oldest moves it to the top.
  - `test_bad_cursor_raises_bad_cursor` for `"x"`, `""`-free garbage and valid base64 of nonsense.
  - `test_messages_keep_order_steps_and_sources`: user then assistant (steps and sources lists round-trip), `seq` 1 and 2, `message_count == 2`.
  - `test_delete_cascades_messages`: after delete, the raw `chat_messages` count for that session is 0.
  - `test_set_title_if_default_only_once`: first call `True` and sets it; second `False` and keeps the first; after `rename_session`, `False`.
  - `test_concurrent_add_message_keeps_seq_unique`: 8 threads × 10 messages into one session → 80 rows, seqs 1..80.
  - `test_times_are_utc_aware`.
- [ ] **Step 2: Run, see them fail.** `python -m pytest tests/test_chat_store.py -q`
- [ ] **Step 3: Implement `core/chat_store.py`.**
- [ ] **Step 4: Run, see them pass.**
- [ ] **Step 5: Commit** `feat(chat): per-user chat sessions in SQLite`.

### Task 3: Warehouse tools

**Files:**
- Rewrite: `agent/tools.py`
- Delete: `models/sentiment.py` (and `models/` if then empty of `.py` files; keep the `.gitignore` rule), `agent/agent.py`, `agent/chains.py` (they import the old tool names, so they break the moment `agent/tools.py` is rewritten)
- Rewrite: `tests/test_agent_tools.py`; `api/routes_chat.py` becomes the 503 stub (see Step 3)
- Modify: `tests/test_routes_auth.py` (its chat cases expect the 503 stub)

**Interfaces:**
- Consumes: `core.search.search`, `core.stock_rows.build_detail / build_stocks_response / build_stock_history / build_nifty_history / normalise_symbol`, `core.market.build_market_overview`, `core.news.query_news`, `core.funds.build_funds_response / build_fund_detail`, `core.universe.load_universe`, `core.state_store.StateStore.get`.
- Produces:

```python
@dataclass(frozen=True)
class ToolContext:
    warehouse: Warehouse
    universe: Universe
    settings: Settings
    state_store: StateStore
    username: str
    today: date            # IST, for "ytd" and news windows

def make_tools(ctx: ToolContext) -> list[BaseTool]   # the nine tools of design §8, in that order
def step_label(tool_name: str, args: dict) -> str     # the step label copy of design §8
def result_provenance(tool_output: str) -> tuple[str | None, str | None]   # (source, as_of) parsed from a tool's JSON; (None, None) when absent or unparsable
MAX_TOOL_OUTPUT_CHARS = 6000
```

- Each tool: a `@tool`-decorated closure over `ctx` with a short docstring (the model reads it: one line on what it returns, the argument formats, and "Prices are in rupees; null means FinAiMine has no value"). Argument schemas use `Literal` enums for `period`, `sort_by`, `order`, `sentiment`. Output is `json.dumps(…, ensure_ascii=False, allow_nan=False)` of a dict that always has `source` and `as_of`, values rounded (prices 2 dp, NAV 4 dp, percentages 2 dp), lists truncated so the string stays ≤ `MAX_TOOL_OUTPUT_CHARS` with `"truncated": true`.
- Shapes the tests pin (other fields are the implementer's choice, taken from the contract models):
  - `get_stock`: `symbol, name, as_of, close, change, ret_1d_pct, ret_1w_pct, ret_1m_pct, ret_1y_pct, excess_1m_pts, rsi_14, delivery_pct, delivery_avg_20_pct, delivery_spike, pos_52w, above_sma_200, volatility_20d_pct, sentiment_7d, model` (with its baseline and `beats_baseline`, or `null`), `fundamentals`.
  - `get_price_history`: `symbol, period, from, to, start_close, end_close, return_pct, high {close, date}, low {close, date}, max_drawdown_pct, nifty_return_pct, excess_pts, points` (≤ 24 evenly spaced `{date, close}`, always including the first and last). `ytd` starts on 1 January of the latest session's year. Windows follow the contract's calendar rule (last value on or before the window start).
  - `screen_stocks`: rows sorted by the chosen field with `null` values **excluded** (and counted in `"excluded_missing"`), never sorted as 0.
  - `get_my_watchlist`: reads `state_store.get(username, "watchlist")`; items `{kind, id, name}`; a missing or malformed value gives `items: []` and `"note": "No watchlist saved yet."`.
  - Unknown symbol/code: `{"error": "FinAiMine doesn't track X.", "source": null, "as_of": null}`.

- [ ] **Step 1: Write the failing tests** (on the existing `tests/factories.py` warehouse and config store):
  - `test_make_tools_names_and_order` equals `["find_securities", "get_stock", "get_price_history", "compare_stocks", "screen_stocks", "get_market_overview", "get_news", "get_funds", "get_my_watchlist"]`.
  - `test_every_tool_result_has_source_and_as_of` (invoke each with valid factory arguments).
  - `test_get_stock_matches_the_stock_page`: each `get_stock` field equals its builder value for the same symbol: the nested `build_detail(...)` fields (`quote.close`, `quote.change`, `quote.delivery_pct`, `technicals.rsi_14`, …, `model`, `fundamentals`) and, for the fields that exist only on the list row (`ret_1w_pct`, `ret_1m_pct`, `ret_1y_pct`, `excess_1m_pts`, `volatility_20d_pct`, `above_sma_200`, `sentiment_7d`), that stock's row from `build_stocks_response(...)`. The test maps each tool field to its source explicitly (the builders already round).
  - `test_missing_value_is_null_not_zero`: a factory stock with a null latest close gives `"close": null` and `ret_1d_pct: null`.
  - `test_untracked_symbol_is_a_tool_answer_not_an_exception` for `AAPL` and `reliance industries`.
  - `test_price_history_ytd_and_1y_windows` (start date and return match a hand computation on the factory data).
  - `test_screen_excludes_nulls_from_the_sort`.
  - `test_no_dollar_no_confidence_no_us_defaults`: across all tool outputs and `agent/tools.py` source text, no `$`, no `confidence`, no `AAPL`/`MSFT`, no `yfinance`.
  - `test_watchlist_tool_reads_only_this_user` (alice's watchlist never appears for bob) and `test_watchlist_tool_survives_a_malformed_value`.
  - `test_output_is_capped_and_marked_truncated` (news with 200 factory rows).
  - `test_step_label_copy`: `step_label("get_stock", {"symbol": "reliance"}) == "Reading RELIANCE"`, `step_label("get_price_history", {"symbol": "TCS", "period": "1y"}) == "Reading TCS prices, 1 year"`, `step_label("get_my_watchlist", {}) == "Reading your watchlist"`.
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement** `agent/tools.py`; delete `models/sentiment.py`, `agent/agent.py` and `agent/chains.py`; replace `api/routes_chat.py` with a stub that answers every old chat request (`POST /api/chat`, `POST /api/stocks/{ticker}/chat`) with 503 `{"detail": "The assistant is being rebuilt."}` and closes `/ws/chat` (no agent import), and make `tests/test_routes_auth.py`'s chat cases expect that 503; remove `yfinance` and `vaderSentiment` from `requirements.txt`, and `requests` if `grep -rn "import requests\|from requests" --include=*.py .` (outside `.venv`) finds nothing. `prompts.py` keeps its old content until Task 4.
- [ ] **Step 4: Run, see them pass;** then `python -m pytest -q`.
- [ ] **Step 5: Commit** `feat(agent): warehouse tools on the platform builders, no live fallback`.

### Task 4: Model factory, prompt and graph

**Files:**
- Create: `agent/llm.py`, `agent/graph.py`, `tests/fakes.py`, `tests/test_graph.py`, `tests/test_llm.py`
- Rewrite: `prompts.py`
- Modify: `config/settings.py` (delete the module-level `OLLAMA_URL` / `OLLAMA_MODEL` constants), `requirements.txt` (remove `langchain`)

**Interfaces:**
- Consumes: `Settings` (Task 1), `make_tools` (Task 3).
- Produces:

```python
# agent/llm.py
def make_chat_model(settings: Settings) -> BaseChatModel
    # ChatOllama(model, base_url, temperature=0.2, keep_alive, num_ctx, reasoning=settings.ollama_think)
@dataclass(frozen=True)
class ModelStatus: provider: str; model: str; available: bool; loaded: bool
async def model_status(settings: Settings, client: httpx.AsyncClient) -> ModelStatus
    # GET {url}/api/tags (available: model listed) and /api/ps (loaded); 2 s timeout; any error → available=False, loaded=False
async def warm_up(settings: Settings, client: httpx.AsyncClient) -> None
    # POST {url}/api/generate {"model", "prompt": "", "keep_alive"}; logs and swallows errors

# agent/graph.py
MAX_TOOL_ROUNDS = 4
def build_graph(model: BaseChatModel, tools: list[BaseTool]) -> CompiledStateGraph
    # MessagesState; node "agent" = model.bind_tools(tools); node "tools" = ToolNode(tools, handle_tool_errors=True);
    # tools_condition routing; after MAX_TOOL_ROUNDS tool rounds the agent node calls the model with no tools
    # bound (Ollama has no tool_choice=none) so it must answer; recursion_limit set accordingly.

# prompts.py
SYSTEM_PROMPT: str
def system_prompt(context: dict | None, universe: Universe, today: date) -> str
    # SYSTEM_PROMPT + one context line: "The user is asking about RELIANCE (Reliance Industries Ltd)." /
    # "The user is asking about their watchlist: call get_my_watchlist first." /
    # "The user is asking about mutual funds." + "Today is <date> (IST); the data is end-of-day."

# tests/fakes.py
class ScriptedChatModel(BaseChatModel):
    """Replays a list of AIMessages (content and/or tool_calls), streaming content word by word.
    bind_tools returns a bound view that shares the script and the call log. Every call is recorded with its
    input message list and the tool names bound for it (empty for an unbound call), so tests can assert what
    the model saw and whether it could call tools."""
```

- Prompt content: design §8 "Prompt", in plain words, under 500 words (it is re-read on every slow turn). It must not contain `$`, `confidence`, a US ticker, or a disclaimer instruction (the UI adds *Not financial advice.*).

- [ ] **Step 1: Write the failing tests:**
  - `test_graph_answers_without_tools` (fake replays one text answer → final state's last message is that text).
  - `test_graph_runs_a_tool_then_answers` (fake: tool call `get_stock {"symbol":"RELIANCE"}`, then text; the ToolMessage content parses with `source`).
  - `test_bad_tool_call_becomes_a_failed_step_and_the_run_continues` (unknown tool name, then a call with invalid args; both produce error ToolMessages; the run still ends in an answer).
  - `test_tool_rounds_are_capped`: a fake that always calls a tool stops after 4 tool rounds and the model's last call had no tools bound.
  - `test_system_prompt_context_lines` for each context kind and `None`.
  - `test_prompt_has_no_dollar_confidence_or_us_ticker`.
  - `test_model_status_reads_tags_and_ps` and `test_model_status_never_raises` (`httpx.MockTransport` returning 500 / raising `ConnectError`).
  - `test_make_chat_model_uses_settings` (model, base_url, keep_alive, num_ctx, reasoning).
  - `test_no_inline_imports_in_agent`: an `ast` scan of `agent/*.py` and `prompts.py` finds no `Import`/`ImportFrom` below module level (Task 6 adds `api/routes_chat.py` to the list once it is rewritten).
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement** `agent/llm.py`, `agent/graph.py`, `prompts.py`, `tests/fakes.py`; delete the module-level `OLLAMA_URL` / `OLLAMA_MODEL` constants in `config/settings.py` (their only caller, `agent/agent.py`, went in Task 3); remove `langchain` (the meta package) from `requirements.txt`. The old chat routes stay the Task 3 stub until Task 6.
- [ ] **Step 4: Run, see them pass;** then the full suite.
- [ ] **Step 5: Commit** `feat(agent): LangGraph agent on Ollama with a capped tool loop`.

### Task 5: Turn runner (events, queue, stop, timeout, saving)

**Files:**
- Create: `agent/runner.py`, `agent/gate.py`, `tests/test_runner.py`, `tests/test_gate.py`

**Interfaces:**
- Consumes: `ChatStore` (Task 2), `make_tools`, `ToolContext`, `step_label`, `result_provenance` (Task 3), `build_graph`, `make_chat_model`, `system_prompt`, `model_status` (Task 4).
- Produces:

```python
# agent/gate.py
class RunGate:
    def __init__(self, max_concurrent: int, max_queue: int) -> None
    def claim_session(self, session_id: str) -> bool          # False when that session already has a run
    def release_session(self, session_id: str) -> None
    def try_join(self) -> Ticket | None                       # None when max_queue are already waiting
class Ticket:
    def wait(self) -> AsyncIterator[int]   # yields `ahead` (waiting turns in front + 1) whenever it changes; ends when admitted; yields nothing when admitted at once
    def release(self) -> None              # idempotent; safe while still waiting (leaves the queue)

# agent/runner.py
@dataclass(frozen=True)
class ChatEvent: name: Literal["accepted", "status", "step", "reasoning", "token", "title", "done", "error"]; data: dict

@dataclass(frozen=True)
class TurnRequest: username: str; session_id: str; text: str; context: dict | None

ToolObserver = Callable[[str, dict, str], None]   # (tool name, args, raw tool output); for tests and the live check only

class TurnRunner:
    def __init__(self, *, store: ChatStore, gate: RunGate, settings: Settings, model_factory: Callable[[], BaseChatModel],
                 tool_context: Callable[[str], ToolContext], status_probe: Callable[[], Awaitable[ModelStatus]],
                 clock: Callable[[], float] = time.monotonic, tool_observer: ToolObserver | None = None) -> None
    def run(self, req: TurnRequest, ticket: Ticket) -> AsyncIterator[ChatEvent]
        # The caller has already claimed the session and holds the ticket; run() releases both in finally.
def make_title(text: str) -> str   # design §7.2 title rule
```

- Order of events in `run()` (design §7.1): store the user message → `accepted` → (`status queued` with `ahead`, each time it drops) → `status loading_model` if `status_probe().loaded` is false → context prefetch for a stock context (a `step` running/done pair and an injected tool call + result in the model's input) → `status thinking` at the start of every model round → `step` running for each tool call the model makes (from `updates` of the `agent` node), `step` done/failed with `source`/`as_of` from `result_provenance` (from `updates` of the `tools` node) → `status writing` at the first content token of a round → `token`s (from `messages` chunks of the `agent` node; `reasoning` from `additional_kwargs["reasoning_content"]` when present) → `title` (first message of a session only, via `set_title_if_default`) → save the assistant message → `done` (or `error`).
- History for the model: the session's last 10 stored messages before this one, oldest first, each text cut to 2000 characters; an assistant message with steps gets a final line `Steps: <label>; <label>`.
- `<think>…</think>` filtering (when `ollama_think` is false): a small stateful filter over the token stream drops everything from `<think>` to `</think>`, including tags split across chunks.
- Timeouts: the overall `asyncio.timeout(chat_run_timeout_s)` starts at admission; the idle timer resets on every token, reasoning piece and tool result, and fires after `chat_idle_timeout_s` without one.
- The stored assistant text is exactly the concatenation of the `token` texts sent. `sources` = de-duplicated `(table, as_of)` pairs from every `done` step, splitting `source` on commas, in first-seen order.
- Errors: `httpx.ConnectError`, `ollama.ResponseError` and `ConnectionError` → `error model_unavailable` "The assistant's model isn't reachable right now. Try again once Ollama is running." Either timeout → `error timeout` "The answer took too long and was stopped." Anything else → logged with traceback, `error internal` "Something went wrong. Try again." The partial answer is stored with status `failed` and sent as the error event's `partial` (`null` only if storing it failed too).
- Cancellation (`asyncio.CancelledError` / `GeneratorExit` while iterating): store the partial as `stopped` **synchronously** (no `await` after cancellation), release ticket and session, re-raise.

- [ ] **Step 1: Write the failing tests** (`ScriptedChatModel`, factory warehouse, a temp `ChatStore`, `status_probe` stubbed):
  - `test_event_order_for_a_tool_answer`: names are exactly `accepted, status(thinking), step(running), step(done), status(thinking), status(writing), token…, title, done`.
  - `test_stored_text_equals_streamed_tokens` and `test_sources_are_deduplicated_in_first_seen_order`.
  - `test_loading_model_status_when_not_loaded`.
  - `test_stock_context_is_prefetched_as_a_step_and_seen_by_the_model` (the fake's recorded input contains the `get_stock` ToolMessage before its first call).
  - `test_history_is_last_10_messages_cut_to_2000_with_steps_lines` (the fake's recorded input: 10 prior messages, an assistant one ending `Steps: Reading RELIANCE`).
  - `test_think_tags_never_reach_tokens_or_the_store` (a fake emitting `<thi`, `nk>plan</th`, `ink>Answer`; tokens join to `Answer`).
  - `test_idle_timeout_fires_without_progress_but_not_while_tokens_flow` (`chat_idle_timeout_s=0.3`: a fake streaming a token every 0.1 s for 2 s completes; a fake silent for 1 s ends `timeout`).
  - `test_tool_observer_sees_every_tool_result`.
  - `test_title_only_on_the_first_message`.
  - `test_model_unreachable_ends_with_model_unavailable_and_keeps_the_chat_usable` (a fake raising `httpx.ConnectError`; a second turn on the same session then succeeds).
  - `test_overall_timeout_stores_partial_as_failed` (`chat_run_timeout_s=0.5`, a fake streaming a token every 0.1 s forever).
  - `test_consumer_cancel_stores_stopped_partial_and_releases_everything` (consume 3 tokens in a task, cancel it; the stored message is `stopped` with those 3 tokens; `gate.claim_session` succeeds again; a new ticket is admitted at once).
  - `test_last_event_is_exactly_one_done_or_error` across all the scenarios above.
  - Gate: `test_gate_admits_in_order_and_reports_ahead` (one running, two waiting: the second waiter sees `ahead` 2 then 1), `test_gate_refuses_beyond_max_queue` (1 running + 8 waiting: the next `try_join` is `None`), `test_ticket_release_while_waiting_leaves_the_queue`, `test_claim_session_is_exclusive`.
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement** `agent/gate.py` (an `asyncio.Condition` over a FIFO deque) and `agent/runner.py`.
- [ ] **Step 4: Run, see them pass;** then the full suite.
- [ ] **Step 5: Commit** `feat(chat): streamed turns with queue, stop, timeout and saved sources`.

### Task 6: Chat routes, app wiring and removal of the old chat

**Files:**
- Rewrite: `api/routes_chat.py`
- Create: `api/chat_schemas.py`, `tests/test_routes_chat.py`
- Modify: `api/deps.py` (`get_chat_store`, `get_turn_runner`, `get_run_gate`), `main.py` (build `ChatStore`, `RunGate`, `TurnRunner`, one shared `httpx.AsyncClient` closed on shutdown; `warm_up` as a background task in the lifespan when `chat_warmup`; CORS `allow_methods=["GET", "PUT", "POST", "PATCH", "DELETE"]`; `create_app` gains a keyword-only `tool_observer: ToolObserver | None = None` passed to the runner), `tests/test_routes_auth.py` (the old chat, websocket and Task 4 stub cases are replaced by the new routes; its write-method helpers gain `PATCH` and `DELETE`, sending `{}`, so every chat write is covered by the sign-in and CSRF walks), `tests/test_graph.py` (the inline-import scan adds `api/routes_chat.py`), `requirements.txt` (remove `websockets`)

**Interfaces:**
- Consumes: Tasks 2–5.
- Produces: the routes and bodies of design §7, exactly. Pydantic models in `api/chat_schemas.py` with `extra="forbid"`: `ChatContextIn` (a discriminated union on `kind`; `symbol` normalised with `normalise_symbol` and checked against the universe, else 422 `FinAiMine doesn't track X.`), `CreateSessionIn`, `RenameSessionIn`, `SendMessageIn`, `ChatSessionOut`, `ChatStepOut`, `SourceRefOut`, `ChatMessageOut`, `ChatSessionsOut`, `ChatSessionDetailOut`, `ChatStatusOut`. Times serialised in IST (`+05:30`).
- The send route checks, in this order, before returning the stream: sign-in, `require_json_write`, body, session ownership (404), `gate.claim_session` (409), `gate.try_join` (429, releasing the session claim). Then it returns `EventSourceResponse` over `runner.run(...)`, each `ChatEvent` as `ServerSentEvent(event=e.name, data=e.data)`, with headers `Cache-Control: no-cache` and `X-Accel-Buffering: no`.
- Removed: `POST /api/chat`, `POST /api/stocks/{ticker}/chat`, `WebSocket /ws/chat`, `ChatRequest`, `ChatResponse`, `_refusal`.

- [ ] **Step 1: Write the failing tests** (`TestClient`; the app built with a `TurnRunner` whose model factory returns `ScriptedChatModel`):
  - `test_session_crud_round_trip` (create 201 → list → get → rename → delete 204 → get 404).
  - `test_other_users_session_is_404_everywhere` (session mode with a stub checker returning two users).
  - `test_writes_need_json_and_an_allowed_origin` (415 and 403 for create, rename, delete, send; `DELETE` with `{}` and an allowed Origin → 204).
  - `test_every_api_route_requires_sign_in` (the existing walk) now covers `PATCH`/`DELETE /api/chat/sessions/{id}` and `POST /api/chat/sessions/{id}/messages`.
  - `test_send_streams_events_in_order` (parse the SSE body; names as in Task 5; `done.message` validates as `ChatMessageOut`).
  - `test_second_send_to_a_busy_chat_is_409` (hold the first run open with a gated fake).
  - `test_full_queue_is_429_and_frees_the_session_claim`.
  - `test_text_limits` (empty after trim → 422; 4001 chars → 422; 4000 → 200).
  - `test_unknown_stock_context_is_422`.
  - `test_status_route_reports_unavailable_without_500` (`MockTransport` raising).
  - `test_old_chat_routes_are_gone` (`POST /api/chat` and `/api/stocks/RELIANCE/chat` → 404/405; websocket connect to `/ws/chat` fails).
  - `test_cors_allows_patch_and_delete_from_ui_origins` (preflight).
  - `test_sse_response_headers`.
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, see them pass;** then `python -m pytest -q` and `python -c "import main"` from a fresh shell.
- [ ] **Step 5: Commit** `feat(api): chat session routes and the streamed turn; remove the old chat`.

### Task 7: Live check against the real Ollama

**Files:**
- Create: `scripts/chat_smoke.py`, `scripts/golden_questions.json`, `tests/test_ollama_live.py`
- Modify: `.gitignore` (add `docs/superpowers/reports/*.jsonl`)

**Interfaces:**
- `python scripts/chat_smoke.py [--only N] [--repeat 2] [--cold]` starts the app **in-process** (uvicorn in a background thread on a free port, dev auth, the real warehouse from `.env`, `create_app(..., tool_observer=...)`), then drives it over real HTTP: a session per question, send, read the stream. `--cold` runs `ollama stop <model>` first. It writes `docs/superpowers/reports/chat-smoke-<timestamp>.jsonl` (one line per event with monotonic ms, plus every raw tool payload from the observer) and prints a table per question: ms to `accepted`, to the first `status`/`step`, to the first `token`, total; tools used vs expected; sources; flags.
- **Flags** (the rule agreed with Grok). **Hard** (exit code 1): a `$`; the word `confidence`; a US ticker treated as tracked; a stream without exactly one final `done`/`error`; empty `sources` when a tool step ended `done`; any `reasoning` event or `<think>` text while `OLLAMA_THINK=false`; a price, NAV or percentage in the answer that matches no tool value within 0.05 absolute or 0.5% relative and is not the difference or ratio of two tool values; the AAPL question answered with a price; the model-estimate question without its baseline and whether it beats it. **Soft** (listed for review): counts (`top 5`, `3 funds`) that don't match a tool list's length; a tool other than the expected one; an answer without an as-of date. Numbers are extracted with Indian grouping (`1,23,456.78`) and `%`. Only two kinds are ignored, both by context: a year (an integer 2000–2030 with no decimal, no `₹` and no `%`), and an indicator constant (14, 20, 50, 52, 70, 30, 200) that sits next to `RSI`, `SMA`, `EMA`, `Nifty`, `week`, `session` or `day`. Every other price, NAV or percentage is checked.
- `scripts/golden_questions.json`: the design §8.7 starting prompts plus: "Which Nifty 50 stocks had a delivery spike in the latest session?", "Compare TCS and INFY over the last 3 months.", "What's the news sentiment for HDFCBANK this week?", "What does the model expect for ITC next session?", "What is AAPL trading at?", "Top 5 gainers today.", and a follow-up pair in one chat ("How did RELIANCE do against the Nifty this year?" then "And TCS?") — each with the tools it is expected to use.
- `tests/test_ollama_live.py` (`@pytest.mark.ollama`): one end-to-end turn against the real model through `TurnRunner` (asserts a `done` with non-empty text and at least one `done` step for "What did RELIANCE close at?").

- [ ] **Step 1:** Write the script, the questions and the live test.
- [ ] **Step 2:** With Ollama up: `python -m pytest -m ollama -q` → passes. `python scripts/chat_smoke.py --repeat 2` (warm) and `python scripts/chat_smoke.py --cold --only 1` → no hard flags, timing gates in the Validation section met.
- [ ] **Step 3:** Write the summary to `docs/superpowers/reports/<date>-chat-smoke.md` (timings, flags, the soft-flag list with a one-line judgement each; no secrets). The `.jsonl` logs are git-ignored (`docs/superpowers/reports/*.jsonl`).
- [ ] **Step 4: Commit** `test(chat): live golden-question check against Ollama`.

### Task 8: Container and docs

**Files:**
- Create: `Dockerfile`, `.dockerignore`, `deploy/docker-compose.yml`, `deploy/.env.example`, `tests/test_deploy_files.py`
- Modify: `README.md`

**Interfaces:**
- `Dockerfile`: `python:3.12-slim-bookworm`; `pip install -r requirements.txt`; non-root `app` with `APP_UID`/`APP_GID` build args (default 1000); `/data/state` owned by `app`; `ENV DELTA_WAREHOUSE_PATH=/data/delta_warehouse CONFIG_STORE_PATH=/data/config STATE_DB_PATH=/data/state/user_state.db CHAT_DB_PATH=/data/state/chat.db`; `EXPOSE 8000`; `HEALTHCHECK` on `/api/health` (Python one-liner, no curl needed); `CMD ["uvicorn", "main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]`.
- `.dockerignore`: `.git`, `.venv`, `.env`, `.env.*` (but `!.env.example`), `state`, `tests`, `docs`, `.superpowers`, `__pycache__`, `.pytest_cache`.
- `deploy/docker-compose.yml`: project `name: finaimine-ai`; service `finaimine-ai` (build `..`), `env_file: .env`, `ports: ["8000:8000"]`, `extra_hosts: ["host.docker.internal:host-gateway"]`, `restart: unless-stopped`, `networks: [finaimine-net]` (external, named `finaimine-net`, created by the Data stack); volumes: `${FINAIMINE_WAREHOUSE_DIR:-finaimine-warehouse}:/data/delta_warehouse:ro`, `${FINAIMINE_CONFIG_DIR:-finaimine-config}:/data/config:ro`, `finaimine-ai-state:/data/state`; the named volumes `finaimine-warehouse` / `finaimine-config` declared `external: true` with names `finaimine_finaimine-warehouse` / `finaimine_finaimine-config` (the Data stack's), used only when the folder variables are empty.
- `deploy/.env.example`: `FINAIMINE_WAREHOUSE_DIR=C:/FinAiMine/delta_warehouse` (Windows example; Linux `/DATA/FinAiMine/delta_warehouse`), `FINAIMINE_CONFIG_DIR=` (empty = the Data stack's volume), `FINAIMINE_AUTH_MODE=session`, `WORKSPACE_URL=http://finaimine-jobs:8090`, `UI_ORIGINS=http://localhost:5173`, `OLLAMA_URL=http://host.docker.internal:11434`, `OLLAMA_MODEL=qwen3.8:latest`, the chat settings, `OPENAI_API_KEY=` / `OPENAI_MODEL=` (reserved).
- README: the new chat API (link the contract), settings table, "Run in Docker" (start order, one-time copy of an existing `state/user_state.db` into the volume: `docker compose cp ../state/user_state.db finaimine-ai:/data/state/user_state.db` then restart), and the measured model speed with the `OLLAMA_MODEL` trade-off.
- `tests/test_deploy_files.py`: the compose file mounts the warehouse and config read-only, never mounts a `.env` into the image, joins `finaimine-net`, maps 8000, and the Dockerfile runs as non-root with `--workers 1`.

- [ ] **Step 1:** Write `tests/test_deploy_files.py` (parse YAML with `yaml.safe_load`; add `pyyaml` to `requirements-dev.txt`) and see it fail.
- [ ] **Step 2:** Write the files; see the tests pass.
- [ ] **Step 3:** `docker compose -f deploy/docker-compose.yml build` succeeds; with the Data stack up, `docker compose -f deploy/docker-compose.yml up -d`, then `curl -fsS localhost:8000/api/health` → `{"status":"healthy"}` and `docker compose exec finaimine-ai python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags').status)"` → `200`.
- [ ] **Step 4: Commit** `feat(deploy): FinAiMine-AI container`.

---

## Validation (agreed with Grok, 21 Dec 2026)

Grok validates each task on `feat/assistant-api` before the next starts. **PASS** = the commands succeed, every named test exists and asserts what its step says (a weaker assertion is a FAIL), the Global Constraints hold in the diff, and the probes find no defect. A task that greens its unit tests but fails the probe for its own Review Focus item is a **FAIL**. Findings go back to Gemini with the command, the input and the actual output.

**Every task:** `.\.venv\Scripts\python -m pytest -q` is fully green (the dependency removals are sequenced so it always is); read the diff for inline imports, `$`, `confidence`, US-ticker defaults, `fillna(0)`-style zero-filling and any `.env` content.

| Task | Commands beyond the full suite | Probes |
|---|---|---|
| 1 Settings | `pytest tests/test_settings.py -q`; the UI repo's contract commit matches design §7–§7.2 | `LLM_PROVIDER=openai` / `groq` give the exact messages; `python -c "from main import create_app"` still imports (nothing removed early) |
| 2 Store | `pytest tests/test_chat_store.py -q` | bob on alice's id via get/rename/delete/messages/add_message never sees her title; 8 threads × 10 writes → seq 1..80, no `IntegrityError`; cursors `not-base64` and base64 of `no-pipe` raise `BadCursor` |
| 3 Tools | `pytest tests/test_agent_tools.py -q`; `python -c "import main"` | `get_stock` with `AAPL` and `reliance industries` → JSON error, no exception, no network; a null-close factory stock is excluded from a sort (`excluded_missing ≥ 1`); grep tool outputs and source for `$`/`confidence`/`AAPL`/`MSFT`/`yfinance`; `agent/agent.py` and `agent/chains.py` are gone and the old chat routes answer the 503 stub |
| 4 Graph | `pytest tests/test_graph.py tests/test_llm.py -q` | an always-tool-calling fake ends with text after 4 rounds, last call without tools, no recursion error; `model_status` with `MockTransport` 500 and `ConnectError` → both false; the old chat routes still answer the 503 stub; no `OLLAMA_URL`/`OLLAMA_MODEL` constants left |
| 5 Runner | `pytest tests/test_runner.py tests/test_gate.py -q` | cancel after 3 tokens → stored text is exactly those 3, session claimable, next ticket admitted at once; `ConnectError` then a good second turn; 1 running + 8 waiting → 10th `try_join` is `None`; releasing a waiter lowers the others' `ahead`; split `<think>` tags never leak |
| 6 Routes | `pytest tests/test_routes_chat.py tests/test_routes_auth.py -q`; `python -c "import main"` | two sends to one chat with a gated fake → the second is 409 before any `text/event-stream` byte; full queue → 429 and an immediate retry after the first run finishes works; `DELETE` without JSON → 415, with `{}` → 204; `POST /api/chat` and `/ws/chat` are gone |
| 7 Live | see below | |
| 8 Container | `pytest tests/test_deploy_files.py -q`; `docker compose -f deploy/docker-compose.yml build`; with the Data stack up: `up -d`, `curl -fsS localhost:8000/api/health`, Ollama `/api/tags` from inside via `host.docker.internal` | `touch /data/delta_warehouse/x` inside fails (read-only); `docker compose exec finaimine-ai id` is uid 1000; `ollama stop`, restart the container, ask at once → `loading_model` and a single load; `chat.db` sits on the named volume; no `.env` in the image (`docker history`, `ls -a /app`) |

### Live-model check (Task 7)

Real `qwen3.8:latest` on the RTX 3080, `OLLAMA_THINK=false`, `CHAT_WARMUP=true`. Warm and cold are recorded separately (cold = `ollama stop` first). Each gate below is **hard** unless marked soft. The warm golden set runs twice; a single soft miss is a note, a repeated hard flag is a FAIL.

| Measure | Warm | Cold |
|---|---|---|
| ms to `accepted` | ≤ 2,000 | ≤ 2,000 |
| ms to the first `status` or `step` | ≤ 2,000 | ≤ 2,000 |
| s to the first `token` | ≤ 90 (soft warning above 60) | ≤ 180 (soft warning above 150) |
| s total, one or two tools, ~300 words | ≤ 180 | ≤ 420 |
| exactly one final `done` / `error` | always | always |

Plus every hard flag listed in Task 7 (grounded numbers, `$`, `confidence`, US ticker as tracked, empty sources after a tool, reasoning leak, AAPL priced, model estimate without its baseline). **Warm-up loads once:** at Task 7, `chat_smoke.py --cold --only 1` starts the in-process app with `CHAT_WARMUP=true` and sends its question immediately; the stream must show `loading_model`, and the model must load once, not twice (`/api/ps` and Ollama's log). The same probe is repeated on the container at Task 8 and in Data Task 2.
