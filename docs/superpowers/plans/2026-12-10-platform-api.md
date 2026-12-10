# FinAiMine Platform API — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve everything the new FinAiMine platform UI reads, from the shared Delta warehouse, to users signed in with their Data workspace account.

**Architecture:**
- **App and routers:** a FastAPI app factory (`create_app(settings)`). One router per page area, all behind a `current_user` dependency. That dependency forwards the workspace session cookie to the workspace's `GET /api/whoami`, the same way JupyterLab does.
- **Warehouse reads:** a cached `Warehouse` reader (re-reads a table only when its Delta version changes).
- **Computation:** pure calculation helpers turn Gold/Silver rows into the response models. The response models implement the shared contract exactly.
- **Saved UI state:** per user, in a small SQLite file.

**Tech Stack:**
- Python 3.12, FastAPI, pydantic v2, pandas, `deltalake`, `httpx` (whoami client and tests), SQLite (stdlib `sqlite3`).
- Tests: pytest with FastAPI `TestClient`.

**Spec:**
- [`../FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-ui-design.md`](../../../../FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-ui-design.md) §10–§11
- **The contract:** [`../FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-api-contract.md`](../../../../FinAiMine-UI/docs/superpowers/specs/2026-12-10-platform-api-contract.md)

Read both before starting. The contract wins on any field name, unit or rule.

## Global Constraints

**Data honesty**
- Missing is `null`. Never `0`, never `fillna(0)`, never a default like `row.get("close", 0.0)`.
- No yfinance or any live fallback in any route. Data comes from the warehouse only.
- Percent fields end `_pct` and are percent numbers. Warehouse returns and accuracies are fractions, so multiply by 100. `dividend_yield` and `profit_margin` are already percent, so pass them through.
- Return windows are calendar-based, measured from "last value on or before" the window start (contract §Conventions).

**Responses and auth**
- Every top-level response has `as_of` and `source`. Models use `extra="forbid"`.
- Every route except `GET /api/health` depends on `current_user`.
- The session cookie name is `finaimine_session`. The whoami cache is keyed by `sha256(cookie)`, never the cookie, with a TTL of 30 s.
- CORS: `allow_origins` = `UI_ORIGINS` (never `*`), `allow_credentials=True`.

**Environment**

| Variable | Default | Notes |
|---|---|---|
| `DELTA_WAREHOUSE_PATH` | `../FinAiMine-Data/delta_warehouse` | |
| `CONFIG_STORE_PATH` | `../FinAiMine-Data/config_store` | |
| `WORKSPACE_URL` | — | Required in session mode |
| `UI_ORIGINS` | — | Comma list of `http(s)://host[:port]` |
| `FINAIMINE_AUTH_MODE` | `session` | `session` or `dev` |
| `DELIVERY_SPIKE_RATIO` | `1.5` | |
| `STATE_DB_PATH` | `./state/user_state.db` | |

**Code rules**
- Imports at the top of every module. No inline imports.
- Commit messages are `type(scope): summary`.
- Run uvicorn as `uvicorn main:create_app --factory`. There is no module-level `app`.

## Review Focus

1. **The latest session's close is null** for one stock (a data gap). Expect `close: null`, all returns from it `null`, and the row still listed. Pinned in Task 5 (`test_stock_with_missing_last_close_is_null_not_previous`).
2. **An enabled stock with no warehouse rows at all.** Expect a row with nulls, not a 500 or a missing row. Task 5 (`test_enabled_stock_without_data_is_listed_with_nulls`).
3. **The workspace is down** while a user browses. Expect 503 with the contract copy, not 401 (which would bounce them to sign-in) and not 500. Task 4 (`test_workspace_down_is_503_and_not_cached`).
4. **Fund history shorter than 3 years.** Expect `cagr_3y_pct: null`, never a short-window CAGR labelled 3-year. Task 8 (`test_cagr_3y_null_when_history_short`).
5. **One news URL linked to two stocks.** Expect one item with both symbols, counted once in the summary. Task 9 (`test_article_linked_to_two_stocks_is_one_item`).

---

### Task 1: Settings, app factory and test harness

**Files:**
- Modify: `config/settings.py` (add a `Settings` dataclass and `load_settings`. Keep the existing module-level constants and `read_delta_table`: `agent/`, the old routers and `main.py`'s `__main__` import them until Task 12 removes the unused ones)
- Modify: `main.py`
- Create: `pytest.ini`, `requirements-dev.txt`, `tests/__init__.py`, `tests/test_settings.py`
- Modify: `requirements.txt` (add `httpx>=0.27`)

**Interfaces:**
- Produces:
  - `config.settings.Settings`: a frozen dataclass with these fields:

    | Field | Type |
    |---|---|
    | `host` | `str` |
    | `port` | `int` |
    | `warehouse_path` | `Path` |
    | `config_store_path` | `Path` |
    | `workspace_url` | `str` |
    | `ui_origins` | `tuple[str, ...]` |
    | `auth_mode` | `Literal["session","dev"]` |
    | `delivery_spike_ratio` | `float` |
    | `state_db_path` | `Path` |
    | `ollama_url`, `ollama_model`, `groq_api_key`, `gemini_api_key` | `str` |

  - `config.settings.load_settings(env: Mapping[str, str] = os.environ) -> Settings`
  - `main.create_app(settings: Settings | None = None, *, session_checker: "SessionChecker | None" = None, warehouse: "Warehouse | None" = None) -> FastAPI`. Task 1 accepts and stores these on `app.state` and wires only `/api/health`. Later tasks add routers.

- [ ] **Step 1: Write failing tests** in `tests/test_settings.py`:
  - `test_defaults_in_dev_mode`: `load_settings({"FINAIMINE_AUTH_MODE": "dev"})` gives `auth_mode == "dev"`, `delivery_spike_ratio == 1.5`, `ui_origins == ()`.
  - `test_session_mode_requires_workspace_url`: `load_settings({})` raises `ValueError` whose message contains `WORKSPACE_URL`.
  - `test_ui_origins_parsed_and_trailing_slash_dropped`: `UI_ORIGINS="http://casaos.local:5173/, https://x.example"` gives `("http://casaos.local:5173", "https://x.example")`.
  - `test_ui_origin_with_path_rejected`: `UI_ORIGINS="http://a:1/app"` raises `ValueError` mentioning `UI_ORIGINS`.
  - `test_bad_auth_mode_rejected`: `FINAIMINE_AUTH_MODE="open"` raises.
  - `test_health_is_public`: `TestClient(create_app(load_settings({"FINAIMINE_AUTH_MODE":"dev"}))).get("/api/health")` gives 200 `{"status": "healthy"}`.
- [ ] **Step 2: Run them and see them fail.** `python -m pytest tests/test_settings.py -q`. Expect import or attribute errors.
- [ ] **Step 3: Implement.**
  - `pytest.ini`: `[pytest]`, `pythonpath = .`, `testpaths = tests`.
  - `requirements-dev.txt`: `-r requirements.txt`, `pytest>=8`.
  - `main.py`:
    - add `create_app`;
    - CORS from `settings.ui_origins` with `allow_credentials=True`, methods `GET, PUT, POST`, headers `Content-Type`;
    - delete the module-level `app` and the `__main__` block's `"main:app"` string;
    - use `uvicorn.run("main:create_app", factory=True, ...)`.
  - **Temporary step:** keep the old routers mounted for now. Task 12 removes them.
- [ ] **Step 4: Run** `python -m pytest -q`. Expect all pass.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat(api): settings dataclass, app factory and test harness"`

### Task 2: Warehouse reader, universe and test warehouse

**Files:**
- Create: `core/__init__.py`, `core/warehouse.py`, `core/universe.py`
- Create: `tests/factories.py`, `tests/conftest.py`, `tests/test_warehouse.py`
- Leave `config/settings.py`'s `TABLE_PATHS` and `read_delta_table` in place. The old routers and `agent/tools.py` use them until Task 12.

**Interfaces:**
- Produces:
  - `core.warehouse.TABLES: dict[str, str]`: key → path relative to the warehouse root:
    - `gold_stock_features` → `gold/stock_features`
    - `gold_sentiment_agg` → `gold/sentiment_agg`
    - `gold_predictions` → `gold/predictions`
    - `silver_news` → `silver/news`
    - `silver_fundamentals` → `silver/fundamentals`
    - `silver_mutual_funds` → `silver/mutual_funds`
  - `class Warehouse(root: Path, recheck_s: float = 60.0, clock: Callable[[], float] = time.monotonic)` with:
    - `table(key) -> pd.DataFrame`: an empty frame when the table is missing. It caches the frame and its Delta version, and asks `DeltaTable.version()` again only after `recheck_s`.
    - `latest_session() -> date | None`: the max `date` of `^NSEI` rows in `gold_stock_features`, or else the max `date` overall.
  - `core.universe.UniverseStock(ticker: str, symbol: str, name: str)` and `Universe(stocks: list[UniverseStock], fund_codes: list[str])`.
  - `core.universe.load_universe(config_store: Path, wh: Warehouse) -> Universe`:
    - reads `universe.json` (`stocks[]` with `enabled` and `name`, `mutual_funds[]` with `enabled` and `scheme_code`);
    - skips tickers starting with `^`;
    - `symbol` = the ticker without `.NS` / `.BO`;
    - falls back to every ticker or code present in the warehouse (name = symbol) when the file is missing, and logs a warning.
  - `tests/factories.py: make_warehouse(root: Path) -> None` and `make_config_store(root: Path) -> None` build the fixture world below.
  - `tests/conftest.py` fixtures:
    - `wh_root` (tmp path with the built warehouse), `config_root`;
    - `settings` (dev auth, those paths, `state_db_path` in tmp);
    - `client` (`TestClient(create_app(settings))`).

**Column names:** the factories write each table with the real column names from `FinAiMine-Data/etl/create_gold_tables.py` and `create_silver_tables.py`. Write only the columns the API reads, and leave a column out rather than inventing one.

**Fixture world** (dates are NSE sessions = Mon–Fri, 2023-09-01 → 2026-12-09; the latest session is **2026-12-09**):

| Ticker | Close series | Other facts the tests use |
|---|---|---|
| `^NSEI` | 20000.0 every session, except 20100.0 on 2026-12-09 | — |
| `RELIANCE.NS` | 1600.0 to 2025-12-09; 2000.0 to 2026-11-09; 2400.0 to 2026-12-02; 2900.0 to 2026-12-08; **2936.25** on 2026-12-09 | last day: `delivery_pct` 60.0, `delivery_spike` 1.6, `rsi_14` 64.8, `sma_200` 2100.0 |
| `TCS.NS` | 3800.0 every session | last day `delivery_spike` 1.2 |
| `INFY.NS` | 1500.0, but **`close` null on 2026-12-09** | `delivery_pct` and `delivery_spike` null throughout |
| `WIPRO.NS` | 500.0 | **disabled** in `universe.json` |
| `HDFCBANK.NS` | (no rows) | enabled in `universe.json` |

The remaining tables:

- **`gold_predictions`:**
  - RELIANCE `as_of_date` 2026-12-08 (older) and 2026-12-09: `predicted_return` 0.0042, `current_close` 2936.25, `implied_close` 2948.58, `beats_baseline` True, `test_direction_accuracy` 0.541, `baseline_direction_accuracy` 0.503.
  - TCS 2026-12-09: `predicted_return` −0.0031, beats True, same accuracies.
- **`silver_fundamentals`:** RELIANCE periods `FY2025` and `FY2026`. The latest has `pe_ratio` 24.1, `market_cap` 1.98e13, `dividend_yield` 0.45, `profit_margin` 9.1.
- **`gold_sentiment_agg`:** RELIANCE has 14 dates ending 2026-12-09, each with `bullish_count` 2, `bearish_count` 1, `neutral_count` 1, `news_count` 4, `avg_sentiment` 0.2. TCS has 2026-12-09 only, with `news_count` 1 (bullish 1).
- **`silver_news`:**
  - 5 rows from 2026-12-03 to 2026-12-09, with **4 distinct URLs**: one URL appears on two rows (RELIANCE.NS and TCS.NS).
  - Labels are `Bullish`, `Bearish`, `Neutral` and one `Mixed`.
  - One `content` is 600 characters with `<p>` tags.
  - `published_at_ist` uses the `+05:30` offset.
- **`silver_mutual_funds`:**
  - `120716` "UTI Nifty 50 Index Fund - Direct Growth": business days 2021-12-10 → 2026-12-08, NAV 100.0 up to 2023-12-08, then 133.1 from 2023-12-11 onward.
  - `119551` "Short History Fund - Direct Growth": 2026-01-02 → 2026-12-08, NAV 10.0.
  - `100000` (disabled in the universe).

**Steps**

- [ ] **Step 1: Write failing tests** in `tests/test_warehouse.py`:
  - `test_missing_table_is_empty_frame`
  - `test_table_cached_until_version_changes`: read, append a row with `write_deltalake(mode="append")`, advance a fake clock past `recheck_s`, read, and expect one more row. Without advancing the clock, expect the same row count.
  - `test_latest_session_is_last_nifty_date`: expect `date(2026,12,9)`.
  - `test_universe_lists_enabled_stocks_without_index`: expect symbols `["HDFCBANK","INFY","RELIANCE","TCS"]` (sorted), no WIPRO, no `^NSEI`.
  - `test_universe_falls_back_to_warehouse_when_file_missing`
- [ ] **Step 2: Run** `python -m pytest tests/test_warehouse.py -q`. Expect FAIL.
- [ ] **Step 3: Implement** `core/warehouse.py`, `core/universe.py` and the factories. Write with `deltalake.write_deltalake`. Store `date` as `YYYY-MM-DD` strings, the same as the real tables.
- [ ] **Step 4: Run** `python -m pytest -q`. Expect PASS.
- [ ] **Step 5: Commit.** `feat(core): cached warehouse reader, universe loader and fixture warehouse`

### Task 3: Calculation helpers and contract models

**Files:**
- Create: `core/calc.py`, `api/schemas.py`, `tests/test_calc.py`, `tests/test_schemas.py`

**Interfaces:**
- Produces, in `core.calc`:
  - `num(x) -> float | None`: `None`, NaN and ±inf give `None`, otherwise `float`.
  - `pct(fraction) -> float | None`: ×100 via `num`.
  - `dated(df: pd.DataFrame, value_col: str) -> pd.Series`: a series indexed by `datetime.date`, ascending, NaN kept.
  - `window_return_pct(s: pd.Series, *, days: int = 0, months: int = 0) -> float | None`: end = `s.iloc[-1]` (if NaN → `None`); start = last non-NaN on or before `s.index[-1] - DateOffset(days, months)`; `None` if there is none or start ≤ 0.
  - `cagr_pct(s: pd.Series, years: int) -> float | None`: the same window rule with `months=12*years`.
  - `excess_pts(a, b) -> float | None`
  - `spark(s: pd.Series, n: int = 30) -> list[float | None]`
  - `snippet(text: str | None, limit: int = 200) -> str`: strip tags, collapse whitespace, cut at the last space at or before `limit`, append `…` when cut.
  - `symbol_of(ticker: str) -> str`
  - `round_or_none(x, dp) -> float | None`
- Produces, in `api.schemas`: pydantic models named **exactly** after the contract's types and responses, all with `model_config = ConfigDict(extra="forbid")`:
  - shared types: `StockRow`, `FundRow`, `DayCounts`, `TopEstimate`;
  - responses: `Me`, `MarketOverview`, `StocksResponse`, `StockDetail`, `StockHistory`, `IndexHistory`, `FundsResponse`, `FundDetail`, `FundNav`, `NewsItem`, `NewsResponse`, `SearchResult`, `SearchResponse`, `StateOut`, `StatePutIn`, `StatePutOut`.
  - Nested objects are their own models (`Quote`, `Technicals`, `ModelOut`, `Fundamentals`, …). Field names and nullability are copied from the contract.

**Steps**

- [ ] **Step 1: Write failing tests** in `tests/test_calc.py`, using the RELIANCE series from `tests/factories.py`:
  - `window_return_pct(s, days=1)` = **1.25**
  - `days=7` = **22.34375**
  - `months=1` = **46.8125**
  - `months=12` = **83.515625**
  - `test_window_return_none_when_history_too_short`: a 10-day series with `months=1` gives `None`.
  - `test_window_return_none_when_last_value_missing`
  - `test_cagr_3y`: the fund 120716 series gives `cagr_pct(s, 3)` ≈ **10.0** (abs 1e-9).
  - `test_snippet_strips_tags_and_cuts_on_word`: the result has length ≤ 201, ends with `…`, and contains no `<`.
  - `test_num_nan_is_none`
- [ ] **Step 2: Write failing tests** in `tests/test_schemas.py`:
  - `test_stock_row_rejects_unknown_field`
  - `test_stock_row_allows_nulls_everywhere_contract_allows`
- [ ] **Step 3: Run them and see them fail.** Implement. Run `python -m pytest -q`. Expect PASS.
- [ ] **Step 4: Commit.** `feat(core): return/CAGR helpers and contract response models`

### Task 4: Sign-in through the workspace

**Files:**
- Create: `core/auth.py`, `api/deps.py`, `api/routes_me.py` (only `GET /api/me` in this task), `tests/test_auth.py`
- Modify: `main.py` (build a `SessionChecker` from settings unless one is injected; mount `routes_me`)

**Interfaces:**
- Produces:
  - In `core.auth`:
    - `User(username: str, role: str)`, a frozen dataclass.
    - `class WorkspaceUnavailable(Exception)`
    - `class SessionChecker(workspace_url: str, transport: httpx.BaseTransport | None = None, ttl_s: float = 30.0, clock=time.monotonic)` with `check(cookie: str | None) -> User | None`.
  - `check()` behaviour:
    - It calls `GET {workspace_url}/api/whoami` with the header `Cookie: finaimine_session=<cookie>` and a timeout of 3 s.
    - **200** `{"user","role"}` → `User`. **401** → `None`. Both are cached for `ttl_s`, keyed by `sha256(cookie)`.
    - Anything else (other statuses, timeouts, bad JSON) raises `WorkspaceUnavailable` and is **not** cached.
    - A missing or empty cookie gives `None` with no request.
  - In `api.deps`:
    - `current_user(request: Request) -> User` reads `request.app.state.settings` and `request.app.state.session_checker`.
    - Dev mode returns `User("dev", "admin")`.
    - `None` → `HTTPException(401, "login required")`. `WorkspaceUnavailable` → `HTTPException(503, "Can't check your sign-in right now.")`.
    - Also `get_warehouse(request) -> Warehouse`, `get_universe(request) -> Universe` (loaded per request; cheap) and `get_settings(request) -> Settings`.
  - `GET /api/me` → `Me`.

**Steps**

- [ ] **Step 1: Write failing tests** in `tests/test_auth.py`. They use an `httpx.MockTransport` whose handler counts calls and answers by cookie value (`"good"` → 200 `{"user":"alex","role":"reader"}`, `"bad"` → 401, `"boom"` → 500):
  - `test_me_with_good_cookie`: a client in session mode with `cookies={"finaimine_session": "good"}` gets `/api/me` → 200 `{"username":"alex","role":"reader"}`.
  - `test_me_without_cookie_is_401`: the body is `{"detail":"login required"}` and the transport was never called.
  - `test_bad_cookie_is_401_and_cached`: two requests make one transport call.
  - `test_workspace_down_is_503_and_not_cached`: `"boom"` twice gives two 503s with `{"detail":"Can't check your sign-in right now."}` and two calls.
  - `test_cache_key_is_not_the_cookie`: no key in the checker's internal cache equals `"good"`.
  - `test_cors_allows_ui_origin_with_credentials`: an `OPTIONS /api/me` preflight from `Origin: http://casaos.local:5173` (configured) echoes that origin and `access-control-allow-credentials: true`. One from `http://evil.example` gets no `access-control-allow-origin`.
- [ ] **Step 2: Run them and see them fail. Implement. Run** `python -m pytest -q`. Expect PASS.
- [ ] **Step 3: Commit.** `feat(auth): verify the workspace session cookie via /api/whoami`

### Task 5: Stock rows, `/api/stocks` and `/api/stocks/{symbol}`

**Files:**
- Create: `core/stock_rows.py`, `api/routes_stocks.py` (**replaces** the old file wholesale), `tests/test_stocks.py`

**Interfaces:**
- Consumes: `Warehouse`, `Universe`, `Settings` (Task 2/1); `core.calc` and `api.schemas` (Task 3); `current_user` (Task 4).
- Produces:
  - `core.stock_rows.build_rows(wh: Warehouse, uni: Universe, s: Settings) -> tuple[list[StockRow], list[float | None]]`: the rows sorted by symbol, plus `nifty_spark_30`.
  - `core.stock_rows.nifty_series(wh) -> pd.Series`
  - `core.stock_rows.build_detail(wh, uni, s, symbol: str) -> StockDetail | None`
  - Router `APIRouter(prefix="/api/stocks", dependencies=[Depends(current_user)])` with `GET ""` → `StocksResponse` and `GET "/{symbol}"` → `StockDetail` (404 copy from the contract).

**Where each field comes from** (`gold_stock_features` unless named)

| Contract field | Warehouse source |
|---|---|
| `ret_*_pct`, `excess_*_pts` | computed from `close` with `window_return_pct` (never from `daily_return` / `excess_return`, so every window uses the same rule) |
| `pos_52w`, `week_52_high`, `week_52_low` | `dist_52w`, `week_52_high`, `week_52_low` |
| `volatility_20d_pct` | `volatility_20d` × 100 |
| `delivery_qty`, `delivery_pct`, `rsi_14`, `macd*`, `sma_*`, `atr_14` | same-named columns |
| `delivery_spike`, `delivery_avg_20_pct` | the `delivery_spike` ratio, by the contract's rule |
| `model.*_return_pct`, `*_accuracy_pct` | `gold_predictions` `predicted_return`, `baseline_return`, `test_mae_return`, `baseline_mae_return`, `test_direction_accuracy`, `baseline_direction_accuracy` × 100 |
| `sentiment_7d`, `sentiment_daily` | `gold_sentiment_agg` `bullish_count`, `bearish_count`, `neutral_count`, `avg_sentiment` |
| `fundamentals.pe`, `dividend_yield_pct`, `profit_margin_pct` | `silver_fundamentals` `pe_ratio`, `dividend_yield`, `profit_margin` (no scaling) |
| history `avg_sentiment`, `news_count` | same-named columns in `gold_stock_features` |

**Rules** (beyond the contract)

- Each row describes **the latest session** (`Warehouse.latest_session()`). A stock without a row on that date gets `close: null`.
- `change` = close − the previous session's close.
- `model` comes from the stock's row with the max `as_of_date` in `gold_predictions`.
- `sentiment_7d` sums the last 7 dates in `gold_sentiment_agg`, and `avg` is the mean of `avg_sentiment`.
- Fundamentals come from the row with the max `period` (string sort).
- `above_sma_200` = `close > sma_200` when both are known.

**Steps**

- [ ] **Step 1: Write failing tests** in `tests/test_stocks.py`:
  - `test_list_shape_and_order`: `GET /api/stocks` gives 200, symbols `["HDFCBANK","INFY","RELIANCE","TCS"]`, `as_of == "2026-12-09"`, and `len(nifty_spark_30) == 30`.
  - `test_reliance_row_values`:
    - `close` 2936.25, `ret_1d_pct` 1.25, `ret_1m_pct` 46.8125, `excess_1d_pts` 0.75;
    - `delivery_spike` True, `delivery_avg_20_pct` 37.5;
    - `model.predicted_return_pct` 0.42, `model.beats_baseline` True;
    - `pe` 24.1, `above_sma_200` True.
  - `test_tcs_spike_false_below_ratio`
  - `test_stock_with_missing_last_close_is_null_not_previous`: INFY has `close` None, `ret_1d_pct` None, `change` None.
  - `test_enabled_stock_without_data_is_listed_with_nulls`: HDFCBANK has `close` None, `spark_30 == [None]*30`, `model` None.
  - `test_detail_reliance`:
    - `quote.change` 36.25, `quote.prev_close` 2900.0;
    - `model.test_direction_accuracy_pct` 54.1, `model.as_of_date == "2026-12-09"`;
    - `fundamentals.period == "FY2026"`, `fundamentals.dividend_yield_pct` 0.45;
    - `len(sentiment_daily) == 7`.
  - `test_detail_symbol_case_insensitive`: `/api/stocks/reliance` gives 200.
  - `test_detail_unknown_is_404`: `/api/stocks/XYZ` gives 404 `{"detail":"FinAiMine doesn't track XYZ."}`.
  - `test_disabled_stock_is_404`: WIPRO.
- [ ] **Step 2: Run them and see them fail. Implement. Run** `python -m pytest -q`. Expect PASS.
- [ ] **Step 3: Commit.** `feat(stocks): stock rows and stock detail from Gold/Silver`

### Task 6: History endpoints

**Files:**
- Modify: `api/routes_stocks.py` (add `GET /{symbol}/history`)
- Create: `api/routes_index.py` (`GET /api/index/nifty50/history`), `tests/test_history.py`

**Interfaces:**
- Produces: `StockHistory`, `IndexHistory` responses. `from` and `to` are optional `date` query params (FastAPI alias `from`), and both bounds are inclusive.

**Steps**

- [ ] **Step 1: Write failing tests:**
  - `test_history_all_bars_oldest_first`
  - `test_history_from_to_inclusive`: `?from=2026-12-03&to=2026-12-09` gives 5 bars.
  - `test_history_nulls_kept`: INFY's last bar has `close` None and `delivery_spike` False.
  - `test_history_reliance_spike_flag`: the last bar has `delivery_spike` True.
  - `test_nifty_history`: the last bar has `close` 20100.0.
  - `test_history_unknown_404`
- [ ] **Step 2: Run them and see them fail. Implement. Run** `python -m pytest -q`. Expect PASS.
- [ ] **Step 3: Commit.** `feat(stocks): daily history for stocks and the Nifty 50`

### Task 7: Market overview

**Files:**
- Create: `api/routes_market.py`, `tests/test_market.py`

**Interfaces:**
- Consumes: `build_rows`, `nifty_series` (Task 5).
- Produces: `GET /api/market/overview` → `MarketOverview` (the contract's rules on breadth, movers order, model rows and top lists).
- **News counts** all come from `gold_sentiment_agg` for enabled stocks:
  - `movers.most_news` and `sentiment.most_covered` rank by `news_count` on the latest session (stocks with none are left out).
  - `sentiment.last_session` sums the three `*_count` columns on that date.
  - `sentiment.daily_14` sums them per date over the last 14 dates that have any rows.
- **Model block:** the latest prediction per enabled stock; `rows_total` counts those, and the accuracies are their medians.

**Steps**

- [ ] **Step 1: Write failing tests:**
  - `test_breadth_counts`: up 1 (RELIANCE), down 0, unchanged 3 (TCS = 0, INFY null, HDFCBANK null), `delivery_spikes` 1.
  - `test_gainers_first_is_reliance`
  - `test_delivery_spikes_only_flagged_rows`
  - `test_model_rows_and_top_lists`:
    - `rows_total` 2, `rows_beating` 2;
    - `top_up[0].symbol == "RELIANCE"`, `top_down[0].symbol == "TCS"`;
    - accuracies 54.1 and 50.3.
  - `test_model_top_lists_empty_when_none_beat`: rewrite predictions with `beats_baseline` False; expect `top_up == []` and `rows_beating == 0`.
  - `test_nifty_block`: `change_pct` 0.5, and `bars_1y` starts on or after 2025-12-09.
  - `test_sentiment_daily_14_len`
  - `test_most_covered_ranks_by_last_session_count`: RELIANCE (4) before TCS (1), and `sentiment.last_session == {"bullish": 3, "bearish": 1, "neutral": 1}`.
  - `test_map_has_every_enabled_stock`
- [ ] **Step 2: Run them and see them fail. Implement. Run** `python -m pytest -q`. Expect PASS.
- [ ] **Step 3: Commit.** `feat(market): market overview endpoint`

### Task 8: Funds

**Files:**
- Create: `core/funds.py`, `api/routes_funds.py`, `tests/test_funds.py`

**Interfaces:**
- Produces:
  - `core.funds.fund_series(wh, code) -> pd.Series` (NAV by date)
  - `core.funds.build_fund_row(wh, code) -> FundRow | None`
  - Routes `GET /api/funds`, `GET /api/funds/{code}`, `GET /api/funds/{code}/nav?from=&to=`
- Rules:
  - The name is from the latest `scheme_name`.
  - `ret_1d_pct` compares with the previous NAV.
  - `since_start_pct` uses the first non-null NAV.
  - `as_of` for the list = max `nav_date`.

**Steps**

- [ ] **Step 1: Write failing tests:**
  - `test_funds_list_enabled_sorted_by_name`: 2 funds, with 100000 absent.
  - `test_fund_row_values_120716`: `nav` 133.1, `nav_date` "2026-12-08", `cagr_3y_pct` ≈ 10.0.
  - `test_cagr_3y_null_when_history_short`: 119551.
  - `test_fund_detail_returns_and_history_start`: `history_start` "2021-12-10", `cagr_5y_pct` None (the history starts after 2021-12-08, the 5-year boundary).
  - `test_nav_range`
  - `test_unknown_fund_404`
- [ ] **Step 2: Run them and see them fail. Implement. Run** `python -m pytest -q`. Expect PASS.
- [ ] **Step 3: Commit.** `feat(funds): fund list, detail and NAV history`

### Task 9: News

**Files:**
- Create: `core/news.py`, `api/routes_news.py`, `tests/test_news.py`

**Interfaces:**
- Produces:
  - `core.news.query_news(wh, uni, *, symbols: list[str], sentiment: str | None, source: str | None, start: date | None, end: date | None, cursor: str | None, limit: int, today: date) -> NewsResponse`
  - Route `GET /api/news` with the contract's params. `limit` is validated 1–100, else 422. A bad `cursor` gives 400 `{"detail":"Bad cursor."}`.
  - The cursor is base64url JSON `[published_at_ist, id]`, and the next page is items strictly after it in the ordering.
- Uses `snippet()` (Task 3) and `id = sha1(url)`.

**Steps**

- [ ] **Step 1: Write failing tests:**
  - `test_default_window_is_7_days_ending_today`: inject `today=2026-12-09`; expect all 4 distinct URLs.
  - `test_article_linked_to_two_stocks_is_one_item`: `symbols == ["RELIANCE","TCS"]`, and `summary.total` counts it once.
  - `test_labels_lowercased_and_unknown_is_null`: `Mixed` gives None.
  - `test_filter_by_symbol_and_sentiment`
  - `test_paging_with_cursor_no_overlap`: `limit=2`, follow `next_cursor` until it is null; expect 4 unique ids in order.
  - `test_summary_describes_whole_filtered_set_not_page`
  - `test_snippet_used`
- [ ] **Step 2: Run them and see them fail. Implement. Run** `python -m pytest -q`. Expect PASS.
- [ ] **Step 3: Commit.** `feat(news): filtered, paged news with sentiment summary`

### Task 10: Search

**Files:**
- Create: `api/routes_search.py`, `tests/test_search.py`

**Interfaces:**
- Produces: `GET /api/search?q=` → `SearchResponse`, using the contract's matching and order rules. The stock data comes from `build_rows`.

**Steps**

- [ ] **Step 1: Write failing tests:**
  - `test_symbol_prefix`: `q=rel` gives the first result RELIANCE, kind `stock`.
  - `test_name_word_prefix`: `q=industr` matches "Reliance Industries".
  - `test_fund_by_name`: `q=uti` gives kind `fund`, id `"120716"`.
  - `test_index_first`: `q=nifty` gives the first result kind `index`, id `nifty50`.
  - `test_blank_query_empty`
- [ ] **Step 2: Run them and see them fail. Implement. Run** `python -m pytest -q`. Expect PASS.
- [ ] **Step 3: Commit.** `feat(search): stocks, funds and index search`

### Task 11: Saved UI state per user

**Files:**
- Create: `core/state_store.py`, `tests/test_state.py`
- Modify: `api/routes_me.py` (add `GET` and `PUT /api/me/state/{key}`), `main.py` (open the `StateStore` at `settings.state_db_path`, creating parent dirs), `.gitignore` (`state/`)

**Interfaces:**
- Produces:
  - `core.state_store.KEY_RE = re.compile(r"^(watchlist|layouts|formulas|prefs|drawings:[A-Z0-9&-]{1,20})$")`
  - `class VersionConflict(Exception)` with `.value` and `.version`
  - `class StateStore(path: Path)` with:
    - `get(username, key) -> tuple[Any | None, int]`
    - `put(username, key, value, expected_version) -> int`: in one transaction, it compares the stored version (0 if absent) with `expected_version` and raises `VersionConflict` on a mismatch. Otherwise it writes `version + 1`.
  - Table: `user_state(username TEXT, key TEXT, value_json TEXT, version INTEGER, updated_at TEXT, PRIMARY KEY(username, key))`.
- Route rules:
  - A key not matching `KEY_RE` → 400 `{"detail":"Unknown state key."}`.
  - A body larger than 256 KiB serialised → 413.
  - A conflict → 409 with `StateOut`.

**Steps**

- [ ] **Step 1: Write failing tests:**
  - `test_get_empty_is_null_version_0`
  - `test_put_then_get_roundtrip`: PUT `{value:["RELIANCE"],version:0}` gives `{version:1}`; GET returns the same value.
  - `test_stale_version_is_409_with_current`
  - `test_users_are_isolated`: two session-mode users via the mock whoami.
  - `test_bad_key_400`: `drawings:../x`.
  - `test_too_large_413`
- [ ] **Step 2: Run them and see them fail. Implement. Run** `python -m pytest -q`. Expect PASS.
- [ ] **Step 3: Commit.** `feat(me): per-user saved UI state with optimistic versions`

### Task 12: Remove the old surface and pin auth on every route

**Files:**
- Delete: `api/routes_dashboard.py`
- Modify: `main.py` (mount only the new routers plus chat), `api/routes_chat.py` (add `dependencies=[Depends(current_user)]` to the HTTP routes. `/ws/chat` checks the `finaimine_session` cookie with the app's `SessionChecker` (dev mode passes) and closes with code 1008 when not signed in)
- Modify: `config/settings.py` (remove `DEFAULT_TICKERS`, `TABLE_PATHS`, `read_delta_table` and any other constant with no remaining user)
- Modify: `agent/tools.py` (replace `from config.settings import read_delta_table` with a `Warehouse` built on first use through a cached module-level getter, so nothing runs at import time; **behaviour is otherwise untouched**, because the Assistant plan owns the agent)
- Modify: `README.md` and `.env.example` (new env vars, `uvicorn main:create_app --factory`, the endpoint list pointing at the contract)
- Create: `tests/test_routes_auth.py`

**Steps**

- [ ] **Step 1: Write the failing test** `test_every_api_route_requires_sign_in`:
  - Build the app in session mode with a mock whoami that always answers 401.
  - For every `APIRoute` in `app.routes` whose path starts with `/api` and isn't `/api/health`, request it with path params filled (`symbol` and `ticker` = `RELIANCE`, `code=120716`, `key=prefs`) and the route's first method.
  - Expect 401 for each.
  - Also assert `/api/dashboard` is absent.
  - `test_ws_chat_requires_sign_in`: in session mode with no cookie, connecting to `/ws/chat` is closed with code 1008.
- [ ] **Step 2: Run it and see it fail** (the chat routes and the dashboard are still open).
- [ ] **Step 3: Implement the removals and wiring.** Then `grep -rn "DEFAULT_TICKERS\|routes_dashboard\|yfinance" api core main.py` should return nothing.
- [ ] **Step 4: Run** `python -m pytest -q`. Expect all PASS.
- [ ] **Step 5: Smoke against the real warehouse:**
  - `FINAIMINE_AUTH_MODE=dev uvicorn main:create_app --factory --port 8000`
  - `curl -s localhost:8000/api/stocks | python -m json.tool | head -40`
  - The output shows Nifty 50 symbols and `as_of`, with no `0.0` where a value is unknown.
- [ ] **Step 6: Commit.** `refactor(api): drop the old dashboard/US defaults; sign-in required on every route`
