# US Stocks: Assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Assistant answer for the screen it is on, in that screen's currency, and still answer about the other country with converted amounts and a disclaimer.

**Architecture:** Each turn carries a screen country. `ToolContext` holds both countries' data; tools look in the screen's country first. Code, not the model, converts money and decides when the disclaimer shows.

**Tech Stack:** Python 3.12, FastAPI, LangGraph, langchain-ollama (`qwen3.5:9b`), SQLite, pandas, deltalake, pytest.

**Spec:** [`2026-12-30-us-stocks-design.md`](../../../../FinAiMine-UI/docs/superpowers/specs/2026-12-30-us-stocks-design.md), section 6 and the Data Assistant part of section 5.

**Branch:** `feat/us-stocks` from `main`. Needs Data plan Tasks 1–12. **Builder:** Sol. **Checker:** Claude. Task 4 is built by Helium and checked by Astra (high).

## Global Constraints
- Existing chats and requests without a country are India's and behave as today.
- The model never does currency arithmetic. Tools return finished text.
- Percentages are never converted.
- Disclaimer, exactly: "Comparing stocks between countries is experimental and can give mixed results."
- No conversion when the rate is more than seven days older than the price.
- Predictions stay hidden from accounts that can't see them, in both countries.
- Added memory at most 600 MB with 503 US stocks.
- Only accounts with `us_access` get anything about US stocks. If Data's answer lacks the field or it isn't `true`, there is no access.
- Missing stays missing. Imports at the top of every module. The unused market routes in `api/` stay India-only.

## Review Focus
1. **Follow-up "And Apple?" in an Indian chat** after a Reliance question: a fresh lookup, in rupees, with the disclaimer. Task 3.
2. **No rate stored yet:** the original currency is shown and the answer says it couldn't convert. Task 2.
3. **Large amounts:** billions become crore correctly, not by the model. Task 2.
4. **A symbol in both countries:** the screen's one is used and the other is mentioned. Task 3.
5. **A chat opened from the wrong screen's link** still answers for the country it belongs to. Task 1.
6. **A Writer who becomes a Reader** has an old Indian chat that compared TCS with Apple. That answer and later ones in the chat are hidden, and the model doesn't see them either. Task 3.

---

### Task 1: A country on every chat

**Files:** Create `core/markets.py`, `tests/test_markets.py`. Modify `core/auth.py`, `core/wiki.py`, `core/chat_store.py`, `core/chat_wire.py`, `api/chat_schemas.py`, `api/routes_chat.py`, `agent/runner.py`, `tests/test_chat_store.py`, `tests/test_routes_chat.py`

**Interfaces:**
- `core/markets.py`: `MarketId = Literal["IN", "US"]`; `Market(id, query, label, currency, tz, index_ticker, index_name, db_prefix, config_subdir)`; `IN`, `US`, `MARKETS`. Values match Data's `config/markets.py`.
- `User.us_access: bool`, read from Data's whoami by both sign-in checks.
- `chat_sessions.market TEXT NOT NULL DEFAULT 'IN'`; `chat_messages.cross_country` and `chat_messages.uses_us`, both `INTEGER NOT NULL DEFAULT 0`; `user_version` 2. `uses_us` is internal and never sent to the browser.
- `CreateSessionIn.market: Literal["in","us"] = "in"`; `GET /api/chat/sessions?market=in|us` (default `in`); session answers gain `market`, message answers gain `cross_country: bool`.
- `TurnRequest.market: MarketId`, always read from the stored session, never from the request. `TurnRequest.us_access: bool`.
- Without `us_access`: `market=us` is 403, and every route on a stored US chat answers 404. The chats are kept.

- [ ] **Step 1: Failing tests.** A version 1 database opens, keeps its chats, and lists them under `in`; opening it twice is safe; US and Indian lists don't mix, including across pages of the cursor; sending to a US chat uses `US` whatever the client sends; funds context in a US chat is 422; a Viewer and a Reader get 403 for `market=us` and 404 when reading, sending to, renaming or deleting their own stored US chat; a whoami answer with no `us_access`, or with `"true"` as text, gives no access.
- [ ] **Step 2:** `python -m pytest tests/test_markets.py tests/test_chat_store.py tests/test_routes_chat.py -q` fails.
- [ ] **Step 3:** Implement. **Step 4:** `python -m pytest -q` passes.
- [ ] **Step 5: Commit** `feat(chat): remember which country a chat belongs to`.

### Task 2: Both countries' data, and money

**Files:** Create `core/money.py`, `tests/test_money.py`. Modify `core/warehouse.py`, `core/universe.py`, `core/stock_rows.py`, `core/market.py`, `core/news.py`, `core/search.py`, `core/forecasts.py`, `main.py`

**Interfaces:**
```python
@dataclass(frozen=True)
class FxRate: rate: float; date: date            # rupees for one dollar
def fx_on(wh: Warehouse, day: date) -> FxRate | None   # that day or the last earlier one; None if over 7 days older
def money_text(amount: object, native: MarketId, screen: MarketId, fx: FxRate | None) -> str | None
```
`Warehouse(root, market=IN, …)` as in Data Task 4, with the same column selection. `load_universe(config_store, wh, market=IN)`. Rates come from the **screen's** `silver/fx_rates`.

- [ ] **Step 1: Failing tests**, with a rate of 93.637:

  | Amount | Native → screen | Text |
  |---|---|---|
  | 1423.28 | IN → US | `$15.20 (₹1,423.28)` |
  | 340 | US → IN | `₹31,836.58 ($340.00)` |
  | 8944998154240 | IN → US | `$95.53 billion (₹8,94,500 crore)` |
  | 340 | US → US | `$340.00` |
  | 340, no rate | US → IN | `$340.00` |
  | None | any | `None` |

  Also: a Saturday uses Friday's rate; a rate eight days older gives `None`; existing `rupees_text` results don't change; US reads never touch Indian folders.
- [ ] **Step 2:** They fail. **Step 3:** Implement. **Step 4:** All tests pass, and memory with Data's generated 503-stock table is within the limit.
- [ ] **Step 5: Commit** `feat(assistant): read both countries and convert money`.

### Task 3: Tools, prompt and disclaimer

**Files:** Modify `agent/tools.py`, `agent/runner.py`, `prompts.py`, `main.py`, `core/chat_visibility.py`, `api/routes_chat.py`, `scripts/golden_questions.json`, `scripts/chat_smoke.py`, `tests/test_agent_tools.py`, `tests/test_runner.py`

**Interfaces:**
- `MarketData(market: Market, warehouse: Warehouse, universe: Universe)`; `ToolContext` replaces `warehouse` and `universe` with `markets: Mapping[MarketId, MarketData]` and `screen: MarketId`.
- `screen_stocks`, `get_market_overview`, `get_news` and symbol-less `get_predictions` gain `country: Literal["india", "us"] | None = None`; `None` is the screen's. Symbol tools find the country themselves.
- Every result has `country`. One from the other country also has `other_screen: "This stock is on the India screen."` (or US), `fx_rate`, `fx_date`.
- The runner sets `cross_country` when any successful tool result came from the other country, stores it, and sends it in the `done` event. It sets `uses_us` when any successful result held US data.
- Without `us_access`, `ToolContext.markets` holds India only and no tool has a `country` argument. The prompt adds: "US stocks are not available to this account. If asked about one, say so and don't answer from memory."
- `chat_visibility.without_us(messages)` follows `without_predictions`: it replaces each `uses_us` answer and every later answer in that chat with "This answer is hidden because US stocks are not available to this account." It applies to chat reads and to the history given to the model.

- [ ] **Step 1: Failing tests.** From the US screen `get_stock("RELIANCE")` gives dollar text with rupees beside it and `other_screen`; from India, `get_stock("AAPL")` gives rupees first; returns are the same numbers on both screens; `compare_stocks(["AAPL", "RELIANCE"])` returns both, with a note that each return is in its own currency; a symbol in both countries uses the screen's and names the other; an unknown symbol is not tracked in either; `get_funds` isn't offered on the US screen; `screen_stocks` in the US has no delivery sort or filter; the watchlist tool reads `us:watchlist` on the US screen; `cross_country` is false for a same-country turn and for a failed lookup, and true otherwise; for accounts with access, the Indian prompt is unchanged except for one added rule about the other country; **for a Reader, `get_stock("AAPL")` and `compare_stocks(["AAPL", "TCS"])` return no US data and no US warehouse is read; after a Writer becomes a Reader, the hidden answers above are missing from the chat, and from the model's history, and come back when the role is raised**.
- [ ] **Step 2:** They fail.
- [ ] **Step 3: Implement.** The US prompt says S&P 500, dollars, New York dates, and no funds. Both prompts say: name the screen the stock belongs to, then answer; quote converted text exactly; don't write a disclaimer. Tool descriptions name only the screen's currency and index.
- [ ] **Step 4:** All tests pass.
- [ ] **Step 5: Real model.** Add 12 questions, asked as a Writer: six on the US screen, two about Reliance and TCS from the US screen, two about Apple from the India screen, one comparison and one follow-up. Ask the Apple questions again as a Reader. Run the full set with `scripts/chat_smoke.py`. **Pass:** the Reader's answers give no US figures, every figure in an answer appears in a tool result, none has the wrong currency, and the Indian questions do no worse than before.
- [ ] **Step 6: Commit** `feat(assistant): answer for the US and across countries`.

### Task 4: Wiki answers for both countries

**Files:** Modify `core/wiki.py`, `api/routes_workspace_assistant.py`, `tests/test_workspace_assistant.py`, `README.md`

**Interfaces:** `question_markets(text: str) -> frozenset[MarketId]`, empty when unclear. `search_wiki(..., prefer: MarketId | None = None)`; the dashboard Assistant passes its screen, and the Data Assistant passes nothing. Data already leaves US entries out of `/api/wiki` for Readers (Data Task 13), and the wiki is fetched with the user's own cookie, so it must never be cached across users.

- [ ] **Step 1: Failing tests.** "How is us_bronze.prices filled?" returns only US entries; "Where do Nifty prices come from?" only Indian ones; "What fills the prices table?" returns both, labelled; "tell us about news" isn't read as the US (only `US` in capitals, `U.S.`, `USA`, `American`, `S&P`, `SEC`, or a `us_` name count); entries without `market` count as India's; a dashboard answer that used a US wiki entry gets `uses_us`; when the wiki holds no US entries, a US question gets "US stocks are not available to this account." for a Reader.
- [ ] **Step 2:** They fail. **Step 3:** Implement. **Step 4:** All tests pass.
- [ ] **Step 5: Commit** `feat(wiki): pick the right country's entries`.
