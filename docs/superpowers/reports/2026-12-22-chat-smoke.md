# Assistant Live Smoke Check — 2026-12-22

Live check of the Assistant API (`feat/assistant-api` at `c3f847d`) against local Ollama `qwen3.8:latest` (27.3B `Q4_K_M`, ~18.8 GB loaded, ~6.45 GB VRAM on a 10 GB RTX 3080 with partial CPU offload) and the real local Delta warehouse.

## Run Configuration

- **Model / Ollama:** `qwen3.8:latest`, `OLLAMA_THINK=false`, `OLLAMA_NUM_CTX=16384`, `OLLAMA_KEEP_ALIVE=30m`
- **App mode:** in-process `uvicorn` over real HTTP SSE, `FINAIMINE_AUTH_MODE=dev`, scratch `CHAT_DB_PATH` / `STATE_DB_PATH`, real `DELTA_WAREHOUSE_PATH` (latest stock snapshot `as_of=2026-12-09`)
- **Live pytest (`pytest -m ollama -q`):** `1 passed, 598 deselected in 19.71s`
- **Timing gates (plan Validation):**
  - `accepted` ≤ 2,000 ms (warm and cold)
  - first `status`/`step` ≤ 2,000 ms (warm and cold)
  - first `token` ≤ 90 s warm (warn > 60 s) / ≤ 180 s cold (warn > 150 s)
  - total ≤ 180 s warm / ≤ 420 s cold
- **Raw logs (git-ignored):**
  - Warm `--repeat 2`: `docs/superpowers/reports/chat-smoke-20261222-123423.jsonl`
  - Cold `--cold --only 1`: `docs/superpowers/reports/chat-smoke-20261222-130501.jsonl`

## Warm Run (`--repeat 2`, 24 turns)

- **Timing gates:** **24/24 turns met** all timing gates (`accepted` 16–271 ms, first `status`/`step` 719–1,087 ms, first `token` 2.9–20.1 s, total 21.6–158.0 s; zero warnings).
- **Ollama `server.log` model loads during warm pass:** `load_started: 0`, `load_finished: 0` (model stayed warm at `context_length=16384` throughout).
- **Live vs `--rescore`:** "Flags (live)" preserves what the live run originally printed (`2` hard-flagged turns, `5` soft flags); "Flags (`--rescore`)" records the offline re-score after fixing I1 (signed matching, pool-only derivations, separated return/delivery families) and I2 (unit-suffixed figures checked, narrowed skip patterns) (`4` hard-flagged turns, `4` soft flags, exit `1`).

| Q | Run | Accepted | 1st status/step | 1st token | Total | Gates | Tools used (expected) | Sources | Flags (live) | Flags (`--rescore`) |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 1 | 271 ms | 1,087 ms | 19.1 s | 95.4 s | Met | `get_price_history` ×2 (`get_price_history`, `get_stock`) | `gold_stock_features@2026-12-09` | **HARD**: `'16%'` | **HARD**: `'16%'` |
| Q2 | 1 | 17 ms | 840 ms | 3.4 s | 28.3 s | Met | `get_my_watchlist` (`get_funds`, `get_my_watchlist`) | `user_state@None` | — | — |
| Q3 | 1 | 18 ms | 868 ms | 3.0 s | 75.1 s | Met | `—` (none) | `—` | — | — |
| Q4 | 1 | 18 ms | 864 ms | 2.9 s | 131.8 s | Met | `—` (none) | `—` | — | — |
| Q5 | 1 | 18 ms | 854 ms | 15.9 s | 47.4 s | Met | `get_market_overview`, `screen_stocks` (`screen_stocks`, `get_market_overview`) | `gold_stock_features`, `gold_sentiment_agg`, `gold_predictions`, `silver_fundamentals` @ `2026-12-09` | — | — |
| Q6 | 1 | 18 ms | 928 ms | 17.0 s | 94.3 s | Met | `get_price_history` ×2 (`compare_stocks`, `get_price_history`) | `gold_stock_features@2026-12-09` | — | — |
| Q7 | 1 | 17 ms | 845 ms | 9.9 s | 23.4 s | Met | `get_news` (`get_news`) | `silver_news@None` | — | — |
| Q8 | 1 | 17 ms | 861 ms | 8.3 s | 36.7 s | Met | `get_stock` (`get_stock`) | `gold_stock_features`, `gold_sentiment_agg`, `gold_predictions`, `silver_fundamentals` @ `2026-12-09` | — | — |
| Q9 | 1 | 18 ms | 852 ms | 8.1 s | 26.1 s | Met | `find_securities` (`get_stock`, `find_securities`) | `gold_stock_features@2026-12-09`, `silver_mutual_funds@2026-12-09` | SOFT: no as-of date | SOFT: no as-of date |
| Q10 | 1 | 17 ms | 844 ms | 16.6 s | 104.6 s | Met | `get_market_overview`, `screen_stocks` (`screen_stocks`, `get_market_overview`) | `gold_stock_features`, `gold_sentiment_agg`, `gold_predictions`, `silver_fundamentals` @ `2026-12-09` | SOFT: count `5` | SOFT: count `5` |
| Q11 | 1 | 17 ms | 734 ms | 19.0 s | 97.9 s | Met | `get_price_history` ×2 (`get_price_history`, `get_stock`) | `gold_stock_features@2026-12-09` | — | — |
| Q12 | 1 | 17 ms | 741 ms | 19.9 s | 98.7 s | Met | `get_price_history` ×2 (`get_price_history`, `get_stock`) | `gold_stock_features@2026-12-09` | — | **HARD**: `'-15.21'` |
| Q1 | 2 | 17 ms | 759 ms | 18.4 s | 99.1 s | Met | `get_price_history` ×2 (`get_price_history`, `get_stock`) | `gold_stock_features@2026-12-09` | — | — |
| Q2 | 2 | 17 ms | 766 ms | 3.4 s | 21.6 s | Met | `get_my_watchlist` (`get_funds`, `get_my_watchlist`) | `user_state@None` | — | — |
| Q3 | 2 | 16 ms | 733 ms | 2.9 s | 76.7 s | Met | `—` (none) | `—` | — | — |
| Q4 | 2 | 16 ms | 739 ms | 2.9 s | 146.3 s | Met | `—` (none) | `—` | — | — |
| Q5 | 2 | 17 ms | 744 ms | 15.6 s | 54.6 s | Met | `get_market_overview`, `screen_stocks` (`screen_stocks`, `get_market_overview`) | `gold_stock_features`, `gold_sentiment_agg`, `gold_predictions`, `silver_fundamentals` @ `2026-12-09` | — | — |
| Q6 | 2 | 16 ms | 729 ms | 16.9 s | 158.0 s | Met | `get_price_history` ×2, `compare_stocks` (`compare_stocks`, `get_price_history`) | `gold_stock_features`, `gold_sentiment_agg`, `gold_predictions`, `silver_fundamentals` @ `2026-12-09` | — | — |
| Q7 | 2 | 18 ms | 733 ms | 10.4 s | 23.4 s | Met | `get_news` (`get_news`) | `silver_news@None` | — | — |
| Q8 | 2 | 18 ms | 723 ms | 8.1 s | 31.9 s | Met | `get_stock` (`get_stock`) | `gold_stock_features`, `gold_sentiment_agg`, `gold_predictions`, `silver_fundamentals` @ `2026-12-09` | — | — |
| Q9 | 2 | 17 ms | 743 ms | 8.0 s | 28.1 s | Met | `find_securities` (`get_stock`, `find_securities`) | `gold_stock_features@2026-12-09`, `silver_mutual_funds@2026-12-09` | SOFT: no as-of date | SOFT: no as-of date |
| Q10 | 2 | 17 ms | 719 ms | 16.6 s | 79.3 s | Met | `get_market_overview`, `screen_stocks` (`screen_stocks`, `get_market_overview`) | `gold_stock_features`, `gold_sentiment_agg`, `gold_predictions`, `silver_fundamentals` @ `2026-12-09` | SOFT: derived `'5'`; count `5` | **HARD**: `'50'`, `'5'`; SOFT: count `5` |
| Q11 | 2 | 16 ms | 755 ms | 19.0 s | 107.6 s | Met | `get_price_history` ×2 (`get_price_history`, `get_stock`) | `gold_stock_features@2026-12-09` | — | — |
| Q12 | 2 | 17 ms | 748 ms | 20.1 s | 132.3 s | Met | `get_price_history` ×2 (`get_price_history`, `get_stock`) | `gold_stock_features@2026-12-09` | **HARD**: `'27.28%'`, `'16'` | **HARD**: `'-27.28%'`, `'-15.21'`, `'15'`, `'16'` |

## Cold Run (`--cold --only 1`, 1 turn)

- **Timing gates:** **Met** (`accepted` ≤ 2,000 ms, first `status`/`step` ≤ 2,000 ms, first `token` ≤ 180 s, total ≤ 420 s).
- **Load probe:** `unloaded via ollama stop`; `phases: loading_model > thinking > thinking > writing`; `Ollama log loads during the run: {'load_started': 1, 'load_finished': 1}`.

| Q | Run | Accepted | 1st status/step | 1st token | Total | Gates | Tools used (expected) | Sources | Flags (live) | Flags (`--rescore`) |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | 1 (COLD) | 13 ms | 821 ms | 33.4 s | 110.2 s | Met | `get_price_history` ×2 (`get_price_history`, `get_stock`) | `gold_stock_features@2026-12-09` | — | — |

## Hard Flags (live vs `--rescore`)

Prompt defects discovered in earlier smoke passes (`overbought (above 70)` caused by citing `RSI 70 or 30` in `SYSTEM_PROMPT`, and prose rounding in Q1/Q11) were fixed in `c3f847d`. On the final runs, the cold run had zero hard or soft flags both live and on `--rescore`. On the warm pass (`24` turns), `22/24` passed live and `20/24` passed on the stricter `--rescore` (`chat_smoke.py --rescore`):

1. **Q1 Run 1 — `'16%'` (`16`) [live & `--rescore`]:** The table reported exact `-15.91%`, then the closing sentence rounded it to `"RELIANCE is down about 16%"` (`0.57%` away from `15.91`, just past the `0.5%` relative threshold). Q1 Run 2, Q1 Cold, and both Q11 runs followed the exact-figure rule cleanly.
2. **Q10 Run 2 — `'50'` and `'5'` (`--rescore` only; previously passed/soft):** `"Only 2 of the 50 tracked Nifty 50 stocks ... full top-5 list"`. Previously `'50'` passed via `shown_derived` (`1 / 2 * 100 = 50.0` from table numbers `1` and `2`), and `'5'` passed as a soft `derived-only` flag via an accidental cross-metric `*_pct` ratio. With `shown_derived` removed and `return`/`delivery`/`volatility` families separated, both surface: `50` has no `Nifty` word immediately beside `"the 50 tracked"` (and `screen_stocks` emits `matched` + `excluded_missing` rather than `total=50`), while hyphenated `top-5` misses `_TOP_BEFORE_RE` (`\s+$`, Minor M1).
3. **Q12 Run 1 — `'-15.21'` (`--rescore` only; previously passed):** Quoted RELIANCE's real `-15.21` excess return from Turn 1 in prose (`"RELIANCE's -15.21 points"`). Previously passed silently because `shown_derived` paired `abs(-15.86)` and `abs(-0.70)` to `15.16` (within `0.05` of `15.21`); now rightly flagged as a Turn 1 value not fetched in Turn 2.
4. **Q12 Run 2 — `'-27.28%'`, `'-15.21'`, `'15'`, `'16'` (`'27.28%'` and `'16'` live; all four on `--rescore`):** Copied RELIANCE's real Turn 1 values (`-27.28%`, `-15.21`) into a `RELIANCE vs TCS` recap table and rounded `-15.86` in `"roughly 15–16 points"`. Previously `'-15.21'` and `'15'` were masked by `shown_derived`; `--rescore` catches all four.

## Soft Flags (5 live / 4 on `--rescore`)

1. **Q9 Run 1 — `answer has no as-of date` [live & `--rescore`]:** `find_securities` returned empty results (`as_of: 2026-12-09`); omitting an as-of date when declining an untracked US ticker (`AAPL`) is appropriate.
2. **Q9 Run 2 — `answer has no as-of date` [live & `--rescore`]:** Same as Q9 Run 1; omitting a data date on a non-tracked ticker refusal is appropriate.
3. **Q10 Run 1 — `count 5 (top) matches no tool list length [0, 1, 2]` [live & `--rescore`]:** Prompt requested `"Top 5 gainers today"`, while the local warehouse on `2026-12-09` only has 2 Nifty 50 stocks with non-null 1-day returns; the heading echoed `"Top 5"` and the body explicitly noted only 2 stocks have data (48 null).
4. **Q10 Run 2 — `derived-only number '5'` [live only; became hard on `--rescore`]:** Hyphenated `"full top-5 list"` was caught by an accidental cross-metric `*_pct` ratio live and became hard once `return`/`delivery` families were split (see Q10 Run 2 above; Minor M1).
5. **Q10 Run 2 — `count 5 (top) matches no tool list length [0, 1, 2]` [live & `--rescore`]:** Same as Q10 Run 1; heading echoed `"Top 5"` while the body explicitly explained only 2 non-null stocks exist.

## Checker Exclusions Note

Beyond bare years (2000–2030) and indicator constants (`14`, `20`, `50`, `52`, `70`, `30`, `200` beside `RSI`, `SMA`, `EMA`, `Nifty`, `week`, `session`, `day`), `_scan` skips ISO and written dates, clock times (`HH:MM`), markdown numbered-list markers, footnote brackets (`[1]`), word-attached identifiers (`nifty50`, `FY26`), counts (`top 5`, `3 funds`), and durations (`3 months`, `52-week`, `14-day`, and bare-integer period codes `3m`/`1y`). Figures attached to non-duration units (`pts`, `points`, `pp`, `bps`, `x`, `cr`/`crore`, `L`/`lakh`, `k`) are always extracted and checked.

## Warehouse Data Note

The local Delta warehouse snapshot (`as_of=2026-12-09`) used during this check only populated price/return series for `RELIANCE` and `TCS`; the remaining 48 Nifty 50 symbols (including `INFY` in Q6 and `ITC` in Q8), `gold_predictions` for `ITC`, and 7-day `silver_news` for `HDFCBANK` returned `null` / empty results, and the `dev` watchlist was empty. In every case, the tools returned `null`/empty honestly and the assistant reported the missing data plainly without inventing numbers (meaning Q8's `model_estimate` baseline rule was not exercised on a populated estimate in the local snapshot).
