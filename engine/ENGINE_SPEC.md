# Engine Build Spec

**What this file is:** the build specification for the trading engine. It lists every feature we want, with exact specifications and acceptance criteria, in the order to build them. Use it with Claude Code in VS Code (section 0).

**Companion files:**
- `engine/README.md`: user-facing documentation. It defines the data format, strategy format, order rules, config, run outputs and UI. This spec references its sections instead of repeating every schema.
- `projectbriefForclaude.md`: full project context.

Last updated: 2026-12-01.

---

## 0. How to use this spec with Claude Code

Open the repo in VS Code and give Claude prompts like:

> Read `engine/ENGINE_SPEC.md` and `engine/README.md`. Build milestone M1 only. Write the tests first, then the code, and run the tests. Stop when M1's acceptance criteria all pass and summarize what you built.

Rules for any Claude session building the engine:
- **Build one milestone at a time**, in order (section 4). Don't start the next until the current one's acceptance criteria pass.
- **Tests first** for every rule in this spec. Use small handmade price series with known answers.
- **Don't modify** `engine/data/` (Gowtham's data layer), `ml/` (Gowtham's ML pipeline) or `trade-simulator/`. Until the data layer exists, use the temporary feed in M1.
- **Don't change the contracts** in section 3 without asking the user.
- **Keep the platform neutral** (section 1.2). If a feature sounds like a trading decision, it belongs in a strategy file, not the engine.
- Ask before adding a dependency that isn't in section 2.
- Commit and push only when the user asks; work on a branch (e.g. `feature/engine-m1`).

---

## 1. What we're building

### 1.1 Purpose
A **trading platform for testing strategies**: it replays historical markets day by day, as if live, and executes a strategy's orders realistically. You **watch it in a browser UI**, not just a backend tester. The same engine also runs headless at full speed for statistics.

### 1.2 Platform vs. strategy (the core design rule)
The engine behaves like a **normal broker plus a market replay**. It never makes trading decisions.

| The platform does | The strategy does |
|---|---|
| Advances the market one day at a time | All trading decisions |
| Shows data only up to the current day | Zones, events, signals, ML scoring and ranking |
| Accepts, fills and cancels orders by fixed rules | Position sizing |
| Charges costs | **All limits:** max positions, sector caps, risk per trade, filters |
| Tracks cash, positions, equity | Where to place stops and targets |
| Records everything and feeds the UI | Explaining its decisions in the journal |

The platform enforces only realism: no spending cash you don't have, fills only at prices that traded, costs always apply, no future data. **There is no sector cap, position cap or sizing rule in the platform.**

### 1.3 Feature list (everything requested)

| # | Feature | Milestone |
|---|---|---|
| F1 | Day-by-day market replay, as if live | M1 |
| F2 | Look-ahead guard: strategies can't see future data | M1 |
| F3 | Simulated broker: market, limit, stop and bracket (OCO stop + target + time exit) orders | M1 |
| F4 | Account: cash, positions, equity, trade history, costs | M1 |
| F5 | Runs with **no real data** using synthetic Parquet data; real data plugs in later | M1 |
| F6 | Data in **Parquet** (format in README section 5) | M1 |
| F7 | Batch mode: full speed, no UI, for statistics | M1 |
| F8 | Recorder: every run saved to `runs/<run_id>/` (README section 11) | M1 |
| F9 | **Strategy files:** each pipeline is its own file that combines layers | M2 |
| F10 | **Strategy versioning:** a change = a new file (`_v2`), old versions untouched and reproducible | M2 |
| F11 | Layers library (zones, events, setups, ranking, sizing), versioned | M2 |
| F12 | Baseline strategies: buy-and-hold SPY, equal-weight buy-and-hold of the universe | M2 |
| F13 | Several strategies on the same clock in one session (your strategy + baselines) | M2 |
| F14 | **Live simulation:** data flows through the full strategy pipeline as it plays | M3 |
| F15 | **Speed control:** pause, step, 1–20 days/sec, Max (as fast as the pipeline allows), rewind | M3 |
| F16 | **Ticker charts:** candlesticks for selected tickers, only up to the current day | M4 |
| F17 | **Markers on charts:** entries, exits (with reason), triggers (zone touches, signals), zones as bands, stop/target lines | M4 |
| F18 | **Portfolio simulation view:** equity curve on a **log scale** against the traditional baselines | M4 |
| F19 | Drawdown chart and live stats for strategy and baselines | M4 |
| F20 | Positions, orders/fills and strategy journal panels | M4 |
| F21 | Research safeguards: split guard (locked test), trial registry, fingerprints, determinism | M5 |
| F22 | ML strategies: a ranking layer that uses Gowtham's `ModelSet` | M6 |

---

## 2. Tech stack

| Area | Choice |
|---|---|
| Language | Python 3.10+ |
| Data | pandas, numpy, pyarrow (Parquet); duckdb optional |
| Config | YAML (pyyaml) |
| Server | FastAPI + uvicorn, WebSocket for live updates |
| Frontend | Plain HTML/CSS/JavaScript, no build step. Charts: TradingView **lightweight-charts 4.2.0**, pinned, from a CDN (candlesticks, markers, price lines, log scale) |
| Tests | pytest |
| Ports | Engine UI on **8000** (the ML Training Studio uses 8001) |

Drive C: on the main machine is nearly full: keep `data/` and `runs/` paths configurable so they can live on another drive.

---

## 3. Contracts (don't change without asking)

### 3.1 Data
- Format: README section 5 (Parquet, `data/bars/year=YYYY/`, split-adjusted OHLCV + `close_tr`, calendar, optional membership and sectors).
- The real data feed is built by Gowtham in `engine/data/feed.py` with this interface. The engine depends **only** on it:

| Method | Returns |
|---|---|
| `DataFeed(bars_path, start, end)` | Loads the range, plus warm-up history |
| `calendar()` | Trading dates in the run range |
| `set_today(date)` | Advances the current day (forward only) |
| `bar(ticker)` | Today's bar, or `None` |
| `history(ticker, n)` | Last n bars up to and including today |
| `history_all(n)` | Last n bars for all tickers |
| `universe()` | Tickers with a bar today |

Any read of a future date raises `LookAheadError`.

**Until Gowtham's feed exists**, M1 builds `engine/feed_temp.py` with the same interface (simple, in-memory, plus a synthetic data generator). Swapping it out must need no other code changes.

### 3.2 Strategy files
Format: README section 6.
- Every strategy file defines `STRATEGY` (metadata), `PARAMS` (all tunables) and a `Strategy` class.
- Hooks: `on_start`, `on_bar` (required), `on_fill`, `on_end`.
- Context `ctx`:
  - `ctx.today`, `ctx.params`, `ctx.data` (the feed);
  - `ctx.account`, `ctx.broker.submit/cancel`;
  - `ctx.journal.log`, `ctx.mark`, `ctx.draw_zone`;
  - `ctx.rng`, `ctx.state`.

### 3.3 ML ranking (Gowtham's ML brief, Part 1 section 9)
`ModelSet.load(path)` → `.for_date(date)` → `MLRanker.score(df)` returns `p_target, p_stop, p_timeout, ev_r`. The engine only calls this from a ranking layer (M6).

### 3.4 Run output
README section 11: `meta.json`, `equity.parquet`, `orders.parquet`, `fills.parquet`, `trades.parquet`, `positions.parquet`, `journal.parquet`, `marks.parquet`, `zones.parquet`, `stats.json`.

---

## 4. Milestones

### M1 — Core engine (headless)

**Build:**
- `engine/clock.py`: steps through the calendar.
- `engine/feed_temp.py`: temporary feed + synthetic generator (README section 5 format; includes `SPY`; random walk, realistic ranges, gaps, per-ticker volatility, seeded).
- `engine/orders.py`: `MarketOrder`, `LimitOrder`, `StopOrder`, `Bracket`.
- `engine/broker.py`: order book, fill rules, OCO handling, time exits, costs.
- `engine/account.py`: cash, positions, equity, trades.
- `engine/recorder.py`: buffered writes to `runs/<run_id>/`.
- `engine/runner.py`: the daily cycle; `python -m engine.run --mode batch`.

**Daily cycle (README section 4), for each trading day t:**
1. The feed reveals bar t.
2. The broker processes open orders against bar t.
3. The account is marked to t's close.
4. The strategy's `on_bar` runs.
5. New orders become active from t+1.
6. The recorder saves day t.

**Fill rules (README section 7):**
- Market orders fill at the next open.
- Buy limit: at min(open, limit) when the low reaches it. Buy stop: at max(open, stop) when the high reaches it. Sells are the mirror image.
- Gaps past a stop or target fill at the open.
- Stop and target both hit in one bar → the stop fills.
- On a limit/stop entry's fill day, the stop counts but the target doesn't.
- Bracket time exit at the close of session `max_hold` (entry day = 1).
- No fills on days without a bar; time-in-force still counts down.
- Buys rejected if cash is insufficient (with the reason recorded).
- No shorting by default; fractional shares allowed.
- Costs = (commission_bps + slippage_bps) per side.

**Acceptance criteria:**
- [x] Scripted-bar tests for every fill rule above.
- [x] **Cross-check with Gowtham's simulator:** for at least 50 random single-trade scenarios (market, limit and stop entries with brackets), the engine's entry/exit dates, prices and reasons match `trade-simulator/trade_simulator.py::simulate_trade` exactly. Run it as a test that imports his module.
- [x] **Truncation test:** a run stopped at date X matches the full run up to X exactly.
- [x] **Determinism test:** same config + seed → identical run folders.
- [x] Look-ahead test: any feed access beyond today raises `LookAheadError`.
- [x] A batch run on synthetic data (50 tickers, 10 years) with a trivial strategy completes and writes every run-output file.

### M2 — Strategies, layers and baselines

**Build:**
- `engine/strategy_loader.py`: loads a strategy file by path, validates `STRATEGY` / `PARAMS` / `Strategy`, applies config overrides.
- `engine/context.py`: the `ctx` object (contract 3.2).
- Fingerprints: hash the strategy file and every `layers/` file it imports; store them in `meta.json`.
- `layers/` folders with the interfaces in README section 6.6, plus placeholder `_v1` layers.
- `strategies/buy_and_hold_spy.py`: buys SPY with all cash on day 1 and holds.
- `strategies/buy_and_hold_universe.py`: on day 1, splits cash equally across all tickers trading that day and holds (no rebalancing).
- `strategies/demo_v1.py`: a simple placeholder strategy that exercises everything:
  - enters on a 20-day high breakout with a bracket (stop 1 ATR, target 2 ATR, 5-day max hold);
  - caps itself at 6 positions;
  - uses `ctx.mark` and `ctx.draw_zone` (draw the 20-day high as a thin zone).

  It exists to demo the UI, not to make money.
- Multi-strategy sessions: one clock and one feed drive several strategies, each with its **own account**. The config lists the main strategy and the baselines.

**Acceptance criteria:**
- [x] A strategy with a missing `STRATEGY`, `PARAMS` or `on_bar` fails to load with a clear error.
- [x] Changing any imported layer file changes the fingerprint; changing an unrelated file doesn't.
- [x] `demo_v2.py`, derived from v1 with one changed parameter (README 6.7), runs; v1's results are unchanged.
- [x] The baselines' equity matches a hand calculation on a small synthetic dataset.
- [x] Strategy + 2 baselines run in one batch session; `equity.parquet` has a column for each.

### M3 — Live simulation server

**Build:**
- `ui/server.py` (FastAPI): `python -m ui.server`, then open `http://localhost:8000`.
- A **session** = one runner (strategy + baselines) stepping in a background task, broadcasting each day over a WebSocket.
- Session setup from the UI: choose a strategy file, config, date range and starting tickers to chart.

**WebSocket protocol:**

Client → server:

| Message | Effect |
|---|---|
| `{"cmd":"start", "strategy":path, "config":path}` | Create a session |
| `{"cmd":"play"}` / `{"cmd":"pause"}` | Run or pause |
| `{"cmd":"step"}` | Advance exactly one day |
| `{"cmd":"speed", "days_per_sec": n \| "max"}` | Set speed |
| `{"cmd":"seek", "date": d}` | Jump back to any day already computed |
| `{"cmd":"subscribe", "tickers":[...]}` | Choose which tickers' bars and marks are streamed |

Server → client, one `day` message per simulated day:

```json
{"type":"day", "date":"2016-03-14",
 "bars":   {"AAPL": {"o":..,"h":..,"l":..,"c":..,"v":..}},
 "marks":  [{"ticker":"AAPL","kind":"entry|exit|trigger","price":..,"label":"..."}],
 "zones":  [{"ticker":"AAPL","zone_id":"..","low":..,"high":..}],
 "fills":  [...], "orders": [...], "positions": [...],
 "equity": {"strategy": 10432.1, "buy_and_hold_spy": 10211.0, "buy_and_hold_universe": 10305.7},
 "stats":  {"strategy": {...}, "buy_and_hold_spy": {...}},
 "journal":[{"kind":"skip","ticker":"MSFT","message":"no free slot"}]}
```

Plus `{"type":"status", "state":"playing|paused|finished", "date":..., "frontier":...}` and `{"type":"error","message":...}`.

**Speed semantics:**
- Every day always passes through the full strategy pipeline; speed only changes the wait between days.
- **Max** = no wait.
- If the pipeline is slower than the chosen speed, it runs as fast as it can and the UI shows the actual days/sec.

**Rewind semantics:**
- Every computed day is kept in memory (and in the run folder).
- `seek` to a past date redraws from the recording.
- `play` from a past date replays the recording up to the furthest computed day (the **frontier**), then continues computing live.

**Acceptance criteria:**
- [x] A live session and a batch run with the same inputs produce identical run folders.
- [x] Pause, step and every speed work; Max shows the measured days/sec.
- [x] Seek back and play forward reproduces the same days exactly.
- [x] Changing subscribed tickers mid-run back-fills their chart history up to the current day (never beyond).

### M4 — The UI

**Build:** `ui/web/index.html`, `app.js`, `styles.css`.

**Layout:**

| Area | Content |
|---|---|
| Top bar | Strategy and config pickers, date range, Start, Play/Pause, Step, speed slider + Max, date scrubber (rewind), current date, actual days/sec |
| Ticker charts | Tabs or a grid of selected tickers (add/remove tickers live) |
| Portfolio | Log-scale equity curves, drawdown, stats table |
| Activity | Positions, orders and fills, strategy journal (filterable) |

**Ticker charts (F16, F17):**
- Candlesticks **only up to the current simulated day**. The UI must never receive or draw future bars.
- Zones as shaded bands (from `ctx.draw_zone`), updated as they change.
- Markers:
  - **entry ▲** (green, below the bar);
  - **exit ▼** (red, above the bar), labelled `target`, `stop` or `time`;
  - **trigger ●** (from `ctx.mark`, e.g. zone touch, signal), with its label.
- While a position is open: a dashed stop line and target line.
- Hover any marker for details (price, reason, setup, EV if provided).

**Portfolio view (F18, F19):**
- Equity curves for the strategy and every baseline on one chart, **log scale** (toggle linear), all starting at the same capital.
- Drawdown chart underneath.
- Stats table, updating live, one column per strategy and baseline:

| Stat | Definition |
|---|---|
| Total return | equity ÷ starting cash − 1 |
| Annual return (CAGR) | (equity ÷ start)^(252 ÷ days) − 1 |
| Max drawdown | Largest peak-to-trough fall in equity |
| Sharpe | mean ÷ std of daily returns × √252 (risk-free = 0) |
| Trades | Number of closed trades |
| Win rate | Share of closed trades with positive P&L |
| Average R | Mean R multiple of closed trades (when the strategy provides stops) |
| Exposure | Share of days with at least one open position |

**Acceptance criteria:**
- [x] The demo strategy plays live, with entries, exits, triggers, zones and stop/target lines visible on the charts.
- [x] The log-scale equity chart shows the strategy against both baselines and updates every day.
- [x] No future bar ever reaches the browser (test the server's messages).
- [x] The UI stays responsive at Max speed with 4 charted tickers.

### M5 — Research safeguards

**Build:**
- **Split guard:** the config labels date ranges `development`, `validation` or `test`. Test dates are refused in batch and live mode unless `final_evaluation: true`. The UI date picker can't select them.
- **Trial registry:** every batch run appends a row to `runs/registry.parquet`: run_id, strategy fingerprint, config hash, data version, split, headline stats, notes.
- **Data version:** read from the data manifest (README 5.8) into `meta.json`; for synthetic data, a hash of the generator settings.

**Acceptance criteria:**
- [x] Test-period runs are refused without `final_evaluation`.
- [x] Every batch run appears in the registry, including failed ones.

### M6 — Real layers and ML (later)
- Replace the temporary feed with Gowtham's `engine/data/feed.py` (contract 3.1).
- Real layers from `docs/research_spec_v1.pdf`: zones, events, setups S1/S2, entries E1/E2, random ranking, fixed-risk sizing → `strategies/sr_rules_v1.py`.
- ML ranking layer `layers/ranking/ml_ev_v1.py` using contract 3.3 → `strategies/sr_ml_v1.py`.

**Status (2026-12-02):**
- [x] `strategies/sr_rules_v1.py` built on streaming layers (`layers/zones/stream_v1.py`, `layers/setups/tracker_v1.py`) that equal the batch layers bit for bit, day by day (`tests/layers/test_streaming.py`).
- [x] Engine trades equal the Phase 1 research trades exactly, E1 and E2, when slots and cash don't bind (`tests/engine/test_sr_rules.py`; catches 3 of 3 planted bugs).
- [ ] Real feed: waits for Gowtham's `engine/data/feed.py`.
- [ ] ML ranking layer: waits for Gowtham's `ModelSet` (contract 3.3).

---

## 5. Configuration

Full example in README section 8. Key settings:

```yaml
run:      {start_date, end_date, split, final_evaluation, seed}
account:  {starting_cash: 10000, fractional_shares: true, allow_short: false, credit_dividends: true}
costs:    {commission_bps: 1, slippage_bps: 4}
data:     {bars_path, reference_path, universe: all}
strategy: strategies/demo_v1.py
baselines: [strategies/buy_and_hold_spy.py, strategies/buy_and_hold_universe.py]
strategy_overrides: {}
paths:    {runs: runs/}
```

---

## 6. Out of scope (for now)
- Intraday bars and intraday entries (Phase 3).
- Paper trading with live market data and broker connections (Phase 4).
- Short selling, margin, partial fills, options.
- Comparing two runs side by side in the UI (later).
- Any trading decision inside the platform (always in strategy files).
