# Engine — Backtesting and Live Simulation Platform

> **Status: design specification.** Nothing in this document is implemented yet. It defines how the engine will work, the format data must be in, and the format strategies must follow, so code can be written against it. Sections are updated as parts are built.

---

## Contents

1. [What the engine is](#1-what-the-engine-is)
2. [Repository layout](#2-repository-layout)
3. [Quick start](#3-quick-start)
4. [Core concepts](#4-core-concepts)
5. [Data format](#5-data-format)
6. [Strategy format](#6-strategy-format)
7. [Orders and execution rules](#7-orders-and-execution-rules)
8. [Configuration](#8-configuration)
9. [Run modes](#9-run-modes)
10. [The simulation UI](#10-the-simulation-ui)
11. [Run output format](#11-run-output-format)
12. [Research safeguards](#12-research-safeguards)
13. [Testing](#13-testing)
14. [Git workflow](#14-git-workflow)
15. [Roadmap](#15-roadmap)

---

## 1. What the engine is

The engine is a **neutral trading platform**: a market replay plus a simulated broker. It shows a strategy the market one day at a time, accepts its orders, fills them realistically and keeps the account. It makes no trading decisions.

| Platform (this engine) | Strategy (your files) |
|---|---|
| Advances the clock one day at a time | Decides what to trade |
| Shows data only up to the current day | Builds zones, events, signals |
| Accepts and fills orders by fixed rules | Scores and ranks signals (rules or ML) |
| Charges costs | Chooses position sizes |
| Tracks cash, positions, equity | Applies its own limits (max positions, sector caps, etc.) |
| Records everything | Explains its decisions in the journal |

The platform enforces only what a real broker and market would: you can't spend cash you don't have, orders fill only at prices that actually traded, and costs apply. Everything else (caps, sizing, filters) belongs to the strategy, so any strategy can run on the same platform without changes to it.

The same engine runs in three modes: **batch** (fast, no UI, for statistics), **live simulation** (watch it day by day in the browser at a chosen speed), and later **paper trading** (real days as they happen).

---

## 2. Repository layout

```
goyboybot/
  engine/            the platform: clock, data feed, broker, orders, account, costs, recorder, runner
    README.md        this file
  layers/            reusable strategy building blocks, versioned
    zones/           e.g. zones_v1.py
    events/          e.g. events_v1.py
    setups/          e.g. setups_v1.py
    ranking/         e.g. random_v1.py, ml_ev_v1.py
    sizing/          e.g. fixed_risk_v1.py
  strategies/        one file per strategy version (baselines included)
  ui/                backend server and browser page
  configs/           platform settings (YAML)
  tests/             unit tests and look-ahead tests
  data/              market data (NOT committed to git)
    raw/             original files, read-only
    bars/            cleaned working copy in the engine's format
    reference/       calendar, membership, sectors
  runs/              recorded runs (NOT committed to git)
  docs/              project documents
```

---

## 3. Quick start

*Planned commands; they will work once the skeleton is built.*

```powershell
# one-time setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# validate your data against the format in section 5
python -m engine.data validate data/bars

# fast batch run (no UI)
python -m engine.run --strategy strategies/sr_rules_v1.py --config configs/default.yaml --mode batch

# live simulation in the browser
python -m ui.server
# then open http://localhost:8000, pick a strategy, config and speed, press Play
```

Requirements: Python 3.10+. Main packages: pandas, pyarrow, duckdb, numpy, pyyaml, fastapi, uvicorn, pytest. The browser UI uses TradingView's free lightweight-charts library.

---

## 4. Core concepts

| Concept | What it is |
|---|---|
| **Clock** | Steps through trading days in order. One step = one completed daily bar. |
| **Data feed** | The only way a strategy sees market data. Returns data up to and including the current day; any request for a later date raises `LookAheadError`. |
| **Broker** | Holds open orders, fills them against each new bar using the rules in section 7, charges costs. |
| **Account** | Cash, positions, equity, realized and unrealized P&L, trade history. |
| **Strategy** | A file that receives each new day and returns orders. Built from layers. |
| **Journal** | Where a strategy records why it did or didn't act (shown in the UI). |
| **Recorder** | Writes everything that happens to the run folder (section 11). |
| **Run** | One execution of one strategy over one date range with one config. Gets a unique `run_id`. |

**The daily cycle** (for each trading day *t*):

1. The new bar for day *t* becomes visible.
2. The broker processes open orders against bar *t* (fills, stops, targets, expiries).
3. The account is marked to day *t*'s close.
4. The strategy's `on_bar` runs, seeing data up to *t* and the updated account, and submits or cancels orders.
5. New orders become active from day *t+1*. Nothing submitted on day *t* can fill on day *t*.
6. The recorder saves day *t*; the UI receives the update.

---

## 5. Data format

All market data is stored as **Parquet**. Prices are daily bars for now; intraday is reserved for later (section 5.7).

### 5.1 Folder layout

```
data/
  raw/                         original files exactly as received (read-only, never edited)
  bars/                        engine format, daily bars
    year=2015/part-0.parquet
    year=2016/part-0.parquet
    ...
  reference/
    calendar.parquet           trading days
    membership.parquet         index membership over time (optional)
    sectors.parquet            sector per ticker over time (optional)
  manifest.json                data version: files, row counts, checksums, date range
```

`data/bars/` is partitioned by year (Hive style, `year=YYYY`). Each partition holds all tickers for that year, sorted by `ticker` then `date`.

### 5.2 Daily bars — `data/bars/`

| Column | Type | Required | Meaning |
|---|---|---|---|
| `ticker` | string | yes | Symbol, uppercase, e.g. `AAPL`. Benchmarks such as `SPY` are ordinary tickers. |
| `date` | date32 | yes | Exchange session date (US/Eastern). No time component. |
| `open` | float64 | yes | Split-adjusted open |
| `high` | float64 | yes | Split-adjusted high |
| `low` | float64 | yes | Split-adjusted low |
| `close` | float64 | yes | Split-adjusted close |
| `volume` | float64 | yes | Split-adjusted share volume |
| `close_tr` | float64 | recommended | Total-return close (adjusted for splits **and** dividends), used for returns and baselines |
| `dividend` | float64 | optional | Cash dividend per share with ex-date on this day (split-adjusted) |

**Price adjustment convention:**
- OHLC and volume are adjusted for **splits only**. Indicators, pivots, zones and fills use these.
- Returns and baseline comparisons use `close_tr`. If `close_tr` is missing, the engine falls back to `close` and warns that dividends are ignored.
- If `dividend` is present and `credit_dividends: true` in the config, the account receives cash dividends on held positions.

### 5.3 Validation rules

`python -m engine.data validate` must pass before a run. It checks:
- no duplicate (`ticker`, `date`) rows;
- `low ≤ min(open, close)` and `high ≥ max(open, close)`;
- all prices > 0, volume ≥ 0, no NaN in required columns;
- every `date` is in `calendar.parquet`;
- rows sorted by `ticker`, `date` within each partition.

Missing days are **not forward-filled**. A missing row means the stock did not trade that day (or has no data); orders for it cannot fill that day.

### 5.4 Trading calendar — `reference/calendar.parquet`

| Column | Type | Meaning |
|---|---|---|
| `date` | date32 | Every trading session in the data range, ascending |

The clock steps through this list. If absent, it is built from the distinct dates in `bars/`.

### 5.5 Membership — `reference/membership.parquet` (optional)

| Column | Type | Meaning |
|---|---|---|
| `index` | string | e.g. `SP500` |
| `ticker` | string | Symbol |
| `start_date` | date32 | First day in the index |
| `end_date` | date32 or null | Last day in the index; null = still a member |

If present, a strategy can ask "which tickers were members on day *t*?" without look-ahead. If absent, the universe is every ticker in `bars/` (survivorship bias is then accepted and noted in the run metadata).

### 5.6 Sectors — `reference/sectors.parquet` (optional)

| Column | Type | Meaning |
|---|---|---|
| `ticker` | string | Symbol |
| `sector` | string | e.g. GICS sector name |
| `start_date` | date32 | Valid from |
| `end_date` | date32 or null | Valid to; null = current |

### 5.7 Intraday bars (reserved, Phase 3)

`data/bars_intraday/interval=5m/year=YYYY/…` with a `timestamp` column (timestamp[ns, UTC]) instead of `date`; other columns as in 5.2. Not used by the engine yet.

### 5.8 Data version

`data/manifest.json` lists every file with its row count and checksum, plus the overall date range. Its hash is the **data version** stored with every run, so results can always be traced to the exact data used. Regenerate it with `python -m engine.data manifest` after any data change.

### 5.9 Converting your files

Raw files of any shape stay in `data/raw/`. A one-off conversion script (to be written after the data inventory) maps them into `data/bars/` in the format above. The engine never reads `data/raw/` directly.

---

## 6. Strategy format

### 6.1 Principles

- **One strategy version = one file** in `strategies/`.
- **Never rewrite a strategy that has produced recorded results.** Change it by creating a new file with a higher version number. Old versions stay runnable and their results stay reproducible.
- Strategy files are **short**: they choose layers from `layers/` and set parameters. Logic lives in layers.
- A change to a layer's **logic** creates a new layer version (`zones_v2.py`), never an edit to one in use. Changing only parameter values does not need a new layer.

### 6.2 File naming

```
strategies/<family>_<variant>_v<N>.py

buy_and_hold_spy.py          baseline (no version needed; never changes)
buy_and_hold_universe.py     baseline
sr_rules_v1.py               support/resistance, rule-based selection
sr_rules_v2.py               new version of the above
sr_ml_v1.py                  support/resistance, ML ranking
```

### 6.3 Required contents

Every strategy file defines:

| Name | Type | Purpose |
|---|---|---|
| `STRATEGY` | dict | Metadata: `name`, `version`, `description`, `parent` (file it derives from, or `None`) |
| `PARAMS` | dict | Every tunable number the strategy uses. Nothing tunable is hard-coded elsewhere. |
| `Strategy` | class | Implements the hooks below |

**Hooks** (only `on_bar` is required):

| Hook | When it runs |
|---|---|
| `on_start(ctx)` | Once, before the first day |
| `on_bar(ctx)` | Every trading day, after the broker has processed that day's bar |
| `on_fill(ctx, fill)` | Whenever one of its orders fills |
| `on_end(ctx)` | Once, after the last day |

### 6.4 The context object (`ctx`)

The strategy's only window to the platform:

| Member | What it gives |
|---|---|
| `ctx.today` | Current session date |
| `ctx.params` | The `PARAMS` dict (after any config overrides) |
| `ctx.data.bar(ticker)` | Today's bar for a ticker |
| `ctx.data.history(ticker, n)` | Last *n* bars up to and including today (DataFrame) |
| `ctx.data.history_all(n)` | Last *n* bars for all tickers |
| `ctx.data.universe()` | Tickers tradable today (uses membership if present) |
| `ctx.data.sector(ticker)` | Sector today, if sectors data exists |
| `ctx.account` | `cash`, `equity`, `positions`, `open_orders`, `trades` |
| `ctx.broker.submit(order)` | Submit an order; returns an order id |
| `ctx.broker.cancel(order_id)` | Cancel an open order |
| `ctx.journal.log(kind, ticker, message, **fields)` | Record a decision or reason |
| `ctx.mark(ticker, kind, price, label)` | Draw a marker on the UI chart (e.g. a zone touch) |
| `ctx.draw_zone(ticker, zone_id, low, high)` | Draw or update a shaded zone on the UI chart |
| `ctx.rng` | Seeded random generator (use instead of `random`) |
| `ctx.state` | A dict the strategy can use to keep its own state between days |

There is no way to read future data through `ctx`.

### 6.5 Example strategy file

```python
# strategies/sr_rules_v1.py
from engine.orders import Bracket, MarketOrder
from layers.zones.zones_v1 import ZoneBuilder
from layers.events.events_v1 import EventEngine
from layers.setups.setups_v1 import SetupRules
from layers.ranking.random_v1 import RandomRanker
from layers.sizing.fixed_risk_v1 import FixedRiskSizer

STRATEGY = {
    "name": "sr_rules",
    "version": 1,
    "description": "S/R zones, events, S1/S2 setups, random selection when slots are short",
    "parent": None,
}

PARAMS = {
    "pivot_window": 3, "zone_lookback": 120, "cluster_tol_atr": 0.5,
    "activation_atr": 0.75, "stop_atr": 1.0, "target_atr": 2.0, "max_hold": 5,
    "max_positions": 6, "risk_per_trade": 0.01,
}

class Strategy:
    def on_start(self, ctx):
        p = ctx.params
        self.zones = ZoneBuilder(p)
        self.events = EventEngine(p)
        self.setups = SetupRules(p)
        self.ranker = RandomRanker(ctx.rng)
        self.sizer = FixedRiskSizer(p)

    def on_bar(self, ctx):
        zone_map = self.zones.update(ctx)
        new_events = self.events.update(ctx, zone_map)
        signals = self.setups.find(ctx, new_events)

        free = ctx.params["max_positions"] - len(ctx.account.positions) - len(ctx.account.open_orders)
        for sig in self.ranker.rank(ctx, signals)[:max(free, 0)]:
            qty = self.sizer.size(ctx, sig)
            ctx.broker.submit(Bracket(
                entry=MarketOrder(sig.ticker, "buy", qty),
                stop_distance=sig.atr * ctx.params["stop_atr"],
                target_distance=sig.atr * ctx.params["target_atr"],
                max_hold=ctx.params["max_hold"],
            ))
            ctx.journal.log("take", sig.ticker, "signal taken", setup=sig.setup)
        for sig in signals[max(free, 0):]:
            ctx.journal.log("skip", sig.ticker, "no free slot", setup=sig.setup)
```

### 6.6 Layer interfaces

Each layer type has a fixed interface, so versions are interchangeable:

| Layer | Method | Returns |
|---|---|---|
| Zones | `update(ctx)` | Current zone map per ticker |
| Events | `update(ctx, zone_map)` | Events that activated, touched or resolved today |
| Setups | `find(ctx, events)` | Signals (ticker, setup, entry variant, ATR, prices) |
| Ranking | `rank(ctx, signals)` | Signals ordered best first, optionally with a score (e.g. EV) |
| Sizing | `size(ctx, signal)` | Share quantity |

### 6.7 Deriving a new version

```python
# strategies/sr_rules_v2.py — same as v1 but a wider activation distance
from strategies.sr_rules_v1 import Strategy as V1Strategy, PARAMS as V1_PARAMS

STRATEGY = {"name": "sr_rules", "version": 2,
            "description": "v1 with activation at 1.0 ATR", "parent": "sr_rules_v1.py"}
PARAMS = {**V1_PARAMS, "activation_atr": 1.0}

class Strategy(V1Strategy):
    pass
```

### 6.8 Fingerprints

When a run starts, the engine hashes the strategy file and every layer file it imports. The hash is stored in the run metadata and the trial registry, so any result can be traced to the exact code that produced it.

---

## 7. Orders and execution rules

### 7.1 Order types

| Order | Fields | Fills |
|---|---|---|
| `MarketOrder` | ticker, side, qty | At the next session's open |
| `LimitOrder` | ticker, side, qty, limit_price, tif_days | Buy: first active day with low ≤ limit, at min(open, limit). Sell: first day with high ≥ limit, at max(open, limit). |
| `StopOrder` | ticker, side, qty, stop_price, tif_days | Buy: first active day with high ≥ stop, at max(open, stop). Sell: first day with low ≤ stop, at min(open, stop). |
| `Bracket` | entry order, stop_distance, target_distance, max_hold | Entry as its type; once filled, a stop-loss and a take-profit are placed as a one-cancels-other pair, plus a time exit at the close of session `max_hold` (entry day = session 1) |

`tif_days` = sessions the order stays active, counted from the session after submission. Default: 1 for limit/stop orders. Market orders always fill or are rejected at the next open.

### 7.2 Timing

- Orders submitted during `on_bar` on day *t* are active from day *t+1*. Nothing fills on the day it was submitted.
- Exits (stops, targets, time exits) are processed before the strategy runs each day.

### 7.3 Conservative fill rules

These rules keep the backtest from filling trades more favorably than reality:

1. **Gaps fill at the open.** If a session opens past a stop or target, the fill is at the open, not the order price.
2. **Same-bar conflict = worse outcome.** If a bar's range reaches both the stop and the target of a position, the stop fills.
3. **Fill-day rule.** On the day a limit or stop entry fills, the position's stop can trigger (if the low reaches it), but its target cannot, because the high may have come before the fill. Market entries fill at the open, so the rest of that bar is checked normally.
4. **No partial fills.** Daily bars can't show liquidity; v1 fills orders whole. (A volume cap can be added later in the config.)
5. **No trading on missing bars.** If a ticker has no bar on a day, its orders don't fill that day; time-in-force still counts down.

### 7.4 Account rules

- **Cash check:** a buy is rejected if its estimated cost (price × qty + costs) exceeds available cash. Rejections are recorded with a reason.
- **No margin and no short selling** by default (`allow_short: false`). Shorting can be enabled in the config later.
- **Fractional shares** allowed by default (`fractional_shares: true`).
- **Costs** per side: `commission_bps` + `slippage_bps`, applied to every fill.

---

## 8. Configuration

Platform settings live in YAML in `configs/`. Strategy parameters live in the strategy file's `PARAMS`; a config may override them for experiments.

```yaml
# configs/default.yaml
run:
  start_date: 2015-01-02
  end_date: 2017-12-29
  split: development          # development | validation | test (test needs final_evaluation)
  final_evaluation: false
  seed: 42

account:
  starting_cash: 10000
  fractional_shares: true
  allow_short: false
  credit_dividends: true

costs:
  commission_bps: 1
  slippage_bps: 4             # 5 bps per side total

data:
  bars_path: data/bars
  reference_path: data/reference
  universe: all               # all | SP500 (requires membership.parquet)

baselines:
  - strategies/buy_and_hold_spy.py
  - strategies/buy_and_hold_universe.py

strategy_overrides: {}        # e.g. {activation_atr: 1.0}
```

---

## 9. Run modes

| Mode | Command | Use |
|---|---|---|
| **Batch** | `python -m engine.run --mode batch …` | Full-speed runs for statistics and gate decisions. No UI. |
| **Live simulation** | `python -m ui.server`, then press Play | Watch the strategy trade day by day. |
| **Paper trading** | *(Phase 4)* | Real sessions as they happen. |

**Live simulation controls:**
- **Speed:** days per second (e.g. 1, 5, 20) or **Max**. Every day still passes through the full strategy pipeline; higher speed only removes the wait between days.
- **Pause** and **Step** (one day at a time).
- **Rewind:** scrub back to any earlier day using the recorded history. Moving forward again replays the recording, then continues computing live from the furthest day reached.

Batch and live runs use the identical engine and produce identical results for the same strategy, config and data.

---

## 10. The simulation UI

Opened in the browser at `http://localhost:8000`.

**Ticker charts**
- Select one or several tickers (tabs or a grid).
- Candlesticks are shown **only up to the current simulated day**.
- Overlays:
  - shaded **zones** (from `ctx.draw_zone`);
  - **triggers**: zone activations, touches and signals (from `ctx.mark`);
  - **entries ▲** and **exits ▼**, labelled target / stop / time;
  - stop and target lines while a position is open.
- Hover a marker to see its details.

**Portfolio**
- Equity curve on a **log scale**, plotted against the baselines in the config (by default: buy and hold SPY, and equal-weight buy and hold of the universe).
- Drawdown chart.
- Live statistics for the strategy and each baseline: total return, annual return, max drawdown, Sharpe, number of trades, win rate.

**Activity**
- Open positions, orders and fills log, and the strategy journal (taken and skipped signals with reasons).

---

## 11. Run output format

Every run writes a folder `runs/<run_id>/` (`run_id` = timestamp + strategy name + short hash):

| File | Contents |
|---|---|
| `meta.json` | run_id, strategy name, version and fingerprint, layer fingerprints, config, data version, date range, split, seed, start and end time, engine version |
| `equity.parquet` | date, cash, positions_value, equity, plus one equity column per baseline |
| `orders.parquet` | order_id, date_submitted, ticker, side, type, qty, limit_price, stop_price, tif_days, parent_id, status, status_date, reject_reason |
| `fills.parquet` | fill_id, order_id, date, ticker, side, qty, price, commission, slippage |
| `trades.parquet` | trade_id, ticker, entry_date, entry_price, exit_date, exit_price, qty, exit_reason (target / stop / time / manual), r_multiple, pnl, net_return_pct |
| `positions.parquet` | date, ticker, qty, avg_price, market_value (daily snapshot) |
| `journal.parquet` | date, kind, ticker, message, fields (JSON) |
| `marks.parquet` | date, ticker, kind, price, label (chart markers) |
| `zones.parquet` | date, ticker, zone_id, low, high (chart zones, recorded when they change) |
| `stats.json` | Final statistics for the strategy and each baseline |

Outputs are written in chunks (e.g. once per simulated year) because Parquet does not support efficient row-by-row appends.

---

## 12. Research safeguards

| Safeguard | How the engine enforces it |
|---|---|
| **No look-ahead** | The data feed only returns data up to `ctx.today`; later requests raise `LookAheadError`. Orders can't fill on the day they're submitted. The UI never draws future bars. |
| **Locked test period** | Date ranges are labelled development, validation or test. Test dates are refused unless `final_evaluation: true`, in both batch and live mode. |
| **Trial registry** | Every batch run appends a row to `runs/registry.parquet`: run_id, strategy fingerprint, config hash, data version, split, headline stats, notes. Failed experiments are kept. |
| **Determinism** | All randomness goes through `ctx.rng`, seeded from the config. The same inputs give identical outputs. |
| **Reproducibility** | Strategy and layer fingerprints plus the data version identify exactly what produced a result. |

---

## 13. Testing

```powershell
pytest
```

| Test | What it checks |
|---|---|
| Unit tests per component | Clock, data feed, every order type and fill rule, account maths, costs |
| Scripted price series | Small handmade bars with known correct outcomes for each execution rule |
| **Truncation test** | A run cut off at date *X* must match the full run exactly up to *X*. Catches any look-ahead. |
| Determinism test | Two runs with the same seed produce identical outputs |
| Data validation tests | The validator catches each class of bad data in 5.3 |

---

## 14. Git workflow

- `main` holds working code. Do larger work on a branch (`feature/<name>`) and merge when tests pass.
- **Never commit** `data/`, `runs/`, `.venv/` or credentials; these are listed in `.gitignore`.
- One logical change per commit, with a message that says what changed and why.
- Strategy files that have produced recorded results are never edited; add a new version instead (section 6.1).

---

## 15. Roadmap

| Step | Content |
|---|---|
| 1. Skeleton | Clock, data feed with look-ahead guard, broker (market, limit, stop, bracket), account, costs, recorder, batch runner, synthetic data generator, baseline strategies, demo strategy, live UI (charts, markers, log-scale portfolio, stats, controls) |
| 2. Real data | Data inventory, conversion into `data/bars/`, validation, manifest |
| 3. Layers | Pivots and zones, events, setups (Sprints 1–3 of the project plan) |
| 4. Research runs | Phase 0 placebo test, Phase 1 strategy vs. controls |
| 5. ML ranking | Meta-labeling ranker layer and `sr_ml_v1` |
| 6. Later | Intraday data, paper trading mode, run comparison in the UI |
