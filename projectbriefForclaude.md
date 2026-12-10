# projectbriefForclaude

**Purpose of this file:** complete context for any Claude session working on this project. Read it fully before doing anything. Last updated: 2026-12-03 (split dates frozen).

---

## 1. Working agreements with the user (follow these first)

| Rule | Detail |
|---|---|
| **Don't build unless asked** | The user has stopped implementation before. Answer questions as answers; write code, install packages or train models only when explicitly asked. When they say "just answer me", answer only. |
| **Documents as PDF** | Deliverable documents go in `docs/` as PDF unless the user asks otherwise. Method that works on this machine: write HTML with inline CSS/SVG, print it with headless Edge (`msedge.exe --headless --print-to-pdf --no-pdf-header-footer`). This file is the exception: it's Markdown so Claude can read it. |
| **Challenge assumptions** | The user wants trade-offs, evidence over complexity, and honest pushback. Indicator and S/R beliefs are hypotheses to test, never facts. |
| **Use defaults, don't stall** | The user has said "do what you think is best" for parameter choices. Propose concrete defaults and mark them as beta defaults instead of asking open-ended questions. |
| **Parameters are tunable later** | Most numbers are beta defaults, tuned after beta testing. A small set is frozen (section 9). |
| **Decisions the user made** | Ignore survivorship bias for now. One active event per ticker. Enter only the strongest signals, with a position cap (top-K). Data-provider details are out of scope for now ("forget about the data related stuff"). |
| **Team** | Two people. **The user** has the market and strategy expertise and owns all strategy decisions (zones, events, setups, rules, research design). **Gowtham** (partner) is the technical builder: give him engineering tasks with tight, fully specified requirements (data pipelines, engine parts, UI, tooling, tests), **not** tasks that need market judgment or creative strategy design. |

---

## 2. What the project is

An **ML-assisted, event-driven stock trading research system** built on support/resistance (S/R) zones.

**Research question:** can machine learning identify which S/R trade setups have positive expected value, and improve on an otherwise identical rule-based strategy after costs and risk?

**What it is not:** a next-day price predictor, a trend predictor, or a bar-by-bar entry model.

**Core design:**
- **Rules** detect zone interactions and propose specific trades (entry, stop, target).
- **The ML model** is a *meta-labeling* filter and ranker. It scores each proposed trade by expected value and decides which to take.
- **Risk rules** size positions and enforce caps.
- **Exits** are rule-based.

**Long-term vision (kept, but deferred):** hybrid multi-timeframe (weekly/daily structure, intraday entries), direction-agnostic scanning, dynamic watchlist, real-time alerts, paper trading. All of this is described in `docs/reference/project_spec.md` (v0.3). v1 is a deliberately narrow research prototype.

---

## 3. Status

- Code exists on branch `feature/engine-m1` (uncommitted as of 2026-12-02): engine milestone M1 (headless core), layers v1 (ATR, pivots, zones, events), and the Phase 0 placebo generator and analyzer (`research/phase0_v1.py`). The spec's position-in-range stratification showed +2.3 pp (CI excludes 0) on pure random-walk data. On 2026-12-02 the user approved switching Phase 0 to propensity-score deciles (all balance features), before any real data was seen. Gate 1 now also requires a day-shuffled null check whose CI contains 0 (user decision 2026-12-02, before real data). Nothing has run on real data; nothing has been backtested. Progress, decisions and open questions: `engine/DEVLOG.md`.
- Built 2026-12-02/03 while the user was away (all uncommitted, all beta decisions logged in `engine/DEVLOG.md` for the user to confirm): Phase 1 (`layers/setups/setups_v1.py`, `research/phase1_v1.py`, `research/portfolio_v1.py`: S1/S2 × E1/E2, matched random entries, placebo strategy, Gate 2, $10k K = 6 random-K over 200 seeds); engine M2–M5 (strategy loader with fingerprints, baselines, live UI on port 8000, split guard and trial registry); M6 `strategies/sr_rules_v1.py`, whose trades equal the research trades exactly. **Gate 2's random control** is "anywhere in the test period, more than 10 sessions from the trade", because the spec's ±10-session control is biased on pure noise (user decision 2026-12-03, before any real data; FROZEN).
- The partner finished the trade simulator (`trade-simulator/` on GitHub `AbleObject7/goyboybot`); a review found it passes all seven rules. Their next task is the data layer (`docs/task_brief_data_layer.pdf`).
- Gowtham pushed the ML pipeline (`feature/ml-pipeline`) and the Training Studio (`feature/ml-studio`) on 2026-12-04 UTC; not merged into `main` yet. Their files are extracted into this checkout and work (136 tests; a synthetic run reproduces his README; Studio at port 8001 with the real backend). Missing for real data: a feature builder that turns Phase 1 signals into his training table, (his locked-test date now matches the frozen splits in `configs/ml.yaml`). Details: `engine/DEVLOG.md`.
- **Phase 0 on development (2026-12-03): GATE 1 FAILS.** Δ = −2.17 pp, CI [−3.73, −0.61] (real zones bounce less than placebos); null check OK. Validation not run. Per section 5: revise zone/event rules before anything else. Details: `engine/DEVLOG.md`.
- **Overnight factor search (2026-12-04, development only):** 5,912 zone-source/parameter/filter variants (pivots, Donchian, Fibonacci, volume profile, period levels, round numbers, SMA, confluence) via `research/search/runner.py`. No robust candidate: search-vs-holdout Δ correlation 0.06; the 4 confirmed passes are about what chance gives, and the 2 that survive multi-seed nulls are unstable across neighbouring settings. Details and recommendation: `engine/DEVLOG.md`; overview `runs/search/dashboard.png`.
- **H-BREAK-1 (2026-12-04, owner decision, pre-registered): zones as breakout points. REJECTED on development.** Primary S2/E1 edge vs random −0.11% per trade, CI [−0.25%, +0.03%] (fails Gate 2); S2/E2 −0.49%; no S1/S2 variant passes. Real breakouts lose less than placebo breakouts but don't beat random entries. Phase 1 now has `--workers`. Details: `engine/DEVLOG.md`, `runs/phase1/hbreak1_dev/`.
- **Phase 3 (intraday) blocked on data (2026-12-04):** existing hourly bars are all inside the locked test. Options, recommendation and Gowtham's intraday data task: `docs/intraday_data_options.pdf` (recommended: validate MarketParquet's free sample, then the owner buys the $79 archive; converter drops all bars from 2023 on).
- Engine: M1–M5 are built and tested; M6 has the rules strategy, but the real feed and the ML ranking layer wait for Gowtham's `engine/data/feed.py` and `ModelSet`. Phase 0 and Phase 1 code are built; the next step is running it on real data, once real data is available; the timeout rule is settled (excluded). The user started building the engine themselves on 2026-12-01; Claude helps with the rest of the engine; Gowtham owns `engine/data/` only, to avoid overlapping files. Strategy layers (zones, events, setups) are the user's domain, built with Claude.
- **Real data arrived 2026-12-03:** `C:/Users/aryac/Downloads/ticker_data/ticker_data` (daily: 4,939 tickers, 2010-01 → 2026-07, split-adjusted OHLCV + dividend-adjusted `adj_close`; also hourly bars for 300 tickers, 2023–2026). Loaded as-is by `engine/ticker_folder.py` (cleaning rules and findings in `engine/DEVLOG.md`); the engine, the Phase 0/1 command lines and the UI accept the folder directly. **Universe (user decision 2026-12-03): a point-in-time liquidity filter** (`layers/universe/liquidity_v1.py`: 60-day median dollar volume ≥ $20M and close ≥ $5 on the activation day, SPY excluded), applied the same way in Phase 0, Phase 1 and the engine strategy; about 590 stocks a day in 2011 rising to 1,480 in 2025. No sector data, so the sector cap stays off. **Split dates FROZEN (user decision 2026-12-03, before any research result on real data):** development 2011-01-01 → 2019-12-31, validation 2020-01-01 → 2022-12-31, locked test 2023-01-01 → 2026-06-09; 2010 is warm-up history only (`configs/splits.yaml`).

---

## 4. Files in this folder

| Path | What it is |
|---|---|
| `projectbriefForclaude.md` | This file |
| `docs/research_spec_v1.pdf` | **Authoritative v1 strategy spec**: all rules and numbers |
| `docs/project_briefing.pdf` | Short overview for the team, with pipeline and phase diagrams |
| `docs/task_brief_trade_simulator.pdf` | The partner's test task (done: `trade-simulator/` in the repo, passed all seven rules in review) |
| `docs/task_brief_data_layer.pdf` | Gowtham's second task: the data layer in `engine/data/` (inventory, synthetic data, converter, validator, manifest, look-ahead-safe data feed), branch `feature/data-layer` |
| `docs/task_brief_ml_pipeline.pdf` | Gowtham's ML brief, two independent parts. **Part 1:** meta-labeling pipeline in `ml/` on synthetic data (walk-forward, purging, LogReg + XGBoost/LightGBM + optional TabPFN, Optuna, calibration, EV_R, top-K vs random-K), plug-and-play (data file + config only), branch `feature/ml-pipeline`. **Section 9 is the contract:** saved model format, engine API (`ModelSet.load`, `.for_date`, `MLRanker.score`), Studio API (`ml/api.py`), event schema, run folder. **Part 2:** Training Studio UI (FastAPI + D3 bubbles, port 8001, mock backend), branch `feature/ml-studio` |
| `docs/intraday_data_options.pdf` | Intraday data options for Phase 3 (2011–2022 hourly bars), recommendation, and Gowtham's intraday data-layer task (converter with 2023 hard cut, validator vs daily bars, loader, manifest) |
| `docs/task_brief_ml_studio_ui.md` | Part 2 as a standalone file, with the contract in its appendix |
| `engine/README.md` | Engine design spec: data format, strategy format, orders, run modes, UI, run outputs |
| `docs/reference/context.md` | The user's original project context |
| `docs/reference/project_spec.md` | Long-term architecture spec v0.3 (superseded for v1 by research_spec_v1) |

Online editable copies of the briefing and the task brief also exist as Claude Docs. They are not synced with the PDFs.

If this file and `research_spec_v1.pdf` disagree, ask the user which is current.

---

## 5. Phases and gates

Each phase must pass its gate before the next starts. A failed gate is a valid result.

| Phase | Question | Gate | If it fails |
|---|---|---|---|
| 0 | Do algorithmic zones carry information? | Real zones beat matched placebo zones | Revise zone and event rules; don't move on |
| 1 | Does a simple rule strategy work? | Beats matched random entries after costs | Try entry variants or intraday (Phase 3). **Never use ML to rescue it** |
| 2 | Does ML improve it? | ML top-K beats random-K selection | Keep the rule-only strategy |
| 3 | Do intraday entries help? | Better entries and net returns than daily | Stay daily |
| 4 | Operational system | Forward paper trading confirms the backtest | No live money |

If Phase 0 passes but Phase 1 fails on daily entries, that's the trigger for Phase 3, not a reason to abandon zones.

---

## 6. v1 strategy specification

**Conventions:**
- Daily bars only. Every decision is made at a day's close using data up to that close; every order executes at the next open or later.
- ATR = ATR(14) as of the decision day.
- ATR, pivots and zones use split-adjusted OHLC; returns use dividend-adjusted closes.
- Universe: S&P 500 stocks. Long-only execution; detection is direction-agnostic.

### 6.1 Pivots
- **Swing high on day s:** high on s is strictly above the 3 highs before it and at least as high as the 3 highs after it. Swing low is the mirror image.
- **Usable from the close of s+3** (confirmation lag), never earlier.
- Recorded per pivot: price, date, type, ATR on day s.

### 6.2 Zones (rebuilt daily from confirmed pivots in the last 120 sessions)
1. Sort all pivot prices, highs and lows together (this allows role reversal).
2. Consecutive prices within 0.5 ATR form a cluster.
3. Discard clusters with fewer than 2 pivots.
4. Bounds = [lowest pivot, highest pivot], widened evenly to at least 0.5 ATR.
5. Width cap 1 ATR: a wider cluster is split at its largest internal gap, repeated as needed.
6. Recorded per zone: pivot count, highs vs. lows, first and last pivot date, width in ATR.

A zone disappears when its last pivot leaves the 120-session window. Being broken does not remove it.

### 6.3 Event state machine (one active event per ticker)

| State | Rule |
|---|---|
| Armed | The ticker's last 2 closes were more than 1 ATR from the zone. New zones start unarmed. |
| Activation (day a) | No active event on the ticker, zone armed, close within 0.75 ATR. Several qualify: nearest wins; tie: more pivots. |
| Freeze | Freeze bounds [L, U] and ATR_a. Close above the zone = support test; below = resistance test; inside = side of the previous close. |
| Touch (t0) | First day from a onward whose high–low range overlaps [L, U]. A bar that jumps past the zone counts, flagged `gap_through`. |
| Expire | No touch within 10 sessions, or 2 closes more than 1 ATR_a away first. Logged with no t0. |
| Resolution | From t0+1, the first of: reaction (1 ATR_a beyond the zone on the approach side), break (1 ATR_a beyond the opposite edge), timeout (10 sessions). Both in one bar: `ambiguous`. |
| Re-arm | The ticker can take new events immediately; the same zone (any overlapping the frozen bounds) re-arms after 2 closes more than 1 ATR away. |

### 6.4 Phase 0: placebo test
- **Placebo zones:** each real zone gets a twin of the same width, shifted ±U(1.5, 4) ATR, seeded from its pivot set (stable, reproducible). Twins within 1 ATR of a real zone are rejected. Placebos run through the same state machine, separately from real zones.
- **Balance checks:** position in the 120-day range, distance to the 120-day high and low, ATR%, approach speed, side. Any standardized difference above 0.1 → stratify. **Changed 2026-12-02 (user-approved, before any results):** propensity-score deciles on all balance features instead of position-in-range quintiles, which were biased on null data.
- **Primary metric (FROZEN):** Δ = P(reaction before break | real) − P(reaction before break | placebo), pooled across sides, stratified; ambiguous events excluded and counted. Timeouts are also excluded: P = reaction ÷ (reaction + break) (user-confirmed 2026-12-02, before any results).
- **Go/no-go (FROZEN):** Δ ≥ 3 percentage points and 95% CI lower bound above 0 (block bootstrap over 20-session date blocks), in development and confirmed in validation. **Added 2026-12-02 (user-approved, before any results):** the same test on day-shuffled copies of the data must give a CI that contains 0.
- **Secondary, descriptive only:** Δ by side, pivot count, freshness; MFE/MAE; time to resolution.

### 6.5 Phase 1: setups, entries, exits

| Setup | Signal | Invalidated if |
|---|---|---|
| S1: Support bounce | Support test: first close above U within 3 sessions of t0 (t0 counts); captures sweep-and-reclaim | Low reaches L − 1 ATR_a first |
| S2: Resistance breakout | Resistance test: first close above U within 5 sessions of t0 | Low reaches L − 1 ATR_a first |

| Entry variant | S1 | S2 |
|---|---|---|
| E1: Confirmation | Buy at the next open after the signal | Same |
| E2: Resting order | Buy limit at U from the activation close until expiry; fill at min(open, U) | Buy stop at U; fill at max(open, U) |

**Exits:**
- Stop = entry − 1 ATR_a; target = entry + 2 ATR_a; time exit at the close of session 5, counting the entry day.
- Open gaps past a barrier → fill at the open.
- Both barriers in one bar → stop.
- E2 fill day: the stop counts if the low reached it; the target doesn't count that day.
- One position per ticker; signals during an open position are ignored.

**Costs (FROZEN, may only become more conservative):** 5 bps per side; sensitivity sweep at 2, 10, 20.

**Controls:**
- Matched random entries: 10 per trade, same ticker, identical barrier and cost rules. **Changed 2026-12-03 (user-approved, before any results):** entry days anywhere in the test period, more than 10 sessions from the trade (the ±10-session window was biased on pure noise).
- Placebo strategy: the same setups run on placebo events.

**Pass (FROZEN):**
- Mean edge over matched random entries > 0, with CI lower bound > 0 at 5 bps.
- Edge still ≥ 0 at 10 bps.
- The real strategy beats the placebo strategy.
- All of this holds in development and validation.

Positive returns alone are **not** enough: long-only S&P 500 trades are positive on average because of market drift.

### 6.6 Portfolio rules (the user's top-K requirement)
- $10k starting equity, max **K = 6** concurrent positions (user's range was 5–8), max 2 per sector.
- Each day: free slots = K − open positions − pending E2 orders. New signals are ranked by EV_R, and the best fill the free slots.
- Only signals with EV_R > 0 are taken; slots are never filled just because they're empty. Zero trades is acceptable.
- No swapping: open positions are never closed to make room.
- Sizing: 1% of equity at risk per trade; shares = risk ÷ stop distance; position notional capped at equity ÷ K; fractional shares assumed.
- Rank by **EV, not raw probability**: probability ignores payoff and costs.
- Phase 1 has no model, so it selects **at random** among same-day signals when slots are short. Run 200 seeds and compare against that distribution.
- Report: return, max drawdown, Sharpe, slot utilization, and signals skipped for lack of slots.

### 6.7 Phase 2: ML meta-labeling
- **Role:** filter and rank rule-proposed trades only. The model cannot create trades, change entry/stop/target, override risk limits, or exit early.
- **Training rows:** one per historical signal; features as of the signal close; label = target / stop / timeout from the trade simulator. The model trains on **pipeline output**, not raw prices.
- **Output:** calibrated p_target, p_stop, p_timeout, then:
  ```
  EV_R = 2·p_target − 1·p_stop + p_timeout·E[R | timeout] − cost_in_R
  cost_in_R = round-trip cost ÷ stop distance
  ```
- **Models:** logistic regression baseline, then XGBoost.
- **Training cadence:** offline and walk-forward (train to Dec 2014 → score 2015; retrain → score 2016; and so on). Yearly retraining in backtests, quarterly live. Scoring happens every run; **retraining does not**.
- **Training data rules:** only trades whose 5-session window has closed are used. Retrain outside the schedule only when engine rules change.
- **Candidate features:**
  - zone: pivot count, high/low mix, width, age, freshness;
  - approach: speed, side, `gap_through`;
  - trend context (weekly/daily);
  - volatility: ATR%, ATR ratios;
  - volume: relative volume;
  - relative strength vs. market and sector;
  - market context;
  - room to the next opposing zone.

  Not final.
- **Gate 3 (FROZEN):** ML top-K vs. the distribution of 200 random-K runs on the same signals, days, capital and rules.

---

## 7. Architecture: components and interfaces

| # | Component | Input → Output | Phase |
|---|---|---|---|
| 1 | Data layer | Raw Parquet → clean daily bars, membership by date, sector | — |
| 2 | Indicators | Bars → ATR(14) etc. | 0 |
| 3 | Pivot detector | Bars → pivots with usable date | 0 |
| 4 | Zone builder | Pivots + ATR + date → zone map as of date | 0 |
| 5 | Placebo generator | Zone map → placebo zone map | 0 |
| 6 | Event engine | Bars + zone map → event table | 0 |
| 7 | Phase 0 analyzer | Real + placebo events → Δ, balance, bootstrap CI | 0 |
| 8 | Setup rules | Events + bars → signals (S1/S2 × E1/E2) | 1 |
| 9 | Trade simulator | Signals + bars + costs → trades | 1 |
| 10 | Random-entry generator | Trades → matched random trades | 1 |
| 11 | Portfolio simulator | Ranked signals + K + sector cap + sizing → equity curve | 1–2 |
| 12 | Feature builder | Signals + bars + zones → features at signal time | 2 |
| 13 | ML pipeline | Features + outcomes → calibrated probabilities, EV_R | 2 |
| 14 | Evaluation and stats | Results → bootstrap, calibration, comparisons | all |
| 15 | Trial registry | Config + results → logged run (config hash, data version, split) | all |
| 16 | Split guard | Dates → dev/validation/test; blocks the locked test unless `final_evaluation` is set | all |

**Table formats to define before coding:**

| Table | Columns |
|---|---|
| Zone map | zone_id, as_of_date, lower, upper, pivot_count, n_highs, n_lows, first_pivot_date, last_pivot_date, width_atr |
| Event table | event_id, ticker, zone snapshot (lower, upper, ATR_a), activation_date, t0, side, gap_through, resolution, resolution_date |
| Signal table | signal_id, event_id, setup, entry_variant, signal_date, order_type, order_price |
| Trade table | signal_id, entry_date, entry_price, stop_price, target_price, exit_date, exit_price, exit_reason, r_multiple, net_return_pct, costs |

**Build order (critical path in bold):** interfaces → 15, 16 → **3 → 4 → 6** → 5, 7 (Phase 0) → 8, 9, 10 → 11 → 12, 13.

- 14, 15 and 16 have no dependencies.
- The trade simulator (9) and the ML plumbing (12–13, on synthetic data) can be built in parallel with the critical path.

---

## 8. Sprint plan (1–2 week sprints, two people)

| Sprint | Goal | Done when |
|---|---|---|
| 0 | Foundations | Data copied and inventoried; loader; table formats; registry and split guard |
| 1 | ATR and pivots | Usable dates correct; handmade-series tests; truncation-test harness |
| 2 | Zone builder | Zone maps by date; clustering and width-cap tests; zones charted over price for ~10 tickers look sensible |
| 3 | Event engine | Scripted paths cover every state; full-universe event table; counts by year, ticker and side reviewed |
| 4 | Phase 0 | Placebo, balance, Δ with CI in development, then validation → **Gate 1** |
| 5 | Setups and trade simulator | S1/S2 × E1/E2; fill, gap, same-bar and cost rules tested |
| 6 | Baselines and portfolio | Random entries, placebo strategy, $10k portfolio, 200-seed random-K, cost sweep → **Gate 2** |
| 7 | ML plumbing | Features, purged splits, logistic regression, calibration, EV_R; planted-signal test passes, no-signal test finds nothing |
| 8 | Real ML run | XGBoost, walk-forward, ML top-K vs. random-K → **Gate 3** |
| 9+ | Phases 3–4 | Planned only after Gate 3 |

---

## 9. Research rules

**Never violate:**
- **No look-ahead.** Pivots are usable only after confirmation. No incomplete candles. Fills happen at the next open or later.
- **Compare against controls,** not absolute returns.
- **Trial registry:** every run is logged, failures included.
- **Locked test** is enforced in code and used once.
- **Truncation test:** results computed with data cut at a date must match the full-history results up to that date. Automate it.
- **Test each component on handmade price series** with known answers before using real data.

**Tunable after beta testing (development data only, one change at a time, prefer stable regions):**
- pivot window, cluster tolerance, zone width and cap, lookback;
- activation, expiry and re-arm settings;
- barriers and horizon;
- confirmation windows;
- K, sector cap, risk per trade.

**FROZEN (never change after seeing results):**
- the Phase 0 primary metric and the 3-point threshold;
- the cost model (it may only become more conservative);
- the Phase 1 and Phase 2 pass criteria;
- the split dates (frozen 2026-12-03: development 2011–2019, validation 2020–2022, locked test 2023-01-01 → 2026-06-09; `configs/splits.yaml`).

---

## 10. Data

- The user's ~6 GB of Parquet files on another computer is the primary source; it's being copied to this machine (keep it in a permanent folder such as `D:\trading-data\raw\`, read-only). Query it with DuckDB or Polars; don't load everything into memory.
- **Survivorship bias is accepted for beta** (the user's decision). Effects:
  - Comparisons against controls are mostly protected.
  - Absolute returns and S1 (support bounce) will look optimistic.
  - Prefer recent backtest windows (7–10 years) and label runs "survivor universe".
  - Forward paper trading is the real check.
- Free online sources (yfinance etc.) are acceptable for developing engine code, but downloads must be stored as snapshots, never re-downloaded per run: reproducibility, rate limits.
- Sharadar, Norgate and CRSP were researched as survivorship-free options; none has been selected or purchased.
- **Split dates are FROZEN** (user, 2026-12-03, before any research result on real data): warm-up 2010 (history only), development 2011-01-01 → 2019-12-31, validation 2020-01-01 → 2022-12-31, locked test 2023-01-01 → 2026-06-09 (the data's suggested end). Stored in `configs/splits.yaml`, enforced by the split guard; the ML config `configs/ml.yaml` uses `locked_test_start: 2023-01-01`.

---

## 11. Rejected or deferred ideas (don't re-propose without reason)

| Idea | Reason |
|---|---|
| Weighted OpportunityScore (30/20/15/15/10/10) | Removed from v1: too many free parameters, and it biases the training set. May return in Phases 3–4. |
| KDE, volume profile, order-book zones | Deferred; order books need different data. |
| Per-ticker models, HMM regimes, ML-driven exits, deep learning | Later research only. |
| Intraday entries | Phase 3. Daily v1 is a conservative lower bound. |
| Short selling | Not in v1; bearish outcomes only inform the model. |
| Predicting trend or next-day direction | Not the model's job. |

---

## 12. Partner's test task

**Build the trade simulator** (component 9). The full brief is in `docs/task_brief_trade_simulator.pdf`. It takes one order and daily bars, and returns fill, exit, exit reason, R multiple and net return after costs.

Seven rules:
1. Market orders fill at the next open.
2. Limit/stop order fill rules.
3. Gaps exit at the open.
4. Both barriers in one day count as a stop.
5. Fill-day rule for limit/stop orders.
6. Time exit after `max_hold` sessions.
7. Costs: net = exit × (1 − c) ÷ (entry × (1 + c)) − 1.

**Deliberate gap:** the brief doesn't say what happens when the price series ends before the trade finishes. Whether the partner notices it and documents a choice is part of the evaluation.

**No answer key** was written (the user chose "brief only").

---

## 13. Next steps

1. Gate 1 failed on development (2026-12-03); the overnight zone-source search found no robust edge; H-BREAK-1 (zones as breakouts, S2 trades) was rejected on development (2026-12-04). Owner decision needed: S/R as meta-labeler features only, a new pre-registered hypothesis (post-breakout reversal, longer horizon, Phase 3 intraday entries), or pause the S/R line. Owner chose Phase 3 intraday entries (2026-12-04): first get 2011–2022 intraday data (`docs/intraday_data_options.pdf`).
2. Build the feature builder (Phase 1 signals → Gowtham's training table).
3. Build the engine ML ranking layer (`sr_ml_v1`) against his `ModelSet`.
4. Phase 1 / Gate 2 only after Gate 1 passes.
