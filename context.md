# Project context: ML-assisted S/R trading research system

One-file overview of the whole project: what it is, how it's built, what has been decided, what has been run, what the results were, and what's next. Last updated: 2026-12-10.

For the full detail behind each point:
- `projectbriefForclaude.md`: the working brief for Claude sessions.
- `engine/DEVLOG.md`: every decision, run and result, in order.
- `docs/research_spec_v1.pdf`: the authoritative v1 strategy rules.

---

## 1. The project in one paragraph

An event-driven research system for US stocks, built around **support/resistance (S/R) zones**.
- **Rules** find moments when price meets a zone and propose a specific trade (entry, stop, target).
- **A machine-learning model** (meta-labeling) is meant to score each proposed trade by expected value, so only the best 5–6 are taken.
- **Risk rules** size and cap positions; **exits** are rule-based.

**Research question:** can ML pick the S/R setups that have positive expected value, and beat an otherwise identical rule-only strategy after costs and risk?

It is **not** a price predictor, a trend predictor, or a bar-by-bar entry model.

## 2. Team

| Person | Role |
|---|---|
| **Owner** | Market and strategy expertise. Owns every strategy decision: zones, events, setups, rules, research design. |
| **Gowtham** | Technical builder. Gets tightly specified engineering tasks (data pipelines, engine parts, UI, tooling, tests), not tasks that need market judgment. Built the trade simulator, the ML pipeline and the Training Studio. Owns `engine/data/`. |
| **Claude** | Builds the engine and research code with the owner, runs the experiments, keeps the DEVLOG. |

## 3. How the research is organised: phases and gates

Each phase must pass its gate before the next starts. A failed gate is a valid result, never a reason to bend the rules.

| Phase | Question | Gate | If it fails |
|---|---|---|---|
| 0 | Do algorithmic zones carry information? | Real zones bounce more than matched **placebo** zones: Δ ≥ 3 pp, CI lower bound > 0, and a day-shuffled null check whose CI contains 0 | Revise zone/event rules |
| 1 | Does a simple rule strategy work? | Beats **matched random entries** after costs (CI > 0 at 5 bps, ≥ 0 at 10 bps, beats the placebo strategy) | Try entry variants or intraday (Phase 3). Never use ML to rescue it |
| 2 | Does ML improve it? | ML top-K beats 200 random-K portfolios | Keep the rule-only strategy |
| 3 | Do intraday entries help? | Better entries and net returns than daily | Stay daily |
| 4 | Operational system | Forward paper trading confirms the backtest | No live money |

**Research rules that are never broken:**
- No look-ahead: pivots are used only after confirmation, and fills happen at the next open or later.
- Compare against controls, never absolute returns: long-only stocks drift up.
- Every run goes in the trial registry, failures included.
- A truncation test is automated: results with data cut at a date must equal the full-history results up to that date.
- Every component is tested on handmade price series first.
- The locked test is enforced in code and used once.

**FROZEN (never changed after results are seen):**
- the Phase 0 metric and its 3 pp threshold;
- the cost model (5 bps per side; it may only get more conservative);
- the Phase 1 and Phase 2 pass criteria;
- the split dates.

## 4. Data

- **Daily bars:** 4,939 US tickers, 2010-01 → 2026-07. Split-adjusted OHLCV, plus a dividend-adjusted `adj_close`. Kept in a read-only local folder outside the repo and loaded as-is by `engine/ticker_folder.py`.
- **Hourly bars:** 300 tickers, 2023-07 → 2026-06. These are entirely inside the locked test, so they are **unusable for research** (see section 8).
- **Universe:** a point-in-time liquidity filter (`layers/universe/liquidity_v1.py`): 60-day median dollar volume ≥ $20M and close ≥ $5 on the activation day, SPY excluded. That is about 590 stocks a day in 2011, rising to 1,480 in 2025. There is no sector data, so the sector cap is off.
- **Survivorship bias is accepted for beta.** Comparisons against controls are mostly protected; absolute returns look optimistic.
- **Split dates (FROZEN 2026-12-03, before any real-data result; `configs/splits.yaml`):**

| Split | Dates | Use |
|---|---|---|
| Warm-up | 2010 | History only |
| Development | 2011-01-01 → 2019-12-31 | All research and tuning |
| Validation | 2020-01-01 → 2022-12-31 | Confirms a development pass; **not touched yet** |
| Locked test | 2023-01-01 → 2026-06-09 | Used once, at the very end; blocked in code by the split guard |

## 5. The v1 strategy (summary; exact rules in `docs/research_spec_v1.pdf`)

- **Pivots:** a swing high/low with 3 bars on each side, usable only from the close 3 days later. ATR = ATR(14).
- **Zones:** rebuilt daily from the pivots of the last 120 sessions. Pivot prices within 0.5 ATR are clustered, highs and lows together. A zone needs at least 2 pivots, is at least 0.5 ATR wide, and is capped at 1 ATR wide.
- **Events:** one active event per ticker. A zone is *armed* after 2 closes more than 1 ATR away. It *activates* when the close comes within 0.75 ATR. Then:
  - *touch*: the bar's range overlaps the zone, within 10 sessions;
  - *resolution*, the first of:
    - **reaction**: 1 ATR beyond the zone on the approach side;
    - **break**: 1 ATR beyond the opposite edge;
    - **timeout**: 10 sessions.
- **Placebo zones:** each real zone gets a twin of the same width, shifted ±1.5–4 ATR. Twins run through the same state machine.
- **Setups (Phase 1):**
  - **S1** support bounce: a close back above the zone within 3 sessions.
  - **S2** resistance breakout: a close above the zone within 5 sessions.
- **Entries:**
  - **E1:** next open.
  - **E2:** a resting limit/stop order at the zone edge.
- **Exits:** stop at entry − 1 ATR, target at entry + 2 ATR, time exit after 5 sessions. Gaps fill at the open; if both barriers are hit in one bar, it counts as the stop.
- **Portfolio:** $10k, at most **K = 6** positions, 1% risk per trade, notional capped at equity ÷ K. Signals are ranked by EV_R (Phase 2). Phase 1 picks at random among same-day signals over 200 seeds.
- **ML (Phase 2):** calibrated p(target), p(stop), p(timeout) → `EV_R = 2·p_target − p_stop + p_timeout·E[R|timeout] − cost_in_R`. Logistic regression and XGBoost, retrained yearly walk-forward. The model can only filter and rank rule-proposed trades.

## 6. What's built (branch `feature/engine-m1`, plus Gowtham's branches)

| Area | Where | State |
|---|---|---|
| Engine core (clock, orders, broker, account, recorder, runner, stats) | `engine/` | M1–M5 done and tested: strategy loader with fingerprints, baselines, live UI on port 8000, split guard, trial registry |
| Engine spec and dev log | `engine/ENGINE_SPEC.md`, `engine/README.md`, `engine/DEVLOG.md` | Current |
| Strategy layers v1 (indicators, pivots, zones, events, placebo, setups, universe) | `layers/` | Done, tested on handmade series, truncation-tested |
| Rules strategy in the engine | `strategies/sr_rules_v1.py` | Its trades equal the research trades exactly |
| Phase 0 / Phase 1 research pipelines | `research/phase0_v1.py`, `research/phase1_v1.py`, `research/portfolio_v1.py` | Done; both support `--workers` (parallel, identical results) |
| Diagnostics | `research/diagnostics/` | Phase 0 failure diagnosis |
| Zone-source search | `research/search/` (`sources.py`, `runner.py`) | 8 zone sources (pivots, Donchian, Fibonacci, volume profile, period levels, round numbers, SMA, confluence), screen → confirm → multi-seed null |
| Trade simulator (Gowtham) | `trade-simulator/` | Done; passed all 7 rules in review |
| ML pipeline (Gowtham) | `ml/`, branch `feature/ml-pipeline` | Walk-forward, purging, calibration, EV_R, top-K vs random-K; works on synthetic data. Not merged into `main` yet |
| Training Studio UI (Gowtham) | `ml/studio/`, branch `feature/ml-studio` | Port 8001. Not merged yet |
| Configs | `configs/` | `splits.yaml` (frozen), `ticker_data.yaml`, `ml.yaml` |
| Documents | `docs/` | Spec, briefing, task briefs, research playbook, strategy/layer template, intraday data options |

**Missing:**
- the feature builder (Phase 1 signals → ML training table);
- the engine ML ranking layer (`sr_ml_v1` against `ModelSet`);
- Gowtham's real data feed (`engine/data/feed.py`).

## 7. Results so far (all on development data; validation and test untouched)

| Date | Experiment | Result |
|---|---|---|
| 2026-12-03 | **Phase 0, v1 pivot zones** | **Gate 1 FAILS.** Δ = −2.17 pp, CI [−3.73, −0.61]; the null check is fine. Real zones bounce *less* than placebos. |
| 2026-12-03 | Diagnosis | Real zones act more like breakout points. Worst cases: close already inside the zone at activation (−5 pp), resistance tests (−3.6 pp), swing-high resistance zones (−4.3 pp). Better balancing doesn't rescue it (−4 pp with a boosted propensity model). |
| 2026-12-04 | **Overnight zone-source search** (5,912 variants: 8 sources × parameters × volume/side filters) | **No robust edge.** A variant's Δ in 2011–16 barely predicts its Δ in 2017–19 (correlation 0.06). 4 of 113 confirmed on unseen tickers, about what chance gives. The Fibonacci "winners" also score +3 pp on shuffled data. The 2 that survive multi-seed nulls are unstable across neighbouring settings. Weak consistent hints: round-number levels and high relative volume on the activation day (about +2 pp, below the gate). |
| 2026-12-04 | **H-BREAK-1: zones as breakouts** (pre-registered; S2/E1 primary; Gate 2 rules) | **Rejected.** S2/E1 edge vs random entries −0.11% per trade, CI [−0.25%, +0.03%]. S2/E2 −0.49%. No S1/S2 × E1/E2 variant passes. Real breakouts lose less than placebo breakouts but don't beat random entries. |

**Bottom line so far:** on daily bars with these definitions, S/R zones carry a little information (they break more than placebo levels), but no daily long entry built on them beats a random entry after costs.

## 8. Current step: Phase 3 (intraday entries), blocked on data

The owner chose intraday entries as the next step. The existing hourly bars are all in the locked test, so we need **2011–2022 intraday bars**. See `docs/intraday_data_options.pdf`.
- **Recommended:** validate MarketParquet's free sample against our daily bars. If it passes and the licence allows keeping the files, the owner buys the archive ($79 one-time, 1-hour bars, 2000–2026, delisted stocks included).
- **Fallbacks:** FirstRate Data, one month of Massive (formerly Polygon) Advanced, Kibot ($3,000).
- **Free cross-check:** Alpaca SIP bars from 2016.
- **Gowtham's task:** a converter, validator, loader and manifest in `engine/data/intraday/`. The converter **drops every bar from 2023-01-01 on**, so locked-test prices never reach research folders.
- **Then:** pre-register one Phase 3 hypothesis before any intraday result. For example: the breakout entered at the close of the first hour above the zone, instead of the next daily open.

## 9. Next steps

1. Get and validate 2011–2022 intraday data (owner buys; Gowtham builds the intraday data layer).
2. Pre-register and run the Phase 3 hypothesis on development; run validation only if development passes and the owner approves.
3. In parallel, optionally: build the feature builder and the engine ML ranking layer (`sr_ml_v1`). Merge Gowtham's ML branches into `main`.
4. Alternatives if Phase 3 fails: use S/R only as ML features (this needs a base signal set with positive edge), a new pre-registered hypothesis (post-breakout reversal, longer horizon), or pause the S/R line.

## 10. Rejected or deferred ideas

| Idea | Reason |
|---|---|
| Weighted hand-made score (30/20/15/15/10/10) | Too many free parameters; biases the training set. Ranking is the ML model's job. |
| Order-book zones | Need data we don't have |
| Per-ticker models, regime models, ML exits, deep learning | Later research only |
| Short selling | Not in v1 |
| Predicting trend or next-day direction | Not the model's job |
| More blind parameter search on daily zones | 5,912 variants showed it mostly selects noise |

## 11. How to run things

```powershell
# tests (everything)
.venv\Scripts\python.exe -m pytest -q

# Phase 0 on development
.venv\Scripts\python.exe -m research.phase0_v1 --bars <ticker_data folder> --start 2011-01-01 --end 2019-12-31 --out runs/phase0/<name> --workers 12

# Phase 1 on development
.venv\Scripts\python.exe -m research.phase1_v1 --bars <ticker_data folder> --start 2011-01-01 --end 2019-12-31 --out runs/phase1/<name> --workers 12

# zone-source search (screen / confirm / multi-seed null)
.venv\Scripts\python.exe -m research.search.runner --round <name> --plan sweep|random:SEED:N|confluence:SEED:N|evolve:SEED:N|confirm|nullk --workers 12
```

The split guard refuses the locked test unless `--final-evaluation` is passed. Run outputs go to `runs/` (git-ignored). Data stays outside the repo.

## 12. Where to read more

| File | What |
|---|---|
| `docs/research_spec_v1.pdf` | Authoritative v1 rules and numbers |
| `docs/project_briefing.pdf` | Short team overview with diagrams |
| `docs/research_playbook.pdf` | How to run hypotheses and branches safely |
| `docs/strategy_layer_template.pdf` | Layer contracts, formulas, scoring levels, code templates |
| `docs/intraday_data_options.pdf` | Phase 3 data options and Gowtham's intraday task |
| `docs/task_brief_*.pdf` | Gowtham's task briefs (trade simulator, data layer, ML pipeline) |
| `engine/DEVLOG.md` | Every decision and result, in order |
| `engine/ENGINE_SPEC.md`, `engine/README.md` | Engine milestones, contracts and formats |
| `projectbriefForclaude.md` | Working brief for Claude sessions |
