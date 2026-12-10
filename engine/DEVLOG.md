# Engine development log

How the engine is built, and what was decided along the way. Read this before continuing work on the engine.

## The development loop

Every milestone (and every piece inside one) goes through the same loop. A step that fails sends you back round the loop, not forward.

1. **Goal check (before).** Re-read the milestone in `ENGINE_SPEC.md`. Ask:
   - Does this serve the research question (can ML pick positive-EV S/R trades, beating identical rules after costs)?
   - Is it on the critical path to a gate, or is it nice-to-have?
   - Is the platform staying neutral (no trading decisions in `engine/`)?
2. **Tests first.** Write tests with small handmade price series and known answers, for every rule in the milestone.
3. **Build** the smallest code that passes them.
4. **Run** the whole test suite, not just the new tests.
5. **Self-review.** Re-read the diff against this checklist:
   - Look-ahead: can anything see a bar after `today`? Can anything fill on the day it was submitted?
   - Determinism: is all randomness seeded? Is any output order dependent on dict/set iteration or wall-clock time?
   - Conservatism: when a rule is ambiguous, does the code pick the outcome that is worse for the strategy?
   - Contracts: did any interface in `ENGINE_SPEC.md` section 3 change? (It mustn't without asking.)
   - Neutrality: is there a cap, size or filter in the platform? (There mustn't be.)
   - Simplicity: is there code no test needs?
6. **Goal check (after).** Tick the acceptance criteria. Log decisions and open questions below. Raise the important questions with the user before starting the next milestone.

## Order of work

2026-12-02: after M1 the user chose **layers first** (pivots → zones → events), because Gate 1 (Phase 0) needs them and needs none of M2–M5. M2–M5 follow later.

## Phase 0: placebo generator and analyzer (2026-12-02)

Code: `layers/placebo/placebo_v1.py` (twins), `research/phase0_v1.py` (pipeline, analyzer, report, command line), `research/synthetic_sr.py` (test prices with planted levels). Tests: `tests/research/` (18 fast + 3 slow). Run on data: `python -m research.phase0_v1 --bars <bars> --start <d> --end <d> --out <folder>`.

### Decisions (beta: the user's to confirm)

| # | Topic | Decision |
|---|---|---|
| P1 | Twin shift | Sign and size U(1.5, 4) × ATR_t drawn from a generator seeded by the zone ID (its pivot set) plus a global seed. Daily ATR changes move the twin slightly, the same way real zones move |
| P2 | Rejected twins | Within 1 ATR of any real zone, or a lower bound ≤ 0: dropped, not re-drawn |
| P3 | **Timeouts (FROZEN metric)** | Primary = reaction ÷ (reaction + break). Timeouts and expiries are excluded and counted; "timeouts count as no reaction" is reported alongside (descriptive only). **Confirmed by the user 2026-12-02, before any real data. Now FROZEN** |
| P4 | Balance features | Measured at the activation close: position in the 120-day range, distance to the 120-day high/low (ATR), ATR%, approach speed = \|close_a − close_{a−5}\| ÷ ATR_a, side |
| P5 | Stratified Δ | Pooled quintile edges; Δ = Σ (real count share) × (p_real − p_placebo) per stratum; strata missing either group are dropped |
| P6 | Bootstrap | Block = trading-calendar index of the activation date ÷ 20. Blocks are resampled with real and placebo events together; 2,000 replicates; percentile CI; stratum edges fixed from the full sample |
| P7 | MFE/MAE | Over the 10 sessions after t0, in ATR_a units (descriptive only) |

### Verification

- Hand-computed analyzer tests: Δ, exclusions, stratification with per-stratum weights, standardized differences, single-block CI, and the gate (including Δ ≥ 3 pp with a CI crossing 0).
- Placebo maps are built from the same day's real zones (checked on every day). Real and placebo events pass the truncation test.
- **Mutation test:** six planted bugs. All six were caught, after three test gaps the first pass revealed were fixed: equal per-stratum Δs hid the weighting, a truncation test only sees one-day leaks on the cut date, and no test had Δ ≥ 3 pp with an interval crossing 0.
- End to end, 40 tickers × 2,000 days:
  - no signal: gate failed 3/3;
  - planted bounce levels: Δ +4.6 to +7.3 pp, gate passed 2/3 (slow tests pin one of each).

### Decision 2026-12-02: propensity-score stratification (user approved, before any real data)

- `balance_method = "propensity"` is now the default. A logistic regression (IRLS, ridge 1.0, standardized features, zero-variance features dropped) predicts real vs. placebo from all six balance features. It is fitted on eligible events; its score is binned into deciles of the pooled eligible events (`n_strata_propensity = 10`). Weights are real counts per stratum, as before. Stratification still triggers only when a standardized difference exceeds 0.1. The spec's method remains as `balance_method = "position"`.
- The report now shows balance **after** stratification (placebo reweighted to real stratum shares), so you can see whether the strata worked.
- **Null check:** reruns Phase 0 on day-shuffled copies of the same bars, which keep each ticker's distribution of gaps, bodies and wicks but destroy price memory. **Part of Gate 1 (user decision 2026-12-02, before any real data):** Gate 1 passes only if the delta criterion passes AND the null-check CI contains 0. `run_phase0()` always runs it (the `--null-check` flag is gone); `analyze()` alone reports `passes_delta_criterion` only. Tests: `tests/research/test_phase0_gate.py`; three planted gate bugs (gate ignores the null check, one-sided containment, null check reusing the real report) were all caught.
- Tests: a scenario where outcomes depend only on approach speed and placebos approach faster. Position strata give a false −3.5 pp (CI excludes 0); propensity strata give +1.4 pp (CI includes 0) and balance speed (−0.87 → −0.02). Four new planted bugs are all caught.

**Confirmation on six datasets** (full pipeline, 2,000 bootstrap draws):

| Data | Position strata (spec) | Propensity strata (now default) |
|---|---|---|
| Null, seed 42 | +2.33 pp [+0.12, +4.57] ✗ CI excludes 0 | +0.26 pp [−2.04, +2.50] ✓ |
| Null, seed 43 | +1.24 [−0.88, +3.28] | +1.89 [−0.18, +3.97] |
| Null, seed 44 | −0.24 [−2.39, +2.15] | −0.15 [−2.49, +2.03] |
| Planted, seed 1 | +7.33 [+2.66, +12.09] pass | +6.84 [+1.88, +14.10] pass |
| Planted, seed 2 | +4.55 [+0.38, +8.65] pass | +4.86 [+0.63, +9.30] pass |
| Planted, seed 3 | +4.61 [−0.98, +9.92] **fail** | +5.58 [+1.49, +9.83] pass |
| Worst standardized difference after stratification | 0.41–0.48 | 0.08–0.18 |

Propensity strata: every null CI contains 0, and the planted signal is detected 3/3 (position: 2/3). **Residual to watch:** balance after stratification is still 0.11–0.18 on the null datasets (above the 0.1 rule), and null seed 43 sits at +1.9 pp. Options if real data shows the same: 20 strata, or adding the propensity score as a matching variable. Look at "balance after" in the real-data report before trusting Δ. A slow test pins the seed-42 null.

### Findings that needed a decision (kept for the record)

1. **The spec's design is biased on pure noise.** On 120 random-walk tickers × 10 years, Δ = **+2.33 pp, CI [+0.07, +4.56]**: it excludes 0, and the gate failed only because 2.33 < 3. Real events happen in different conditions from placebo events (approach speed standardized difference −0.43, distance to low −0.26), because real zones sit where price recently turned, while placebos are pushed into empty price areas. Position-in-range stratification doesn't remove it, and adding approach speed doesn't either.
   - **Propensity-score stratification fixes it in this test.** Deciles of a logistic model predicting real vs. placebo from all six balance features give: null +0.27 pp, CI [−2.17, +2.37]; planted signal +6.84 pp, CI [+2.04, +12.42].
   - Evidence so far: one null dataset and one planted dataset. Confirm on more seeds when implementing.
   - **Proposal:** replace "stratify by position-in-range quintile" with "stratify by propensity-score deciles on all balance features". Also add a **null-calibration run** to the gate: the same pipeline on random-walk data with real-data volatility must show a CI containing 0. This changes a FROZEN item's method before any results are seen, so the user must decide.
2. **Low placebo yield.** Only 27% of real zone-days keep a twin after the 1-ATR rejection, and placebo events are about 17% of real ones. Estimated for the real universe (500 tickers, about 13 development years): about 100k real and 17k placebo eligible events, so the CI half-width is about 1–1.5 pp. That's adequate. On small universes it isn't.
3. Fresh zones (last pivot ≤ 20 sessions ago) show +4.8 pp on pure noise. The secondary "by freshness" splits are biased by the same mechanism, so read them only after the balancing fix.

## Layers v1: ATR, pivots, zones, events (2026-12-02)

Code: `layers/common/indicators.py`, `layers/zones/pivots_v1.py`, `layers/zones/zones_v1.py`, `layers/events/events_v1.py`. Tests: `tests/layers/` (34 tests). Rules follow research spec 6.1–6.3 and the earlier zones brief (Wilder ATR, worked examples, split ties at the lower gap, zone IDs from member pivots).

### Decisions (beta: strategy calls, the user's to confirm)

| # | Topic | Decision |
|---|---|---|
| L1 | ATR | Wilder's ATR(14): the first value on bar 14 is the mean of the first 14 true ranges |
| L2 | Clustering | A gap equal to the tolerance joins the cluster; split before discarding clusters with fewer than 2 pivots; widen to exactly 0.5 ATR |
| L3 | Zone ID | Hash of member pivots (date + type). A new pivot joining a zone gives it a new ID |
| L4 | Arming is a latch | After 2 consecutive closes more than 1 ATR away, a zone stays armed until a close comes within 0.75 ATR. That close **disarms it even if the ticker is busy** with another event, so every event starts from a fresh approach |
| L5 | Arming across days | Zones are rebuilt daily, so a zone inherits arming from yesterday's zones it overlaps (armed only if all were). A zone that overlaps nothing is new and starts unarmed |
| L6 | Activation ties | Nearest first, then more pivots, then the lower zone |
| L7 | Side when the close is inside the zone | Side of the previous close relative to the zone's midpoint |
| L8 | Touch window | 10 sessions **counting the activation day** (expires on a+9). Touching on the activation day itself is allowed |
| L9 | Resolution | Uses intraday highs and lows. Starts at t0+1; timeout at t0+10; both levels in one bar → `ambiguous` |
| L10 | Same-day re-activation | After an event resolves, the ticker can activate a new event the same day |

### Self-review

- 34 tests pass, including the truncation test on 210 random dates across 3 synthetic series (zones), pivots, and events.
- **Mutation test:** five bugs planted one at a time (pivot usable a day early, zones using tomorrow's ATR, events seeing tomorrow's close, no disarm while busy, touch window off by one). All five were caught.
- Two test mistakes were fixed: an "edge" series that really did contain a valid pivot, and dtype mismatches in empty zone maps.
- Speed: 0.38 s per ticker for 10 years, so about 3 minutes for 500 tickers. The brief's target was under 10 s for zone history.

### Findings on synthetic data (50 tickers × 10 years, pure random walk)

- 21.5 events per ticker per year. Reaction 50%, break 26%, expired 18%, timeout 5%, ambiguous 0.2%.
- **P(reaction | reaction or break) = 0.66 with no real S/R in the data.** The definitions favour reaction (1 ATR from the near edge, against crossing the whole zone plus 1 ATR). Absolute reaction rates are therefore meaningless; only Δ against same-width placebo zones counts, as the frozen Phase 0 metric requires. On this data the Phase 0 analyzer must find Δ ≈ 0 (no-signal test).
- `gap_through` never occurred. That's plausible for synthetic gaps, but check it on real data.
- The median zone width is 0.5 ATR: most zones are widened to the minimum, so pivots cluster tightly relative to ATR. Look at this on real data too.

### Not built yet

- The engine adapter (layers as a `ctx`-driven strategy) waits for M2's strategy loader.
- Next on the critical path: the placebo generator and the Phase 0 analyzer (Δ, balance checks, block bootstrap), with a no-signal test (random walk → Δ ≈ 0) and a planted-signal test.

## M1: core engine

### Decisions (beta, change by asking)

| # | Topic | Decision | Why |
|---|---|---|---|
| D1 | Order processing within a day | Dividends first, then exits and sells (by order id), then entries (by order id), then expiries | Sells free cash before buys; fixed order keeps runs deterministic |
| D2 | Cash check | At fill time, against the fill price plus costs. Buys that don't fit are rejected (`insufficient_cash`) | The fill price is only known then; cash can never go negative |
| D3 | Costs | Charged as separate cash amounts (commission, slippage); the fill price stays the traded price | Matches the trade simulator's net-return formula exactly |
| D4 | Bracket exits | Three child orders: stop (sell stop), target (sell limit), time exit. One fills, the others are cancelled (OCO) | Every exit appears in `orders.parquet` with a reason |
| D5 | Time exit on a missing bar | Session counting follows the calendar. If the ticker has no bar on session `max_hold`, the exit happens on its next bar: barriers checked first, else at the close | No fills without a bar; the trade can't stay open forever |
| D6 | Run end | Open positions and orders stay open; they appear in the final positions snapshot, not in `trades.parquet` | No invented exit price; same idea as Gowtham's `incomplete` |
| D7 | Market order with no next bar | Expires (`no_bar`) | Market orders fill or die at the next open |
| D8 | Lots | Each buy fill is a lot. A bracket's exit sells its own lot. A plain sell takes free lots first-in-first-out and is rejected if it would touch shares held by an active bracket. Cancelling a filled bracket frees its lot | Keeps each trade's R and exit reason exact |
| D9 | `open_orders` | Lists pending orders, excluding the exit legs of filled brackets | So `max_positions − positions − open_orders` counts each trade once |
| D10 | `net_return_pct` | A fraction (0.039 = +3.9%), the trade simulator's formula | Exact cross-check |
| D11 | Orders table | Written once at the end with final status; every other table is written in yearly chunks | Order status changes over time; Parquet can't update rows |
| D12 | Feed extras | The temporary feed adds optional `date`/`end` arguments that raise `LookAheadError` when past today | Lets the look-ahead test probe the guard; the engine itself doesn't use them |

### Status (2026-12-02): M1 done, all acceptance criteria pass

| Criterion | Result |
|---|---|
| Scripted-bar tests for every fill rule | 28 tests in `tests/engine/test_fill_rules.py` |
| Cross-check with Gowtham's simulator (≥ 50 scenarios) | 300 random scenarios, 241 with a completed trade, all exact matches (dates, prices, reason, R, net return); every type × outcome covered |
| Truncation test | Passes (`test_runner.py::test_truncation`) |
| Determinism test | Passes; a different seed gives different fills |
| Look-ahead test | Passes (`test_feed_temp.py`) |
| Batch run, synthetic 50 tickers × 10 years | Passes, about 6 s including data generation (`pytest -m slow`) |

Run the tests: `.\.venv\Scripts\python.exe -m pytest` (fast suite) or add `-m "slow or not slow"` for everything.

### Self-review findings

- **The cross-check was blind to one rule.** A mutation test (deliberately breaking the engine) showed that the 300 scenarios caught a broken gap rule but **not** a broken same-bar rule (stop and target in one bar), because random bars almost never span both barriers. Fixed by adding wide-range bars to 15% of scenario days. Both mutations are now caught (13 and 21 mismatches). Lesson: a cross-check that passes first time must be mutation-tested.
- The look-ahead test itself was wrong at first: it jumped two days ahead, and the feed's guard correctly refused. The test was fixed, not the guard.
- `journal.log(kind, ...)` collided with a field named `kind`; its first three arguments are now positional-only.
- Environment: C: has about 250 MB free, and Windows ran out of commit memory once ("paging file is too small") while loading pyarrow in a subprocess. It isn't a code problem, but real data and bigger runs need space on another drive.

### Open questions for the user (goal check after M1)

1. **Critical path.** Gate 1 (Phase 0, real vs. placebo zones) is an event-level analysis: it needs pivots → zones → events → placebo analyzer, and **none of M2–M5**. The live UI (M3–M4) doesn't move any gate forward. Proposal: build the strategy layers next as plain functions that both the Phase 0 analysis and the engine can call, and do the UI after.
2. **Phase 1 speed.** 200 random-K seeds × (about 500 tickers, real layers) could take hours with a day-by-day loop. A likely fix: compute the signals and trade outcomes once, then run only the cheap portfolio selection 200 times. Decide before Sprint 6.
3. **Same-day order processing (D1).** Sells are processed before buys, so cash freed by a stop-out can fund a buy at that day's open, which is slightly optimistic. The stricter alternative is to fund buys only from cash held at the previous close. Is the current rule OK?

## Gate 1 null check (2026-12-02, user-approved before any real data)

Gate 1 = the delta criterion (Δ ≥ 3 pp, CI lower bound > 0) **and** the null check: the same test on a day-shuffled copy of the data must give a CI that contains 0. `research/phase0_v1.py`: `run_phase0` runs both, `combine_gate` decides, and the report prints both lines and the combined verdict. Mutation test: 3 of 3 planted gate bugs caught.

## Phase 1: setups, controls, portfolio (2026-12-02)

Code: `layers/setups/setups_v1.py` (S1/S2 × E1/E2 signals), `research/phase1_v1.py` (trades, controls, edge, Gate 2, report, command line), `research/portfolio_v1.py` ($10k, K = 6, random-K over 200 seeds). Tests: `tests/layers/test_setups.py` (25), `tests/research/test_phase1.py`, `tests/research/test_portfolio.py`. Mutation test: 11 of 11 planted bugs caught. Run: `python -m research.phase1_v1 --bars <bars> --start <d> --end <d> --out <folder>`. About 50–75 s for 40 tickers × 8 years.

### Decisions (beta: the user's to confirm)

| # | Topic | Decision |
|---|---|---|
| Q1 | E1 window | From t0 (counted) to t0 + window − 1 (S1: 3 sessions, S2: 5). S2 also counts t0, like S1 |
| Q2 | Invalidation | Low ≤ L − 1 ATR_a, checked only after the activation day, and before the close check on the same day (a bar that invalidates can't also signal) |
| Q3 | E2 order life | Placed at the activation close. Ends at the close of the invalidation day, of t0 + window − 1 once touched, or of the expiry day if never touched. In the engine: time-in-force = the longest possible life, cancelled by the setup tracker |
| Q4 | Simulation | Every signal simulated once with Gowtham's `simulate_trade` at zero cost; costs applied afterwards with the simulator's formula. Exact, and lets one run report every cost level |
| Q5 | One per ticker | A signal while the ticker's previous trade or resting order is live is ignored; a signal on the exit day is allowed (the engine does the same: exits happen before the close) |
| Q6 | **Random control (affects what the FROZEN Gate 2 test means). Confirmed by the user 2026-12-03, before any real data. Now FROZEN** | `random_mode = "period"`: 10 market entries on the same ticker, anywhere in the test period but more than 10 sessions from the trade; same stop, target, hold and costs. See the finding below. The spec's ±10 sessions is kept as `"spec"`, and entries 1–10 sessions after the trade as `"forward"` |
| Q7 | Primary strategy | S1+S2 with E1. The other five variants are secondary; choosing the best of six after seeing results would be data mining |
| Q8 | Edge | Trade net return − mean net return of its matched randoms; mean with a block-bootstrap CI over 20-session blocks of the signal date. Trades with no complete random entry are dropped and counted |
| Q9 | Portfolio | Fills at the open: shares = min(1% × equity ÷ stop distance, equity ÷ K ÷ entry); a buy that doesn't fit the cash is rejected. Unfilled E2 orders hold a slot until they end. Sector cap applies only when sectors are given (none yet) |

### Finding: the spec's random control is biased (no real data seen)

On pure random walks (no S/R at all), matched randoms within ±10 sessions give S1/E1 an edge of about +0.23 to +0.39% and S2/E1 about −0.76 to −0.91% per trade, with CIs far from 0 on every seed. Randoms placed *before* the trade are conditioned on the future signal: before an S1 signal the price fell into support, before an S2 signal it rose. So the spec control would pass or fail strategies on noise.

Three controls compared, 5 bps, 40 tickers × 2,000 days, 4 null seeds (no S/R) and 3 planted seeds (95% of level crossings bounce). E1 variants:

| Control | Null CIs excluding 0 (of 12) | False Gate 2 passes on null | Planted S1/E1 edge (seeds 1, 2, 3) |
|---|---|---|---|
| spec (±10) | 12 of 12 (4 positive) | 0 (the placebo strategy is biased the same way) | +0.36, +0.34, +0.37 (all pass, mostly bias) |
| forward (+1..+10) | 3 (1 positive) | 1 | +0.09, +0.08, +0.08 (none pass) |
| period (> 10 away, beta default) | 3 (all negative) | 0 | +0.14, +0.12, +0.14 (all pass) |

Period is the choice: its errors on null data are on the conservative side, and it detects the planted signal that forward partly absorbs (forward randoms start right after the trade, still near the level). On planted data the primary S1+S2/E1 does **not** pass (about +0.05%, CI crossing 0): in the synthetic model levels hold 95% of the time, so S2 breakouts lose by construction and dilute S1. Real data may differ, but it shows that combining both setups can hide a working one; worth weighing before the primary strategy is frozen (open question 2). E2 edges are negative on every control because the fill-day rule (a stop counts on the fill day, a target doesn't) hurts E2 against market-entry randoms; that bias is conservative. The edge is almost cost-neutral, since the randoms pay the same costs; the 10 bps check mostly matters through the placebo comparison.

## M2–M5: loader, live UI, safeguards (2026-12-02)

- **M2** `engine/strategy_loader.py`: validates `STRATEGY`, `PARAMS`, `Strategy.on_bar`; rejects unknown overrides; fingerprints the strategy file plus every `layers/` and `strategies/` module it imports (followed transitively). Baselines run on the same clock and feed in their own slots and add equity columns. `strategies/`: buy-and-hold SPY, buy-and-hold universe, demo_v1/v2.
- **M3** `ui/session.py` + `ui/server.py`: a session steps the runner, keeps every day's frame so you can rewind, and logs to the registry as mode `live`. FastAPI on port 8000, WebSocket commands start/play/pause/step/speed/seek/subscribe.
- **M4** `ui/web/`: lightweight-charts 4.2.0 (pinned, unpkg), candles with zones (dotted step lines), entry/exit/trigger markers, stop and target lines, log-scale equity with baselines, drawdown, stats, activity. About 42 days/s at max speed with four charts.
- **M5** `engine/safeguards.py`: `configs/splits.yaml` (dates frozen 2026-12-03, see "Split dates frozen" below). The test split needs `final_evaluation` and can be used once per kind; every run, failed ones included, goes to `runs/registry.parquet`. Phase 0 and Phase 1 command lines use the same guard.
- Installed: fastapi, uvicorn, websockets, httpx (in `requirements.txt`).

## M6: S/R rules in the engine (2026-12-02)

- `layers/zones/stream_v1.py` and `layers/setups/tracker_v1.py` are one-bar-at-a-time forms of the batch layers. Tested equal day by day, bit for bit (the first ATR value uses the same numpy mean as `indicators.atr`).
- `strategies/sr_rules_v1.py`: per ticker zones → events → setups; E1 or E2 (param `entry`); K = 6 slots counting positions and resting orders; same-day signals taken in random order (`ctx.rng`); 1% risk, notional capped at equity ÷ K, sized at the signal close (the research portfolio sizes at the fill: a small, deliberate difference, since the engine can't know the fill price in advance). Draws event zones and marks activation, touch and resolution.
- Cross-check: with slots and cash never binding, the engine takes exactly the research trades (E1 and E2: same entry and exit dates, prices and reasons). 3 of 3 planted bugs caught.
- Smoke run on the 50-ticker synthetic data: 3,066 trades, 1,264 signals skipped for lack of a slot (random-walk data, so the returns mean nothing).
- Not built: the real feed (Gowtham's `engine/data/feed.py`) and the ML ranking layer (needs Gowtham's `ModelSet`).

## Open questions for the user (2026-12-02)

1. ~~Random control (Q6).~~ **Settled 2026-12-03:** the user approved "anywhere in the period, more than 10 sessions away" (before any real data). Part of the FROZEN Gate 2 criteria from now on.
2. Confirm the Phase 1 beta decisions Q1–Q9, especially the primary strategy (S1+S2/E1).
3. Split dates: set them once the real data's coverage is known.

## Ticker folder loader: the real data, as downloaded (2026-12-03)

The user's data is `C:/Users/aryac/Downloads/ticker_data/ticker_data` (6.25 GB): `daily/` (4,939 tickers, one Parquet file each, 2010-01 → 2026-07), `daily_features/` (1,523 tickers, ~100 indicators, dividend-adjusted prices: not for zones), `intraday_1h/` (300 tickers, 2023-07 → 2026-06: Phase 3), `crypto/` (out of scope), plus the user's own README, manifest and build script. The user asked to load the folder as-is, not convert it into `data/bars/`.

Code: `engine/ticker_folder.py` (outside `engine/data/`, which is Gowtham's). The feed (`DataFeed(path)`), the Phase 0/1 command lines (`--bars <folder>`) and the UI ("Data folder" field, or `configs/ticker_data.yaml`) all accept the folder directly. Tests: `tests/engine/test_ticker_folder.py` (15); 10 of 10 planted bugs caught. Report: `python -m engine.ticker_folder <folder>`.

### Cleaning rules (beta defaults, the user's to confirm)

| # | Rule | On the real data |
|---|---|---|
| T1 | Calendar = SPY's dates; rows off it dropped | 1,261 rows (mostly Dec 2009, before SPY starts) |
| T2 | Rows with a missing price dropped; rows with a price ≤ 0 dropped | 46,072 and 19 rows; 7 tickers have nothing usable (BF-B, CCEP, CWEN-A, ECHO, FDXF, FER, VGNT) |
| T3 | Unadjusted split: close moves ≥ 1.8× overnight while adj_close moves < ~20% → earlier OHLC × the jump, volume ÷ it | 37 splits in 37 tickers (e.g. GSAT's 1-for-15 in Feb 2025: 1.56 → 26.99 overnight in the raw OHLC) |
| T4 | High/low widened to include open and close | 778 rows |
| T5 | A hole of more than 20 sessions keeps only the part after it (reused symbols) | 69 tickers, 68,509 rows (ARM, BJ, BNY, APLD, ...) |
| T6 | close_tr = close × the dividend steps (0–15%) of adj_close/close, equal to close on the last day; other steps ignored; a step on the final adj_close value ignored | Final value ignored in 1,364 tickers (a source glitch on 2026-06-29 in 663 of them); CRWD's adj_close is a constant 4× its close (harmless, ignored) |
| T7 | Suggested research end = the date by which 95% of recently active tickers still have bars | 2026-06-09 (2,542 tickers end 06-10, 1,636 end 07-15) |

Result: 4,932 tickers, 14.58M rows, 2010-01-04 → 2026-07-15. Loads in ~52 s, ~1.4 GB working set in the engine. The last load is cached in memory until the files change.

### Findings

- **SPY has no adj_close**, so close_tr = close for SPY and the SPY baseline ignores dividends (~1.5%/yr). Same for ANSS and AZN.
- 118 overnight moves ≥ 1.8× remain on liquid days; the ones checked are real events (MLTX −90% 2025-09-29, NVAX 2016, March 2020).
- **The folder is not the S&P 500.** It holds every downloaded ticker: closed-end funds, penny stocks, and old OTC histories whose back-adjusted prices are absurd. A first live run of `sr_rules_v1` on the whole folder traded JOF, WIA, GCV, PALI (at $2.25M a share after reverse-split adjustment), CVM ($4,650), and lost 17% in two months. **A universe rule is needed before any research run** (open question below).
- Speed on the full folder: first day ~90 s (every ticker's zones built from history), then ~0.5 s per day in batch (2011–2017 ≈ 15 min); the live UI is slower (~0.3 days/s).

### Open question for the user

4. ~~Universe.~~ **Settled 2026-12-03: liquidity filter** (user decision, before any research run on real data; see the next section). Original question: the spec says S&P 500, but the folder has no membership or sector data. Options: (a) an S&P 500 membership list by date (survivorship-free, needs a source); (b) today's S&P 500 list (survivor universe, accepted for beta in the brief); (c) a point-in-time liquidity and price filter (e.g. 60-day median dollar volume ≥ $20M and close ≥ $5 as of the previous day), excluding funds. Until decided, research runs on this folder are not meaningful.

## Liquidity universe (user decision 2026-12-03)

Code: `layers/universe/liquidity_v1.py` (batch `eligible`, streaming `LiquidityTracker`, `universe_mask`, `filter_events`). Tests: `tests/layers/test_universe.py` (10, streaming = batch), `tests/research/test_universe_research.py` (2), `tests/engine/test_sr_rules.py` (engine = research with the filter, E1 and E2, including a ticker that enters the universe mid-run).

| # | Rule (beta defaults; the choice of a liquidity filter is the user's) |
|---|---|
| U1 | In the universe on day t if, as of t's close: median dollar volume (close × volume) of the last 60 sessions ≥ $20M, and close ≥ $5. Data up to t only |
| U2 | Fewer than 60 sessions of history: not in the universe. Missing volume counts as 0 |
| U3 | Excluded: SPY (the benchmark). No other ETF among ~70 common ones ever passes; small closed-end funds fail the $20M bar |
| U4 | An event counts only if its ticker is in the universe on the **activation day**: Phase 0 (real and placebo events), Phase 1 (signals come from those events) and `strategies/sr_rules_v1.py` alike. Matched random entries stay on the same ticker and aren't filtered |
| U5 | Phase 0's null check uses the real data's universe mask (same tickers, same days) on the shuffled prices |
| U6 | Command lines default to `--universe liquid`; `--universe all` turns it off. Inside the functions the default is off, so synthetic tests are unchanged |

On the real data: 2,292 tickers are ever in the universe; on a typical day about 590 in 2011, 790 in 2015, 1,070 in 2020 and 1,480 in 2025. The engine strategy computes zones and events for a ticker from its first liquid day (primed from its full history, equal to tracking it all along, tested): first day ~30 s, then ~0.26 s per day (2011: 642 tickers tracked). A first live run trades liquid names (AMZN, AMGN, ACN, CRM, …) at prices from $5 to $600.

Survivorship: the folder only holds tickers that were downloaded, so delisted names are mostly missing; accepted for beta (brief, section 10).

## Gowtham's ML pipeline and Studio pulled in (2026-12-03)

- Source: `origin/feature/ml-pipeline` (5826838) and `origin/feature/ml-studio` (b4e1b86), pushed 2026-12-04 00:33–00:51 UTC, not yet merged into `main`. Their files (`ml/`, `ml/studio/`, `tests/ml/`, `tests/fixtures/ml_runs/`, `configs/ml.template.yaml`) were **extracted as plain files** into this checkout (`git archive`), so no branch was switched or merged. Merged by hand: `requirements.txt` (scikit-learn, xgboost, lightgbm, optuna, matplotlib, joblib, python-multipart), `pytest.ini` (his two warning filters), `.gitignore` (`models/`, `ml_runs/`). Kept ours: `tests/__init__.py` (both empty).
- **Before merging his PRs into this branch, delete these extracted copies** (or commit them): git refuses to overwrite untracked files during a merge.
- Installed: scikit-learn 1.7.2, xgboost 3.2.0, lightgbm 4.7.0, optuna 5.1.0 (+ matplotlib, joblib, python-multipart).
- Tests: his 136 pass; combined suite 660 pass.
- Synthetic planted table (20,000 rows): `ml.check` ready, 7 windows (test 2014–2020); `ml.train` with defaults in ~6 min → gbt +0.891 R/trade, logistic +0.515, both 100th percentile of 200 random-K runs (random median +0.13). Matches his README. Run: `ml_runs/20261203-194753-7e2be0`, models: `models/20261203-194753-7e2be0`.
- Engine contract checked: `ModelSet.load(path).for_date(d)` refuses dates before the first model's train_end + embargo (LookupError), picks the newest earlier model otherwise; `score()` returns p_target, p_stop, p_timeout, ev_r.
- Studio: `.claude/launch.json` entry `ml-studio` (port 8001, real backend). Check, Money and Runs screens verified against the run.

### Gaps before ML on real data

1. **No real training table yet.** A feature builder must turn Phase 1's signals into his format: `signal_id, ticker, signal_date, entry_date, exit_date, setup, f_*, label (target/stop/timeout; our "time" = his "timeout"), r_realized (after costs), cost_r`.
2. ~~Locked test start~~ settled: `configs/ml.yaml` (a copy of his template) sets `data.locked_test_start: 2023-01-01`, matching the frozen splits.
3. The engine ranking layer (`layers/ranking/ml_ev_v1.py`, `strategies/sr_ml_v1.py`) can now be built against his real `ModelSet`.
4. His open contract question: `summary.feature_info` in the check report (the Studio reads the Parquet itself for now).

## Split dates frozen (user decision 2026-12-03, before any research result on real data)

| Split | Dates | Why |
|---|---|---|
| Warm-up | 2010-01-04 → 2010-12-31 | History only: ATR, pivots, 120-session zones and the 60-day liquidity filter need it. No run period may start here. |
| Development | 2011-01-01 → 2019-12-31 | 9 years; all tuning and Gate 1/2 development checks. |
| Validation | 2020-01-01 → 2022-12-31 | 3 years incl. the 2020 crash and the 2022 bear market. |
| Locked test | 2023-01-01 → 2026-06-09 | ~3.4 years; end = the loader's suggested end (T7). Once per analysis kind, with `--final-evaluation`. |

- `configs/splits.yaml`: `status: frozen`. FROZEN item (brief section 9): never change.
- `configs/ticker_data.yaml`: run 2011-01-03 → 2019-12-31, split development.
- `configs/ml.yaml` (new, copy of Gowtham's template; his template untouched): `locked_test_start: 2023-01-01`. His walk-forward test years then run through 2022: report 2020–2022 (validation) separately from 2011–2019.
- Seen before freezing: only the live UI demo through Feb 2014 (eyeballing, not a gate). No Phase 0/1 result on real data.
- Tests: the Phase 0 and Phase 1 CLI tests now pass their own test splits file (`--splits`), so no test depends on the frozen file. Full suite passes.


## Phase 0 on development, first real-data run (2026-12-03): GATE 1 FAILS

Run `89ea9fc1f56b` (registry), output `runs/phase0/dev_2011_2019_liquid/`. Activations 2011-01-03 → 2019-12-31, liquidity universe (1,322 tickers with events), propensity-decile stratification, 2,000 block-bootstrap draws (114 blocks of 20 sessions), 8 workers, ~8 minutes.

| | Real | Placebo |
|---|---|---|
| Events | 151,700 | 22,137 |
| Reaction / break | 70,959 / 43,357 | 10,245 / 5,811 |
| P(reaction before break) | 0.621 | 0.638 |

- **Δ = −2.17 pp, 95% CI [−3.73, −0.61]** (unstratified −1.74; timeouts as no reaction −1.89). The delta criterion fails: real zones bounce *less* often than placebo zones, and the CI excludes 0 on the negative side.
- **Null check OK:** day-shuffled data Δ −0.19 pp, CI [−1.09, +0.76]. The test is not biased by construction, so the negative result is about the data.
- By side: support −0.86 pp, resistance −3.30 pp. By pivot count: 2 → −2.14, 3 → −1.37, 4+ → −3.20. By freshness: ≤20 → −2.84, 21–60 → −2.13, >60 → +0.38. Descriptive only.
- **Caveat:** balance after stratification is still above 0.1 on pos_in_range (+0.21), dist_high_atr (−0.20), dist_low_atr (+0.12); placebo n is 7× smaller than real (twins near real zones are rejected). Residual imbalance can bias Δ either way; it does not turn −2.2 pp into +3 pp without a large effect.
- Spec rule (section 5): revise zone and event rules; don't move on. Validation was **not** run (it is only for confirming a development pass) and must not be used to look for a fix.
- Code change for speed only: `run_universe` skips tickers never in the universe and takes `workers` (parallel processes); test `test_phase0_skip_and_workers_change_nothing` shows identical events.

### Diagnosis of the Gate 1 failure (2026-12-03, development events only; descriptive, not a gate)

Scripts: `research/diagnostics/phase0_diag.py` (output `runs/phase0/dev_2011_2019_liquid/diagnostics.txt`), `phase0_diag_inside.py`, `phase0_diag_room.py` (500-ticker sample). Many slices were looked at: treat every subgroup number as a hypothesis, never as evidence.

1. **Balancing doesn't rescue it; better balance makes Δ more negative.** Linear propensity at 10/20/50 strata: −2.2 pp, with pos_in_range still off by +0.21. A boosted propensity model balances every feature within 0.05 and gives **−4.0 to −4.3 pp**. An outcome model (P(reaction | features) fit on placebos, applied to real events) gives −2.7 pp [−4.1, −1.5] boosted and −2.4 [−3.7, −1.1] logistic. Restricted to common support: −2.6. The residual imbalance was hiding a *larger* negative gap, not a positive one.
2. **Activations with the close inside the zone are the worst slice.** They are 20% of real eligible events vs 15% of placebo ones; P(reaction) is 0.52 vs 0.58 placebo inside (−5.0 pp stratified). Outside the zone, real ≈ placebo in raw terms (−0.2 to −0.8 pp by distance bucket), −2.3 pp after stratifying by side, distance, width and range position.
3. **Resistance is where real zones differ most:** −3.6 pp (support −1.9). Resistance zones made of swing highs: −4.3 pp. Price breaks through real recent highs more often than through random levels with the same features: a momentum/breakout pattern, the opposite of the bounce hypothesis.
4. **Neighbouring zones are not the explanation.** 47% of real events have another real zone within 1 ATR on the reaction side (placebos: 0%, by construction). Real P(reaction) rises only slightly with room (0.616 → 0.646). Real events with more than 1 ATR of clear room on both sides: Δ −1.4 pp (support −0.4, resistance −2.9).
5. **No slice comes near +3 pp.** The best are wide zones (≥ 0.75 ATR, +0.1), activations 0.25–0.5 ATR outside the zone (+0.7) and flipped highs-as-support (−0.7). 8 of 9 years are negative (2015 is −0.1).
6. Selection differs (placebos: 3 events per ticker-year vs 19; 42% support vs 51%; fewer same-day touches, 31% vs 38%), but stratification and the outcome model control for the measured features.

**Reading:** under the frozen metric the zones fail cleanly; it isn't a balancing artifact or a placebo-design artifact. The zones are not pure noise either: Δ is reliably *negative*, so real swing-high/low clusters are where price breaks through more often than at random levels, mostly at resistance and when price is already inside the zone. The frozen Phase 0 metric only rewards bounces, and the spec says revise zone/event rules. Any revision must be decided by the user, written down before the rerun, run on development and confirmed on validation. Choosing it from the slices above is a forking-paths risk, so prefer changes with a market rationale over the best-looking slice.

## Overnight factor search (started 2026-12-03, user asleep; rules written before the first run)

The user asked for an unattended search over "hundreds and thousands" of combinations, saving only promising results. To keep it honest:

- **Development data only.** Bars cut at 2019-12-31. Validation (2020–2022) and test are never read.
- **Screen set:** 600 random liquid tickers (seed 0). **Confirm set:** all other tickers liquid in 2011–2019, never used in screening. Stored in `runs/search/ticker_sets.json`.
- **Metric:** the frozen Phase 0 Δ (propensity strata, block bootstrap), computed separately on **search** activations 2011–2016 and **holdout** 2017–2019. Resolution rules (1 ATR, 10 sessions) are not searched: they define the metric.
- **Search space** (`research/search/runner.py`): zone sources pivots (generalised v1, with volume-confirmed pivots and minimum span), Donchian, Fibonacci, volume profile, prior-period highs/lows, round numbers, SMAs, confluence of 2–3 sources; event arming/activation/touch parameters; event filters (outside-zone activation, relative volume on activation day ≥ 1.5 or ≤ 0.8, support only). Outside-only and RV filters are applied after the event machine (an approximation of a true rule change).
- **Logging:** every variant is one row in `runs/search/log.csv`, failures included. The number of variants tried is part of every result.
- **Promising:** Δ search ≥ +2.0 pp and Δ holdout ≥ +1.0 pp, with ≥ 300 / 150 placebo events. Only these get a chart card in `runs/search/promising/`.
- **Confirm:** promising variants rerun on the confirm set, full development, plus the day-shuffled null. **Candidate** = Gate 1 rule holds there (Δ ≥ 3 pp, CI low > 0, null CI contains 0). A candidate is a hypothesis for the owner, not a pass: with thousands of variants, luck is expected, and validation is the real test.
- **Dashboard:** `runs/search/dashboard.png` (all variants, Δ search vs holdout, by source, top list, confirmations).
- Speed-up done first: placebo twin draws cached by zone_id (`layers/placebo/placebo_v1._draw`), 5× faster, identical results (tests pass).

### 2026-12-04 Overnight search, round r1_sweep (one factor at a time, screen set, development only)
- 952 variants (source × parameter × filter) logged in `runs/search/log.csv`; 30 met the promising rule.
- **Search-tool change (not a frozen item):** variants whose worst standardized difference after stratification is > 0.15 are no longer sent to confirmation. Their Δ compares unlike real and placebo events, so it is not evidence either way. This hit most SMA, Donchian-100, weekly/monthly period and pivot-lookback-500 "winners", for example Donchian highs, support side: Δ +11 / +13 pp, but balance 0.30. SMA zones swing from +24 to −19 pp between search and holdout: their placebos are not comparable to moving lines.
- **Round-number levels** remain the only source that is positive, well balanced (SMD < 0.01) and stable across parameters. They are positive only with a volume filter (relative volume high on the activation day): about +2.5 pp in search and +1.2 to +2.2 pp in holdout, which is below the 3 pp gate on the screen set.
- Duplicates (defaults written out explicitly) are confirmed once.
- 11 variants are queued for confirmation on unseen tickers plus the null check (`runs/search/confirm.csv`), followed by the random, confluence and evolve rounds.

### 2026-12-04 Overnight search: result (development data only; validation and test untouched)
- **Volume:** 5,912 variants screened (rounds r0–r4: sweep, 3,280 random, 960 confluence, 656 evolve), 370 promising, 113 confirmed on unseen tickers plus the null check, 10 given 5 extra shuffled nulls (`runs/search/nullk.csv`). Overview: `runs/search/dashboard.png`.
- **Headline: no zone source carries a robust bounce edge.** Across the 2,683 well-balanced variants with enough events, the mean Δ is −0.8 pp in search (2011–16) and −0.4 pp in holdout (2017–19). **The correlation between a variant's search Δ and its holdout Δ is 0.06**: doing well in search barely predicts holdout, so the search mostly selects noise. 6% of variants have Δ search ≥ 3 pp, about what noise gives.
- **Confirmation:** 4 of 113 met the Gate 1 rule on unseen tickers (3 Fibonacci 0.618, 1 volume profile). About 5 would pass by chance.
- **Extra nulls:** the Fibonacci 0.618 candidates (+6.3 to +6.7 pp) have shuffled-data nulls averaging +3 pp with an SD of about 4 pp (z ≈ 0.85), so they are not distinguishable from chance. The narrow Fibonacci zone construction itself produces positive Δ on noise.
- **Two leads survived the extra nulls:** volume profile `2cdd8c385b` (excess +3.1 pp over the null mean, z 3.0) and Fibonacci 0.382/0.5/0.618 `5667feceef` (excess +2.2 pp, z 3.8). **Neither is stable across neighbouring settings:** the Fibonacci lead with default event settings gives −3.4 pp holdout on the screen set, and the volume-profile lead turns negative when the bin size or width bounds change. Treat both as noise until shown otherwise.
- **Consistent descriptive patterns (not gate results):**
  - Round-number levels are the only source with a small positive mean that keeps the same sign in search and holdout. They help only with high relative volume on the activation day (about +2 pp, below the gate).
  - High-volume activation (`rvhi`) appears in most of the better variants across sources.
- **Search-tool lessons:**
  - Moving-line sources (SMA, Donchian) give badly balanced placebo comparisons; their large Δs are not evidence.
  - A single shuffled null is not enough for sources whose null is biased: use several seeds and report the excess over the null mean.
  - Stop blind parameter search here: more variants mainly add false positives.
- **Recommendation for the owner:**
  1. Accept that, on this data and these definitions, zones (any source tried) are not bounce points.
  2. Test the reverse hypothesis, already suggested by the diagnosis (zones as breakout points), as a new pre-registered H-card on development data.
  3. Or move the S/R idea into features for the meta-labeler, judged by Gate 2/3 rather than Gate 1. That is a strategy decision, not one for the search.

### 2026-12-04 PRE-REGISTRATION H-BREAK-1: "zones are breakout points" (owner decision; written before any trade result)
- **Why:** Phase 0 development failed because real zones break *more* often than placebos (Δ −2.17 pp; inside-zone activations −5 pp; resistance tests −3.6 pp). That is where the idea comes from, so the zone-level break rate on development is **not** evidence for it; it is reported only as context. The test has to be on something not yet looked at: the **trades**.
- **Order:** section 5 says Phase 1 waits for Gate 1. The owner decided to test the breakout reading directly with the Phase 1 machinery. This is logged as a departure from the phase order; Gate 1 (bounce) stays FAILED and is not re-scored.
- **Primary strategy:** **S2/E1**, the resistance breakout. A resistance test, then the first close above U within 5 sessions of t0, then buy at the next open. It uses the unchanged v1 rules: zones, events, stop −1 ATR_a, target +2 ATR_a, 5-session time exit, 5 bps costs, one position per ticker, and the liquidity universe.
- **Secondary (reported, not decisive):** S2/E2 (buy stop at U). The S1 variants are reported by the same run, but they are not part of this hypothesis.
- **Data:** development, signals 2011-01-01 → 2019-12-31. Validation stays untouched.
- **Pass rule:** the FROZEN Gate 2 criteria, unchanged.
  - Mean edge over matched random entries ("period" control) > 0 with the 95% block-bootstrap CI lower bound > 0 at 5 bps.
  - Edge ≥ 0 at 10 bps.
  - The real S2/E1 edge beats the placebo-strategy edge.
- **Afterwards:** if development passes, confirmation on validation (2020–2022) runs only with the owner's approval. If development fails, H-BREAK-1 is rejected as written. No parameter changes after seeing the result: tuning a failed S2 on development would be a new hypothesis.
- Command: `python -m research.phase1_v1 --bars <ticker_data> --start 2011-01-01 --end 2019-12-31 --out runs/phase1/hbreak1_dev --workers 12 --notes "H-BREAK-1 primary S2/E1"`.

### 2026-12-04 RESULT H-BREAK-1 (development 2011–2019): REJECTED
- Run `runs/phase1/hbreak1_dev/` (report.txt, edges.png), logged in the trial registry. 25,769 S2/E1 trades with 10 matched random entries each.
- **Primary S2/E1:** edge vs random −0.108% per trade, 95% CI [−0.250%, +0.029%]. The CI is not above 0 and the edge is below 0 at 10 bps, so it fails Gate 2. It does beat the placebo strategy (−0.247%), which is the only check that passes.
- **S2/E2 (buy stop at U):** −0.49% [−0.61, −0.37], clearly worse than random. Buying as price pushes through the zone loses about 0.5% per trade over 5 sessions compared with a random entry.
- **Same run, the other variants:** S1/E1 −0.03%, S1/E2 −0.03%, S1+S2/E1 −0.06%, S1+S2/E2 −0.19%. None passes. The S1 variants lose to their own placebo strategy.
- **Reading (descriptive):**
  - Real zones break more often than placebos, and breakouts at real zones lose less than at placebo levels. But no long breakout entry beats a random entry at the 5-session horizon.
  - The E2 result points to short-term reversal after a push through a level.
  - "Breaks more often" is information about zones, not a tradable long edge under v1 exits.
- As pre-registered: no tuning of S2 on development. Validation stays untouched.
- **Owner decision next:**
  - (a) S/R as meta-labeler features only, judged by Gates 2–3. This needs a base signal set with positive edge, which v1 setups don't provide.
  - (b) A new, separately pre-registered hypothesis, for example the post-breakout reversal, a longer horizon, or Phase 3 intraday entries (section 5 names intraday as the response to a daily Phase 1 failure).
  - (c) Pause the S/R line.

### 2026-12-04 Phase 3 blocked on data; sourcing older intraday bars (owner decision: "source older data")
- The only intraday data (`intraday_1h/`, 300 tickers, 2023-07-18 → 2026-06-12) lies inside the frozen locked test, so it is unusable for research.
- Options and recommendation: `docs/intraday_data_options.pdf`.
  1. Test MarketParquet's free sample (1-hour bars, 2000–2026, delisted included, $79 one-time) with a validator against our daily bars. The owner buys it if it passes and the licence allows keeping the files.
  2. Fallbacks: FirstRate (ask for the price), Massive Advanced for one month ($199) if downloads may be kept, Kibot ($3,000).
  3. Free Alpaca SIP from 2016 as a cross-check.
- Gowtham's task (same PDF, section 4): converter, validator, loader and manifest in `engine/data/intraday/`, with a **hard cut of every bar from 2023-01-01 on**, so locked-test intraday prices never reach research folders.
- Purchases and sign-ups are the owner's. No Phase 3 result exists yet. The hypothesis is pre-registered once the data passes validation.
