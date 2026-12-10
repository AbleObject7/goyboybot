# Project Specification — Event-Driven ML Trading System

**Version:** 0.3 — design working draft  
**Date:** November 30, 2026  
**Status:** Planning and research; implementation not authorized  
**Companion file:** `context.md`

> This specification consolidates the design discussions to date. It is not a validated trading strategy or a finalized implementation contract. Architectural agreements, working proposals, and unresolved decisions are distinguished throughout. No code, model training, backtesting, or live execution has been completed.

## 1. Project objective

Develop a machine learning–assisted quantitative equity trading research system that:

1. Scans a universe of stocks for potentially meaningful interactions with support and resistance zones using volatility, volume, structural proximity, and other contextual features.
2. Maintains a dynamic, prioritized watchlist of developing opportunities.
3. Runs inference using previously trained ML models to estimate conditional outcome probabilities, potential reward, risk, and expected value.
4. Waits for qualifying entry conditions, rather than immediately trading every detected opportunity.
5. Monitors qualifying positions and generates exit or invalidation alerts.
6. Logs predictions, rejected opportunities, simulated execution, and realized outcomes for rigorous evaluation and subsequent model improvement.

The central research question is:

**Can machine learning identify which technical trading setups offer positive expected value under specific market conditions, and improve on an otherwise identical rule-based strategy after costs and risk?**

This is not an exact-price prediction project, nor is its primary objective next-day directional accuracy. The system is intended to predict economically meaningful outcomes conditional on identifiable market events.

## 2. Decision status

| Status | Meaning |
|---|---|
| Agreed | Explicitly selected by the user during discussion. |
| Working design | Proposed architecture or research principle carried forward in the discussion; subject to revision. |
| Provisional | Illustrative numerical setting, model choice, or technical approach requiring validation. |
| Open | Not yet selected or designed in sufficient detail. |

| Decision | Status |
|---|---|
| Hybrid, multi-timeframe trading (Option C) | Agreed |
| Direction-agnostic opportunity detection | Agreed |
| Separate scanner, predictive engine, and execution engine | Working design |
| Deterministic scanner and ML-based outcome evaluation | Working design |
| Dynamic watchlist and event lifecycle | Working design |
| Expected value rather than raw win probability as ranking objective | Working design |
| Rule-based risk controls and initially rule-based exits | Working design |
| Alerts and paper trading before any live execution | Working design |
| Initial long-only execution, while modeling both directional outcomes | Provisional |
| Pooled ML model, initially testing tree-based classifiers | Provisional |
| Scanner weights, activation thresholds, timeframes, and holding periods | Provisional |
| Support/resistance algorithm | Open — next design iteration |
| Market data provider, deployment, costs, capital and risk limits | Open |

## 3. Trading philosophy

### 3.1 Hybrid multi-timeframe approach

Use higher timeframes to establish market structure and lower timeframes to identify actionable entries. Positions may be intraday or extend across trading sessions, depending on the evaluated setup and exit policy. Do not force every opportunity into a next-day return prediction.

| Timeframe | Proposed responsibility |
|---|---|
| Weekly | Major structural support and resistance zones, long-term trend. |
| Daily | Opportunity detection, structural proximity, historical volatility, volume and market context. |
| 1 hour | Setup development: consolidation, momentum shifts, breakouts and retests. |
| 15 minutes | Entry confirmation: closed-candle patterns, rejection, reclaim and volume confirmation. |
| 5 minutes | Position monitoring and developing price action. |

The timeframe choices are starting hypotheses. Weekly/daily information must be based on data available at the decision timestamp; an unfinished higher-timeframe candle must not be treated as a completed candle.

### 3.2 Direction-agnostic approach

The scanner does not classify a stock as a buy merely because it is near support, or as a sell merely because it is near resistance. Its job is to find meaningful interactions worth evaluating.

Candidate outcomes:

| Encountered zone | Upward outcome | Downward outcome |
|---|---|---|
| Support | Bounce/reversal | Breakdown |
| Resistance | Breakout | Rejection/reversal |

An additional outcome is inconclusive movement: neither direction develops sufficiently within the defined observation window. A failed breakout or liquidity sweep is a path-dependent setup in which price briefly crosses a zone and subsequently reclaims it.

Modeling bearish outcomes does not require short-selling. A proposed initial long-only paper-trading strategy can use bearish predictions to avoid or invalidate long trades. Short execution is an unresolved extension.

## 4. End-to-end architecture

```mermaid
flowchart TD
    A[Market data and historical context] --> B[Structural zone detection]
    A --> C[Engine 1: Opportunity scanner]
    B --> C
    C --> D[Dynamic ranked watchlist]
    D --> E[Engine 2: Predictive ML inference]
    E --> F[Engine 3: Entry and risk gates]
    F -->|Not ready| D
    F -->|Invalidated or expired| I[Event and outcome log]
    F -->|Qualified| G[Entry alert / paper position]
    G --> H[Position and exit monitoring]
    H --> I
    D --> I
    E --> I
    I --> J[Historical evaluation and model development]
    J --> E
```

### Engine 1 — Opportunity detection

- Apply universe eligibility, liquidity, data quality and structural proximity gates.
- Compute direction-neutral measures of event significance.
- Rank eligible candidates by scanner score and maintain passive/active watchlists.
- Record all candidate events, including candidates that are filtered out where sufficient data is available.

### Engine 2 — Predictive intelligence

- Evaluate selected stock-zone interactions using a model trained on historical events.
- Estimate directional/setup outcomes and probabilities of economically defined trade outcomes.
- Estimate expected value, uncertainty and candidate trade scenarios.
- Re-evaluate when relevant new information becomes available, especially at entry confirmation.

The scanner triggers **inference, not training**. Model fitting and recalibration occur separately on historical data using controlled time splits.

### Engine 3 — Execution intelligence

- Monitor developing candidates and wait for a confirmed, risk-qualified entry.
- Apply deterministic risk constraints and initially deterministic exit policies.
- Generate entry, exit, expiration and invalidation alerts.
- Monitor paper positions and record the full trade lifecycle.

Working allocation of responsibility:

| Decision | Owner |
|---|---|
| Stock selection and event detection | Rules and mathematical scoring |
| Setup identification | Rules identify candidate interactions; ML evaluates possible outcomes |
| Outcome prediction | ML |
| Entry timing | Rule-based confirmation plus ML rescore |
| Exit timing | Rules initially; ML-assisted exits may be researched later |
| Risk management | Deterministic controls |

## 5. Stock universe and scanning cadence

### 5.1 Proposed universe

Start with approximately 100–500 liquid US equities. A universe of 500 was used in architecture examples, not selected as a fixed requirement. Broad-market ETFs such as SPY and QQQ may serve as benchmarks or contextual inputs; whether they are tradable candidates remains open.

Eligibility filters should consider minimum dollar volume, spreads where data is available, data completeness, valid structural zones, and corporate actions. Exact eligibility thresholds and historical membership rules are not yet defined. Historical universe construction must avoid survivorship bias.

### 5.2 Two-tier watchlist

| Stage | Illustrative size | Function |
|---|---:|---|
| Eligible universe | 500 | Broad scanning after eligibility filters. |
| Passive watchlist | 50 | Stocks approaching meaningful zones. |
| Active watchlist | 10–15 | More frequent monitoring and ML inference. |
| Qualified entries | 0–3 | Confirmed setups that satisfy economic and risk requirements. |

These counts are illustrative, not caps or quotas. Zero trades is an acceptable result. Watchlist promotion, demotion, expiry and reactivation thresholds remain to be designed.

| Process | Proposed frequency |
|---|---|
| Weekly structural analysis | Once per week, after relevant bars are complete |
| Daily zone updates | After market close |
| Broad market scan | Every 15 minutes |
| Active watchlist monitoring | Every 5 minutes |
| ML inference | On initial detection, material changes and final entry evaluation |
| Entry confirmation | After relevant candle closes |
| Exit monitoring | Continuous or frequent price updates, subject to data availability |
| Model retraining | Periodic walk-forward schedule; quarterly rolling retraining was one example |

The exact session schedule, premarket/after-hours handling, timestamp convention and definition of a material change are open. Use consistent exchange-session timestamps in research and production simulation.

## 6. Mathematical scanner design

### 6.1 Structural proximity

For current price `P`, a zone `[L, U]` and positive 14-day ATR:

```text
dist(P, [L, U]) = max(L - P, 0, P - U)
D = dist(P, [L, U]) / ATR_14
```

Distance is zero within the zone. ATR normalization makes price proximity comparable across securities with different volatility and nominal prices.

**Initial activation hypothesis:** `D <= 0.75` ATR. This is not an optimized threshold.

Preserve the zone type, approach side, signed distance, and distances to nearby opposing levels for the predictive engine. The scanner's opportunity ranking should not implicitly favor bullish setups.

### 6.2 Volatility dynamics

Use daily ATR as a measure of price movement magnitude, and include both relative volatility and changes in volatility.

```text
ATR_pct = ATR_14 / P
V_R = ATR_5 / ATR_20
```

Historical realized-volatility or ATR percentiles are additional proposed features.

| V_R | Initial interpretation |
|---|---|
| < 0.7 | Compression |
| 0.7–1.3 | Normal |
| > 1.3–2.0 | Expansion |
| > 2.0 | Extreme |

Boundary conventions above are illustrative; exact binning is not finalized. Both compression and expansion should be eligible for detection. Extreme volatility may indicate excessive execution risk rather than higher opportunity quality. Volatility scoring should therefore not automatically increase monotonically with volatility.

### 6.3 Relative volume

```text
RVOL(t) = current cumulative session volume through time t
          / historical mean cumulative session volume through the same time t
```

Intraday volume must be compared with comparable historical times of day, not full-session averages. A 20-session reference window is a candidate based on the original feature guide, not a selected intraday setting.

Additional candidates: volume acceleration, change in volume, compression-period volume decline, and volume during a zone interaction. OHLCV volume is not direct evidence of institutional buying or selling.

### 6.4 Zone quality

Proposed structural measurements:

| Feature | Meaning |
|---|---|
| Touch count | Number of distinct historical interactions, not number of bars inside a zone. |
| Freshness | Time elapsed since last interaction. |
| Departure strength | Magnitude of historical movement away from the zone in ATR units. |
| Historical rejection rate | Fraction of completed prior interactions satisfying a defined rejection criterion. |
| Timeframe | Weekly, daily, or hourly source. |
| Confluence | Overlap of separately identified structural levels. |
| Width | Zone width normalized by ATR. |
| Age | Time since formation or confirmation. |

The idea that repeated touches weaken levels is a testable hypothesis, not a rule to assume. Define departures and rejection outcomes using only information known by the current decision time.

### 6.5 Approach dynamics

For a lookback of `k` bars and ATR measured in compatible price units:

```text
v(t) = [P(t) - P(t-k)] / [k * ATR]
a(t) = [v(t) - v(t-k)] / k
```

These represent normalized price velocity per bar and change in velocity per bar. Also consider rate of change in distance to the zone so that a rapid downward approach to support and a rapid upward approach to resistance can be compared without assigning a direction preference. Lookback and smoothing rules are open.

### 6.6 Relative strength

```text
RS_sector = return_stock - return_sector
RS_market = return_stock - return_market
```

Use consistent horizons and available timestamps. Relative strength direction is useful to the prediction model. If included in a direction-neutral scanner, score the magnitude or another explicitly neutral measure rather than automatically rewarding positive relative strength. The exact transformation remains open.

### 6.7 Opportunity ranking

```text
OpportunityScore = 100 * sum(w_i * x_i)
0 <= x_i <= 1; sum(w_i) = 1
```

Latest proposed scanner weights (superseding the earlier illustrative weighting mix for purposes of this draft):

| Component | Weight |
|---|---:|
| Support/resistance proximity | 30% |
| Zone quality | 20% |
| Volatility dynamics | 15% |
| Relative volume | 15% |
| Approach dynamics | 10% |
| Relative strength | 10% |
| **Total** | **100%** |

Illustrative watchlist score bands from the discussion: below 60 not selected; 60 to below 75 watch; 75 or more priority watch. Hard liquidity, valid-data and proximity gates take precedence over score bands.

Exact functions mapping the raw features to `[0, 1]` have **not** been defined. These weights and thresholds are experimental baselines, not learned probabilities or proven parameters. Risk/reward and market context were included in an earlier score proposal; the latest six-component scanner separates these into downstream economic qualification and predictive context. Test whether including them in the scanner adds value rather than silently fixing them as requirements.

Optimize the scanner independently of the ML model using event coverage, event quality, alert burden and missed-opportunity analysis. Keep rejected candidates or a broader reference sample so recall can be estimated.

## 7. Algorithmic support and resistance — pending design

Treat support/resistance as price **zones**, not exact lines. The reference guide motivates zones through price memory, liquidity and market behavior, but historical OHLCV cannot prove the presence or intent of resting institutional orders.

Candidate techniques discussed:

| Method | Purpose | Relative complexity |
|---|---|---|
| Swing-point detection | Find historical local highs/lows. | Low |
| Price clustering | Group nearby turning points into zones. | Medium |
| Volume profile | Find price ranges with concentrated executed volume. | Medium |
| Kernel density estimation (KDE) | Estimate density of historical turning-point prices. | High |
| Order book analysis | Measure observable resting liquidity when suitable data is available. | High |

Current preferred research direction: combine **confirmed swing points, ATR-normalized price clustering, and possibly KDE** to construct an evolving map of structural levels. This is a proposal, not a finalized algorithm. KDE density is a measure of concentration, not itself a calibrated probability of reversal.

Possible zone categories from the source guide: horizontal swing zones, polarity/role-reversal zones, round-number levels, and dynamic levels such as moving averages and VWAP. Higher-timeframe and overlapping levels are candidate features, not guaranteed predictors.

Still to design: pivot window and confirmation lag; clustering method and bandwidth; zone width; lookback and recency weighting; multi-timeframe overlap; touch definition and cooldown; zone merging, splitting, decay, invalidation and role reversal; treatment of gaps, corporate actions and new highs/lows. Any historical zone must have a creation/confirmation timestamp and be reconstructed as it existed at each decision point. No future pivots may be used in earlier simulations.

## 8. Predictive ML engine

### 8.1 Model families

Start with a pooled model trained on historical events across eligible stocks. Include event type/zone context as features. Avoid fitting a new model to each ticker whenever it enters the watchlist.

- Logistic regression: interpretable baseline.
- Random Forest: candidate from the original project blueprint.
- XGBoost: proposed primary nonlinear tree-based candidate.
- Specialized setup or regime models: later experiments only when event counts justify them.
- Deep learning: not selected for the initial design.

Original blueprint examples of shallow trees (depth 4–5) and Random Forest minimum leaf size 25 are starting regularization ideas, not tuned parameters. No model architecture or hyperparameters are finalized. Feature importance is an interpretability aid, not evidence of causation.

### 8.2 Prediction inputs

In addition to scanner and zone features, candidates include:

| Feature group | Candidate features |
|---|---|
| Momentum | 1-, 3-, 5-, 10-day returns, lower-timeframe returns, relative strength. |
| Candlestick anatomy | Normalized body, upper/lower wick fractions, range and rejection/reclaim indicators. |
| Trend | Distance to SMA 10, SMA 50, EMA 20; weekly/daily/hourly trend context. |
| Volatility | ATR percentage, high-low range percentage, volatility ratios and percentiles. |
| Volume | Relative volume, 20-day daily volume ratio, volume change and acceleration. |
| Structure | Zone proximity, quality, age, width, touch count, approach direction, room to next zone. |
| Market context | SPY/QQQ returns, sector returns, breadth, VIX, realized volatility. |
| Calendar/event context | Day of week, time of session, scheduled earnings and macroeconomic releases. |

These are a feature candidate inventory, not a requirement to use every variable. Prefer normalized, comparable features and test their marginal contribution. Any macroeconomic series must use point-in-time release data where revisions matter.

### 8.3 Distinguish structural outcomes from trade outcomes

Two related prediction questions were discussed:

1. **Structural:** will price bounce, reject, break through, break down, or remain inconclusive around a particular zone?
2. **Economic:** for a specified entry, direction, target, stop and time horizon, will a target be reached before a stop, and what return can be expected?

They are not identical labels. A breakout can occur without reaching a feasible trade target. A temporary breakout can become a failed breakout. The design of a joint model versus separate heads/models, and exact structural-event labeling definitions, remain open. Do not use hindsight-defined setup types as entry-time features.

### 8.4 Triple-barrier labeling

Proposed primary economic target: classify a defined trade opportunity by the first barrier reached after a simulated feasible entry.

| Label | Meaning |
|---:|---|
| +1 | Profit target reached before stop and expiration. |
| -1 | Stop-loss reached before target and expiration. |
| 0 | Neither price barrier reached before time expiration. |

For a long scenario, the target is above entry and stop below entry; reverse for a short scenario if tested. Proposed barriers may be based on structural zones and ATR buffers rather than fixed percentage changes. At time expiration record the actual realized exit return, not an assumed zero return.

Illustrative example only: $100 entry, $104 target, $98 stop, five-session expiration. The 2:1 payoff is not a universal barrier rule.

The observation timestamp, actual feasible entry timestamp, barrier definition and holding period must align. If both price barriers fall within the same OHLC bar, use sufficiently granular data or explicitly conservative/ambiguous handling; never assume a favorable order without evidence. Stops may fill worse than specified due to gaps or spreads.

Initial watchlist forecasts and final entry-time forecasts need clearly defined respective targets. A prediction conditional on a confirmed entry must not be represented as an unconditional watchlist-event probability. Training data must reproduce the same information and selection process used at inference time.

### 8.5 Prediction horizons

The first experiment should use a fixed horizon and fixed exit policy before researching adaptive exits. A 1–5 trading-day hold and a five-session maximum were proposed, not confirmed.

Later candidate horizons: 1 hour, 4 hours, 1 trading day, 3 trading days and 5 trading days. For consistent entry/target/stop definitions, cumulative target-before-stop probability should not decrease solely because a longer expiration window is allowed.

Additional potential outputs: expected time to target, maximum favorable excursion (MFE), maximum adverse excursion (MAE), expected return by horizon, and uncertainty. Adaptive exit policies are a future experiment, not initial requirements.

### 8.6 Probability calibration and expected value

Classifier probabilities must be calibrated on chronological validation data and assessed out of sample. A score of 70 is not automatically a 70% probability of a successful trade.

Simplified two-outcome expected return:

```text
EV = P(win) * average_win - P(loss) * average_loss - cost
```

For triple-barrier outcomes:

```text
EV = p_target * E[R | target]
   + p_stop * E[R | stop]
   + p_timeout * E[R | timeout]
   - expected_cost
```

`R` is signed return and probabilities sum to one. Use expected realized outcomes including gap/slippage effects where appropriate; avoid double-counting costs if returns are already net. Compare candidate trades using net expected value, risk, exposure and capacity rather than probability alone.

For a simplified binary fixed-payoff trade, the break-even win probability is `(loss + cost) / (win + loss)`. This relationship does not directly apply to timeout outcomes or variable realized payoffs.

## 9. Market regime and external context

The predictive engine should evaluate stock behavior in the context of broader market, sector and macroeconomic conditions. Start with simple observable indicators and test whether regime features actually improve generalization. A Hidden Markov Model (HMM) is a later possibility, not an initial dependency.

| Candidate regime | Hypothesis to test, not a trading rule |
|---|---|
| Bullish trend | Support pullbacks and upward continuation may perform differently. |
| Bearish trend | Resistance rejection and downward continuation may perform differently. |
| Sideways | Mean-reversion setups may be more relevant. |
| Volatility expansion | Breakout/breakdown behavior may change. |
| Extreme uncertainty | Execution risks may justify reducing or avoiding exposure. |

Context layers: macroeconomic conditions and scheduled releases; broad index trend and breadth; sector momentum and relative strength; individual security behavior. Regime categories may overlap; exact classification and event-risk policy remain open.

## 10. Watchlist, execution and alert lifecycle

### 10.1 Event states

```text
Detected -> Watching -> Developing -> Confirmed -> Entry -> Monitoring -> Exit -> Evaluated
                  \-> Invalidated / Expired -------------------------------> Evaluated
```

A candidate may be invalidated or expire before entry; positions exit under the configured policy rather than merely disappearing from the watchlist. Re-score existing candidates when new qualifying information arrives. The eventual system should not issue repeated duplicate alerts for the same developing event.

Assign a stable event ID to each stock-zone interaction, with successive observations linked to it. Define when a completed interaction can become a genuinely new event. Repeated observations are correlated, not independent training samples.

### 10.2 Scores and outputs

| Output | Meaning |
|---|---|
| Opportunity score | Direction-neutral event relevance. |
| Structural score | Quality/significance of the relevant zone. |
| Prediction score | Calibrated probability for a specifically defined outcome. |
| Execution score | Entry readiness based on current conditions. |
| Expected value | Estimated net economic outcome of a candidate trade. |

Structural-score aggregation and execution-score formula are open. Do not conflate heuristic scores with calibrated probabilities or allow a weighted score to override mandatory safety/risk gates.

### 10.3 Candidate entry logic

The scanner first detects an interaction. The model evaluates its potential outcomes. A candidate is monitored until price-action confirmation and economic qualification occur. A final rescore precedes an alert. Proposed confirmation patterns from the source guide:

- **Range bounce:** a closed rejection candle, engulfing pattern or higher low near support (mirrored logic may be evaluated for resistance rejection).
- **Break-and-retest:** confirmed zone crossing followed by a retest and confirmation on the new side.
- **Failed breakout / sweep:** a temporary zone breach followed by a confirmed reclaim, potentially within one to three candles as suggested in the guide.

These are candidate deterministic patterns, not mandatory definitions yet. High volume, zone confluence, and room to the opposing zone are candidate qualifying conditions. The algorithm should remain agnostic during detection and only evaluate execution rules appropriate to the chosen scenario.

### 10.4 Exit and risk controls

Initial exit candidates: structural profit target, stop outside the zone with an ATR buffer, invalidation, and time expiration. Avoid adaptive stop/target changes until a fixed-policy baseline is established.

The support/resistance guide suggests at least 2:1 reward-to-risk and account risk of 0.5–1% per setup. These are **reference-document suggestions**, not agreed portfolio rules. A 3:1 example was also discussed. Actual minimum reward/risk, stop buffer, maximum exposure, portfolio concentration, correlated positions, total risk, and position sizing remain open.

Reference sizing formula for a long position, prior to gap/slippage and portfolio constraints:

```text
shares = risk_budget_dollars / (entry_price - stop_price)
```

Use an absolute positive stop distance for generalized scenarios and round to permissible position sizes. Risk budgets must account for potential gaps and aggregate exposure. Scheduled earnings, CPI and FOMC events warrant an explicit risk policy; its specific exclusions or adjustments are not yet set.

### 10.5 Example alert schema (illustrative)

```text
Ticker: NVDA (hypothetical values, not current market data)
State: Awaiting confirmation
Setup candidate: Support bounce
Opportunity score: 87/100
Estimated probability of target before stop: 62%
Market regime: Bullish trending
Relative volume: 1.84x
Support zone: $148.50–$150.00
Proposed entry: $150.20
Proposed stop: $147.80
Proposed target: $157.40
Reward-to-risk: 3:1 before costs
Horizon: 5 trading days
Pending: Closed bullish rejection candle; final ML rescore
```

Actual alerts should carry timestamps, event IDs, model version, probability definition, estimated costs/EV, reason for the alert and invalidation conditions. Delivery channel, alert frequency limits and notification UI are open.

## 11. Historical data and validation

### 11.1 Data requirements

Historical weekly, daily and intraday OHLCV data; market and sector reference series; corporate actions and point-in-time eligibility; scheduled event timestamps; and execution-quality data where available (quotes/spreads, finer bars or trades). Use consistent price adjustment and timestamp conventions.

Original project blueprint suggested Python, Google Colab, yfinance, pandas, scikit-learn and tree-based models. Those were designed for a daily-bar prototype. No provider, runtime or deployment stack has been selected for the hybrid system; historical intraday coverage, licensing, latency, cost and data reliability must be assessed before selection. Daily bars alone cannot validate intraday execution.

### 11.2 Chronological evaluation

Use training, validation/calibration and locked final test periods; never randomly shuffle time-series events. Split all tickers by common dates to prevent shared market periods leaking across partitions. Purge or otherwise handle overlapping label windows at split boundaries and evaluate correlated events appropriately.

The original daily-bar PDF proposed 2015–2023 training and 2024–2026 testing. This is historical context, not an adopted split for the revised system. A separate chronological validation period is necessary for model selection, calibration and threshold tuning. The 2026 calendar year is incomplete as of this draft; do not assume full-year data is available. Exact date ranges depend on data coverage and event sample size.

Walk-forward testing should simulate periodic refitting using only data and completed labels available at each training time. Do not tune on locked test results. Retain a forward paper-trading log for independent evaluation.

### 11.3 Backtesting safeguards

- Reconstruct scanner, structural zones, watchlist, inference, entry and exit exactly as they would have existed at the timestamp.
- Avoid look-ahead bias, especially future-confirmed pivots and incomplete candles.
- Use feasible entry fills after signals; do not generate a signal from a completed closing bar and assume an otherwise unavailable fill at that same close.
- Avoid survivorship and selection bias; use point-in-time universes and retain failed/rejected setups.
- Account for overlapping events, shared market exposures and label windows.
- Model commissions where applicable, spreads, slippage, gaps, latency and liquidity constraints. The original PDF's 0.05–0.10% per-trade friction was illustrative; cost assumptions and whether they apply per leg or round trip must be defined explicitly.
- Avoid repeated testing of many parameters against the same holdout; record research trials and assess sensitivity.
- Distinguish predicted outcomes from simulated fills and paper-trading outcomes.
- Maintain a realistic portfolio simulation, with capital constraints and simultaneous positions; do not simply compound every overlapping trade independently.

### 11.4 Comparative benchmarks

| Benchmark | Purpose |
|---|---|
| Buy and hold | Passive comparison; report exposure and risk differences. |
| Scanner + deterministic entry/exit rules | Establish whether the technical setup itself has an edge. |
| Same scanner + logistic regression | Simple ML baseline. |
| Same scanner + XGBoost | Test incremental value from nonlinear ML. |
| Random Forest | Additional candidate model comparison. |

Use equivalent tradable universes, risk policies, execution assumptions and evaluation periods where feasible. Compare the ML strategy against the rule-only version rather than attributing all strategy returns to ML. Feature ablation and regime-by-regime evaluation should reveal which components add value.

### 11.5 Evaluation metrics

| Layer | Metrics / diagnostic questions |
|---|---|
| Scanner | Candidate coverage and count, event quality, meaningful movement rate, missed opportunities, duplicate alerts, alert burden. |
| ML | Outcome-specific precision/recall, calibration, probability reliability, discrimination, performance by setup/regime/horizon. |
| Trading | Net expected and realized returns, win rate, payoff ratio, cumulative portfolio return, maximum drawdown, Sharpe ratio, trade frequency and cost sensitivity. |
| Robustness | Out-of-sample consistency, parameter sensitivity, performance across securities and regimes, uncertainty in estimated edge. |

Report uncertainty and sample sizes, particularly for rare event types. The previous daily-bar blueprint's precision and trading frequency targets are not validated acceptance criteria for this revised event-driven model. Profitability is a research hypothesis, not a project guarantee.

## 12. Logging and feedback

Maintain a historical record of detected and rejected events, including available feature snapshots, zone IDs/versions, timestamps, scanner ranking, predicted probabilities, candidate trade parameters, state transitions and reason codes. For executed paper scenarios, record actual simulated fills, costs, exit reason, returns and barrier outcomes.

Keep model versions, data versions and research configurations associated with every prediction so the experiment can be reproduced. Update labels only after outcomes mature. This logging design is conceptual; exact database schema, storage technology, APIs and module names have not been determined.

Evaluate the scanner, model and execution layer separately. If the scanner produces no incremental candidate value, revise it. If ML cannot outperform identical rules after costs and uncertainty, prefer the simpler strategy. If execution erodes an apparent predictive edge, investigate fills, risk and timing rather than optimizing accuracy alone.

## 13. Design roadmap and open decisions

| Iteration | Focus | Status |
|---|---|---|
| 1 | Overall philosophy: hybrid multi-timeframe trading | Agreed |
| 2 | Engines, watchlist, authority and prediction horizons | Discussed; working design |
| 3 | Agnostic scanner and mathematical ranking | Direction agreed; numerical design provisional |
| 4 | Algorithmic support and resistance detection | Next discussion |
| 5 | ML features, architecture and outcome labels | Initial ideas recorded; detailed design pending |
| 6 | Entry and exit signals | Pending |
| 7 | Risk and portfolio management | Pending |
| 8 | Backtesting, statistical validation and data selection | Pending |
| 9 | Final approved technical specification | Pending |

Key unresolved decisions before implementation:

- Exact zone detection, updating and invalidation algorithm.
- Event identity, observation timing, deduplication, state transitions and rescore triggers.
- Scanner feature normalization, weights, hard gates and selection thresholds.
- Stock universe and historical membership; data provider, intraday history and costs.
- Structural outcome labels versus economic labels and how their predictions interact.
- Baseline holding period, barrier definitions, entry confirmation and exit policies.
- Model family, calibration method, feature selection, retraining frequency and acceptance tests.
- Long-only versus eventual short execution; portfolio sizing, exposure and event-risk constraints.
- Historical split dates, execution cost model, paper validation criteria, runtime and alert delivery.

## 14. Reference materials and interpretation

- `context.md` — project purpose, agreed philosophy and brainstorming status.
- `Support_and_Resistance_Trading_Guide.pdf` — pp. 1–3: structural concepts and zone characteristics; pp. 3–4: range bounce, break-and-retest and failed-breakout patterns; p. 5: risk and execution checklist. Its causal explanations, reliability claims, thresholds and suggested risk levels should be treated as hypotheses or reference guidance, not demonstrated findings of this project.
- `day_to_day_ml_trading_project_spec.pdf` — p. 1: original daily-bar classification pipeline; p. 2: normalized OHLCV features and customization choices; p. 3: tree-based modeling and chronological validation; p. 4: pre-code decisions. The revised project supersedes the original next-day-only prediction objective while retaining its emphasis on normalized inputs, chronological evaluation and interpretable baselines.
- Conversation iterations 1–3 — primary basis for the revised architecture, agnostic approach, scanner formulas, illustrative thresholds and future research directions.

## 15. Implementation boundary

Do not begin coding, training models, setting up broker integrations or executing trades until the user explicitly authorizes development. This document is a full record of the specification as currently discussed, not a claim that all details have been decided. Future iterations should challenge assumptions, revise provisional settings, document changes, and preserve a rigorous research baseline.
