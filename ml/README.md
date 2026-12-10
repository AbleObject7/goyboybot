# ML pipeline (Part 1)

Trains, tunes and calibrates models on a table of historical proposed trades, turns the probabilities into an expected value in R, and tests whether picking the highest-EV trades beats picking at random. It is the layer behind the engine's future `ml_ev_v1` ranker and the Training Studio.

Everything here is **offline research code**. It never decides trades by itself: the engine asks a saved model for scores (section "Use from the engine").

## Quick start

```bash
pip install -r requirements.txt

# 1. make a table where the right answer is known (or use your own, see "Training table")
python -m ml.synthetic --rows 20000 --start 2010-01-01 --end 2024-12-31 --signal planted --seed 1 --out synthetic_planted.parquet
python -m ml.synthetic --rows 20000 --start 2010-01-01 --end 2024-12-31 --signal none    --seed 1 --out synthetic_null.parquet

# 2. is the table safe to train on? (plain-language errors and warnings, the label mix, the windows it would use)
python -m ml.check --data synthetic_planted.parquet

# 3. train with the defaults (about 4 minutes for 20,000 rows on 2 cores)
python -m ml.train --data synthetic_planted.parquet --config configs/ml.template.yaml

# 4. score candidate trades with a saved model
python -m ml.score --models models/<run_id> --date 2016-03-01 --data candidates.parquet --out scored.parquet

pytest        # 96 tests, about 80 seconds
```

A config only needs the settings you want to change: `data: {path: my.parquet}` is a complete config. `configs/ml.template.yaml` lists every setting with its default and range, and a test keeps it equal to the defaults. Unknown or out-of-range settings are rejected with a message.

## What a run does

1. **Check.** `ml.check` runs first; a hard error stops training before anything is recorded.
2. **Walk-forward windows.** For each test year (first = after 4 years of training data, last = the year before the locked test period) the training data is every trade whose *exit* is on or before `train_end`, which is `embargo_days` (default 5) trading days before the last trading day preceding the first test day. That one rule is both the **purge** (no training trade is still open on the first test day) and the **embargo**. Rows are never shuffled.
3. **Inside each training window**, by time: the latest 20% is the **calibration set** (never fitted on); the rest is the **fit pool**; the latest 20% of the fit pool is the **tuning validation** set. Fit-pool rows whose trade was still open when the next period began are dropped at each boundary.
4. **Tune** on validation log loss only (Optuna TPE, up to 50 trials): depth, learning rate, max trees (early stopping decides how many are used), leaf size, row and column subsampling. Logistic regression tunes its regularisation. Test years are never touched.
5. **Refit** on the whole fit pool with the best settings, then **calibrate**: one calibrator per class, isotonic or sigmoid, chosen on a time split of the calibration set, probabilities renormalised to sum to 1. The raw probabilities stay a candidate, so calibration can never make the held-out log loss worse.
6. **Score the test year**: `p_target, p_stop, p_timeout` and
   `EV_R = 2 p_target - 1 p_stop + p_timeout * avg_timeout_R - cost_r`, where `avg_timeout_R` is the training window's mean `r_realized` of timeout trades.
7. **Evaluate** all test years together: log loss, Brier, AUC (per year and overall), a 10-bin calibration table per class, feature importance (exact TreeSHAP for trees, |coefficient x value| for logistic), and the **economic test**.

### The economic test

Day by day over all test years, at most `max_positions` (6) trades are open. A selected trade holds its slot on every later decision day before its `exit_date` (exits are processed before the strategy runs, as in the engine). Each day the **model** fills the free slots with the highest-EV signals, only those with EV > 0. **Random-K** fills them with random signals of that day (it has no model, so no EV filter), repeated for 200 seeds on the same signals, days and rules. The model's `percentile` is the share of random-K runs with a lower average R (0 to 100). The 95% confidence interval is a block bootstrap over 20-day blocks of dates.

## Verified on synthetic data

Full defaults (50 trials per window, 7 test years 2014-2020, 200 random-K runs), 20,000 rows:

| table | model | avg R / trade | trades | percentile vs random-K | 95% CI |
|---|---|---|---|---|---|
| planted | gbt | +0.901 | 2943 | 100 | [+0.848, +0.951] |
| planted | logistic | +0.515 | 3001 | 100 | [+0.460, +0.566] |
| null | gbt | +0.119 | 3382 | 48 | [+0.078, +0.159] |
| null | logistic | +0.133 | 3398 | 82 | [+0.089, +0.176] |

- On the planted table the five planted features are the five most important (shares of total importance: `f_zone_width` 0.34, `f_dist_next_zone` 0.19, `f_approach_speed` 0.15, `f_market_trend` 0.10, `f_rel_volume` 0.03; the next feature has 0.03), and the model holds AUC about 0.81.
- **The null table also has a positive average R** (+0.12): with a 30/45/25 label mix and +2R / -1R outcomes, a randomly chosen trade earns about +0.12 R even after cost. That is why every result is judged against random-K and never by its raw return.
- **False-discovery check.** 24 more null tables with a cheap tuning budget: percentile means 45 (logistic) and 47 (trees), spread about uniform (SD 31 and 33), and 1 of 48 model runs reached the 95th percentile (expected 2.4). The logistic model once showed 98, 98, 92 on three of the first five null tables, which looked like a leak. The sweep shows it was chance, and an unbiasedness test of the evaluation itself (random EV scores, 400 random-K runs against 200 noise-EV runs: mean 0.076 vs 0.079) confirms the economic test has no tilt.
- While building the null table, two real leaks in the *generator* were found and removed: a cost that varied with `f_atr_pct`, and a setup effect. Both are genuine edges for an EV ranking, so a null table must not contain them (`cost_r` is constant, setup has no effect).

## Training table

One Parquet row per proposed trade, built by running the rule strategy over history.

| column | meaning |
|---|---|
| `signal_id`, `ticker` | unique id, symbol |
| `signal_date`, `entry_date`, `exit_date` | decision day, fill day, exit day |
| `setup` | S1 / S2 (one-hot encoded) |
| `f_*` | features known at the signal close; any column starting `f_` is a feature, missing values allowed |
| `label` | `target`, `stop` or `timeout` |
| `r_realized` | R multiple after costs |
| `cost_r` | round-trip cost in R (cost / stop distance) |

Different column names: `data.column_map: {date_signal: signal_date}`. Different features: just name them `f_...` (and `data.exclude_features` to drop some). `python -m ml.synthetic --schema alt` makes a table with other column names, 14 differently named features and another date range, and a test trains it with only a config change.

## Outputs

`ml_runs/<run_id>/` (override with `--runs-dir` or `$ML_RUNS_DIR`): `config.yaml`, `events.jsonl`, `metrics.parquet`, `trials.parquet`, `predictions.parquet`, `calibration.parquet`, `importance.parquet`, `economic.json`, `report.html`. Cancelled and failed runs keep every file. `metrics` and `calibration` also contain a window called `overall`.

`models/<run_id>/` (override with `--models-dir` or `$ML_MODELS_DIR`): `modelset.json` and, per test year, `<window>/{preprocess,model,calibrator}.joblib` + `meta.json`. This holds the model type set in `evaluation.deploy_model` (default `gbt`); other trained types are under `alt_models/<model>/` with the same layout. Both folders are git-ignored.

Regenerate the small committed sample run (`tests/fixtures/ml_runs/sample`, 580 KB) with `python -m ml.make_sample`.

## Use from the engine

```python
from ml.ranker import ModelSet
models = ModelSet.load("models/<run_id>")
ranker = models.for_date(ctx.today)         # newest model whose train_end + embargo is before today; LookupError if none
scores = ranker.score(signals_df)           # p_target, p_stop, p_timeout, ev_r; same index as signals_df
```

`signals_df` needs exactly the model's `f_*` features (`ranker.feature_names`), plus `setup` and `cost_r`. A missing or extra feature column raises `ValueError`; missing values in features are fine. 100 rows score in about 6 ms, the first call included (measured).

## Use from the Studio

`ml/api.py` is the only module the Studio imports: `config_schema, default_config, load_config, save_config, check, start_training, cancel, list_runs, load_run, run_count`. `start_training` blocks, so the Studio runs it in a thread; every event goes to `on_event` and to `events.jsonl`. The locked test period is refused **in the API** (`LockedTestError`, a `ValueError`), not in the UI.

## Decisions where the brief was silent

1. **Slot accounting.** A selected trade holds its slot on later decision days *before* its exit date (not from `entry_date`), matching the engine's order: exits are processed before the strategy runs. Differs from "entry to exit" only for trades entered more than one day after the signal.
2. **Random-K has no EV filter**; the model does (EV > 0). The model's advantage therefore includes skipping bad trades, which is the filter's job.
3. **Percentile is on average R per trade**, not total R: a model that skips trades would otherwise be compared on trade count.
4. **EV double-counts cost for timeouts**: `avg_timeout_R` comes from `r_realized`, which is already after cost, and `cost_r` is subtracted again as the brief's formula says. This is slightly conservative and unchanged.
5. **`train_end`** (reported in the windows, `modelset.json`, `meta.json`) is the last day whose information the model may have used, i.e. the embargo cut-off, not the last signal date.
6. **Timeout label in the economic test and importance** use only the test year's rows; the training window never sees them.
7. **Added settings** (all in the schema, all optional): `data.end`, `walk_forward.last_test_year`, the extra tree ranges, `logistic.trials/C`, `tabpfn.max_train_rows`, `evaluation.bootstrap_resamples`, `evaluation.deploy_model`, `check.*`.
8. **TabPFN is untested**: it is not installed here. The check refuses it with a clear message when the package is missing. The code path is a thin wrapper and should be treated as unverified.
9. **Failed runs do not raise** from `start_training`: they end with status `failed` and an `error` event (with the traceback) so the Studio can show them. Configuration, locked-test and data-check problems *do* raise, before anything is recorded.
10. **`n_estimators` in trial params** is the number of trees early stopping kept (what the Studio sizes bubbles by); the sampled cap is in `n_estimators_cap`.

## Contract extension to raise with the Studio side

The brief asks for feature bubbles sized by coverage and coloured by type, but the check report's `summary.features` is only a list of names. The Studio currently derives coverage and type by reading the Parquet file itself. A cleaner contract is `summary.feature_info: [{name, coverage, type}]` in the check report. Not implemented, to avoid changing the agreed contract without a decision.

## First run on real data

1. `python -m ml.check` and read every warning. Constant, empty and mostly-missing features are flagged.
2. Confirm the windows it prints match your split plan, and that the locked test period starts where you intend (`data.locked_test_start`).
3. Train with the defaults. Compare each model with random-K, not with zero.
4. The more runs on one dataset, the higher the chance one looks lucky: the Studio counts them (`run_count`). Decide the final model before touching the locked period, and evaluate it once with `python -m ml.train --final-evaluation`.
