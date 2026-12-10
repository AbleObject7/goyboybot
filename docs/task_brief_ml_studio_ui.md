# Task Brief: ML Training Studio UI

*December 1, 2026 · For Gowtham · Part 2 of the ML brief (`docs/task_brief_ml_pipeline.pdf`) · Estimate: 2–3 weeks part-time*

## 1. The task

Build a browser app for running and watching ML training that is genuinely **fun to use**: modern and animated, built around bubbles and blobs rather than plain tables.

It sits on top of the ML pipeline (Part 1) and talks to it **only** through the contract in the appendix of this file (Part 1, section 9). It can be built **before Part 1 is finished**, using a mock backend (section 4).

**Context in one paragraph:** the trading strategy proposes trades; each ends as *target* (+2R), *stop* (−1R) or *timeout*. The ML pipeline trains models that predict those three probabilities from a table of features, turns them into an expected value (EV), and tests whether picking the highest-EV trades beats picking at random. The Studio is where a person loads that table, sets parameters, launches training and explores the results.

## 2. Screens

| Screen | Content | Data source |
|---|---|---|
| **Dataset** | Load a training table (file picker or drag and drop), press **Check data**. Problems appear as red bubbles with a plain-language fix. Features appear as bubbles sized by coverage and colored by type; click to include or exclude. The label mix shows as three blobs. | `check()` report |
| **Settings** | A form generated from the config schema: sliders for ranges, toggles for models, descriptions on hover. Load and save configs. A **timeline** shows the train / calibration / embargo / test periods for each window. | `config_schema()`, check report windows |
| **Training (live)** | Press Train. Each tuning trial pops in as a **bubble** (x = trial number, y = validation log loss, size = number of trees, color = depth). The best-so-far glows; a progress ring per window; a Cancel button. | Live events |
| **Features** | Importance as a **packed bubble cluster**: bigger blob = more important. Switch between windows to watch importance shift. | `importance.parquet` |
| **Calibration** | Predicted vs. actual per class, with dots sized by trade count. | `calibration.parquet` |
| **Does it make money?** | The 200 random-K results as a **swarm of small dots**; the model's result drops in as one large highlighted bubble, with its percentile and confidence interval. | `economic.json` |
| **Runs** | History of every run; pick two to compare side by side. Opening a past run replays its training animation from `events.jsonl`. | `list_runs()`, run folders |

## 3. Technology

- **Backend:** FastAPI in `ml/studio/server.py`. It calls `ml.api` functions, runs training in a background thread or process, and streams events to the browser over a WebSocket (or server-sent events).
- **Frontend:** plain JavaScript or React (your choice), with **D3.js** for bubble layouts, force simulations and transitions.
- **Look and feel:** smooth animations, light and dark mode, responsive while training runs.
- **Launch:** `python -m ml.studio` opens it at `http://localhost:8001`. (The engine's simulation UI uses port 8000.)

## 4. Building it independently: the mock backend

- Write `ml/studio/mock_api.py`, implementing the same functions as `ml.api` (appendix A) with fake but realistic outputs. Its `start_training` emits events (appendix C) on a timer, about 50 trials over 30 seconds, and writes a run folder (appendix D).
- A switch selects mock or real: `STUDIO_BACKEND=mock` or `real`.
- When Part 1 ships its sample run (`tests/fixtures/ml_runs/sample/`), the UI must display it correctly too.
- **Switching to the real pipeline must need no UI code changes.** If the contract lacks something the UI needs, raise it with the Part 1 side; don't work around it.

## 5. Rigor rules the UI must keep

- Every training started from the UI goes through `start_training` and is recorded, including cancelled ones. Nothing runs off the record.
- The locked test period can't be selected; final evaluation is command-line only.
- A visible counter shows how many runs have been made on this dataset (`run_count`), with a note that many runs raise the chance of a lucky result.
- The economic result always appears with the random-K swarm, never alone.
- The UI contains no training logic; it only calls the API and displays results.

## 6. Deliverables and done criteria

- Branch `feature/ml-studio`, pull request into `main`. Code in `ml/studio/`; frontend assets in `ml/studio/web/`. Don't change `ml/` outside `ml/studio/`, or `engine/`.
- `ml/studio/README.md`: how to launch, how to switch between mock and real, screenshots.
- Tests:
  - the backend's endpoints return contract-valid data from the mock;
  - a training started from the UI produces a run folder;
  - cancel works;
  - locked-test dates can't be submitted.
- **Done when:**
  - every screen works against the mock and against the Part 1 sample run;
  - a full training runs from the browser with live bubbles (attach a short screen recording to the PR);
  - switching to the real pipeline needs no UI code changes;
  - the PR is reviewed and merged.

---

## Appendix: the contract (from Part 1, section 9)

### A. Python API — `ml/api.py` (the only module the UI may import)

| Function | Returns |
|---|---|
| `config_schema()` | A list of settings, each `{key, section, type, default, min, max, choices, description}`, e.g. key `gbt.trials`. Build the settings form from this. |
| `default_config()`, `load_config(path)`, `save_config(cfg, path)` | Config as a dict |
| `check(data_path, config)` | A check report (B) |
| `start_training(data_path, config, on_event=None)` | Runs training (blocking; run it in a thread or process) and returns `run_id`. Calls `on_event(event)` for every event (C) and appends each to the run's `events.jsonl`. |
| `cancel(run_id)` | Stops a running training; the run is kept with status `cancelled` |
| `list_runs()` | Runs: `{run_id, created_at, dataset_path, dataset_hash, status, models, headline}` |
| `load_run(run_id)` | The run's files (D) as Python objects |
| `run_count(dataset_hash)` | Number of runs ever made on that dataset |

The API itself refuses the locked test period unless the config sets `final_evaluation: true`.

### B. Check report

```json
{ "ok": false,
  "errors":   [{"code": "missing_column", "message": "Column exit_date not found", "fix": "Add it or map it in data.column_map"}],
  "warnings": [{"code": "constant_feature", "message": "f_gap is constant", "fix": "Exclude it"}],
  "summary": { "rows": 18432, "features": ["f_zone_width", "..."], "date_range": ["2010-01-04", "2024-12-31"],
               "label_mix_by_year": {"2010": {"target": 0.31, "stop": 0.44, "timeout": 0.25}},
               "windows": [{"window": "2015", "train_start": "2010-01-04", "train_end": "2014-12-23",
                            "test_start": "2015-01-02", "test_end": "2015-12-31"}] } }
```

### C. Training events

One JSON object per line in `ml_runs/<run_id>/events.jsonl`, also passed to `on_event`. Every event has `type`, `run_id` and `ts` (ISO time).

| type | Extra fields |
|---|---|
| `run_started` | `dataset_path`, `dataset_hash`, `config`, `models`, `windows` (as in B) |
| `progress` | `fraction` (0–1), `stage` |
| `window_started` | `window`, `model` |
| `trial` | `window`, `model`, `trial`, `params`, `val_logloss`, `is_best`, `elapsed_s` |
| `window_finished` | `window`, `model`, `metrics` (`logloss`, `brier`, `auc_target`), `best_params` |
| `evaluation_finished` | `model`, `avg_r`, `total_r`, `n_trades`, `percentile`, `ci_low`, `ci_high` |
| `run_finished` | `status` (`completed` / `cancelled` / `failed`), `summary` |
| `error` | `message`, `detail` |

### D. Run folder

```
ml_runs/<run_id>/
  config.yaml          the exact config used
  events.jsonl         all events (C)
  metrics.parquet      window, model, logloss, brier, auc_target
  trials.parquet       window, model, trial, params (JSON), val_logloss
  predictions.parquet  signal_id, window, model, p_target, p_stop, p_timeout, ev_r, label, r_realized
  calibration.parquet  window, model, class, bin, predicted_mean, actual_rate, count
  importance.parquet   window, model, feature, importance
  economic.json        per model: avg_r, total_r, n_trades, percentile, ci_low, ci_high,
                       random_k: [ {seed, avg_r, total_r}, ... 200 ]
  report.html          static report of all of the above
```

Questions are welcome any time.
