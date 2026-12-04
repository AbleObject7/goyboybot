# ML Training Studio

A browser app for loading a training table, launching ML training and exploring the results, built from bubbles and blobs instead of tables. It sits on top of the ML pipeline and talks to it **only** through the contract in Part 1, section 9 (`ml/api.py`). It can be built, run and tested **before** Part 1 exists, using a mock backend.

![Training, live](docs/screenshots/05_training_live_light.png)

An animated capture of a full mock run (about 15 s, sped up): [`docs/training_demo.gif`](docs/training_demo.gif).

## Launch

```bash
pip install -r ml/studio/requirements.txt     # FastAPI, uvicorn, pandas, pyarrow ... (the Studio's own packages)
python -m ml.studio                           # opens http://localhost:8001
```

Options: `--port 8001`, `--host 127.0.0.1`, `--no-browser`. Port 8000 belongs to the engine's simulation UI. Run it from the repository root.

No build step: the frontend is plain ES modules plus D3 v7 (vendored in `web/vendor/`, so it works offline).

## Mock or real pipeline

| | Mock (default) | Real |
|---|---|---|
| Switch | `STUDIO_BACKEND=mock` | `STUDIO_BACKEND=real` |
| Uses | `ml/studio/mock_api.py` | `ml/api.py` (Part 1) |
| Data | fake but realistic: about 50 tuning trials over about 30 s, a complete run folder, 200 random-K results | the pipeline's own |

```bash
STUDIO_BACKEND=real python -m ml.studio
```

Switching needs **no UI code change**: `ml/studio/backend.py` is the only place that chooses, `ml.api` is imported only in real mode, and the mock implements the same signatures. The header shows which backend is active (`mock backend` in amber).

Other environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `STUDIO_RUNS_DIR` | `./ml_runs` | Where the **mock** writes run folders. (The real pipeline decides its own location.) |
| `STUDIO_DATA_DIR` | `./data/studio` | Uploaded datasets, saved configs and demo tables made by the Studio. Keep it out of git (the planned `.gitignore` already covers `data/`). |
| `STUDIO_MOCK_SPEED` | `1` | Time compression of the mock: `2` = about 15 s, `5000` = instant (used by the tests). |
| `STUDIO_NO_BROWSER` | unset | Do not open a browser tab. |

## The seven screens

| Screen | What you do | Source |
|---|---|---|
| **Dataset** | Drop or pick a Parquet file (or type a path), press **Check data**. Problems appear as red bubbles with a plain-language fix, warnings in amber. Features are bubbles sized by coverage and coloured by type; click one to leave it out. The label mix is three blobs, with a year selector. With the mock there are two demo tables, one healthy and one broken. | `check()` |
| **Settings** | A form generated from the config schema: sliders for ranges, toggles for models, `?` help on every setting, load, save and reset. A **timeline** shows train, calibration, embargo and test periods for every window and refreshes as you change settings. | `config_schema()`, check windows |
| **Training** | **Train** runs the check first, then launches. Every tuning trial pops in as a bubble (x trial number, y validation log loss, size number of trees, colour depth); the best so far glows and a dashed line tracks it. A progress ring per window, a live activity feed, **Cancel**. | live events |
| **Features** | Importance as a packed bubble cluster; switch windows (or **Play through the years**) and watch the blobs move. | `importance.parquet` |
| **Calibration** | Predicted vs. actual per class, dot size = trades in the bin; pooled or per window. | `calibration.parquet` |
| **Does it make money?** | The random-K results as a swarm of small dots; the model drops in as one large bubble with its percentile and 95% CI. Average R or total R. | `economic.json` |
| **Runs** | History of every run, cancelled ones included. Pick two to compare (quality, economics, settings that differ). **Replay** re-runs a past training animation from its `events.jsonl`. | `list_runs()`, run folders |

| | |
|---|---|
| ![Dataset, broken](docs/screenshots/02_dataset_broken_light.png) | ![Settings](docs/screenshots/04_settings_light.png) |
| ![Features](docs/screenshots/07_features_light.png) | ![Calibration](docs/screenshots/08_calibration_light.png) |
| ![Does it make money?](docs/screenshots/09_money_light.png) | ![Runs, compared](docs/screenshots/11_runs_compare_light.png) |

Dark mode follows the system and has a manual toggle; the layout works down to phone width and the motion respects `prefers-reduced-motion`.

| | | |
|---|---|---|
| ![Dark: training](docs/screenshots/05_training_live_dark.png) | ![Dark: money](docs/screenshots/09_money_dark.png) | ![Narrow: training](docs/screenshots/05_training_live_light_narrow.png) |

More captures (dataset, replay, the narrow views) are in [`docs/screenshots/`](docs/screenshots/).

## Rigor rules and where they are enforced

| Rule (task brief, section 5) | How |
|---|---|
| Every training goes through `start_training` and is recorded, cancelled ones included | The only way to train is `POST /api/train` → `start_training`. Cancel calls `cancel(run_id)`; the run folder is kept with status `cancelled`. One training at a time (HTTP 409 otherwise). |
| The locked test period can't be selected; final evaluation is command line only | Three layers: the form caps dates at the day before `locked_test_start` and shows the locked part greyed as "command line only"; the server answers **422** to any config that has `final_evaluation: true`, changes `locked_test_start`, picks a test year in the locked period or contains a date from it (on train, check and save); and the backend API refuses it too. |
| A visible counter of runs on this dataset, with a warning | Header pill on every screen; full note on Dataset, Training and Does it make money? (`run_count`). |
| The economic result never appears without the random-K swarm | `money.js` draws both together and shows nothing if `random_k` is missing or empty. |
| The UI has no training logic | `web/` only calls `/api/*` and draws the answers. `server.py` forwards, streams and guards; it trains nothing. |

## Architecture

```
browser (web/)  ──REST + WebSocket──▶  server.py  ──▶  backend.py  ──▶  ml.api          (STUDIO_BACKEND=real)
 D3 screens                              FastAPI         chooses         mock_api.py     (STUDIO_BACKEND=mock)
```

- `ml/studio/server.py`: REST endpoints around each API function, an event hub, the locked-period guard, static files.
- Training runs in a **background thread**. `start_training` returns the run id only when it ends, so the server reads it from the `run_started` event and answers `POST /api/train` as soon as it appears.
- **Live events**: `WS /ws/runs/{run_id}` replays every event already emitted (so a late browser tab catches up), then streams until `run_finished`. Past runs replay from `events.jsonl`. If the socket drops mid-run the browser fetches the missed events over REST.
- `GET /api/runs/{id}/data/{metrics|trials|calibration|importance|economic|config}` return JSON for the result screens; `/api/runs/{id}/events`, `/api/runs/{id}/report` (the static `report.html`).
- The frontend keeps one small store (`state.js`) and one `Session` class (`session.js`) that folds the event stream into what the Training screen draws; a replay uses the same class.

## Tests

```bash
pip install -r ml/studio/requirements.txt
python -m pytest tests/ml/studio -q       # 39 tests, about 6 s
```

`tests/ml/studio/conftest.py` puts the repository root on `sys.path`; every test gets its own run and data folders and an instant mock.

- **Contract**: the mock's check report (9.4), all event types and fields (9.5), the complete run folder (9.6), random-K has 200 entries, run listing, `run_count`.
- **Endpoints**: schema, config load and save, upload, check, profile, run data, report.
- **A training started over HTTP produces a run folder**; a second start is refused while one runs.
- **Cancel** works (status `cancelled`, folder complete, counted in `run_count`), for the mock and over HTTP.
- **Locked test dates can't be submitted**: five config variants rejected on train, check and save, nothing recorded; the mock refuses them too. (Checked by switching the guard off: the tests fail.)
- **WebSocket**: live stream, replay for a late subscriber, replay of a past run from disk, unknown run.
- Backend selection: real mode is never imported in mock mode.

## Where the contract was silent (for the Part 1 side)

The UI does not invent contract fields. These are the places where something had to be assumed; please confirm or add them to section 9:

1. **Dataset hash before the first run.** `run_count(dataset_hash)` needs a hash, but the check report has none. The server finds it from `list_runs()` by matching `dataset_path`. A dataset that was never trained on shows 0. Adding `dataset_hash` to the check summary would remove the workaround.
2. **Coverage and type per feature.** The check report lists feature names only. The bubbles need sizes and colours, so the server reads the Parquet schema (read-only, `/api/dataset/profile`): coverage = share of non-missing values; type = continuous / count / flag. If the file can't be read that way, all bubbles get the same size.
3. **Keys of `load_run()`.** Section 9.3 says "the run's files as Python objects" without names. The Studio expects a dict keyed by file stem: `config`, `events`, `metrics`, `trials`, `predictions`, `calibration`, `importance`, `economic`, plus `report` (the HTML text). Parquet tables may be DataFrames or lists of records.
4. **`config_schema()` types.** The type vocabulary is not specified. The Studio understands `int`, `float`, `bool`, `choice`, `multichoice`, `int_range`, `float_range`, `int_or_auto`, `date`, `list`, `mapping`, `path`, `string`; anything else falls back to an input chosen by the default's type. `min`/`max` of a range type are its bounds. The keys `data.locked_test_start` and `data.final_evaluation` are recognised by name and always locked.
5. **Trial parameters.** Bubble size uses `params.n_estimators` and colour `params.max_depth` (with `gbt.n_estimators` / `gbt.max_depth` ranges from the run's config for scaling); without them bubbles are equal and one colour. The logistic model emits no `trial` events in the mock; if it does in reality, the model selector appears automatically.
6. **Calibration part of the timeline.** Drawn as the last `walk_forward.calibration_fraction` of each training span **by time**. If the pipeline splits by number of trades, the drawing is approximate.
7. **`list_runs()[].headline`** is treated as a string (a small object is tolerated). **`cancel()`** for an unknown run should raise `KeyError`; an already finished run returns a falsy value.
8. **Errors**: a `ValueError` from `start_training` before the run starts (data check failed, locked dates) is shown to the user as the message; anything after `run_started` should be reported with an `error` event followed by `run_finished` with status `failed`.

## Not done here

- The **screen recording for the pull request** has to be made by hand (the GIF above is a frame capture of the mock run).
- Verified against the **mock** (40 tests) and, on a scratch merge with Part 1, against the **real** backend (`STUDIO_BACKEND=real`, `ML_RUNS_DIR`, `ML_MODELS_DIR`): the sample run loads on every screen, a full training started from the browser completes, and a saved run replays. The combined suite is 136 tests.
- The mock-only helpers (`make_demo_dataset`, the demo buttons) are not part of the contract and disappear automatically with the real backend.
