"""The interfaces other people depend on: section 9.1 (models), 9.2 (ranker), 9.3 (api), 9.5 (events), 9.6 (run folder)."""
import json
import threading
import time

import numpy as np
import pandas as pd
import pytest

from ml import api
from ml import runstore as rs
from ml.ranker import MLRanker, ModelSet
from tests.ml.conftest import fast_config, make_table, train

# ----- section 9.5: required extra fields per event type -----
EVENT_FIELDS = {
    "run_started": {"dataset_path", "dataset_hash", "config", "models", "windows"},
    "progress": {"fraction", "stage"},
    "window_started": {"window", "model"},
    "trial": {"window", "model", "trial", "params", "val_logloss", "is_best", "elapsed_s"},
    "window_finished": {"window", "model", "metrics", "best_params"},
    "evaluation_finished": {"model", "avg_r", "total_r", "n_trades", "percentile", "ci_low", "ci_high"},
    "run_finished": {"status", "summary"},
    "error": {"message", "detail"},
}
WINDOW_KEYS = {"window", "train_start", "train_end", "test_start", "test_end"}
# ----- section 9.6 -----
FILES = ["config.yaml", "events.jsonl", "metrics.parquet", "trials.parquet", "predictions.parquet",
         "calibration.parquet", "importance.parquet", "economic.json", "report.html"]
COLUMNS = {
    "metrics": ["window", "model", "logloss", "brier", "auc_target"],
    "trials": ["window", "model", "trial", "params", "val_logloss"],
    "predictions": ["signal_id", "window", "model", "p_target", "p_stop", "p_timeout", "ev_r", "label", "r_realized"],
    "calibration": ["window", "model", "class", "bin", "predicted_mean", "actual_rate", "count"],
    "importance": ["window", "model", "feature", "importance"],
}


def validate_events(events: list[dict]) -> None:
    assert events, "no events"
    for e in events:
        assert {"type", "run_id", "ts"} <= set(e), e
        assert e["type"] in EVENT_FIELDS, e["type"]
        assert EVENT_FIELDS[e["type"]] <= set(e), (e["type"], set(e))
        pd.Timestamp(e["ts"])                                    # ISO time
        if e["type"] == "progress":
            assert 0.0 <= e["fraction"] <= 1.0 and isinstance(e["stage"], str)
        if e["type"] == "run_started":
            assert all(WINDOW_KEYS == set(w) for w in e["windows"])
        if e["type"] == "window_finished":
            assert {"logloss", "brier", "auc_target"} <= set(e["metrics"])
        if e["type"] == "run_finished":
            assert e["status"] in ("completed", "cancelled", "failed")
    assert events[0]["type"] == "run_started" and events[-1]["type"] == "run_finished"
    assert len({e["run_id"] for e in events}) == 1


def validate_folder(rdir, models) -> None:
    for f in FILES:
        assert (rdir / f).is_file() and (rdir / f).stat().st_size > 0, f
    for name, cols in COLUMNS.items():
        assert list(pd.read_parquet(rdir / f"{name}.parquet").columns) == cols, name
    eco = json.loads((rdir / "economic.json").read_text())
    for m in eco.values():
        assert {"avg_r", "total_r", "n_trades", "percentile", "ci_low", "ci_high", "random_k"} <= set(m)
        assert all(set(r) == {"seed", "avg_r", "total_r"} for r in m["random_k"])


def test_events_follow_the_contract(planted_run):
    ev = planted_run["events"]
    validate_events(ev)
    assert ev == rs.read_events(planted_run["dir"])                  # on_event and events.jsonl carry the same events
    assert {"run_started", "progress", "window_started", "trial", "window_finished", "evaluation_finished", "run_finished"} <= {e["type"] for e in ev}
    fr = [e["fraction"] for e in ev if e["type"] == "progress"]
    assert fr == sorted(fr) and fr[0] == 0.0 and fr[-1] == 1.0
    best = {}
    for e in (e for e in ev if e["type"] == "trial"):                  # is_best marks a strict improvement
        key = (e["window"], e["model"])
        assert e["is_best"] == (e["val_logloss"] < best.get(key, np.inf))
        best[key] = min(best.get(key, np.inf), e["val_logloss"])
    trials = [e for e in ev if e["type"] == "trial" and e["model"] == "gbt" and e["window"] == "2015"]
    assert [t["trial"] for t in trials] == list(range(1, 9)) and "n_estimators" in trials[0]["params"]
    assert ev[-1]["summary"]["headline"]


def test_run_folder_has_every_file_and_column(planted_run):
    validate_folder(planted_run["dir"], planted_run["models"])
    html = (planted_run["dir"] / "report.html").read_text(encoding="utf-8")
    assert "random-K" in html and html.count("<img") >= 3
    cal = pd.read_parquet(planted_run["dir"] / "calibration.parquet")
    assert cal.groupby(["window", "model", "class"])["bin"].nunique().max() <= 10
    assert set(cal["class"]) == {"target", "stop", "timeout"}
    assert "overall" in set(cal.window)


# ----- section 9.1/9.2: saved models and the ranker -----
def test_saved_model_layout(planted_run):
    root = planted_run["models"] / planted_run["run_id"]
    sets = json.loads((root / "modelset.json").read_text())
    assert [s["window"] for s in sets] == ["2014", "2015", "2016", "2017"]
    assert {"window", "train_start", "train_end", "test_year", "path"} <= set(sets[0])
    for s in sets:
        for f in ("preprocess.joblib", "model.joblib", "calibrator.joblib", "meta.json"):
            assert (root / s["path"] / f).is_file()
    meta = json.loads((root / "2016" / "meta.json").read_text())
    for key in ("run_id", "window", "model_type", "train_start", "train_end", "test_year", "features", "setup_categories",
                "avg_timeout_R", "hyperparameters", "calibration_method", "metrics", "training_table_hash", "config_hash",
                "library_versions", "created_at"):
        assert key in meta, key
    assert meta["model_type"] == "gbt" and meta["run_id"] == planted_run["run_id"] and len(meta["features"]) == 20
    assert (root / "alt_models" / "logistic" / "modelset.json").is_file()      # the other model type is kept too


def test_for_date_never_returns_a_model_trained_on_that_date(planted_run):
    ms = ModelSet.load(planted_run["models"] / planted_run["run_id"])
    emb = planted_run["events"][0]["config"]["walk_forward"]["embargo_days"]
    rng = np.random.default_rng(0)
    for d in pd.bdate_range("2014-01-02", "2018-06-01")[:: 7]:
        try:
            r = ms.for_date(d)
        except LookupError:
            assert d <= pd.Timestamp("2014-01-03")                               # only before the first model existed
            continue
        end = pd.Timestamp(r.meta["train_end"])
        assert np.busday_offset(end.date(), emb, roll="forward") < np.datetime64(d.date())
        assert end < d
    assert ms.for_date("2016-03-01").meta["window"] == "2016"                    # newest model that qualifies
    assert ms.for_date("2015-12-30").meta["window"] == "2015"                    # 2016's model is not ready yet at year end
    with pytest.raises(LookupError):
        ms.for_date("2013-06-01")
    assert ms.for_date("2030-01-01").meta["window"] == "2017"


def _candidates(planted_run, n=100):
    t = pd.read_parquet(planted_run["data"])
    return t[pd.to_datetime(t.signal_date).dt.year == 2016].head(n)


def test_score_output_shape_and_values(planted_run):
    r = ModelSet.load(planted_run["models"] / planted_run["run_id"]).for_date("2016-03-01")
    c = _candidates(planted_run)
    out = r.score(c[r.feature_names + ["setup", "cost_r"]])
    assert list(out.columns) == ["p_target", "p_stop", "p_timeout", "ev_r"] and out.index.equals(c.index)
    assert np.allclose(out[["p_target", "p_stop", "p_timeout"]].sum(axis=1), 1.0)
    pd.testing.assert_series_equal(out["ev_r"], 2 * out.p_target - out.p_stop + out.p_timeout * r.meta["avg_timeout_R"] - c["cost_r"], check_names=False)
    # the same rows scored in the run (2016 window) get the same probabilities
    p = rs.load_run(planted_run["runs"], planted_run["run_id"])["predictions"]
    p = p[(p.model == "gbt") & (p.window == "2016")].set_index("signal_id").loc[c["signal_id"]]
    assert np.allclose(p["p_target"].to_numpy(), out["p_target"].to_numpy(), atol=1e-6)
    assert out.loc[c.index[:1]].shape == (1, 4) and r.score(c.iloc[:0][r.feature_names + ["setup", "cost_r"]]).empty


def test_score_raises_on_missing_or_extra_columns(planted_run):
    r = ModelSet.load(planted_run["models"] / planted_run["run_id"]).for_date("2016-03-01")
    c = _candidates(planted_run)[r.feature_names + ["setup", "cost_r"]]
    with pytest.raises(ValueError, match="missing"):
        r.score(c.drop(columns=[r.feature_names[3]]))
    with pytest.raises(ValueError, match="extra"):
        r.score(c.assign(f_new_feature=1.0))
    with pytest.raises(ValueError, match="cost_r"):
        r.score(c.drop(columns=["cost_r"]))
    with pytest.raises(ValueError, match="setup"):
        r.score(c.drop(columns=["setup"]))
    with pytest.raises(ValueError, match="numeric"):
        r.score(c.assign(**{r.feature_names[0]: "abc"}))
    nan_row = c.copy(); nan_row.iloc[0, :5] = np.nan
    assert r.score(nan_row).notna().all().all()                                  # missing values are handled


def test_score_100_rows_in_under_50_ms(planted_run):
    r = MLRanker.load(planted_run["models"] / planted_run["run_id"] / "2016")
    c = _candidates(planted_run)[r.feature_names + ["setup", "cost_r"]]
    times = []
    for _ in range(7):
        t = time.perf_counter(); r.score(c); times.append(time.perf_counter() - t)
    assert min(times) < 0.05 and times[0] < 0.05, times                          # including the first call


def test_every_model_type_loads_and_scores(planted_run):
    c = _candidates(planted_run)
    r = ModelSet.load(planted_run["models"] / planted_run["run_id"] / "alt_models" / "logistic").for_date("2016-03-01")
    assert r.meta["model_type"] == "logistic"
    assert np.allclose(r.score(c[r.feature_names + ["setup", "cost_r"]])[["p_target", "p_stop", "p_timeout"]].sum(axis=1), 1.0)


def test_score_command_line(planted_run, tmp_path, capsys):
    from ml import score
    c = _candidates(planted_run)
    src, out = tmp_path / "c.parquet", tmp_path / "o.parquet"
    c.to_parquet(src, index=False)
    assert score.main(["--models", str(planted_run["models"] / planted_run["run_id"]), "--date", "2016-03-01", "--data", str(src), "--out", str(out)]) == 0
    o = pd.read_parquet(out)
    assert len(o) == 100 and o["ev_r"].is_monotonic_decreasing and "p_target" in o


# ----- section 9.3: the Studio-facing API -----
def test_api_lists_and_loads_runs(planted_run, use_runs):
    use_runs(planted_run)
    runs = api.list_runs()
    r = next(x for x in runs if x["run_id"] == planted_run["run_id"])
    assert set(r) == {"run_id", "created_at", "dataset_path", "dataset_hash", "status", "models", "headline"}
    assert r["status"] == "completed" and r["models"] == ["logistic", "gbt"] and "percentile" in r["headline"]
    loaded = api.load_run(planted_run["run_id"])
    assert loaded["economic"]["gbt"]["n_trades"] > 0 and isinstance(loaded["metrics"], pd.DataFrame)
    with pytest.raises(KeyError):
        api.load_run("does-not-exist")


def test_run_count_counts_every_run_including_cancelled_and_failed(work, use_runs):
    data = make_table(work, "count", rows=3000, end="2015-12-31")
    other = make_table(work, "count2", rows=3000, end="2015-12-31", seed=9)
    run = {"runs": work / "runs_count", "models": work / "models_count"}
    use_runs(run)
    h1, h2 = api.dataset_hash(data), api.dataset_hash(other)
    assert h1 != h2 and api.run_count(h1) == 0
    cfg = fast_config(models=["logistic"], logistic={"trials": 2})
    api.start_training(str(data), cfg)
    assert api.run_count(h1) == 1 and api.run_count(h2) == 0
    cancel_cfg = fast_config(models=["gbt"], gbt={"trials": 30, "n_estimators": [50, 100]})

    def cancel_on_first_trial(e):
        if e["type"] == "trial":
            api.cancel(e["run_id"])

    rid = api.start_training(str(data), cancel_cfg, cancel_on_first_trial)
    assert api.run_count(h1) == 2                                                   # the cancelled run counts
    api.start_training(str(other), cfg)
    assert api.run_count(h1) == 2 and api.run_count(h2) == 1
    assert next(r for r in api.list_runs() if r["run_id"] == rid)["status"] == "cancelled"


def test_cancel_leaves_a_complete_cancelled_run(work, use_runs):
    data = make_table(work, "cancel", rows=3000, end="2015-12-31")
    run = {"runs": work / "runs_cancel", "models": work / "models_cancel"}
    use_runs(run)
    seen: list[dict] = []

    def hook(e):
        seen.append(e)
        if e["type"] == "trial" and e["trial"] == 3:
            assert api.cancel(e["run_id"]) is True

    rid = api.start_training(str(data), fast_config(models=["gbt"], gbt={"trials": 40, "n_estimators": [50, 100]}), hook)
    validate_events(seen)
    assert seen[-1]["status"] == "cancelled"
    assert sum(e["type"] == "trial" for e in seen) <= 4                              # it stopped promptly
    assert not any(e["type"] == "evaluation_finished" for e in seen)
    validate_folder(run["runs"] / rid, run["models"])                                # every file is still there
    assert json.loads((run["runs"] / rid / "economic.json").read_text()) == {}
    assert api.cancel(rid) is False                                                  # already finished
    with pytest.raises(KeyError):
        api.cancel("nope")


def test_cancel_from_another_thread(work, use_runs):
    data = make_table(work, "cancel2", rows=3000, end="2015-12-31")
    run = {"runs": work / "runs_cancel2", "models": work / "models_cancel2"}
    use_runs(run)
    started = threading.Event()
    ids: list[str] = []

    def hook(e):
        if e["type"] == "run_started":
            ids.append(e["run_id"]); started.set()

    result: list[str] = []
    t = threading.Thread(target=lambda: result.append(api.start_training(str(data), fast_config(models=["gbt"], gbt={"trials": 40, "n_estimators": [50, 100]}), hook)))
    t.start()
    assert started.wait(30)
    assert next(r for r in api.list_runs() if r["run_id"] == ids[0])["status"] == "running"
    api.cancel(ids[0])
    t.join(60)
    assert not t.is_alive() and result == ids
    assert next(r for r in api.list_runs() if r["run_id"] == ids[0])["status"] == "cancelled"


def test_cancel_works_across_processes_through_the_cancel_file(work, use_runs):
    """A run in another process cannot be reached through memory, so cancel() falls back to a file."""
    data = make_table(work, "cancel3", rows=3000, end="2015-12-31")
    run = {"runs": work / "runs_cancel3", "models": work / "models_cancel3"}
    use_runs(run)

    def hook(e):
        if e["type"] == "run_started":                                    # simulate "not in this process"
            rs.unregister_active(e["run_id"])
            assert api.cancel(e["run_id"]) is True
            assert (run["runs"] / e["run_id"] / "CANCEL").exists()

    rid = api.start_training(str(data), fast_config(models=["logistic"], logistic={"trials": 10}), hook)
    assert next(r for r in api.list_runs() if r["run_id"] == rid)["status"] == "cancelled"
    assert not (run["runs"] / rid / "CANCEL").exists()


def test_failure_is_recorded_not_raised(work, use_runs, monkeypatch):
    data = make_table(work, "fail", rows=3000, end="2015-12-31")
    run = {"runs": work / "runs_fail", "models": work / "models_fail"}
    use_runs(run)
    import ml.pipeline as pl

    def boom(*a, **k):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(pl, "tune", boom)
    events: list[dict] = []
    rid = api.start_training(str(data), fast_config(models=["gbt"]), events.append)
    validate_events(events)
    assert [e["type"] for e in events][-2:] == ["error", "run_finished"] and events[-1]["status"] == "failed"
    assert "synthetic failure" in events[-2]["message"] and "Traceback" in events[-2]["detail"]
    validate_folder(run["runs"] / rid, run["models"])
    assert next(r for r in api.list_runs() if r["run_id"] == rid)["status"] == "failed"


def test_api_refuses_a_failing_data_check_without_recording(work, use_runs):
    bad = work / "bad.parquet"
    pd.read_parquet(make_table(work, "tmpbad", rows=3000, end="2015-12-31")).drop(columns=["label"]).to_parquet(bad)
    run = {"runs": work / "runs_bad", "models": work / "models_bad"}
    use_runs(run)
    with pytest.raises(api.DataCheckError, match="label"):
        api.start_training(str(bad), {})
    assert api.list_runs() == []
