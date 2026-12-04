"""The mock backend honours the contract (Part 1, section 9.3 to 9.6)."""
import json
import threading
from pathlib import Path

import pytest

from conftest import EVENT_FIELDS, RUN_FILES, assert_valid_event
from ml.studio import mock_api


def train(path, cfg=None, on_event=None):
    return mock_api.start_training(path, cfg or mock_api.default_config(), on_event=on_event)


def test_schema_covers_the_template_config():
    schema = mock_api.config_schema()
    keys = {s["key"] for s in schema}
    assert {"data.path", "data.column_map", "data.exclude_features", "data.start", "data.locked_test_start", "data.final_evaluation",
            "walk_forward.first_test_year", "walk_forward.embargo_days", "walk_forward.calibration_fraction", "models", "gbt.library",
            "gbt.trials", "gbt.max_depth", "gbt.learning_rate", "gbt.n_estimators", "evaluation.max_positions", "evaluation.random_seeds",
            "evaluation.bootstrap_block_days", "seed"} <= keys
    for s in schema:
        assert set(s) == {"key", "section", "type", "default", "min", "max", "choices", "description"}
        assert s["description"]


def test_default_config_matches_schema_defaults():
    cfg = mock_api.default_config()
    assert cfg["gbt"]["trials"] == 50 and cfg["models"] == ["logistic", "gbt"] and cfg["data"]["locked_test_start"] == "2021-01-01"


def test_config_save_load_roundtrip(tmp_path):
    cfg = mock_api.default_config()
    cfg["gbt"]["trials"] = 12
    cfg["data"]["start"] = "2011-02-03"
    mock_api.save_config(cfg, tmp_path / "c.yaml")
    assert mock_api.load_config(tmp_path / "c.yaml") == cfg


def test_load_config_fills_missing_keys_and_reads_yaml_dates(tmp_path):
    (tmp_path / "partial.yaml").write_text("gbt:\n  trials: 7\ndata:\n  start: 2012-01-01\n")
    cfg = mock_api.load_config(tmp_path / "partial.yaml")
    assert cfg["gbt"]["trials"] == 7 and cfg["gbt"]["library"] == "xgboost" and cfg["data"]["start"] == "2012-01-01"


def test_check_good_dataset(demo_files):
    rep = mock_api.check(demo_files["good"], mock_api.default_config())
    assert rep["ok"] is True and rep["errors"] == []
    s = rep["summary"]
    assert set(s) == {"rows", "features", "date_range", "label_mix_by_year", "windows"}
    assert s["rows"] == 4500 and all(f.startswith("f_") for f in s["features"])
    assert [w["window"] for w in s["windows"]] == ["2014", "2015", "2016", "2017", "2018", "2019", "2020"]
    for w in s["windows"]:
        assert set(w) == {"window", "train_start", "train_end", "test_start", "test_end"}
        assert w["train_end"] < w["test_start"] <= w["test_end"] < "2021-01-01"
    mix = s["label_mix_by_year"]["2012"]
    assert set(mix) == {"target", "stop", "timeout"} and sum(mix.values()) == pytest.approx(1, abs=1e-3)


def test_check_broken_dataset_reports_every_problem(demo_files):
    rep = mock_api.check(demo_files["broken"], mock_api.default_config())
    assert rep["ok"] is False
    codes = {e["code"] for e in rep["errors"]}
    assert {"missing_column", "bad_label", "exit_before_entry"} <= codes
    assert {"constant_feature", "empty_feature"} <= {w["code"] for w in rep["warnings"]}
    for issue in rep["errors"] + rep["warnings"]:
        assert set(issue) == {"code", "message", "fix"} and issue["fix"]


def test_column_map_repairs_a_renamed_column(demo_files):
    cfg = mock_api.default_config()
    cfg["data"]["column_map"] = {"setup_type": "setup"}
    codes = {e["code"] for e in mock_api.check(demo_files["broken"], cfg)["errors"]}
    assert "missing_column" not in codes


def test_check_missing_file():
    rep = mock_api.check("/nope/none.parquet", mock_api.default_config())
    assert rep["ok"] is False and rep["errors"][0]["code"] == "file_not_found"


def test_excluded_features_leave_the_feature_list(demo_files):
    cfg = mock_api.default_config()
    cfg["data"]["exclude_features"] = ["f_zone_width"]
    assert "f_zone_width" not in mock_api.check(demo_files["good"], cfg)["summary"]["features"]


def test_events_follow_contract_and_run_folder_is_complete(demo_files, tmp_path):
    events = []
    run_id = train(demo_files["good"], on_event=events.append)
    assert events[0]["type"] == "run_started" and events[-1]["type"] == "run_finished" and events[-1]["status"] == "completed"
    for e in events:
        assert_valid_event(e)
        assert e["run_id"] == run_id
    assert {e["type"] for e in events} == set(EVENT_FIELDS) - {"error"}
    fractions = [e["fraction"] for e in events if e["type"] == "progress"]
    assert fractions == sorted(fractions) and 0 <= fractions[0] and fractions[-1] == 1.0
    assert events[0]["models"] == ["logistic", "gbt"] and len(events[0]["windows"]) == 7
    trials = [e for e in events if e["type"] == "trial"]
    assert 40 <= len(trials) <= 60                                   # about 50 trials in total
    bests = [t["val_logloss"] for t in trials if t["is_best"] and t["window"] == trials[0]["window"]]
    assert bests == sorted(bests, reverse=True)                      # every new best improves
    # run folder (9.6)
    folder = Path(mock_api._runs_dir()) / run_id
    assert {p.name for p in folder.iterdir()} == RUN_FILES
    assert [json.loads(l) for l in (folder / "events.jsonl").read_text().splitlines()] == events
    eco = json.loads((folder / "economic.json").read_text())
    assert set(eco) == {"logistic", "gbt"}
    for res in eco.values():
        assert {"avg_r", "total_r", "n_trades", "percentile", "ci_low", "ci_high", "random_k"} <= set(res)
        assert len(res["random_k"]) == 200 and set(res["random_k"][0]) == {"seed", "avg_r", "total_r"}
        assert res["ci_low"] < res["avg_r"] < res["ci_high"] and 0 <= res["percentile"] <= 100
    run = mock_api.load_run(run_id)
    assert list(run["metrics"].columns) == ["window", "model", "logloss", "brier", "auc_target"]
    assert list(run["trials"].columns) == ["window", "model", "trial", "params", "val_logloss"]
    assert json.loads(run["trials"]["params"].iloc[0])["max_depth"] >= 2
    assert list(run["predictions"].columns) == ["signal_id", "window", "model", "p_target", "p_stop", "p_timeout", "ev_r", "label", "r_realized"]
    assert (run["predictions"][["p_target", "p_stop", "p_timeout"]].sum(axis=1) - 1).abs().max() < 1e-9
    assert list(run["calibration"].columns) == ["window", "model", "class", "bin", "predicted_mean", "actual_rate", "count"]
    assert list(run["importance"].columns) == ["window", "model", "feature", "importance"]
    assert run["report"].lower().startswith("<!doctype html")


def test_list_runs_and_run_count(demo_files):
    assert mock_api.list_runs() == []
    run_id = train(demo_files["good"])
    [row] = mock_api.list_runs()
    assert set(row) == {"run_id", "created_at", "dataset_path", "dataset_hash", "status", "models", "headline"}
    assert row["run_id"] == run_id and row["status"] == "completed" and row["headline"]
    assert mock_api.run_count(row["dataset_hash"]) == 1
    train(demo_files["good"])
    assert mock_api.run_count(row["dataset_hash"]) == 2 and mock_api.run_count("0000") == 0


def test_cancel_keeps_the_run_with_status_cancelled(demo_files, monkeypatch):
    monkeypatch.setenv("STUDIO_MOCK_SPEED", "20")
    events, ids = [], []

    def on_event(e):
        events.append(e)
        if e["type"] == "trial" and not ids:
            ids.append(e["run_id"])
            assert mock_api.cancel(e["run_id"]) is True

    run_id = train(demo_files["good"], on_event=on_event)
    assert events[-1]["type"] == "run_finished" and events[-1]["status"] == "cancelled"
    assert "evaluation_finished" not in {e["type"] for e in events}
    assert {p.name for p in (Path(mock_api._runs_dir()) / run_id).iterdir()} == RUN_FILES
    assert mock_api.list_runs()[0]["status"] == "cancelled"
    assert mock_api.run_count(mock_api.list_runs()[0]["dataset_hash"]) == 1          # cancelled runs count too


def test_cancel_unknown_run_raises():
    with pytest.raises(KeyError):
        mock_api.cancel("does-not-exist")


@pytest.mark.parametrize("patch", [
    {"walk_forward": {"first_test_year": 2021}},
    {"walk_forward": {"first_test_year": 2023}},
    {"data": {"start": "2021-01-01"}},
])
def test_locked_test_period_is_refused(demo_files, patch):
    cfg = mock_api._merge(mock_api.default_config(), patch)
    with pytest.raises(ValueError, match="locked"):
        train(demo_files["good"], cfg)
    assert mock_api.list_runs() == []                                # nothing started, nothing recorded


def test_windows_never_reach_the_locked_period(demo_files):
    rep = mock_api.check(demo_files["good"], mock_api.default_config())
    assert max(w["test_end"] for w in rep["summary"]["windows"]) < "2021-01-01"


def test_failed_check_refuses_training(demo_files):
    with pytest.raises(ValueError, match="check failed"):
        train(demo_files["broken"])


def test_backend_selection_is_lazy(monkeypatch):
    from ml.studio import backend
    assert backend.name() == "mock" and backend.api() is mock_api
    monkeypatch.setenv("STUDIO_BACKEND", "nonsense")
    with pytest.raises(RuntimeError):
        backend.name()


def test_mock_mode_never_imports_the_real_api():
    """Checked in a fresh interpreter: other tests in the same session may legitimately have imported ml.api."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    code = ("import sys; from ml.studio import backend, server; backend.api(); "
            "assert 'ml.api' not in sys.modules, 'ml.api was imported in mock mode'")
    env = {**__import__("os").environ, "STUDIO_BACKEND": "mock", "PYTHONPATH": str(root)}
    res = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
