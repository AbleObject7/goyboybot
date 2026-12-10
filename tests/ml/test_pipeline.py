"""End-to-end behaviour on synthetic data where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

from ml import runstore as rs
from ml.pipeline import run_training
from ml.synthetic import PLANTED_FEATURES
from tests.ml.conftest import fast_config, make_table, train


def _status(run):
    return next(e["status"] for e in reversed(run["events"]) if e["type"] == "run_finished")


def _eco(run):
    return rs.load_run(run["runs"], run["run_id"])["economic"]


def test_planted_signal_is_found(planted_run):
    assert _status(planted_run) == "completed"
    eco = _eco(planted_run)
    g = eco["gbt"]
    assert g["percentile"] > 95, g["percentile"]                  # the trees beat random-K above the 95th percentile ...
    assert g["ci_low"] > 0 and len(g["random_k"]) == 200
    assert g["avg_r"] > np.mean([x["avg_r"] for x in g["random_k"]]) + 0.2
    assert eco["logistic"]["percentile"] > 90                      # even the linear baseline finds the main effects
    run = rs.load_run(planted_run["runs"], planted_run["run_id"])
    imp = run["importance"]
    top = imp[imp.model == "gbt"].groupby("feature")["importance"].mean().drop("setup").sort_values(ascending=False)
    assert set(top.index[:5]) == set(PLANTED_FEATURES), list(top.index[:7])      # ... and the planted features rank highest
    m = run["metrics"]
    assert m[(m.model == "gbt") & (m.window == "overall")]["auc_target"].iloc[0] > 0.7


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_false_discovery_on_null_data(work, seed):
    data = make_table(work, f"null{seed}", signal="none", seed=seed)
    run = train(work, data, fast_config(models=["gbt"]), f"null{seed}")
    assert _status(run) == "completed"
    g = _eco(run)["gbt"]
    assert g["percentile"] < 95, g["percentile"]                  # a model with nothing to find is not "significantly better"
    # and the probabilities stay close to the base rates: nothing was memorised
    preds = rs.load_run(run["runs"], run["run_id"])["predictions"]
    assert preds["p_target"].std() < 0.08


def test_plug_and_play_other_columns_features_and_dates(work):
    """A table with other column names, other feature names and count, and another date range: config change only."""
    from ml.synthetic import generate
    table, meta = generate(5000, "2012-03-01", "2022-06-30", "planted", 2, "alt")
    path = work / "alt.parquet"
    table.to_parquet(path, index=False)
    cfg = fast_config(models=["gbt", "logistic"])
    cfg["data"] = {"column_map": meta["column_map_for_config"], "locked_test_start": "2020-01-01",
                   "exclude_features": ["f_age"]}
    run = train(work, path, cfg, "alt")
    assert _status(run) == "completed"
    started = run["events"][0]
    assert started["type"] == "run_started"
    assert [w["window"] for w in started["windows"]] == ["2016", "2017", "2018", "2019"]
    imp = rs.load_run(run["runs"], run["run_id"])["importance"]
    assert set(imp.feature) == (set(meta["feature_names"]) - {"f_age"}) | {"setup"}
    top = imp[imp.model == "gbt"].groupby("feature")["importance"].mean().sort_values(ascending=False).index[0]
    assert top in ("f_width", "f_speed", "f_room")
    assert _eco(run)["gbt"]["n_trades"] > 0


def test_a_config_with_only_the_data_path_runs_end_to_end(work):
    data = make_table(work, "defaults", rows=2500, start="2011-01-01", end="2015-12-31")
    run = train(work, data, {"data": {"path": str(data)}}, "defaults")
    assert _status(run) == "completed"
    cfg = rs.load_run(run["runs"], run["run_id"])["config"]
    assert cfg["gbt"]["trials"] == 50 and cfg["evaluation"]["random_seeds"] == 200 and cfg["models"] == ["logistic", "gbt"]
    trials = [e for e in run["events"] if e["type"] == "trial" and e["model"] == "gbt"]
    assert len(trials) == 50                                       # the default tuning budget, one window
    assert len(_eco(run)["gbt"]["random_k"]) == 200


def test_every_window_scores_only_its_own_test_year(planted_run):
    preds = rs.load_run(planted_run["runs"], planted_run["run_id"])["predictions"]
    table = pd.read_parquet(planted_run["data"])
    year = pd.to_datetime(table.set_index("signal_id")["signal_date"]).dt.year
    got = preds.assign(year=preds["signal_id"].map(year))
    assert (got["year"].astype(str) == got["window"]).all()
    assert got["year"].min() == 2014 and got["year"].max() == 2017  # nothing before the first test year, nothing in the locked period
    assert got.groupby(["window", "model"])["signal_id"].apply(lambda s: s.is_unique).all()


def test_probabilities_sum_to_one_and_calibration_never_hurts_validation(planted_run):
    run = rs.load_run(planted_run["runs"], planted_run["run_id"])
    p = run["predictions"]
    assert np.allclose(p[["p_target", "p_stop", "p_timeout"]].sum(axis=1), 1.0)
    from ml.ranker import ModelSet
    ms = ModelSet.load(planted_run["models"] / planted_run["run_id"])
    for e in ms.windows:
        m = ms.for_date(f"{e['test_year']}-06-01").meta
        assert m["metrics"]["calibration_calibrated_logloss"] <= m["metrics"]["calibration_raw_logloss"] + 1e-9
        assert m["calibration_method"] in ("isotonic", "sigmoid", "none")


def test_ev_in_predictions_follows_the_formula(planted_run):
    run = rs.load_run(planted_run["runs"], planted_run["run_id"])
    p = run["predictions"]
    table = pd.read_parquet(planted_run["data"]).set_index("signal_id")
    from ml.ranker import ModelSet
    ms = ModelSet.load(planted_run["models"] / planted_run["run_id"])
    g = p[(p.model == "gbt") & (p.window == "2016")]
    avg_to = ms.for_date("2016-06-01").meta["avg_timeout_R"]
    cost = table.loc[g["signal_id"], "cost_r"].to_numpy()
    expect = 2 * g["p_target"] - g["p_stop"] + g["p_timeout"] * avg_to - cost
    assert np.allclose(g["ev_r"], expect)
    # average timeout R is the training window's, not the test year's
    train = table[(pd.to_datetime(table.exit_date) <= pd.Timestamp(ms.windows[2]["train_end"])) & (table.label == "timeout")]
    assert avg_to == pytest.approx(train["r_realized"].mean())


def test_same_data_config_and_seed_give_identical_results(work):
    data = make_table(work, "det", rows=3500, start="2010-01-01", end="2015-12-31")
    cfg = fast_config(evaluation={"random_seeds": 30, "bootstrap_resamples": 100})
    a, b = train(work, data, cfg, "det_a"), train(work, data, cfg, "det_b")
    ra, rb = rs.load_run(a["runs"], a["run_id"]), rs.load_run(b["runs"], b["run_id"])
    pd.testing.assert_frame_equal(ra["predictions"], rb["predictions"])
    pd.testing.assert_frame_equal(ra["trials"], rb["trials"])
    pd.testing.assert_frame_equal(ra["importance"], rb["importance"])
    assert ra["economic"] == rb["economic"]
    c = train(work, data, {**cfg, "seed": 7}, "det_c")
    assert not rs.load_run(c["runs"], c["run_id"])["trials"]["val_logloss"].equals(ra["trials"]["val_logloss"])


def test_lightgbm_works_too(work):
    data = make_table(work, "lgb", rows=3000, start="2010-01-01", end="2015-12-31")
    run = train(work, data, fast_config(models=["gbt"], gbt={"library": "lightgbm", "trials": 4, "n_estimators": [30, 100]}), "lgb")
    assert _status(run) == "completed"
    imp = rs.load_run(run["runs"], run["run_id"])["importance"]
    assert imp.groupby(["window", "model"])["importance"].sum().round(6).eq(1.0).all()


def test_final_evaluation_includes_the_locked_years_only_when_asked(work):
    data = make_table(work, "locked", rows=6000, start="2012-01-01", end="2022-12-31")
    cfg = fast_config(models=["logistic"], logistic={"trials": 2})
    normal = train(work, data, cfg, "lock_a")
    assert [w["window"] for w in normal["events"][0]["windows"]][-1] == "2020"
    final = train(work, data, {**cfg, "data": {"final_evaluation": True}}, "lock_b")
    assert [w["window"] for w in final["events"][0]["windows"]][-1] == "2022"
