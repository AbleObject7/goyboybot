"""Calibration, expected value, the economic test and config: small units with known answers."""
import numpy as np
import pandas as pd
import pytest
import yaml

from ml import api
from ml import config as cfgmod
from ml.calibration import Calibrator, choose_and_fit, logloss3
from ml.ev import expected_value
from ml.evaluate import economic_test, prediction_metrics


# ----------------------------- expected value ----------------------------- #
def test_expected_value_formula():
    P = np.array([[0.5, 0.3, 0.2], [0.1, 0.8, 0.1]])
    ev = expected_value(P, avg_timeout_r=0.1, cost_r=np.array([0.05, 0.05]))
    assert ev[0] == pytest.approx(2 * 0.5 - 0.3 + 0.2 * 0.1 - 0.05)
    assert ev[1] == pytest.approx(2 * 0.1 - 0.8 + 0.1 * 0.1 - 0.05)


def test_ev_ranks_by_payoff_not_by_raw_probability():
    # A has the higher p_target, but a much higher stop probability and cost
    A = np.array([[0.40, 0.55, 0.05]]); B = np.array([[0.30, 0.20, 0.50]])
    assert expected_value(A, 0.0, 0.0)[0] < expected_value(B, 0.0, 0.0)[0]
    assert expected_value(B, 0.0, 0.0)[0] > expected_value(B, 0.0, 0.4)[0]


# ----------------------------- calibration ----------------------------- #
def _overconfident(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.dirichlet([2, 3, 1.5], n)
    y = np.array([rng.choice(3, p=p) for p in true])
    sharp = true ** 2.5
    return sharp / sharp.sum(1, keepdims=True), y


def test_calibrated_probabilities_sum_to_one_and_are_valid():
    P, y = _overconfident()
    for method in ("isotonic", "sigmoid", "none"):
        out = Calibrator(method).fit(P[:2000], y[:2000]).transform(P[2000:])
        assert np.allclose(out.sum(axis=1), 1.0)
        assert (out > 0).all() and (out <= 1).all()


def test_calibration_fixes_overconfident_probabilities_and_never_hurts_held_out():
    P, y = _overconfident()
    cal, info = choose_and_fit(P[:2000], y[:2000])
    assert info["method"] in ("isotonic", "sigmoid")
    assert info["calibrated_logloss"] < info["raw_logloss"] - 0.01
    assert logloss3(y[2000:], cal.transform(P[2000:])) < logloss3(y[2000:], P[2000:])


def test_calibration_keeps_the_raw_probabilities_when_they_are_already_good():
    rng = np.random.default_rng(1)
    P = rng.dirichlet([2, 3, 1.5], 4000)
    y = np.array([rng.choice(3, p=p) for p in P])
    _, info = choose_and_fit(P, y)
    assert info["calibrated_logloss"] <= info["raw_logloss"] + 1e-12     # 'none' is a candidate, so it cannot get worse


def test_prediction_metrics_perfect_and_uninformative():
    y = np.array([0, 1, 2, 0, 1, 2])
    perfect = np.eye(3)[y] * 0.98 + 0.01
    m = prediction_metrics(y, perfect)
    assert m["auc_target"] == pytest.approx(1.0) and m["logloss"] < 0.05 and m["brier"] < 0.01
    flat = prediction_metrics(y, np.full((6, 3), 1 / 3))
    assert flat["logloss"] == pytest.approx(np.log(3)) and flat["auc_target"] == pytest.approx(0.5)
    assert flat["brier"] == pytest.approx(2 / 3)


# ----------------------------- economic test ----------------------------- #
def _preds(rows):
    df = pd.DataFrame(rows, columns=["signal_date", "exit_date", "ev_r", "r_realized"])
    df["signal_date"] = pd.to_datetime(df["signal_date"]); df["exit_date"] = pd.to_datetime(df["exit_date"])
    return df


def test_slots_ev_ranking_and_ev_filter_with_a_handmade_example():
    # K=1. Day 1: A (ev .5, held until day 4) beats B (ev .2). Day 2 and 3: the slot is busy. Day 4: A has exited
    # (exits are processed before the strategy runs), so C (ev .9) is taken. Day 5: D has ev<=0 and is skipped.
    p = _preds([
        ("2020-01-01", "2020-01-04", 0.5, 2.0), ("2020-01-01", "2020-01-02", 0.2, -1.0),
        ("2020-01-02", "2020-01-03", 0.9, 5.0),
        ("2020-01-04", "2020-01-05", 0.9, 1.0), ("2020-01-04", "2020-01-05", 0.1, 3.0),
        ("2020-01-05", "2020-01-06", -0.1, 4.0),
    ])
    e = economic_test(p, K=1, n_seeds=20, block_days=2, n_resamples=100, seed=0)
    assert e["n_trades"] == 2
    assert e["total_r"] == pytest.approx(3.0) and e["avg_r"] == pytest.approx(1.5)
    assert len(e["random_k"]) == 20 and e["ci_low"] <= e["avg_r"] <= e["ci_high"]


def test_more_slots_take_more_trades():
    p = _preds([("2020-01-01", "2020-01-10", 0.3, 1.0), ("2020-01-01", "2020-01-10", 0.2, 1.0), ("2020-01-01", "2020-01-10", 0.1, 1.0)])
    assert economic_test(p, 2, 5, 5, 50, 0)["n_trades"] == 2
    assert economic_test(p, 6, 5, 5, 50, 0)["n_trades"] == 3


def test_a_perfect_model_is_at_the_top_of_the_random_distribution_and_a_bad_one_at_the_bottom():
    rng = np.random.default_rng(0)
    n = 1500
    days = pd.bdate_range("2020-01-01", periods=300).to_numpy()[rng.integers(0, 300, n)]
    r = rng.choice([2.0, -1.0], n, p=[0.3, 0.7])
    base = pd.DataFrame({"signal_date": days, "exit_date": days + np.timedelta64(3, "D"), "r_realized": r})
    best = economic_test(base.assign(ev_r=r + 0.01), 3, 100, 20, 100, 1)       # ranks by the true outcome
    worst = economic_test(base.assign(ev_r=-r + 3.0), 3, 100, 20, 100, 1)       # ranks backwards (all EV > 0)
    assert best["percentile"] > 99 and worst["percentile"] < 1
    assert best["avg_r"] > worst["avg_r"]


def test_economic_test_is_deterministic_and_unbiased_for_noise_scores():
    rng = np.random.default_rng(3)
    n = 1500
    days = pd.bdate_range("2020-01-01", periods=300).to_numpy()[rng.integers(0, 300, n)]
    base = pd.DataFrame({"signal_date": days, "exit_date": days + np.timedelta64(4, "D"), "r_realized": rng.normal(0, 1, n)})
    ev = rng.normal(0.1, 0.05, n)
    a = economic_test(base.assign(ev_r=ev), 3, 50, 20, 50, 7)
    assert a == economic_test(base.assign(ev_r=ev), 3, 50, 20, 50, 7)           # same inputs, same output
    pct = [economic_test(base.assign(ev_r=np.random.default_rng(s).normal(0.1, 0.05, n)), 3, 100, 20, 50, 7)["percentile"]
           for s in range(30)]
    assert 25 < np.mean(pct) < 75                                              # noise scores land mid-distribution on average


# ----------------------------- config and schema ----------------------------- #
def test_template_config_equals_the_defaults():
    raw = yaml.safe_load(open("configs/ml.template.yaml", encoding="utf-8"))
    assert cfgmod.normalize(cfgmod.merge(cfgmod.default_config(), cfgmod._stringify(raw))) == cfgmod.default_config()


def test_schema_describes_every_default_setting():
    schema = api.config_schema()
    keys = [s["key"] for s in schema]
    assert len(keys) == len(set(keys)) and "gbt.trials" in keys
    for s in schema:
        assert set(s) == {"key", "section", "type", "default", "min", "max", "choices", "description"}
        assert s["description"]
    flat = cfgmod._flatten(api.default_config())
    assert set(flat) == set(keys)
    assert {s["key"]: s["default"] for s in schema} == flat


def test_load_save_roundtrip_and_partial_config(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("data:\n  path: some.parquet\n", encoding="utf-8")
    cfg = api.load_config(p)
    assert cfg["data"]["path"] == "some.parquet" and cfg["gbt"]["trials"] == 50    # everything else is the default
    out = tmp_path / "saved.yaml"
    api.save_config(cfg, out)
    assert api.load_config(out) == cfg


@pytest.mark.parametrize("bad", [
    {"nonsense": 1}, {"gbt": {"typo": 1}}, {"gbt": {"trials": 51}}, {"gbt": {"max_depth": [6, 2]}},
    {"models": []}, {"models": ["svm"]}, {"gbt": {"library": "catboost"}}, {"walk_forward": {"calibration_fraction": 0.9}},
    {"seed": -1}, {"data": {"start": "not-a-date"}}, {"evaluation": {"random_seeds": 5}},
])
def test_invalid_settings_are_rejected_with_a_message(bad):
    with pytest.raises(cfgmod.ConfigError) as e:
        cfgmod.normalize(cfgmod.merge(cfgmod.default_config(), bad))
    assert str(e.value)
