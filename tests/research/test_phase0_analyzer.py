"""Phase 0 analyzer on hand-built event tables with known answers."""
import numpy as np
import pandas as pd
import pytest

from research.phase0_v1 import analyze, smd

CAL = list(pd.bdate_range("2015-01-01", periods=6000))


def events(outcomes, pos=0.5, side="support", start=0, step=1, ticker="AAA"):
    """outcomes: list of resolution strings. One event per `step` calendar days from `start`."""
    rows = []
    for k, res in enumerate(outcomes):
        p = pos[k] if isinstance(pos, (list, tuple, np.ndarray)) else pos
        rows.append({"ticker": ticker, "event_id": f"{ticker}:{k}", "activation_date": CAL[start + k * step],
                     "side": side if isinstance(side, str) else side[k], "resolution": res,
                     "pos_in_range": p, "dist_high_atr": 3.0 + p, "dist_low_atr": 3.0 - p, "atr_pct": 0.02,
                     "approach_speed": 1.0, "pivot_count": 2, "freshness": 10,
                     "mfe_atr": 1.0, "mae_atr": 0.5, "sessions_to_resolution": 3})
    return pd.DataFrame(rows)


R, B = "reaction", "break"


def test_smd():
    assert smd([1, 2, 3], [1, 2, 3]) == 0
    assert smd([0, 0, 1, 1], [1, 1, 1, 1]) == pytest.approx(-0.5 / np.sqrt((1 / 3) / 2))


def test_unstratified_delta_and_exclusions():
    real = events([R] * 6 + [B] * 4 + ["ambiguous"] * 2 + ["timeout", "expired", None], step=7)
    plac = events([R] * 4 + [B] * 6 + ["ambiguous"], step=7)
    rep = analyze(real, plac, CAL, {"n_boot": 200})
    assert not rep["stratified"]
    assert rep["p_real"] == pytest.approx(0.6) and rep["p_placebo"] == pytest.approx(0.4)
    assert rep["delta"] == pytest.approx(0.2)
    assert (rep["n_real"], rep["n_placebo"]) == (10, 10)
    assert (rep["ambiguous_real"], rep["ambiguous_placebo"]) == (2, 1)
    assert rep["counts_real"]["timeout"] == 1 and rep["counts_real"]["expired"] == 1
    # alternative definition: timeouts count as "no reaction"
    assert rep["alt_timeout_as_no_reaction"]["p_real"] == pytest.approx(6 / 11)


def test_stratifies_by_position_in_range_when_unbalanced():
    real = events([R] * 6 + [B] * 2 + [R] + [B], pos=[0.9] * 8 + [0.1] * 2, step=5)
    plac = events([R] * 2 + [R] * 2 + [B] * 6, pos=[0.9] * 2 + [0.1] * 8, step=5)
    rep = analyze(real, plac, CAL, {"n_strata": 2, "n_boot": 200, "balance_method": "position"})
    assert rep["balance"]["pos_in_range"] > 0.1
    assert rep["stratified"]
    # high stratum: 0.75 - 1.0 = -0.25; low: 0.5 - 0.25 = +0.25; weights = real counts 8/10, 2/10
    assert rep["delta"] == pytest.approx(0.8 * -0.25 + 0.2 * 0.25)
    assert rep["delta_unstratified"] == pytest.approx(0.7 - 0.4)


def test_propensity_is_the_default_and_matches_hand_example():
    """Only position-related features differ, so propensity strata = position strata here."""
    real = events([R] * 6 + [B] * 2 + [R] + [B], pos=[0.9] * 8 + [0.1] * 2, step=5)
    plac = events([R] * 2 + [R] * 2 + [B] * 6, pos=[0.9] * 2 + [0.1] * 8, step=5)
    rep = analyze(real, plac, CAL, {"n_strata_propensity": 2, "n_boot": 200})
    assert rep["balance_method"] == "propensity" and rep["stratified"]
    assert rep["delta"] == pytest.approx(0.8 * -0.25 + 0.2 * 0.25)


def test_propensity_balances_a_feature_position_misses():
    """Placebo events approach faster and react more because of it; real and placebo
    have the same position in range. Position strata can't fix it, propensity strata do."""
    rng = np.random.default_rng(11)
    n = 5000
    def make(speed_mean, k):
        speed = rng.gamma(2.0, speed_mean / 2.0, n)
        y = rng.random(n) < 0.4 + 0.15 * np.minimum(speed, 2) / 2   # outcome depends on speed only
        df = events([R if v else B for v in y], pos=list(rng.random(n)), step=1, ticker=k)
        df["approach_speed"] = speed
        return df
    real, plac = make(0.8, "RR"), make(1.6, "PP")
    pos_rep = analyze(real, plac, CAL, {"balance_method": "position", "n_boot": 200})
    ps_rep = analyze(real, plac, CAL, {"n_boot": 200})
    assert abs(ps_rep["balance"]["approach_speed"]) > 0.3
    assert pos_rep["delta"] < -0.025                      # biased: no true difference exists
    assert abs(ps_rep["delta"]) < 0.02                    # bias removed
    assert abs(ps_rep["balance_after"]["approach_speed"]) < 0.05


def test_bootstrap_ci_deterministic_and_contains_delta():
    rng = np.random.default_rng(0)
    real = events(list(rng.choice([R, B], 600, p=[0.6, 0.4])), pos=list(rng.random(600)), step=3)
    plac = events(list(rng.choice([R, B], 600, p=[0.5, 0.5])), pos=list(rng.random(600)), step=3)
    a = analyze(real, plac, CAL, {"n_boot": 500, "seed": 1})
    b = analyze(real, plac, CAL, {"n_boot": 500, "seed": 1})
    assert (a["ci_low"], a["ci_high"]) == (b["ci_low"], b["ci_high"])
    assert a["ci_low"] <= a["delta"] <= a["ci_high"]
    assert a["n_blocks"] == len({i // 20 for i in range(0, 1800, 3)})


def test_single_block_gives_zero_width_ci():
    real = events([R] * 6 + [B] * 4)  # 10 consecutive days -> one 20-session block
    plac = events([R] * 4 + [B] * 6)
    rep = analyze(real, plac, CAL, {"n_boot": 100})
    assert rep["n_blocks"] == 1 and rep["ci_low"] == rep["ci_high"] == pytest.approx(0.2)


def test_gate():
    rng = np.random.default_rng(3)
    pos = list(rng.random(1500))
    strong = analyze(events(list(rng.choice([R, B], 1500, p=[0.62, 0.38])), pos=pos, step=1),
                     events(list(rng.choice([R, B], 1500, p=[0.50, 0.50])), pos=pos, step=1), CAL, {"n_boot": 300})
    assert strong["passes_delta_criterion"]
    null = analyze(events(list(rng.choice([R, B], 1500, p=[0.5, 0.5])), pos=pos, step=1),
                   events(list(rng.choice([R, B], 1500, p=[0.5, 0.5])), pos=pos, step=1), CAL, {"n_boot": 300})
    assert not null["passes_delta_criterion"]
    small = analyze(events([R] * 51 + [B] * 49, step=15), events([R] * 50 + [B] * 50, step=15), CAL,
                    {"n_boot": 200})
    assert small["delta"] == pytest.approx(0.01) and not small["passes_delta_criterion"]  # below 3 points
    shuf = np.random.default_rng(7)
    noisy = analyze(events(list(shuf.permutation([R] * 18 + [B] * 12)), step=20),
                    events(list(shuf.permutation([R] * 15 + [B] * 15)), step=20), CAL, {"n_boot": 500})
    assert noisy["delta"] == pytest.approx(0.1) and noisy["ci_low"] < 0 and not noisy["passes_delta_criterion"]


def test_secondary_by_side():
    real = events([R, R, B, R, B, B], side=["support"] * 3 + ["resistance"] * 3, step=30)
    plac = events([R, B, B, B, B, R], side=["support"] * 3 + ["resistance"] * 3, step=30)
    rep = analyze(real, plac, CAL, {"n_boot": 50})
    by_side = rep["secondary"]["by_side"]
    assert by_side["support"]["delta"] == pytest.approx(2 / 3 - 1 / 3)
    assert by_side["resistance"]["delta"] == pytest.approx(1 / 3 - 1 / 3)
