"""Shuffled-days surrogate: same daily bar shapes, no time structure (null check for Phase 0)."""
import numpy as np
import pandas as pd
import pytest

from research.phase0_v1 import analyze, run_universe, shuffled_surrogate
from research.synthetic_sr import sticky_universe


@pytest.fixture(scope="module")
def bars():
    return sticky_universe(n_tickers=3, n_days=400, bounce_prob=0.9, seed=8)


def comps(df):
    df = df.sort_values("date")
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    return np.column_stack([o[1:] / c[:-1], c[1:] / o[1:], h[1:] / np.maximum(o, c)[1:], l[1:] / np.minimum(o, c)[1:]])


def test_surrogate_keeps_bar_shapes_and_dates(bars):
    s = shuffled_surrogate(bars, seed=1)
    assert len(s) == len(bars) and set(s["ticker"]) == set(bars["ticker"])
    for t in bars["ticker"].unique():
        a, b = bars[bars.ticker == t], s[s.ticker == t]
        assert (a["date"].to_numpy() == b.sort_values("date")["date"].to_numpy()).all()
        ca, cb = comps(a), comps(b)
        for k in range(4):  # same distribution of gaps, bodies and wicks
            np.testing.assert_allclose(np.sort(ca[:, k]), np.sort(cb[:, k]), rtol=1e-9)
        assert not np.allclose(ca[:, 1], cb[:, 1])  # but in a different order
    assert (s["high"] >= s[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (s["low"] <= s[["open", "close"]].min(axis=1) + 1e-9).all()


def test_surrogate_deterministic(bars):
    pd.testing.assert_frame_equal(shuffled_surrogate(bars, seed=3), shuffled_surrogate(bars, seed=3))
    assert not shuffled_surrogate(bars, seed=3).equals(shuffled_surrogate(bars, seed=4))


@pytest.mark.slow
def test_surrogate_of_planted_data_shows_no_signal():
    planted = sticky_universe(n_tickers=40, n_days=2000, bounce_prob=0.95, seed=1, spacing=0.12)
    rep = analyze(*run_universe(shuffled_surrogate(planted, seed=0)), {"n_boot": 1000})
    assert not rep["passes_delta_criterion"] and rep["ci_low"] < 0 < rep["ci_high"]
