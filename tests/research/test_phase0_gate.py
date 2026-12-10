"""Gate 1 = delta criterion (delta >= 3 pp, CI low > 0) AND null check (day-shuffled data: CI contains 0).
Decided by the user on 2026-12-02, before any real data was seen."""
import pandas as pd

from research.phase0_v1 import combine_gate, format_report, run_phase0
from research.synthetic_sr import sticky_universe


def rep(delta, lo, hi, ok):
    return {"delta": delta, "ci_low": lo, "ci_high": hi, "passes_delta_criterion": ok}


def test_gate_needs_both_parts():
    assert combine_gate(rep(0.05, 0.01, 0.09, True), rep(0.0, -0.02, 0.02, False))["passes_gate"]
    # shuffled data shows an edge -> the design is suspect -> fail even with a good delta
    bad_null = combine_gate(rep(0.05, 0.01, 0.09, True), rep(0.03, 0.005, 0.05, True))
    assert not bad_null["passes_gate"] and not bad_null["null_check"]["contains_zero"]
    neg_null = combine_gate(rep(0.05, 0.01, 0.09, True), rep(-0.03, -0.05, -0.002, False))
    assert not neg_null["passes_gate"]  # a CI below 0 also means the design is biased
    assert not combine_gate(rep(0.02, 0.001, 0.04, False), rep(0.0, -0.02, 0.02, False))["passes_gate"]


def test_run_phase0_always_runs_null_check_and_reports_it():
    bars = sticky_universe(n_tickers=3, n_days=700, bounce_prob=0.8, seed=6)
    r, real, plac = run_phase0(bars, "2010-06-01", "2012-06-29", {"n_boot": 50})
    assert set(r["null_check"]) >= {"delta", "ci_low", "ci_high", "contains_zero"}
    assert r["passes_gate"] == (r["passes_delta_criterion"] and r["null_check"]["contains_zero"])
    text = format_report(r)
    assert "NULL CHECK" in text and "GATE 1" in text
    assert real["activation_date"].min() >= pd.Timestamp("2010-06-01")


def test_run_phase0_never_uses_data_after_end():
    bars = sticky_universe(n_tickers=2, n_days=700, bounce_prob=0.8, seed=6)
    a, _, _ = run_phase0(bars, "2010-06-01", "2011-06-30", {"n_boot": 50})
    cut = bars[pd.to_datetime(bars["date"]) <= pd.Timestamp("2011-06-30")]
    b, _, _ = run_phase0(cut, "2010-06-01", "2011-06-30", {"n_boot": 50})
    assert (a["delta"], a["null_check"]["delta"]) == (b["delta"], b["null_check"]["delta"])
