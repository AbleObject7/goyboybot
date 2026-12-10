"""End-to-end Phase 0: smoke test, look-ahead check for placebo events, CLI, and
the no-signal / planted-signal checks (slow)."""
import json

import numpy as np
import pandas as pd
import pytest

from research.phase0_v1 import analyze, iter_tickers, main, run_ticker, run_universe
from research.synthetic_sr import sticky_bars, sticky_universe

OUTCOME_COLS = ["mfe_atr", "mae_atr", "sessions_to_resolution"]  # look forward by design (descriptive)


def test_pipeline_smoke():
    bars = sticky_universe(n_tickers=3, n_days=700, bounce_prob=0.8, seed=5)
    real, plac, cal = run_universe(bars)
    assert len(real) > 50 and len(plac) > 5
    assert plac["zone_id"].str.startswith("P:").all() and not real["zone_id"].str.startswith("P:").any()
    for col in ("pos_in_range", "dist_high_atr", "dist_low_atr", "atr_pct", "approach_speed"):
        assert np.isfinite(real[col]).all() and np.isfinite(plac[col]).all()
    assert real["pos_in_range"].between(0, 1).all()
    rep = analyze(real, plac, cal, {"n_boot": 100})
    assert rep["n_real"] > 0 and rep["n_placebo"] > 0 and not np.isnan(rep["delta"])


def test_real_and_placebo_events_truncation():
    b = sticky_bars(n_days=900, bounce_prob=0.8, seed=9)
    b.index = pd.DatetimeIndex(b.pop("date"))
    b = b.drop(columns="ticker")
    full_r, full_p = run_ticker(b, "S")
    for i in range(300, 900, 97):
        x = b.index[i]
        cut_r, cut_p = run_ticker(b.iloc[: i + 1], "S")
        for full, cut in ((full_r, cut_r), (full_p, cut_p)):
            exp = full[full["activation_date"] <= x].drop(columns=OUTCOME_COLS).copy().reset_index(drop=True)
            got = cut.drop(columns=OUTCOME_COLS).reset_index(drop=True)
            late = exp["resolution_date"].notna() & (exp["resolution_date"] > x)
            exp.loc[late, ["resolution", "resolution_date"]] = None
            late_t0 = exp["t0"].notna() & (exp["t0"] > x)
            exp.loc[late_t0, ["t0", "gap_through"]] = None
            pd.testing.assert_frame_equal(exp.astype(object), got.astype(object))


TEST_SPLITS = ("status: provisional\ndevelopment: [2005-01-01, 2017-12-31]\n"
               "validation: [2018-01-01, 2020-12-31]\ntest: [2021-01-01, 2025-12-31]\n")


def splits_file(tmp_path):
    """Test-only splits, so these tests never depend on the frozen configs/splits.yaml."""
    f = tmp_path / "splits.yaml"
    f.write_text(TEST_SPLITS)
    return str(f)


def test_cli_writes_report(tmp_path):
    bars = sticky_universe(n_tickers=3, n_days=700, bounce_prob=0.8, seed=6)
    bars_path = tmp_path / "bars.parquet"
    bars.to_parquet(bars_path)
    out = tmp_path / "phase0"
    rep = main(["--bars", str(bars_path), "--start", "2010-06-01", "--end", "2012-06-29",
                "--out", str(out), "--n-boot", "50", "--registry", str(tmp_path / "reg.parquet"),
                "--splits", splits_file(tmp_path)])
    reg = pd.read_parquet(tmp_path / "reg.parquet")
    assert list(reg["kind"]) == ["phase0"] and reg["split"].iloc[0] == "development"
    assert reg["status"].iloc[0] == "ok" and reg["run_id"].iloc[0] == rep["run_id"]
    with pytest.raises(Exception, match="test split"):
        main(["--bars", str(bars_path), "--start", "2021-01-04", "--end", "2021-06-30",
              "--out", str(tmp_path / "x"), "--registry", str(tmp_path / "reg.parquet"),
                "--splits", splits_file(tmp_path)])
    for f in ("events_real.parquet", "events_placebo.parquet", "report.json", "report.txt"):
        assert (out / f).exists()
    assert "NULL CHECK" in (out / "report.txt").read_text(encoding="utf-8")
    assert rep["null_check"]["delta"] != rep["delta"]
    saved = json.loads((out / "report.json").read_text())
    assert saved["n_real"] == rep["n_real"]
    ev = pd.read_parquet(out / "events_real.parquet")
    assert ev["activation_date"].min() >= pd.Timestamp("2010-06-01")
    assert ev["activation_date"].max() <= pd.Timestamp("2012-06-29")


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2])
def test_no_signal_gate_fails(seed):
    bars = sticky_universe(n_tickers=40, n_days=2000, bounce_prob=0.0, seed=seed, spacing=0.12)
    rep = analyze(*run_universe(bars), {"n_boot": 1000})
    assert not rep["passes_delta_criterion"]
    assert rep["ci_low"] < 0 < rep["ci_high"]


@pytest.mark.slow
def test_large_null_is_unbiased_with_propensity_strata():
    """The case that exposed the spec method's bias (+2.33 pp, CI excluding 0)."""
    bars = sticky_universe(n_tickers=120, n_days=2500, bounce_prob=0.0, seed=42)
    rep = analyze(*run_universe(bars), {"n_boot": 2000})
    assert rep["ci_low"] < 0 < rep["ci_high"] and not rep["passes_delta_criterion"]


@pytest.mark.slow
def test_planted_signal_gate_passes():
    bars = sticky_universe(n_tickers=40, n_days=2000, bounce_prob=0.95, seed=1, spacing=0.12)
    rep = analyze(*run_universe(bars), {"n_boot": 1000})
    assert rep["passes_delta_criterion"] and rep["delta"] > 0.03
