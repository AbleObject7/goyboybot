"""Whole-run tests: outputs, truncation, determinism, CLI."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from engine.feed_temp import generate_synthetic
from engine.run import main as run_main

ROOT = Path(__file__).resolve().parents[2]
STRAT = ROOT / "tests" / "engine" / "strategies" / "random_brackets.py"
OUTPUT_FILES = ["meta.json", "equity.parquet", "orders.parquet", "fills.parquet", "trades.parquet",
                "positions.parquet", "journal.parquet", "marks.parquet", "zones.parquet", "stats.json"]
TIMELESS = {"start_time", "end_time", "run_id"}


@pytest.fixture(scope="module")
def small_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn")
    generate_synthetic(out, tickers=10, start="2018-01-01", end="2019-12-31", seed=11)
    return out


def test_splits(tmp_path):
    """Synthetic data spans many years; this splits file puts all of it in development."""
    p = tmp_path / "splits_synthetic.yaml"
    p.write_text("status: provisional\ndevelopment: [2000-01-01, 2029-12-31]\n"
                 "validation: [2030-01-01, 2039-12-31]\ntest: [2090-01-01, 2099-12-31]\n")
    return p


test_splits.__test__ = False  # a helper, not a test


def write_config(tmp_path, data, start, end, seed=5):
    cfg = {
        "run": {"start_date": start, "end_date": end, "split": "development",
                "final_evaluation": False, "seed": seed},
        "account": {"starting_cash": 10000, "fractional_shares": True, "allow_short": False,
                    "credit_dividends": True},
        "costs": {"commission_bps": 1, "slippage_bps": 4},
        "data": {"bars_path": str(data / "bars"), "warmup": 30},
        "strategy_overrides": {},
        "paths": {"runs": str(tmp_path / "runs"), "splits": str(test_splits(tmp_path))},
    }
    p = tmp_path / f"cfg_{start}_{end}_{seed}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def batch(tmp_path, data, start, end, run_id, seed=5):
    cfg = write_config(tmp_path, data, start, end, seed)
    return Path(run_main(["--strategy", str(STRAT), "--config", str(cfg), "--mode", "batch",
                          "--run-id", run_id]))


def test_batch_writes_every_output_file(tmp_path, small_data):
    d = batch(tmp_path, small_data, "2018-03-01", "2019-12-31", "full")
    for name in OUTPUT_FILES:
        assert (d / name).exists(), name
    eq = pd.read_parquet(d / "equity.parquet")
    assert list(eq.columns[:4]) == ["date", "cash", "positions_value", "equity"]
    assert len(pd.read_parquet(d / "trades.parquet")) > 20
    assert len(pd.read_parquet(d / "marks.parquet")) > 0
    stats = json.loads((d / "stats.json").read_text())
    assert stats["random_brackets"]["trades"] == len(pd.read_parquet(d / "trades.parquet"))
    assert (eq["cash"] >= -1e-9).all()


def strip_meta(d):
    m = json.loads((d / "meta.json").read_text())
    return {k: v for k, v in m.items() if k not in TIMELESS}


def test_determinism(tmp_path, small_data):
    a = batch(tmp_path, small_data, "2018-03-01", "2019-06-28", "a")
    b = batch(tmp_path, small_data, "2018-03-01", "2019-06-28", "b")
    for name in OUTPUT_FILES:
        if name == "meta.json":
            assert strip_meta(a) == strip_meta(b)
        elif name.endswith(".parquet"):
            pd.testing.assert_frame_equal(pd.read_parquet(a / name), pd.read_parquet(b / name))
        else:
            assert (a / name).read_text() == (b / name).read_text()


def test_different_seed_changes_results(tmp_path, small_data):
    a = batch(tmp_path, small_data, "2018-03-01", "2018-12-31", "s1", seed=1)
    b = batch(tmp_path, small_data, "2018-03-01", "2018-12-31", "s2", seed=2)
    assert not pd.read_parquet(a / "fills.parquet").equals(pd.read_parquet(b / "fills.parquet"))


def test_truncation(tmp_path, small_data):
    """A run stopped at X must match the full run exactly up to X."""
    full = batch(tmp_path, small_data, "2018-03-01", "2019-12-31", "full")
    cut_date = "2019-02-15"
    cut = batch(tmp_path, small_data, "2018-03-01", cut_date, "cut")
    x = pd.Timestamp(cut_date).date()

    def upto(d, name, col="date"):
        df = pd.read_parquet(d / name)
        if name == "journal.parquet":  # on_end logs on the last day, which differs by design
            df = df[df["kind"] != "end"]
        return df[df[col] <= x].reset_index(drop=True)

    for name in ["equity.parquet", "fills.parquet", "positions.parquet", "journal.parquet",
                 "marks.parquet", "zones.parquet"]:
        pd.testing.assert_frame_equal(upto(full, name), upto(cut, name), obj=name)
    pd.testing.assert_frame_equal(upto(full, "trades.parquet", "exit_date"),
                                  upto(cut, "trades.parquet", "exit_date"))
    # orders: everything submitted by X matches, except status that changed after X
    of, oc = upto(full, "orders.parquet", "date_submitted"), upto(cut, "orders.parquet", "date_submitted")
    later = of["status_date"].isna() | (of["status_date"] > x)
    cols = [c for c in of.columns if c not in ("status", "status_date", "reject_reason")]
    pd.testing.assert_frame_equal(of[cols], oc[cols])
    pd.testing.assert_frame_equal(of.loc[~later].reset_index(drop=True), oc.loc[~later].reset_index(drop=True))
    assert (oc.loc[later, "status"] == "open").all()


def test_cli_module_runs(tmp_path, small_data):
    cfg = write_config(tmp_path, small_data, "2018-03-01", "2018-06-29")
    res = subprocess.run([sys.executable, "-m", "engine.run", "--strategy", str(STRAT), "--config",
                          str(cfg), "--mode", "batch", "--run-id", "cli"],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "runs" / "cli" / "stats.json").exists()


@pytest.mark.slow
def test_batch_50_tickers_10_years(tmp_path):
    data = tmp_path / "syn50"
    generate_synthetic(data, tickers=50, start="2015-01-01", end="2024-12-31", seed=1)
    d = batch(tmp_path, data, "2015-03-02", "2024-12-31", "big")
    for name in OUTPUT_FILES:
        assert (d / name).exists(), name
    assert len(pd.read_parquet(d / "equity.parquet")) > 2400
