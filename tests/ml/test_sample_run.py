"""The committed sample run is a valid run folder the Studio can load."""
from pathlib import Path

import pytest

from ml import runstore as rs
from tests.ml.test_contract import validate_events, validate_folder

SAMPLE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "ml_runs"


def test_sample_run_is_complete_and_valid():
    rdir = SAMPLE_ROOT / "sample"
    assert rdir.is_dir(), "run `python -m ml.make_sample`"
    validate_events(rs.read_events(rdir))
    validate_folder(rdir, None)


def test_sample_run_loads_through_the_store():
    runs = rs.list_runs(SAMPLE_ROOT)
    assert [r["run_id"] for r in runs] == ["sample"] and runs[0]["status"] == "completed"
    run = rs.load_run(SAMPLE_ROOT, "sample")
    assert set(run["economic"]) == {"logistic", "gbt"} and len(run["economic"]["gbt"]["random_k"]) == 200
    assert run["economic"]["gbt"]["percentile"] > 90
    assert rs.count_runs(SAMPLE_ROOT, runs[0]["dataset_hash"]) == 1
    assert run["config"]["data"]["path"] == "synthetic_planted.parquet"
    assert (SAMPLE_ROOT / "sample" / "report.html").stat().st_size < 600_000


def test_sample_run_is_small():
    size = sum(f.stat().st_size for f in (SAMPLE_ROOT / "sample").iterdir())
    assert size < 2_000_000, size
