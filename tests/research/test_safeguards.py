"""Split guard (locked test period, used once) and trial registry (every run logged, failures too)."""
import pandas as pd
import pytest

from research.safeguards import (SplitError, check_period, code_fingerprint, data_version, load_splits,
                                 log_run, read_registry, tracked_run)

SPLITS = {"status": "provisional",
          "development": ["2005-01-01", "2017-12-31"],
          "validation": ["2018-01-01", "2020-12-31"],
          "test": ["2021-01-01", "2025-12-31"]}


def test_period_inside_one_split():
    assert check_period("2006-01-01", "2017-12-31", SPLITS) == "development"
    assert check_period("2018-01-01", "2020-12-31", SPLITS) == "validation"


def test_period_spanning_two_splits_is_refused():
    with pytest.raises(SplitError, match="spans"):
        check_period("2016-01-01", "2019-12-31", SPLITS)


def test_test_period_needs_final_evaluation():
    with pytest.raises(SplitError, match="final_evaluation"):
        check_period("2021-01-01", "2025-12-31", SPLITS)
    with pytest.raises(SplitError, match="final_evaluation"):
        check_period("2020-06-01", "2022-01-01", SPLITS)      # touching the test period at all
    assert check_period("2021-01-01", "2025-12-31", SPLITS, final_evaluation=True) == "test"


def test_period_outside_all_splits_is_refused():
    with pytest.raises(SplitError, match="outside"):
        check_period("1999-01-01", "2001-12-31", SPLITS)


def test_test_period_is_used_once(tmp_path):
    reg = tmp_path / "registry.parquet"
    log_run(reg, {"kind": "phase0", "split": "test", "status": "ok"})
    with pytest.raises(SplitError, match="already"):
        check_period("2021-01-01", "2025-12-31", SPLITS, final_evaluation=True, registry=reg, kind="phase0")
    # another analysis kind still has its one use
    assert check_period("2021-01-01", "2025-12-31", SPLITS, final_evaluation=True, registry=reg,
                        kind="phase1") == "test"


def test_load_splits_file(tmp_path):
    f = tmp_path / "splits.yaml"
    f.write_text("status: provisional\ndevelopment: [2005-01-01, 2017-12-31]\n"
                 "validation: [2018-01-01, 2020-12-31]\ntest: [2021-01-01, 2025-12-31]\n")
    s = load_splits(f)
    assert s["status"] == "provisional" and s["test"] == ["2021-01-01", "2025-12-31"]


def test_registry_appends_and_keeps_failures(tmp_path):
    reg = tmp_path / "registry.parquet"
    log_run(reg, {"kind": "phase0", "status": "ok", "headline": {"delta": 0.01}})
    log_run(reg, {"kind": "phase1", "status": "failed", "error": "boom"})
    r = read_registry(reg)
    assert list(r["kind"]) == ["phase0", "phase1"] and list(r["status"]) == ["ok", "failed"]
    assert r["run_id"].is_unique and r["logged_at"].notna().all()


def test_tracked_run_logs_success_and_failure(tmp_path):
    reg = tmp_path / "registry.parquet"
    with tracked_run(reg, {"kind": "phase0", "split": "development"}) as rec:
        rec["headline"] = {"delta": 0.02}
    with pytest.raises(RuntimeError):
        with tracked_run(reg, {"kind": "phase0", "split": "development"}):
            raise RuntimeError("bad data")
    r = read_registry(reg)
    assert list(r["status"]) == ["ok", "failed"] and "bad data" in r["error"].iloc[1]
    assert '"delta": 0.02' in r["headline"].iloc[0]


def test_code_fingerprint_changes_with_code(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    f1 = code_fingerprint([tmp_path])
    (tmp_path / "a.py").write_text("x = 2\n")
    assert code_fingerprint([tmp_path]) != f1
    (tmp_path / "notes.txt").write_text("unrelated")
    assert code_fingerprint([tmp_path]) == code_fingerprint([tmp_path])


def test_data_version_uses_manifest_when_present(tmp_path):
    d = tmp_path / "bars"
    d.mkdir()
    pd.DataFrame({"a": [1]}).to_parquet(d / "x.parquet")
    v1 = data_version(d)
    assert v1.startswith("files:")
    (tmp_path / "manifest.json").write_text('{"files": []}')
    assert data_version(d).startswith("manifest:")
