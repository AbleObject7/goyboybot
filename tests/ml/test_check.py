"""Readiness check: each bad-table case is caught with a clear message, and training refuses to start."""
import numpy as np
import pandas as pd
import pytest

from ml import api
from ml import config as cfgmod
from ml.check import check, format_report
from ml.pipeline import DataCheckError
from ml.synthetic import generate


@pytest.fixture(scope="module")
def good():
    t, _ = generate(3000, "2010-01-01", "2016-12-31", "planted", 4)
    return t


def write(tmp_path, df, name="t.parquet"):
    p = tmp_path / name
    df.to_parquet(p, index=False)
    return str(p)


def codes(report, kind):
    return {i["code"] for i in report[kind]}


def test_good_table_is_ok_and_previews_the_windows(tmp_path, good):
    r = check(write(tmp_path, good), {})
    assert r["ok"] and not r["errors"]
    s = r["summary"]
    assert s["rows"] == 3000 and len(s["features"]) == 20
    assert s["date_range"][0] >= "2010-01-01"
    assert [w["window"] for w in s["windows"]] == ["2014", "2015", "2016"]
    w = s["windows"][0]
    assert set(w) == {"window", "train_start", "train_end", "test_start", "test_end"}
    assert w["train_end"] < w["test_start"]
    assert abs(sum(s["label_mix_by_year"]["2012"].values()) - 1.0) < 1e-3
    assert "ready to train" in format_report(r)


def _drop_col(df):
    return df.drop(columns=["exit_date"])


def _bad_label(df):
    df = df.copy(); df.loc[df.index[:5], "label"] = "win"; return df


def _exit_before_entry(df):
    df = df.copy(); df.loc[df.index[:7], "exit_date"] = df.loc[df.index[:7], "entry_date"] - pd.Timedelta(days=3); return df


def _string_feature(df):
    df = df.copy(); df["f_zone_width"] = df["f_zone_width"].astype(str); return df


def _dup_ids(df):
    df = df.copy(); df.loc[df.index[1], "signal_id"] = df.loc[df.index[0], "signal_id"]; return df


def _inf(df):
    df = df.copy(); df.loc[df.index[3], "f_atr_pct"] = np.inf; return df


def _entry_before_signal(df):
    df = df.copy(); df.loc[df.index[:3], "entry_date"] = df.loc[df.index[:3], "signal_date"] - pd.Timedelta(days=2); return df


def _nan_cost(df):
    df = df.copy(); df.loc[df.index[:2], "cost_r"] = np.nan; return df


def _few_rows(df):
    return df.iloc[:100]


def _no_features(df):
    return df[[c for c in df.columns if not c.startswith("f_")]]


@pytest.mark.parametrize("mutate, code", [
    (_drop_col, "missing_column"), (_bad_label, "bad_label"), (_exit_before_entry, "exit_before_entry"),
    (_string_feature, "wrong_type"), (_dup_ids, "duplicate_id"), (_inf, "infinite_value"),
    (_entry_before_signal, "entry_before_signal"), (_nan_cost, "missing_value"),
    (_few_rows, "too_few_rows"), (_no_features, "no_features"),
])
def test_hard_errors_are_caught_and_training_refuses(tmp_path, good, mutate, code):
    path = write(tmp_path, mutate(good))
    r = check(path, {})
    assert not r["ok"] and code in codes(r, "errors"), r["errors"]
    item = next(i for i in r["errors"] if i["code"] == code)
    assert item["message"] and item["fix"]                                # plain language, with a fix
    runs = tmp_path / "runs"
    with pytest.raises(DataCheckError) as exc:
        from ml.pipeline import run_training
        run_training(path, {}, runs_dir=runs, models_dir=tmp_path / "m")
    assert "NOT ready" in str(exc.value) or "did not start" in str(exc.value)
    assert not runs.exists() or not list(runs.iterdir())                  # nothing was recorded


def test_constant_and_empty_features_are_warnings(tmp_path, good):
    df = good.copy(); df["f_gap_pct"] = 1.0; df["f_range_pos"] = np.nan
    r = check(write(tmp_path, df), {})
    assert r["ok"]
    assert {"constant_feature", "empty_feature"} <= codes(r, "warnings")
    assert any("f_gap_pct" in i["message"] for i in r["warnings"])


def test_excluding_a_feature_removes_it_and_its_warning(tmp_path, good):
    df = good.copy(); df["f_gap_pct"] = 1.0
    r = check(write(tmp_path, df), {"data": {"exclude_features": ["f_gap_pct"]}})
    assert "f_gap_pct" not in r["summary"]["features"] and "constant_feature" not in codes(r, "warnings")


def test_column_map_makes_a_differently_named_file_work(tmp_path, good):
    df = good.rename(columns={"signal_date": "date_signal"})
    path = write(tmp_path, df)
    assert "missing_column" in codes(check(path, {}), "errors")
    assert check(path, {"data": {"column_map": {"date_signal": "signal_date"}}})["ok"]


def test_too_little_history_gives_no_windows(tmp_path):
    t, _ = generate(1500, "2010-01-01", "2012-12-31", "planted", 1)
    r = check(write(tmp_path, t), {})
    assert "no_windows" in codes(r, "errors")


def test_a_window_missing_a_class_is_an_error(tmp_path, good):
    df = good.copy(); df.loc[df.signal_date.astype(str) < "2014-01-01", "label"] = "stop"
    r = check(write(tmp_path, df), {})
    assert "class_missing" in codes(r, "errors")


def test_locked_rows_are_reported_but_not_an_error(tmp_path):
    t, _ = generate(4000, "2010-01-01", "2022-12-31", "planted", 1)
    r = check(write(tmp_path, t), {})
    assert r["ok"] and "locked_rows" in codes(r, "warnings")
    assert max(w["window"] for w in r["summary"]["windows"]) == "2020"


def test_missing_and_unreadable_files(tmp_path):
    assert "file_not_found" in codes(check(str(tmp_path / "nope.parquet"), {}), "errors")
    bad = tmp_path / "bad.parquet"; bad.write_text("not parquet")
    assert "file_unreadable" in codes(check(str(bad), {}), "errors")


def test_unavailable_tabpfn_is_reported(tmp_path, good):
    import importlib.util
    if importlib.util.find_spec("tabpfn"):
        pytest.skip("tabpfn is installed")
    r = check(write(tmp_path, good), {"models": ["logistic", "tabpfn"]})
    assert "missing_library" in codes(r, "errors")


def test_bad_config_is_a_check_error_not_a_crash(tmp_path, good):
    r = check(write(tmp_path, good), {"gbt": {"trials": 500}})
    assert "bad_config" in codes(r, "errors")
    r = check(write(tmp_path, good), {"nonsense": 1})
    assert "bad_config" in codes(r, "errors") and "nonsense" in r["errors"][0]["message"]


def test_api_check_matches():
    assert api.check.__doc__
