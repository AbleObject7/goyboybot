"""Walk-forward splits: purging, embargo, inner validation, and the locked test guard."""
import numpy as np
import pandas as pd
import pytest

from ml import api
from ml import config as cfgmod
from ml.data import calendar_days, prepare
from ml.splits import inner_split, plan_windows, window_rows
from ml.synthetic import generate
from tests.ml.conftest import make_table  # noqa: F401  (also puts the repo root on sys.path)


def _df(embargo=5, rows=6000, end="2018-12-31", **kw):
    t, _ = generate(rows, "2010-01-01", end, "planted", 3)
    cfg = cfgmod.normalize(cfgmod.merge(cfgmod.default_config(), {"walk_forward": {"embargo_days": embargo}, **kw}))
    return prepare(t, cfg), cfg


def test_windows_start_after_four_training_years():
    df, cfg = _df()
    windows, problems = plan_windows(df, calendar_days(df), cfg)
    assert not problems
    assert [w.test_year for w in windows] == [2014, 2015, 2016, 2017, 2018]
    assert all(w.train_start.year == 2010 for w in windows)


@pytest.mark.parametrize("embargo", [0, 5, 20])
def test_purging_and_embargo(embargo):
    df, cfg = _df(embargo)
    cal = calendar_days(df)
    for w in plan_windows(df, cal, cfg)[0]:
        train, test = window_rows(df, w)
        # purge: no training trade is still open on (or after) the first test day
        assert (train["exit_date"] < w.test_start).all()
        assert (train["exit_date"] <= w.train_end).all()
        # embargo: at least `embargo` trading days lie between the end of training data and the test period
        between = ((cal > np.datetime64(w.train_end)) & (cal < np.datetime64(w.test_start))).sum()
        assert between >= embargo
        # never shuffled, never the future: every training signal precedes every test signal
        assert train["signal_date"].max() < test["signal_date"].min()
        assert (test["signal_date"].dt.year == w.test_year).all()
        # the trades dropped by purge/embargo are exactly those that end late
        earlier = df[df["signal_date"] < w.test_start]
        dropped = earlier[earlier["exit_date"] > w.train_end]
        assert len(dropped) + len(train) == len(earlier)


def test_bigger_embargo_drops_more_training_rows():
    sizes = []
    for e in (0, 10, 30):
        df, cfg = _df(e)
        w = plan_windows(df, calendar_days(df), cfg)[0][0]
        sizes.append(len(window_rows(df, w)[0]))
    assert sizes[0] > sizes[1] > sizes[2]


def test_inner_split_is_time_ordered_and_leak_free():
    df, cfg = _df()
    w = plan_windows(df, calendar_days(df), cfg)[0][2]
    train, _ = window_rows(df, w)
    pool, sub, val, cal = inner_split(train, 0.2)
    assert 0.15 < len(cal) / len(train) < 0.25
    assert pool["signal_date"].max() < cal["signal_date"].min()
    assert pool["exit_date"].max() < cal["signal_date"].min()          # calibration rows never overlap fit trades
    assert sub["exit_date"].max() < val["signal_date"].min()           # nor tuning-validation rows
    assert set(pool.index) >= set(sub.index) | set(val.index)
    assert not (set(pool.index) & set(cal.index))


def test_locked_period_rows_are_never_used_by_default():
    df, cfg = _df(end="2023-06-30", rows=9000)
    assert df["signal_date"].max() < pd.Timestamp("2021-01-01")
    windows, _ = plan_windows(df, calendar_days(df), cfg)
    assert max(w.test_year for w in windows) == 2020


def test_final_evaluation_opens_the_locked_period():
    t, _ = generate(9000, "2010-01-01", "2023-06-30", "planted", 3)
    cfg = cfgmod.normalize(cfgmod.merge(cfgmod.default_config(), {"data": {"final_evaluation": True}}))
    df = prepare(t, cfg)
    assert df["signal_date"].max().year == 2023
    assert max(w.test_year for w in plan_windows(df, calendar_days(df), cfg)[0]) == 2023


@pytest.mark.parametrize("override", [
    {"data": {"end": "2021-03-01"}},
    {"data": {"start": "2021-02-01"}},
    {"walk_forward": {"first_test_year": 2021}},
    {"walk_forward": {"last_test_year": 2022}},
])
def test_api_refuses_the_locked_period_without_final_evaluation(override, tmp_path):
    path = make_table(tmp_path, "t", rows=1500, end="2016-12-31")
    cfg = cfgmod.merge(cfgmod.default_config(), override)
    with pytest.raises(api.LockedTestError):
        api.start_training(str(path), cfg)
    assert not list(tmp_path.glob("**/events.jsonl"))                  # refused before anything was recorded


def test_final_evaluation_flag_lifts_the_refusal():
    cfg = cfgmod.merge(cfgmod.default_config(), {"data": {"end": "2021-03-01", "final_evaluation": True}})
    cfgmod.guard_locked(cfgmod.normalize(cfg))                           # does not raise


def test_locked_start_can_be_moved_by_config():
    cfg = cfgmod.normalize(cfgmod.merge(cfgmod.default_config(), {"data": {"locked_test_start": "2019-01-01", "end": "2018-12-31"}}))
    cfgmod.guard_locked(cfg)
    with pytest.raises(cfgmod.LockedTestError):
        cfgmod.guard_locked(cfgmod.normalize(cfgmod.merge(cfg, {"data": {"end": "2019-06-01"}})))
