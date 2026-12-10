"""Look-ahead guard for the layers: results from data cut at t must equal full-history results at t."""
import time

import numpy as np
import pandas as pd
import pytest

from engine.feed_temp import generate_synthetic
from layers.events.events_v1 import event_history
from layers.zones.pivots_v1 import find_pivots
from layers.zones.zones_v1 import zone_history, zones_as_of


@pytest.fixture(scope="module")
def series(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn")
    generate_synthetic(out, tickers=3, start="2016-01-01", end="2019-12-31", seed=21)
    df = pd.read_parquet(out / "bars")
    res = {}
    for t, g in df.groupby("ticker"):
        g = g.drop(columns=["ticker", "year"], errors="ignore")
        g.index = pd.DatetimeIndex(pd.to_datetime(g.pop("date")))
        res[t] = g.sort_index()
    return res


def test_zone_maps_truncation_200_dates(series):
    rng = np.random.default_rng(0)
    checked = 0
    for ticker, bars in series.items():
        hist = zone_history(bars)
        for i in sorted(rng.choice(np.arange(20, len(bars)), size=70, replace=False)):
            d = bars.index[i]
            full = hist[hist["as_of_date"] == d].reset_index(drop=True)
            cut = zones_as_of(bars.iloc[: i + 1], d).reset_index(drop=True)
            pd.testing.assert_frame_equal(full, cut)
            checked += 1
        assert hist["zone_id"].nunique() > 10, "too few zones to make the test meaningful"
    assert checked >= 200


def test_pivots_truncation(series):
    bars = series["SPY"]
    full = find_pivots(bars)
    for i in range(30, len(bars), 37):
        d = bars.index[i]
        cut = find_pivots(bars.iloc[: i + 1])
        exp = full[full["usable_date"] <= d].reset_index(drop=True)
        pd.testing.assert_frame_equal(exp, cut.reset_index(drop=True))


def test_events_truncation(series):
    for ticker, bars in series.items():
        full = event_history(bars, ticker=ticker)
        assert len(full) > 20 and full["t0"].notna().sum() > 10
        for i in range(200, len(bars), 113):
            x = bars.index[i]
            cut = event_history(bars.iloc[: i + 1], ticker=ticker).reset_index(drop=True)
            exp = full[full["activation_date"] <= x].copy().reset_index(drop=True)
            late = exp["resolution_date"].notna() & (exp["resolution_date"] > x)
            exp.loc[late, ["resolution", "resolution_date"]] = None
            late_t0 = exp["t0"].notna() & (exp["t0"] > x)
            exp.loc[late_t0, ["t0", "gap_through"]] = None
            pd.testing.assert_frame_equal(exp.astype(object), cut.astype(object), obj=f"{ticker} cut {x.date()}")


def test_event_history_deterministic(series):
    bars = series["SPY"]
    pd.testing.assert_frame_equal(event_history(bars, ticker="SPY"), event_history(bars, ticker="SPY"))


def test_zone_history_speed_ten_years():
    idx = pd.bdate_range("2010-01-01", periods=2520)
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, len(idx))))
    bars = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": 1.0}, index=idx)
    t = time.perf_counter()
    zone_history(bars)
    assert time.perf_counter() - t < 10
