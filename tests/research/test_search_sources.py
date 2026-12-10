"""Overnight-search zone sources: interface, causality (truncation) and a handmade Donchian case."""
import numpy as np
import pandas as pd
import pytest

from research.search.sources import SOURCES, donchian_zone_maps
from research.synthetic_sr import sticky_universe

KEYS = {"zone_id", "lower", "upper", "width_atr", "pivot_count", "n_highs", "n_lows",
        "first_pivot_date", "last_pivot_date", "source"}


def one_ticker(n=400):
    b = sticky_universe(n_tickers=1, n_days=n, bounce_prob=0.8, seed=3)
    b.index = pd.DatetimeIndex(pd.to_datetime(b.pop("date")))
    return b.drop(columns=["ticker"]).sort_index()


def snap(maps):
    return {d: [(z["zone_id"], round(z["lower"], 9), round(z["upper"], 9)) for z in zs] for d, _, zs in maps}


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_interface_and_truncation(name):
    b = one_ticker()
    full = list(SOURCES[name](b))
    assert len(full) == len(b)
    nz = 0
    for d, a, zs in full:
        for z in zs:
            assert KEYS <= set(z) and z["lower"] < z["upper"] and z["last_pivot_date"] <= d
            nz += 1
    assert nz > 0, f"{name} produced no zones"
    fs = snap(full)
    for cut in (180, 260, 399):
        part = snap(SOURCES[name](b.iloc[:cut]))
        assert all(part[d] == fs[d] for d in part), f"{name} looks ahead at cut {cut}"


def test_donchian_handmade():
    idx = pd.bdate_range("2020-01-01", periods=40)
    h = np.full(40, 10.0); h[5] = 15.0; h[30] = 16.0
    b = pd.DataFrame({"open": 9.5, "high": h, "low": 9.0, "close": 9.5, "volume": 1e6}, index=idx)
    maps = {d: zs for d, _, zs in donchian_zone_maps(b, {"periods": (20,), "sides": "high", "half_width_atr": 0.1})}
    mid = lambda z: (z["lower"] + z["upper"]) / 2
    assert [round(mid(z), 6) for z in maps[idx[25]]] == [15.0]      # bar 5 still inside the prior 20 days
    assert [round(mid(z), 6) for z in maps[idx[26]]] == [10.0]      # bar 5 left the window (last 10.0 high wins)
    assert [round(mid(z), 6) for z in maps[idx[30]]] == [10.0]      # today's 16 is not in the prior window
    assert [round(mid(z), 6) for z in maps[idx[31]]] == [16.0]
