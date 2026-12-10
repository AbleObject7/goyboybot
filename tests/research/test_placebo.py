"""Placebo zones (research spec 6.4): same-width twins, shifted +-U(1.5, 4) ATR, seeded by pivot set."""
import pandas as pd

from layers.placebo.placebo_v1 import DEFAULTS, make_twins


def Z(lower, upper, zid):
    return {"zone_id": zid, "lower": lower, "upper": upper, "pivot_count": 3, "n_highs": 2, "n_lows": 1,
            "width_atr": (upper - lower) / 2.0, "first_pivot_date": pd.Timestamp("2020-01-01"),
            "last_pivot_date": pd.Timestamp("2020-02-01"), "atr": 2.0}


def test_twin_same_width_shift_in_range_and_metadata_copied():
    real = [Z(100, 101, f"id{k}") for k in range(1)]
    for k in range(200):
        real = [Z(100, 101.2, f"id{k}")]
        twins = make_twins(real, atr=2.0)
        for t in twins:
            assert abs((t["upper"] - t["lower"]) - 1.2) < 1e-12
            shift = abs(t["lower"] - 100) / 2.0
            assert DEFAULTS["shift_min_atr"] <= shift <= DEFAULTS["shift_max_atr"]
            assert t["zone_id"] == f"P:id{k}" and t["source_zone_id"] == f"id{k}"
            assert (t["pivot_count"], t["n_highs"], t["last_pivot_date"]) == (3, 2, pd.Timestamp("2020-02-01"))


def test_twins_go_both_directions():
    signs = set()
    for k in range(100):
        for t in make_twins([Z(100, 101, f"z{k}")], atr=2.0):
            signs.add(t["lower"] > 100)
    assert signs == {True, False}


def test_deterministic_from_pivot_set_and_seed():
    a = make_twins([Z(100, 101, "abc")], atr=2.0)
    b = make_twins([Z(100, 101, "abc")], atr=2.0)
    assert a == b
    shifts = {make_twins([Z(100, 101, f"q{k}")], atr=2.0)[0]["lower"] for k in range(20)
              if make_twins([Z(100, 101, f"q{k}")], atr=2.0)}
    assert len(shifts) > 10  # different pivot sets give different shifts
    c = make_twins([Z(100, 101, "abc")], atr=2.0, params={"seed": 99})
    assert c != a or c == []


def test_twin_too_close_to_any_real_zone_is_rejected():
    # real zones every 2 price units (1 ATR): any twin lands within 1 ATR of one of them
    real = [Z(80 + 2 * k, 80.5 + 2 * k, f"r{k}") for k in range(20)]  # 80 .. 118.5
    twins = make_twins(real, atr=2.0)
    assert len(twins) < len(real) / 2
    for t in twins:  # survivors only from edge zones shifted out of the grid, >= 1 ATR away
        assert t["upper"] <= 80 - 2.0 or t["lower"] >= 118.5 + 2.0
    # a lone zone: twin always >= 1.5 ATR away from it -> kept
    assert len(make_twins([Z(100, 101, "lone")], atr=2.0)) == 1


def test_placebo_maps_use_same_day_real_zones():
    """Each day's placebo zones are twins of that same day's real zones (no look-ahead)."""
    import numpy as np
    from layers.placebo.placebo_v1 import placebo_zone_maps
    from layers.zones.zones_v1 import zone_maps
    from research.synthetic_sr import sticky_bars

    b = sticky_bars(n_days=400, bounce_prob=0.8, seed=2)
    b.index = pd.DatetimeIndex(b.pop("date"))
    maps = list(zone_maps(b.drop(columns="ticker")))
    pl = list(placebo_zone_maps(iter(maps)))
    assert len(pl) == len(maps)
    nonempty = 0
    for (d, atr, zones), (d2, atr2, twins) in zip(maps, pl):
        assert d == d2 and (atr == atr2 or (np.isnan(atr) and np.isnan(atr2)))
        assert twins == make_twins(zones, atr)
        nonempty += bool(twins)
    assert nonempty > 50


def test_twin_must_be_positive():
    assert make_twins([Z(2, 3, "low-price")], atr=2.0) == [] or \
        all(t["lower"] > 0 for t in make_twins([Z(2, 3, "low-price")], atr=2.0))
    for k in range(50):
        for t in make_twins([Z(1.0, 1.5, f"p{k}")], atr=2.0):
            assert t["lower"] > 0
