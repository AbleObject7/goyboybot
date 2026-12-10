"""Zone builder: the worked examples from the zones brief, plus window and ID rules."""
import numpy as np
import pandas as pd
import pytest

from layers.zones.zones_v1 import DEFAULTS, build_zones, zone_history, zones_as_of


def pv(price, kind="low", day=1):
    return {"price": price, "type": kind, "pivot_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=day)}


def bounds(zones):
    return [(round(z["lower"], 10), round(z["upper"], 10)) for z in zones]


def test_worked_example():
    pivots = [pv(98.2, "low", 1), pv(98.9, "high", 2), pv(99.6, "low", 3),
              pv(104.0, "high", 4), pv(104.5, "high", 5), pv(110.0, "low", 6)]
    zones = build_zones(pivots, atr=2.0, params=DEFAULTS)
    assert bounds(zones) == [(98.2, 99.6), (103.75, 104.75)]
    z0, z1 = zones
    assert (z0["pivot_count"], z0["n_lows"], z0["n_highs"]) == (3, 2, 1)
    assert z0["width_atr"] == pytest.approx(0.7)
    assert z1["width_atr"] == pytest.approx(0.5)


def test_cap_split_at_largest_gap():
    zones = build_zones([pv(p, day=i) for i, p in enumerate([100.0, 100.95, 101.7, 102.5])], 2.0, DEFAULTS)
    assert bounds(zones) == [(100.95, 102.5)]


def test_cap_split_tie_goes_to_lower_gap_and_repeats():
    prices = [100.0, 100.75, 101.5, 102.25, 103.0]
    zones = build_zones([pv(p, day=i) for i, p in enumerate(prices)], 2.0, DEFAULTS)
    assert bounds(zones) == [(101.5, 103.0)]


def test_gap_equal_to_tolerance_joins():
    zones = build_zones([pv(100.0, day=1), pv(101.0, day=2)], 2.0, DEFAULTS)
    assert bounds(zones) == [(100.0, 101.0)]
    assert build_zones([pv(100.0, day=1), pv(101.01, day=2)], 2.0, DEFAULTS) == []


def test_zone_id_deterministic_and_content_based():
    a = build_zones([pv(100.0, day=1), pv(100.5, "high", day=2)], 2.0, DEFAULTS)[0]["zone_id"]
    b = build_zones([pv(100.5, "high", day=2), pv(100.0, day=1)], 2.0, DEFAULTS)[0]["zone_id"]
    c = build_zones([pv(100.0, day=1), pv(100.5, "high", day=3)], 2.0, DEFAULTS)[0]["zone_id"]
    assert a == b and a != c


def series_with_two_lows(gap_between=30, tail=10):
    """Two swing lows at 99.5 (bars 20 and 20+gap) in an otherwise steadily rising series.

    Rising stretches create no pivots; the only other pivot is a lone swing high
    just before the second dip, which can't form a zone on its own.
    """
    n = 20 + gap_between + tail + 4
    close = 104 + 0.1 * np.arange(n, dtype=float)
    close[:17] = np.linspace(120, 105, 17)
    for k in (20, 20 + gap_between):
        close[k - 3:k + 4] = [104, 103, 102, 100, 102, 103, 104]
        close[k + 4:] = 104.1 + 0.1 * np.arange(n - k - 4)
    idx = pd.bdate_range("2020-01-06", periods=n)
    return pd.DataFrame({"open": close, "high": close + 0.5, "low": close - 0.5, "close": close,
                         "volume": 1.0}, index=idx)


def test_zone_appears_when_second_pivot_is_usable_and_ages_out():
    b = series_with_two_lows(gap_between=30, tail=200)
    p1, p2 = 20, 50
    assert zones_as_of(b, b.index[p2 + 2]).empty          # 2nd pivot not usable yet
    z = zones_as_of(b, b.index[p2 + 3])                    # usable at s+3
    assert len(z) == 1 and z.iloc[0]["pivot_count"] == 2
    last_in = p1 + DEFAULTS["lookback"] - 1                # p1 still in the 120-session window
    assert len(zones_as_of(b, b.index[last_in])) == 1
    assert zones_as_of(b, b.index[last_in + 1]).empty      # p1 left the window -> zone gone


def test_zone_history_matches_zones_as_of():
    b = series_with_two_lows(tail=40)
    hist = zone_history(b)
    for d in b.index[30::7]:
        pd.testing.assert_frame_equal(hist[hist["as_of_date"] == d].reset_index(drop=True),
                                      zones_as_of(b, d).reset_index(drop=True))
