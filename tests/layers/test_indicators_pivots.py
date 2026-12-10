"""ATR(14, Wilder) and swing pivots: handmade series with known answers."""
import math

import numpy as np
import pandas as pd
import pytest

from layers.common.indicators import atr, true_range
from layers.zones.pivots_v1 import find_pivots


def bars_from(highs, lows=None, closes=None):
    highs = np.asarray(highs, float)
    lows = highs - 1 if lows is None else np.asarray(lows, float)
    closes = (highs + lows) / 2 if closes is None else np.asarray(closes, float)
    idx = pd.bdate_range("2020-01-06", periods=len(highs))
    return pd.DataFrame({"open": closes, "high": highs, "low": lows, "close": closes, "volume": 1.0}, index=idx)


def test_true_range_and_wilder_atr_by_hand():
    b = bars_from([10, 11, 12, 11, 14], [8, 9, 9, 10, 12], [9, 10, 11, 10.5, 13])
    assert true_range(b).tolist() == [2, 2, 3, 1, 3.5]
    a = atr(b, period=3)
    assert math.isnan(a.iloc[0]) and math.isnan(a.iloc[1])
    assert a.iloc[2] == pytest.approx(7 / 3)
    assert a.iloc[3] == pytest.approx((2 * 7 / 3 + 1) / 3)
    assert a.iloc[4] == pytest.approx((2 * 17 / 9 + 3.5) / 3)


def test_atr_14_first_value_on_bar_14():
    b = bars_from(np.arange(30) + 10.0)
    a = atr(b)
    assert a.iloc[:13].isna().all() and not math.isnan(a.iloc[13])


def highs_of(p, kind="high"):
    return p[p["type"] == kind]


def test_series_a_swing_high_usable_three_bars_later():
    b = bars_from([10, 11, 12, 15, 13, 12, 11])
    p = highs_of(find_pivots(b))
    assert len(p) == 1
    row = p.iloc[0]
    assert (row["pivot_date"], row["usable_date"], row["price"]) == (b.index[3], b.index[6], 15)


def test_series_b_plateau_only_first_bar():
    p = highs_of(find_pivots(bars_from([10, 11, 12, 15, 15, 12, 11])))
    assert p["pivot_date"].tolist() == [pd.Timestamp("2020-01-09")]


def test_equal_lows():
    lows = [12, 11, 10, 8, 8, 9, 10, 11]
    b = bars_from(np.array(lows) + 5, lows)
    p = highs_of(find_pivots(b), "low")
    assert len(p) == 1 and p.iloc[0]["pivot_date"] == b.index[3]


def test_bar_can_be_both_high_and_low():
    highs = [10, 10, 10, 13, 10, 10, 10]
    lows = [8, 8, 8, 5, 8, 8, 8]
    p = find_pivots(bars_from(highs, lows))
    assert sorted(p["type"]) == ["high", "low"]
    assert (p["pivot_date"] == bars_from(highs, lows).index[3]).all()


def test_no_pivots_near_edges():
    b = bars_from(np.arange(10, 20))  # lowest low on the first bar, highest high on the last
    assert find_pivots(b).empty
    b = bars_from([10, 11, 12, 15, 13, 12])  # peak with only 2 bars after it
    assert find_pivots(b).empty


def test_pivot_atr_recorded():
    b = bars_from(list(range(10, 30)) + [40] + list(range(29, 20, -1)))
    p = highs_of(find_pivots(b))
    s = p.iloc[0]["pivot_date"]
    assert p.iloc[0]["atr"] == pytest.approx(atr(b).loc[s])
