"""Point-in-time liquidity universe (layers/universe/liquidity_v1): a ticker is in the universe on day t
if, as of t's close, the median dollar volume of its last `window` sessions is >= min_dollar_volume
and its close is >= min_price. Excluded tickers (SPY) are never in it."""
import numpy as np
import pandas as pd
import pytest

from layers.universe.liquidity_v1 import LiquidityTracker, eligible, filter_events, universe_mask

P = {"window": 3, "min_dollar_volume": 100.0, "min_price": 5.0, "exclude": ("SPY",)}


def test_hand_computed_eligibility():
    close = np.array([10, 10, 10, 10, 4, 10, 10.0])
    vol = np.array([20, 5, 15, 1, 100, 100, 100.0])
    # dollar volume 200, 50, 150, 10, 400, 1000, 1000 -> 3-day medians from day 2: 150, 50, 150, 400, 1000
    assert eligible(close, vol, "AAA", P).tolist() == [False, False, True, False, False, True, True]
    #  day 4: median 150 but close 4 < 5 -> out


def test_excluded_ticker_never_eligible():
    assert not eligible(np.full(5, 100.0), np.full(5, 1e6), "SPY", P).any()


def test_needs_a_full_window():
    assert eligible(np.full(2, 100.0), np.full(2, 1e6), "AAA", P).tolist() == [False, False]


def test_missing_volume_counts_as_zero():
    close, vol = np.full(4, 10.0), np.array([100, np.nan, 100, 100.0])
    assert eligible(close, vol, "AAA", P).tolist() == [False, False, True, True]   # medians 100*10, 1000, 1000


@pytest.mark.parametrize("seed", range(5))
def test_streaming_equals_batch(seed):
    rng = np.random.default_rng(seed)
    close = np.exp(np.cumsum(rng.normal(0, 0.05, 300))) * rng.uniform(3, 12)
    vol = rng.lognormal(3, 1, 300) * (rng.random(300) > 0.05)
    ref = eligible(close, vol, "AAA", P)
    tr = LiquidityTracker("AAA", P)
    assert [tr.update(c, v) for c, v in zip(close, vol)] == ref.tolist()
    tr2 = LiquidityTracker("AAA", P)                              # primed with history, then streaming
    assert tr2.prime(close[:100], vol[:100]).tolist() == ref[:100].tolist()
    assert [tr2.update(c, v) for c, v in zip(close[100:], vol[100:])] == ref[100:].tolist()
    assert 0 < ref.sum() < len(ref)


def test_universe_mask_and_filter_events():
    dates = pd.bdate_range("2020-01-06", periods=4)
    bars = pd.DataFrame({"ticker": ["AAA"] * 4 + ["BBB"] * 4, "date": list(dates) * 2,
                         "close": [10.0] * 4 + [1.0] * 4, "volume": [100.0] * 8})
    m = universe_mask(bars, P)
    assert m[("AAA", dates[2])] and not m[("AAA", dates[1])] and not m[("BBB", dates[3])]
    ev = pd.DataFrame({"ticker": ["AAA", "AAA", "BBB"], "activation_date": [dates[1], dates[3], dates[3]],
                       "event_id": ["e1", "e2", "e3"]})
    out = filter_events(ev, m)
    assert out["event_id"].tolist() == ["e2"]
    assert filter_events(ev, None).equals(ev)                     # no universe: everything counts
