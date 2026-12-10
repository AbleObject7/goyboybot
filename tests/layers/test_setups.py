"""Setups S1/S2 x entries E1/E2 (research spec 6.5) on handmade bars. Zone [100, 101], ATR_a = 1."""
import pandas as pd
import pytest

from layers.setups.setups_v1 import DEFAULTS, make_signals

DATES = list(pd.bdate_range("2021-01-04", periods=30))


def bars_from(rows):
    """rows: list of (o, h, l, c). Remaining days are quiet bars at 103."""
    rows = list(rows) + [(103, 103.2, 102.8, 103)] * (30 - len(rows))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.DatetimeIndex(DATES))


def ev(side, a, t0=None, resolution=None, res_day=None, eid="AAA:1"):
    return pd.DataFrame([{
        "event_id": eid, "ticker": "AAA", "zone_id": "z", "lower": 100.0, "upper": 101.0, "atr_a": 1.0,
        "activation_date": DATES[a], "side": side, "t0": DATES[t0] if t0 is not None else None,
        "resolution": resolution, "resolution_date": DATES[res_day] if res_day is not None else None}])


def q(x):
    return (x, x + 0.2, x - 0.2, x)


def sig(df, setup, entry):
    s = df[(df["setup"] == setup) & (df["entry_variant"] == entry)]
    assert len(s) <= 1
    return None if s.empty else s.iloc[0]


# ---------------------------------------------------------------- S1, E1
def test_s1_signal_on_first_close_above_upper():
    # a=2 (close 101.5, support), t0=3 dips into the zone and closes inside, day 4 closes above U
    b = bars_from([q(104), q(103), q(101.5), (101.2, 101.3, 100.4, 100.8), (100.8, 101.6, 100.7, 101.4)])
    s = sig(make_signals(b, ev("support", 2, t0=3)), "S1", "E1")
    assert s["signal_date"] == DATES[4] and s["order_type"] == "market_open"
    assert (s["stop_distance"], s["target_distance"], s["max_hold"]) == (1.0, 2.0, 5)


def test_s1_t0_itself_counts():
    b = bars_from([q(104), q(103), q(101.5), (101.3, 101.5, 100.5, 101.3)])
    assert sig(make_signals(b, ev("support", 2, t0=3)), "S1", "E1")["signal_date"] == DATES[3]


def test_s1_window_is_three_sessions_counting_t0():
    inside = (100.6, 100.9, 100.3, 100.6)
    b = bars_from([q(104), q(103), q(101.5), inside, inside, inside, (100.8, 101.6, 100.7, 101.4)])
    assert sig(make_signals(b, ev("support", 2, t0=3)), "S1", "E1") is None   # close above U on t0+3
    b = bars_from([q(104), q(103), q(101.5), inside, inside, (100.8, 101.6, 100.7, 101.4)])
    assert sig(make_signals(b, ev("support", 2, t0=3)), "S1", "E1")["signal_date"] == DATES[5]


def test_s1_invalidated_when_low_reaches_l_minus_atr_first():
    b = bars_from([q(104), q(103), q(101.5), (100.8, 100.9, 98.9, 99.5), (99.5, 101.6, 99.4, 101.4)])
    assert sig(make_signals(b, ev("support", 2, t0=3)), "S1", "E1") is None


def test_s1_sweep_more_than_one_atr_and_reclaim_same_day_is_invalid():
    """The low came before the close, so the invalidation came first."""
    b = bars_from([q(104), q(103), q(101.5), (101.2, 101.6, 98.9, 101.4)])
    assert sig(make_signals(b, ev("support", 2, t0=3)), "S1", "E1") is None


def test_s1_sweep_less_than_one_atr_and_reclaim_is_valid():
    b = bars_from([q(104), q(103), q(101.5), (101.2, 101.6, 99.1, 101.4)])
    assert sig(make_signals(b, ev("support", 2, t0=3)), "S1", "E1")["signal_date"] == DATES[3]


def test_no_e1_signal_without_touch_and_setups_follow_side():
    b = bars_from([q(104), q(103), q(101.5), q(101.6), q(102.0)])
    assert sig(make_signals(b, ev("support", 2, resolution="expired", res_day=11)), "S1", "E1") is None
    b = bars_from([q(104), q(103), q(101.5), (101.3, 101.5, 100.5, 101.3)])
    out = make_signals(b, ev("support", 2, t0=3))
    assert set(out["setup"]) == {"S1"}  # a support test never gives S2


# ---------------------------------------------------------------- S2, E1
def test_s2_breakout_within_five_sessions():
    below = (99.6, 99.9, 99.3, 99.6)
    b = bars_from([q(97), q(98), q(99.4), (99.5, 100.4, 99.4, 99.8), below, below, below,
                   (99.8, 101.5, 99.7, 101.3)])
    s = sig(make_signals(b, ev("resistance", 2, t0=3)), "S2", "E1")
    assert s["signal_date"] == DATES[7]     # t0 + 4
    b = bars_from([q(97), q(98), q(99.4), (99.5, 100.4, 99.4, 99.8), below, below, below, below,
                   (99.8, 101.5, 99.7, 101.3)])
    assert sig(make_signals(b, ev("resistance", 2, t0=3)), "S2", "E1") is None  # t0 + 5


def test_s2_invalidated_by_low_before_breakout():
    b = bars_from([q(97), q(98), q(99.4), (99.5, 100.4, 99.4, 99.8), (99.0, 99.2, 98.9, 99.0),
                   (99.8, 101.5, 99.7, 101.3)])
    assert sig(make_signals(b, ev("resistance", 2, t0=3)), "S2", "E1") is None


# ---------------------------------------------------------------- E2
def test_e2_s1_is_buy_limit_at_upper_from_activation_until_window_end():
    b = bars_from([q(104), q(103), q(101.5), q(101.6), (101.3, 101.5, 100.5, 100.8)])
    s = sig(make_signals(b, ev("support", 2, t0=4)), "S1", "E2")
    assert (s["signal_date"], s["order_type"], s["order_price"]) == (DATES[2], "limit", 101.0)
    assert s["valid_days"] == (4 + 2) - 2     # live on a+1 .. t0+2


def test_e2_s2_is_buy_stop_at_upper_and_ends_at_invalidation():
    b = bars_from([q(97), q(98), q(99.4), (99.5, 100.4, 99.4, 99.8), (99.0, 99.2, 98.9, 99.0), q(99.5)])
    s = sig(make_signals(b, ev("resistance", 2, t0=3)), "S2", "E2")
    assert (s["order_type"], s["order_price"]) == ("stop", 101.0)
    assert s["valid_days"] == 4 - 2           # cancelled after the invalidation day (day 4)


def test_e2_untouched_event_lives_until_expiry():
    b = bars_from([q(104), q(103), q(101.5)] + [q(101.8)] * 8)
    s = sig(make_signals(b, ev("support", 2, resolution="expired", res_day=10)), "S1", "E2")
    assert s["valid_days"] == 10 - 2


def test_e2_still_open_event_runs_to_data_end():
    b = bars_from([q(104), q(103), q(101.5)])
    s = sig(make_signals(b.iloc[:6], ev("support", 2)), "S1", "E2")
    assert s["valid_days"] == 5 - 2


def test_params_select_setups_and_entries():
    b = bars_from([q(104), q(103), q(101.5), (101.3, 101.5, 100.5, 101.3)])
    out = make_signals(b, ev("support", 2, t0=3), {"entries": ("E1",)})
    assert list(out["entry_variant"]) == ["E1"]
    assert DEFAULTS["s1_window"] == 3 and DEFAULTS["s2_window"] == 5


def test_empty_events_give_empty_frame_with_columns():
    out = make_signals(bars_from([]), ev("support", 2).iloc[:0])
    assert out.empty and {"signal_id", "signal_date", "order_type"} <= set(out.columns)


def test_signal_ids_are_unique_and_carry_the_event():
    b = bars_from([q(104), q(103), q(101.5), (101.3, 101.5, 100.5, 101.3)])
    out = make_signals(b, ev("support", 2, t0=3))
    assert out["signal_id"].is_unique and (out["event_id"] == "AAA:1").all()
    assert out["signal_id"].str.startswith("AAA:1:S1:").all()


@pytest.mark.parametrize("cut", range(3, 12))
def test_e1_signals_are_causal(cut):
    """An E1 signal on day d must be found with data cut at d."""
    b = bars_from([q(97), q(98), q(99.4), (99.5, 100.4, 99.4, 99.8), (99.6, 99.9, 99.3, 99.6),
                   (99.8, 101.5, 99.7, 101.3)])
    full = sig(make_signals(b, ev("resistance", 2, t0=3)), "S2", "E1")
    cut_sig = sig(make_signals(b.iloc[: cut + 1], ev("resistance", 2, t0=3)), "S2", "E1")
    if full["signal_date"] <= DATES[cut]:
        assert cut_sig is not None and cut_sig["signal_date"] == full["signal_date"]
    else:
        assert cut_sig is None
