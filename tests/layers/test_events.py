"""Event state machine (research spec 6.3) on scripted closes with fixed zones and ATR = 1."""
import pandas as pd

from layers.events.events_v1 import DEFAULTS, EventMachine


def Z(lower, upper, pc=2, zid=None):
    return {"zone_id": zid or f"z{lower}", "lower": lower, "upper": upper, "pivot_count": pc,
            "n_highs": 1, "n_lows": pc - 1, "width_atr": upper - lower,
            "first_pivot_date": None, "last_pivot_date": None}


def c(x, w=0.2):
    """A quiet bar around close x."""
    return (x, x + w, x - w, x)


def run(bars, zones, atr=1.0):
    m = EventMachine("AAA", DEFAULTS)
    dates = list(pd.bdate_range("2021-01-04", periods=len(bars)))
    for d, (o, h, l, cl) in zip(dates, bars):
        m.step(d, o, h, l, cl, atr, zones)
    return m.events, dates


A = Z(100, 101)


def test_activation_after_two_far_closes():
    ev, d = run([c(105), c(104), c(101.5)], [A])
    assert len(ev) == 1
    e = ev[0]
    assert (e["activation_date"], e["side"], e["t0"], e["lower"], e["upper"], e["atr_a"]) == \
        (d[2], "support", None, 100, 101, 1.0)


def test_new_zone_starts_unarmed():
    assert run([c(101.5), c(101.4)], [A])[0] == []
    assert run([c(105), c(101.5)], [A])[0] == []  # only one far close


def test_armed_latch_survives_a_middle_distance_close():
    ev, d = run([c(105), c(104), c(101.9), c(101.6)], [A])  # 0.9 ATR: neither far nor near
    assert [e["activation_date"] for e in ev] == [d[3]]


def test_nearest_zone_wins_then_more_pivots():
    # close 101.5 is exactly 0.5 from both zones: more pivots wins (both orders of listing)
    for zones in ([Z(100, 101, pc=3, zid="lo3"), Z(102, 103, pc=2, zid="hi2")],
                  [Z(102, 103, pc=2, zid="hi2"), Z(100, 101, pc=3, zid="lo3")]):
        ev, _ = run([c(108), c(107), c(101.5)], zones)
        assert ev[0]["zone_id"] == "lo3"
    ev, _ = run([c(108), c(107), c(101.5)], [Z(100, 101, zid="near"), Z(102.25, 103, pc=5, zid="far")])
    assert ev[0]["zone_id"] == "near"  # 0.5 vs 0.75: nearest wins regardless of pivots


def test_side_resistance_when_approaching_from_below():
    ev, _ = run([c(95), c(96), c(99.4)], [A])
    assert ev[0]["side"] == "resistance"


def test_inside_close_activation_side_from_previous_close():
    # previous close 101.9 is above, not within 0.75 (disarms nothing), today's close inside
    ev, d = run([c(105), c(104), c(101.9), (101.2, 101.3, 100.4, 100.5)], [A])
    e = ev[0]
    assert (e["activation_date"], e["side"], e["t0"]) == (d[3], "support", d[3])  # touched on day a


def test_touch_and_reaction():
    bars = [c(105), c(104), c(101.6), (101.5, 101.6, 100.8, 101.2), (101.5, 102.1, 101.3, 102)]
    ev, d = run(bars, [A])
    e = ev[0]
    assert (e["t0"], e["gap_through"], e["resolution"], e["resolution_date"]) == (d[3], False, "reaction", d[4])


def test_gap_through_counts_as_touch_then_break():
    bars = [c(105), c(104), c(101.6), (99.0, 99.5, 98.8, 99.2), (99.0, 99.1, 98.9, 99.0)]
    ev, d = run(bars, [A])
    e = ev[0]
    assert (e["t0"], e["gap_through"], e["resolution"], e["resolution_date"]) == (d[3], True, "break", d[4])


def test_resolution_starts_day_after_touch():
    # touch day itself reaches the reaction level: ignored; next day nothing; ...
    bars = [c(105), c(104), c(101.6), (101.3, 102.5, 100.9, 102.3), c(101.5)]
    ev, _ = run(bars, [A])
    assert ev[0]["resolution"] is None


def test_ambiguous_when_both_levels_in_one_bar():
    bars = [c(105), c(104), c(101.6), (101.2, 101.4, 100.8, 101.0), (101.0, 102.2, 98.8, 100.5)]
    ev, _ = run(bars, [A])
    assert ev[0]["resolution"] == "ambiguous"


def test_timeout_ten_sessions_after_touch():
    bars = [c(105), c(104), c(101.6), (101.2, 101.4, 100.8, 101.0)] + [c(101.0)] * 12
    ev, d = run(bars, [A])
    assert (ev[0]["resolution"], ev[0]["resolution_date"]) == ("timeout", d[3 + 10])


def test_expire_without_touch_in_ten_sessions():
    bars = [c(105), c(104), c(101.6)] + [c(101.6)] * 12
    ev, d = run(bars, [A])
    assert (ev[0]["t0"], ev[0]["resolution"], ev[0]["resolution_date"]) == (None, "expired", d[2 + 9])


def test_expire_after_two_far_closes():
    bars = [c(105), c(104), c(101.6), c(102.5), c(102.3)]
    ev, d = run(bars, [A])
    assert (ev[0]["resolution"], ev[0]["resolution_date"]) == ("expired", d[4])


def test_one_event_per_ticker_and_disarm_while_busy_then_rearm():
    A_ = Z(101, 102, pc=3, zid="A")
    B_ = Z(103, 104, pc=2, zid="B")
    near_a = (102.5, 102.6, 102.1, 102.5)  # 0.5 from A, B's break level (102) not reached
    bars = ([c(108), c(107), c(104.6), (104.2, 104.3, 103.8, 104.0)] + [near_a] * 11
            + [c(105.2), c(105.2), near_a])
    ev, d = run(bars, [A_, B_])
    assert [e["zone_id"] for e in ev] == ["B", "A"]
    b, a = ev
    assert (b["t0"], b["resolution"], b["resolution_date"]) == (d[3], "timeout", d[13])
    # day 14 (free, 0.5 from A) does not activate: A was disarmed while B was active
    assert a["activation_date"] == d[17] and a["side"] == "support"
