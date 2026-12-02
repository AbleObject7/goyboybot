"""Unit tests on small handmade price series, one section per rule of the brief.

Conventions used by the helpers below:
  * row 0 is always the signal day, rows are consecutive business days;
  * stop_distance = 2 and target_distance = 4 unless stated, so an entry at 100
    gives stop 98 and target 104;
  * FLAT is a day that touches neither barrier for an entry at 100.
"""
import pandas as pd
import pytest

from trade_simulator import Order, TradeResult, simulate_trade

SIG = (100.0, 101.0, 99.0, 100.0)
FLAT = (100.0, 101.0, 99.0, 100.0)
ENTRY_DAY = (100.0, 101.0, 99.5, 100.5)  # market entry at 100, no barrier touched


def make_bars(rows, start="2024-01-02"):
    index = pd.bdate_range(start=start, periods=len(rows), name="date")
    return pd.DataFrame(list(rows), columns=["open", "high", "low", "close"], index=index)


def run(rows, **overrides):
    bars = make_bars(rows)
    params = dict(
        signal_date=bars.index[0],
        order_type="market_open",
        stop_distance=2.0,
        target_distance=4.0,
        max_hold=5,
        cost_bps=5.0,
    )
    params.update(overrides)
    return bars, simulate_trade(bars, Order(**params))


def net(exit_price, entry_price, cost_bps=5.0):
    c = cost_bps / 10_000
    return exit_price * (1 - c) / (entry_price * (1 + c)) - 1


# =========================================================================== #
# Worked example from the brief
# =========================================================================== #
WORKED = [
    (103.00, 104.00, 101.50, 102.00),  # 0 signal day
    (101.80, 102.50, 100.40, 101.00),  # 1 no fill
    (100.60, 101.20, 99.10, 100.80),  # 2 fills at 100
    (101.00, 102.90, 100.20, 102.50),  # 3
    (103.50, 104.60, 103.00, 104.20),  # 4 target
]


def test_worked_example():
    bars, r = run(WORKED, order_type="limit", order_price=100.0, valid_days=3)
    assert r.filled
    assert r.entry_date == bars.index[2]
    assert r.entry_price == 100.0
    assert r.stop_price == 98.0
    assert r.target_price == 104.0
    assert r.exit_date == bars.index[4]
    assert r.exit_price == 104.0
    assert r.exit_reason == "target"
    assert r.r_multiple == pytest.approx(2.0)
    assert r.net_return_pct == pytest.approx(0.038961, abs=1e-6)  # "about +3.90%"


def test_worked_example_gap_past_target_exits_at_open():
    rows = WORKED[:4] + [(104.80, 105.30, 104.50, 105.00)]
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=3)
    assert r.exit_reason == "target"
    assert r.exit_price == 104.80
    assert r.r_multiple == pytest.approx(2.4)


# =========================================================================== #
# Rule 1: market orders fill at the next open
# =========================================================================== #
def test_market_fills_at_next_open_not_signal_day():
    rows = [(50.0, 51.0, 49.0, 50.0), ENTRY_DAY, FLAT, FLAT, FLAT, (100.0, 101.0, 99.0, 100.7)]
    bars, r = run(rows)
    assert r.filled
    assert r.entry_date == bars.index[1]
    assert r.entry_price == 100.0  # day-1 open, signal-day open (50) is irrelevant


def test_market_checks_barriers_on_entry_day_stop():
    bars, r = run([SIG, (100.0, 101.0, 97.5, 99.0), FLAT])
    assert (r.exit_reason, r.exit_price) == ("stop", 98.0)
    assert r.exit_date == r.entry_date == bars.index[1]
    assert r.r_multiple == pytest.approx(-1.0)


def test_market_checks_barriers_on_entry_day_target():
    bars, r = run([SIG, (100.0, 104.5, 99.5, 104.0), FLAT])
    assert (r.exit_reason, r.exit_price) == ("target", 104.0)
    assert r.exit_date == bars.index[1]


# =========================================================================== #
# Rule 2a: buy limit
# =========================================================================== #
def test_limit_fills_at_open_when_open_below_limit():
    rows = [SIG, (99.0, 100.5, 98.5, 99.5)] + [FLAT] * 4
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=1)
    assert r.entry_price == 99.0  # min(open, limit)
    assert r.stop_price == 97.0  # barriers come from the actual fill, not the limit
    assert r.target_price == 103.0


def test_limit_fills_at_limit_when_open_above_limit():
    rows = [SIG, (101.0, 102.0, 99.5, 100.5)] + [FLAT] * 4
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=1)
    assert r.entry_price == 100.0


def test_limit_fills_when_low_equals_limit():
    rows = [SIG, (101.0, 102.0, 100.0, 101.0)] + [FLAT] * 4
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=1)
    assert r.filled and r.entry_price == 100.0


def test_limit_fills_on_last_valid_day():
    nofill = (101.0, 102.0, 100.5, 101.0)
    rows = [SIG, nofill, (101.0, 102.0, 99.5, 100.5)] + [FLAT] * 4
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=2)
    assert r.entry_date == bars.index[2]


def test_limit_expires_after_valid_days():
    nofill = (101.0, 102.0, 100.5, 101.0)
    rows = [SIG, nofill, nofill, (101.0, 102.0, 99.0, 100.0)]  # would fill on day 3
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=2)
    assert r == TradeResult(filled=False, exit_reason="not_filled")


def test_signal_day_cannot_fill_a_limit_order():
    rows = [(100.0, 101.0, 90.0, 95.0), (101.0, 102.0, 100.5, 101.0), FLAT]  # day 0 low is 90
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=1)
    assert not r.filled and r.exit_reason == "not_filled"


# =========================================================================== #
# Rule 2b: buy stop
# =========================================================================== #
def test_buy_stop_fills_at_stop_price_when_open_below():
    rows = [SIG, (99.0, 101.5, 98.5, 101.0)] + [FLAT] * 4
    bars, r = run(rows, order_type="stop", order_price=100.0, valid_days=1)
    assert r.entry_price == 100.0  # max(open, stop)


def test_buy_stop_fills_at_open_on_gap_up():
    rows = [SIG, (102.0, 103.0, 101.5, 102.5)] + [(102.0, 103.0, 101.0, 102.0)] * 4
    bars, r = run(rows, order_type="stop", order_price=100.0, valid_days=1)
    assert r.entry_price == 102.0
    assert r.stop_price == 100.0 and r.target_price == 106.0


def test_buy_stop_fills_when_high_equals_stop():
    rows = [SIG, (98.5, 100.0, 98.5, 99.5)] + [FLAT] * 4
    bars, r = run(rows, order_type="stop", order_price=100.0, valid_days=1)
    assert r.filled and r.entry_price == 100.0


def test_buy_stop_not_filled_when_high_stays_below():
    rows = [SIG, (98.0, 99.9, 97.0, 99.0), (98.0, 100.5, 97.0, 99.0)]
    bars, r = run(rows, order_type="stop", order_price=100.0, valid_days=1)
    assert r.exit_reason == "not_filled" and not r.filled


# =========================================================================== #
# Rule 2c: not_filled output shape
# =========================================================================== #
def test_not_filled_result_has_no_trade_fields():
    rows = [SIG, (101.0, 102.0, 100.5, 101.0), FLAT]
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=1)
    assert r.filled is False
    for name in (
        "entry_date", "entry_price", "stop_price", "target_price",
        "exit_date", "exit_price", "r_multiple", "net_return_pct",
    ):
        assert getattr(r, name) is None, name
    assert r.exit_reason == "not_filled"


# =========================================================================== #
# Rule 3: gaps exit at the open
# =========================================================================== #
@pytest.mark.parametrize(
    "day2, reason, price",
    [
        ((96.0, 97.0, 95.0, 96.5), "stop", 96.0),  # gap below the stop
        ((98.0, 99.0, 97.0, 98.5), "stop", 98.0),  # open exactly at the stop
        ((105.0, 106.0, 104.5, 105.5), "target", 105.0),  # gap above the target
        ((104.0, 105.0, 103.5, 104.5), "target", 104.0),  # open exactly at the target
        ((101.0, 104.5, 100.0, 103.0), "target", 104.0),  # range reaches target: barrier price
        ((99.0, 100.0, 97.5, 98.5), "stop", 98.0),  # range reaches stop: barrier price
    ],
)
def test_gap_and_barrier_prices(day2, reason, price):
    bars, r = run([SIG, ENTRY_DAY, day2])
    assert (r.exit_reason, r.exit_price) == (reason, price)
    assert r.exit_date == bars.index[2]


def test_gap_down_r_multiple_can_be_worse_than_minus_one():
    bars, r = run([SIG, ENTRY_DAY, (96.0, 97.0, 95.0, 96.5)])
    assert r.r_multiple == pytest.approx(-2.0)


def test_gap_up_r_multiple_can_exceed_target_r():
    bars, r = run([SIG, ENTRY_DAY, (105.0, 106.0, 104.5, 105.5)])
    assert r.r_multiple == pytest.approx(2.5)


def test_open_gap_is_decided_before_the_range():
    # Opens above the target, then crashes through the stop: the open came first.
    bars, r = run([SIG, ENTRY_DAY, (105.0, 106.0, 90.0, 95.0)])
    assert (r.exit_reason, r.exit_price) == ("target", 105.0)
    # Opens below the stop, then rallies through the target.
    bars, r = run([SIG, ENTRY_DAY, (96.0, 106.0, 95.0, 100.0)])
    assert (r.exit_reason, r.exit_price) == ("stop", 96.0)


# =========================================================================== #
# Rule 4: both barriers in one day count as a stop
# =========================================================================== #
def test_both_barriers_on_entry_day_is_stop():
    bars, r = run([SIG, (100.0, 105.0, 97.0, 100.0), FLAT])
    assert (r.exit_reason, r.exit_price) == ("stop", 98.0)
    assert r.exit_date == bars.index[1]


def test_both_barriers_on_later_day_is_stop():
    bars, r = run([SIG, ENTRY_DAY, (100.0, 105.0, 97.0, 100.0)])
    assert (r.exit_reason, r.exit_price) == ("stop", 98.0)
    assert r.exit_date == bars.index[2]


# =========================================================================== #
# Rule 5: fill day of limit / stop orders
# =========================================================================== #
def test_limit_fill_day_ignores_target():
    # Fills at 100 on day 1; high 105 is above the target 104 but must be ignored.
    day1 = (100.5, 105.0, 99.5, 101.0)
    rows = [SIG, day1] + [FLAT] * 4
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=1)
    assert r.entry_date == bars.index[1]
    assert r.exit_reason == "time" and r.exit_date == bars.index[5]


def test_market_order_same_bar_does_hit_target():
    # Contrast with the test above: a market order enters at the open, so the high counts.
    bars, r = run([SIG, (100.5, 105.0, 99.5, 101.0), FLAT])
    assert (r.exit_reason, r.exit_price) == ("target", 104.5)


def test_target_counts_from_the_session_after_the_fill_day():
    rows = [SIG, (100.5, 105.0, 99.5, 101.0), (101.0, 104.5, 100.5, 104.0), FLAT]
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=1)
    assert (r.exit_reason, r.exit_price) == ("target", 104.0)
    assert r.exit_date == bars.index[2]


def test_limit_fill_day_stop_counts():
    bars, r = run([SIG, (100.5, 101.0, 97.5, 100.0), FLAT], order_type="limit", order_price=100.0, valid_days=1)
    assert (r.exit_reason, r.exit_price) == ("stop", 98.0)
    assert r.exit_date == r.entry_date == bars.index[1]


def test_fill_day_with_both_barriers_is_stop():
    bars, r = run([SIG, (100.5, 105.0, 97.5, 100.0), FLAT], order_type="limit", order_price=100.0, valid_days=1)
    assert (r.exit_reason, r.exit_price) == ("stop", 98.0)


def test_buy_stop_fill_day_exit_is_at_stop_price_not_the_open():
    # Opens at 97 (below the position's stop of 98), rallies to 101 and fills at 100.
    # The open came BEFORE the fill, so the gap rule must not exit at 97.
    bars, r = run(
        [SIG, (97.0, 101.0, 96.5, 100.5), FLAT],
        order_type="stop", order_price=100.0, valid_days=1,
    )
    assert r.entry_price == 100.0
    assert (r.exit_reason, r.exit_price) == ("stop", 98.0)
    assert r.r_multiple == pytest.approx(-1.0)


# =========================================================================== #
# Rule 6: time exit
# =========================================================================== #
def test_time_exit_at_close_of_session_five_counting_entry_day():
    rows = [SIG, ENTRY_DAY, FLAT, FLAT, FLAT, (100.0, 101.0, 99.0, 100.7)]
    bars, r = run(rows)
    assert r.exit_reason == "time"
    assert r.exit_date == bars.index[5]  # entry day (index 1) is session 1
    assert r.exit_price == 100.7


def test_max_hold_one_exits_at_entry_day_close():
    bars, r = run([SIG, (100.0, 101.0, 99.5, 100.3), FLAT], max_hold=1)
    assert (r.exit_reason, r.exit_date, r.exit_price) == ("time", bars.index[1], 100.3)


def test_max_hold_one_with_limit_order_exits_at_fill_day_close():
    # Target is not counted on a fill day, so the day ends with a time exit.
    bars, r = run([SIG, (100.5, 105.0, 99.5, 101.2), FLAT], order_type="limit", order_price=100.0, valid_days=1, max_hold=1)
    assert (r.exit_reason, r.exit_date, r.exit_price) == ("time", bars.index[1], 101.2)


def test_max_hold_counts_from_the_fill_day_for_resting_orders():
    nofill = (101.0, 102.0, 100.5, 101.0)
    fill_day = (100.6, 101.2, 99.1, 100.8)
    rows = [SIG, nofill, fill_day, FLAT, (100.0, 101.0, 99.0, 100.3), FLAT]
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=3, max_hold=3)
    assert r.entry_date == bars.index[2]
    assert (r.exit_reason, r.exit_date, r.exit_price) == ("time", bars.index[4], 100.3)


def test_barrier_on_last_session_beats_time_exit():
    bars, r = run([SIG, ENTRY_DAY, (101.0, 104.5, 100.0, 103.0)], max_hold=2)
    assert (r.exit_reason, r.exit_price) == ("target", 104.0)


def test_barrier_after_max_hold_is_ignored():
    rows = [SIG, ENTRY_DAY, (100.0, 101.0, 99.0, 100.2), (100.0, 110.0, 90.0, 100.0)]
    bars, r = run(rows, max_hold=2)
    assert (r.exit_reason, r.exit_date, r.exit_price) == ("time", bars.index[2], 100.2)


# =========================================================================== #
# Rule 7: costs and R multiple
# =========================================================================== #
def test_net_return_formula_default_cost():
    bars, r = run([SIG, ENTRY_DAY, (101.0, 104.5, 100.0, 103.0)])
    assert r.net_return_pct == pytest.approx(104 * 0.9995 / (100 * 1.0005) - 1)


def test_zero_cost_net_return_is_plain_return():
    bars, r = run([SIG, ENTRY_DAY, (101.0, 104.5, 100.0, 103.0)], cost_bps=0)
    assert r.net_return_pct == pytest.approx(0.04)


def test_larger_cost_lowers_net_return():
    rows = [SIG, ENTRY_DAY, (101.0, 104.5, 100.0, 103.0)]
    _, cheap = run(rows, cost_bps=5)
    _, dear = run(rows, cost_bps=20)
    assert dear.net_return_pct == pytest.approx(net(104.0, 100.0, 20))
    assert dear.net_return_pct < cheap.net_return_pct


def test_losing_trade_net_return_is_worse_than_gross():
    bars, r = run([SIG, (100.0, 101.0, 97.5, 99.0)])
    assert r.exit_price == 98.0
    assert r.net_return_pct == pytest.approx(net(98.0, 100.0))
    assert r.net_return_pct < -0.02  # gross is exactly -2%


def test_r_multiple_is_before_costs():
    bars, r = run([SIG, ENTRY_DAY, (101.0, 104.5, 100.0, 103.0)], cost_bps=50)
    assert r.r_multiple == pytest.approx(2.0)


def test_barriers_use_float_safe_prices():
    # 100.1 - 2 is not exactly 98.1 in binary floating point; a low of 98.1 must still reach it.
    rows = [SIG, (100.1, 101.0, 99.5, 100.5), (100.0, 100.5, 98.1, 99.0)]
    bars, r = run(rows)
    assert r.stop_price == 98.1
    assert (r.exit_reason, r.exit_price) == ("stop", 98.1)


# =========================================================================== #
# Gaps in the brief: the price series ends early
# =========================================================================== #
def test_signal_on_last_bar_is_incomplete_not_not_filled():
    bars, r = run([SIG])
    assert r.filled is False and r.exit_reason == "incomplete"


def test_resting_order_with_truncated_window_is_incomplete():
    # Window is 3 sessions but the data stops after 1; it might have filled later.
    bars, r = run([SIG, (101.0, 102.0, 100.5, 101.0)], order_type="limit", order_price=100.0, valid_days=3)
    assert r.filled is False and r.exit_reason == "incomplete"


def test_fill_found_inside_a_truncated_window_is_kept():
    rows = [SIG, (101.0, 102.0, 99.5, 100.5), FLAT, FLAT, FLAT, FLAT]
    bars, r = run(rows, order_type="limit", order_price=100.0, valid_days=5)
    assert r.filled and r.exit_reason == "time"


def test_filled_trade_that_runs_out_of_data_is_incomplete():
    bars, r = run([SIG, ENTRY_DAY, FLAT])  # needs 5 sessions, only 2 available
    assert r.filled is True
    assert r.exit_reason == "incomplete"
    assert r.entry_price == 100.0 and r.entry_date == bars.index[1]
    assert r.stop_price == 98.0 and r.target_price == 104.0
    assert r.exit_date is None and r.exit_price is None
    assert r.r_multiple is None and r.net_return_pct is None


def test_trade_that_resolves_before_data_ends_is_complete():
    bars, r = run([SIG, ENTRY_DAY, (99.0, 100.0, 97.5, 98.5)])  # stop on session 2
    assert r.exit_reason == "stop"


def test_time_exit_on_the_final_bar_is_complete():
    bars, r = run([SIG, ENTRY_DAY, FLAT, FLAT, FLAT, FLAT])
    assert r.exit_reason == "time" and r.exit_date == bars.index[-1]


def test_unfilled_order_with_fully_covered_window_stays_not_filled():
    bars, r = run([SIG, (101.0, 102.0, 100.5, 101.0), FLAT], order_type="limit", order_price=100.0, valid_days=1)
    assert r.exit_reason == "not_filled"


# =========================================================================== #
# Interface and input validation
# =========================================================================== #
def test_accepts_plain_dict_and_string_date():
    bars = make_bars([SIG, ENTRY_DAY, (101.0, 104.5, 100.0, 103.0)])
    r = simulate_trade(
        bars,
        {"signal_date": "2024-01-02", "order_type": "market_open", "stop_distance": 2, "target_distance": 4},
    )
    assert r.exit_reason == "target"
    assert r["exit_reason"] == "target"
    assert r.to_dict()["exit_price"] == 104.0


def test_input_bars_are_not_modified():
    bars = make_bars(WORKED)
    before = bars.copy(deep=True)
    simulate_trade(bars, Order(signal_date=bars.index[0], order_type="limit", order_price=100.0, valid_days=3, stop_distance=2, target_distance=4))
    pd.testing.assert_frame_equal(bars, before)


def test_signal_date_must_be_in_index():
    bars = make_bars([SIG, ENTRY_DAY])
    with pytest.raises(ValueError, match="signal_date"):
        simulate_trade(bars, Order(signal_date="2030-01-01", order_type="market_open", stop_distance=2, target_distance=4))


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_type": "sell_short"},
        {"stop_distance": 0},
        {"stop_distance": -1},
        {"target_distance": 0},
        {"max_hold": 0},
        {"max_hold": 2.5},
        {"cost_bps": -1},
        {"order_type": "limit"},  # missing order_price
        {"order_type": "limit", "order_price": -5},
        {"order_type": "stop", "order_price": 100.0, "valid_days": 0},
    ],
)
def test_bad_orders_raise(overrides):
    with pytest.raises(ValueError):
        run([SIG, ENTRY_DAY], **overrides)


def test_missing_column_raises():
    bars = make_bars([SIG, ENTRY_DAY]).drop(columns=["close"])
    with pytest.raises(ValueError, match="columns"):
        simulate_trade(bars, Order(signal_date=bars.index[0], order_type="market_open", stop_distance=2, target_distance=4))


def test_unsorted_index_raises():
    bars = make_bars([SIG, ENTRY_DAY, FLAT]).iloc[::-1]
    with pytest.raises(ValueError, match="ascending"):
        simulate_trade(bars, Order(signal_date=bars.index[0], order_type="market_open", stop_distance=2, target_distance=4))


def test_nan_prices_raise():
    bars = make_bars([SIG, ENTRY_DAY, FLAT])
    bars.iloc[1, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        simulate_trade(bars, Order(signal_date=bars.index[0], order_type="market_open", stop_distance=2, target_distance=4))


def test_high_below_low_raises():
    bars = make_bars([SIG, (100.0, 98.0, 99.0, 100.0), FLAT])
    with pytest.raises(ValueError, match="high < low"):
        simulate_trade(bars, Order(signal_date=bars.index[0], order_type="market_open", stop_distance=2, target_distance=4))
