"""Scripted-bar tests for every fill rule in ENGINE_SPEC M1 / README section 7."""
import pytest

from engine.orders import Bracket, LimitOrder, MarketOrder, StopOrder

from tests.engine.helpers import make_bars, run_script

FLAT = (100, 101, 99, 100)


def only_trade(runner):
    assert len(runner.account.trades) == 1, runner.account.trades
    return runner.account.trades[0]


# ----------------------------------------------------------------- entries ---
def test_market_order_fills_at_next_open_not_same_day(tmp_path):
    df, dates = make_bars([FLAT, (102, 103, 101, 102), FLAT])
    r, _ = run_script(tmp_path, df, {0: [MarketOrder("AAA", "buy", 1)]})
    (f,) = r.fills
    assert f["date"] == dates[1] and f["price"] == 102


def test_buy_limit_fills_at_limit_when_low_reaches_it(tmp_path):
    df, dates = make_bars([FLAT, (100, 101, 97, 98), FLAT])
    r, _ = run_script(tmp_path, df, {0: [LimitOrder("AAA", "buy", 1, 98.5)]})
    (f,) = r.fills
    assert f["date"] == dates[1] and f["price"] == 98.5


def test_buy_limit_gap_down_fills_at_open(tmp_path):
    df, _ = make_bars([FLAT, (95, 96, 94, 95), FLAT])
    r, _ = run_script(tmp_path, df, {0: [LimitOrder("AAA", "buy", 1, 98.5)]})
    assert r.fills[0]["price"] == 95


def test_buy_limit_not_reached_expires_after_tif(tmp_path):
    df, dates = make_bars([FLAT, FLAT, FLAT, (100, 101, 90, 95)])
    r, _ = run_script(tmp_path, df, {0: [LimitOrder("AAA", "buy", 1, 95, tif_days=2)]})
    assert r.fills == []
    o = r.broker.order(1)
    assert o.status == "expired" and o.status_date == dates[2]


def test_buy_stop_fills_at_stop_or_gap_open(tmp_path):
    df, _ = make_bars([FLAT, (100, 104, 99, 103), FLAT])
    r, _ = run_script(tmp_path, df, {0: [StopOrder("AAA", "buy", 1, 102)]})
    assert r.fills[0]["price"] == 102
    df, _ = make_bars([FLAT, (105, 106, 104, 105), FLAT])
    r, _ = run_script(tmp_path, df, {0: [StopOrder("AAA", "buy", 1, 102)]}, run_id="t2")
    assert r.fills[0]["price"] == 105


def test_sell_limit_and_sell_stop_mirror(tmp_path):
    # buy day1 at 100, sell limit 103 -> day2 high 104 -> fill 103
    df, _ = make_bars([FLAT, FLAT, (101, 104, 100, 103), FLAT])
    r, _ = run_script(tmp_path, df, {0: [MarketOrder("AAA", "buy", 1)],
                                     1: [LimitOrder("AAA", "sell", 1, 103)]})
    assert [f["price"] for f in r.fills] == [100, 103]
    # sell stop 97, day2 gaps to 95 -> fill at open 95
    df, _ = make_bars([FLAT, FLAT, (95, 96, 94, 95), FLAT])
    r, _ = run_script(tmp_path, df, {0: [MarketOrder("AAA", "buy", 1)],
                                     1: [StopOrder("AAA", "sell", 1, 97)]}, run_id="t2")
    assert [f["price"] for f in r.fills] == [100, 95]
    assert only_trade(r)["exit_reason"] == "manual"


# ---------------------------------------------------------------- brackets ---
def bracket(entry, stop=2.0, target=4.0, max_hold=5):
    return Bracket(entry=entry, stop_distance=stop, target_distance=target, max_hold=max_hold)


def test_bracket_target(tmp_path):
    df, dates = make_bars([FLAT, FLAT, (101, 105, 100, 104), FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 1))]})
    t = only_trade(r)
    assert (t["exit_reason"], t["exit_price"], t["exit_date"]) == ("target", 104, dates[2])
    assert t["r_multiple"] == 2.0


def test_bracket_stop(tmp_path):
    df, _ = make_bars([FLAT, FLAT, (99, 100, 97, 98), FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 1))]})
    t = only_trade(r)
    assert (t["exit_reason"], t["exit_price"], t["r_multiple"]) == ("stop", 98, -1.0)


def test_gap_through_stop_fills_at_open(tmp_path):
    df, _ = make_bars([FLAT, FLAT, (95, 96, 94, 95), FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 1))]})
    assert only_trade(r)["exit_price"] == 95


def test_gap_through_target_fills_at_open(tmp_path):
    df, _ = make_bars([FLAT, FLAT, (107, 108, 106, 107), FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 1))]})
    t = only_trade(r)
    assert (t["exit_reason"], t["exit_price"]) == ("target", 107)


def test_both_barriers_in_one_bar_is_a_stop(tmp_path):
    df, _ = make_bars([FLAT, FLAT, (100, 105, 97, 101), FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 1))]})
    assert only_trade(r)["exit_reason"] == "stop"


def test_time_exit_at_close_of_session_max_hold(tmp_path):
    rows = [FLAT, FLAT, FLAT, (100, 101, 99, 100.5), FLAT]
    df, dates = make_bars(rows)
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 1), max_hold=3)]})
    t = only_trade(r)
    assert (t["exit_reason"], t["exit_date"], t["exit_price"]) == ("time", dates[3], 100.5)


def test_market_entry_day_checks_whole_bar(tmp_path):
    # entry at open 100, same bar reaches target 104 -> exits on entry day
    df, dates = make_bars([FLAT, (100, 105, 99, 104), FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 1))]})
    t = only_trade(r)
    assert (t["exit_reason"], t["exit_date"]) == ("target", dates[1])


def test_resting_entry_fill_day_ignores_target(tmp_path):
    # limit 99 fills at 99; same bar high 110 is past the target 103 -> ignored
    df, dates = make_bars([FLAT, (100, 110, 98.5, 105), (105, 106, 104, 105), FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(LimitOrder("AAA", "buy", 1, 99))]})
    t = only_trade(r)
    assert t["entry_date"] == dates[1]
    assert (t["exit_reason"], t["exit_date"], t["exit_price"]) == ("target", dates[2], 105)


def test_resting_entry_fill_day_stop_counts_at_stop_price(tmp_path):
    df, dates = make_bars([FLAT, (100, 100.5, 96, 97), FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(LimitOrder("AAA", "buy", 1, 99))]})
    t = only_trade(r)
    assert (t["exit_reason"], t["exit_date"], t["exit_price"]) == ("stop", dates[1], 97)


def test_oco_cancels_the_other_legs(tmp_path):
    df, _ = make_bars([FLAT, FLAT, (101, 105, 100, 104), FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 1))]})
    legs = [o for o in r.broker.all_orders() if o.parent_id == 1]
    assert sorted(o.status for o in legs) == ["cancelled", "cancelled", "filled"]


def test_cancel_unfilled_bracket(tmp_path):
    df, _ = make_bars([FLAT, FLAT, FLAT, (100, 101, 90, 95)])
    r, _ = run_script(tmp_path, df, {0: [bracket(LimitOrder("AAA", "buy", 1, 95, tif_days=5))]},
                      cancels={1: [(0, 0)]})
    assert r.fills == [] and r.broker.order(1).status == "cancelled"


# ---------------------------------------------------------- missing bars ---
def test_no_fill_on_missing_bar_and_tif_counts_down(tmp_path):
    # day 1 missing for AAA; limit tif=1 would have filled on day 2 -> expired instead
    df, dates = make_bars([FLAT, FLAT, (100, 101, 90, 95), FLAT], skip={1})
    r, _ = run_script(tmp_path, df, {0: [LimitOrder("AAA", "buy", 1, 99, tif_days=1)]})
    assert r.fills == [] and r.broker.order(1).status == "expired"


def test_market_order_with_no_next_bar_expires(tmp_path):
    df, _ = make_bars([FLAT, FLAT, FLAT], skip={1})
    r, _ = run_script(tmp_path, df, {0: [MarketOrder("AAA", "buy", 1)]})
    o = r.broker.order(1)
    assert r.fills == [] and o.status == "expired" and o.reject_reason == "no_bar"


def test_time_exit_on_missing_bar_waits_for_next_bar(tmp_path):
    rows = [FLAT, FLAT, FLAT, FLAT, (100, 101, 99, 100.7), FLAT]
    df, dates = make_bars(rows, skip={3})
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 1), max_hold=3)]})
    t = only_trade(r)
    assert (t["exit_reason"], t["exit_date"], t["exit_price"]) == ("time", dates[4], 100.7)


# ------------------------------------------------------------ account rules ---
def test_buy_rejected_when_cash_insufficient(tmp_path):
    df, _ = make_bars([FLAT, FLAT, FLAT])
    r, _ = run_script(tmp_path, df, {0: [MarketOrder("AAA", "buy", 10)]}, cash=500.0)
    o = r.broker.order(1)
    assert o.status == "rejected" and o.reject_reason == "insufficient_cash"
    assert r.account.cash == 500.0


def test_costs_per_side(tmp_path):
    df, _ = make_bars([FLAT, FLAT, (101, 105, 100, 104), FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 10))]}, cash=10_000.0)
    c = 5 / 10_000
    assert r.account.cash == pytest.approx(10_000 - 100 * 10 * (1 + c) + 104 * 10 * (1 - c))
    buy, sell = r.fills
    assert buy["commission"] == pytest.approx(100 * 10 * 1e-4)
    assert buy["slippage"] == pytest.approx(100 * 10 * 4e-4)
    t = only_trade(r)
    assert t["net_return_pct"] == 104 * (1 - c) / (100 * (1 + c)) - 1
    assert t["pnl"] == pytest.approx(104 * 10 * (1 - c) - 100 * 10 * (1 + c))


def test_short_sale_rejected(tmp_path):
    df, _ = make_bars([FLAT, FLAT])
    r, _ = run_script(tmp_path, df, {0: [MarketOrder("AAA", "sell", 1)]})
    assert r.broker.order(1).reject_reason == "no_shorting"


def test_fractional_shares_rejected_when_disabled(tmp_path):
    df, _ = make_bars([FLAT, FLAT])
    r, _ = run_script(tmp_path, df, {0: [MarketOrder("AAA", "buy", 1.5)]}, fractional_shares=False)
    assert r.broker.order(1).reject_reason == "fractional_not_allowed"


def test_plain_sell_cannot_touch_bracket_shares(tmp_path):
    df, _ = make_bars([FLAT, FLAT, FLAT, FLAT])
    r, _ = run_script(tmp_path, df, {0: [bracket(MarketOrder("AAA", "buy", 1), max_hold=10)],
                                     1: [MarketOrder("AAA", "sell", 1)]})
    assert r.broker.order(r_last_id(r)).reject_reason == "shares_held_by_bracket"


def r_last_id(r):
    return max(o.order_id for o in r.broker.all_orders())


def test_equity_marked_to_close(tmp_path):
    df, _ = make_bars([FLAT, (100, 101, 99, 100), (100, 111, 99, 110)])
    r, _ = run_script(tmp_path, df, {0: [MarketOrder("AAA", "buy", 10)]}, cash=10_000.0,
                      commission_bps=0, slippage_bps=0)
    assert r.account.equity == pytest.approx(10_000 - 1000 + 1100)


def test_dividend_credited_on_ex_date(tmp_path):
    df, _ = make_bars([FLAT, FLAT, FLAT])
    df["dividend"] = [0.0, 0.0, 0.5]
    r, _ = run_script(tmp_path, df, {0: [MarketOrder("AAA", "buy", 10)]}, cash=10_000.0,
                      commission_bps=0, slippage_bps=0)
    assert r.account.cash == pytest.approx(10_000 - 1000 + 5)


def test_on_fill_hook_called(tmp_path):
    df, _ = make_bars([FLAT, FLAT, FLAT])
    _, strat = run_script(tmp_path, df, {0: [MarketOrder("AAA", "buy", 1)]})
    assert len(strat.fills) == 1 and strat.fills[0]["order_id"] == 1
