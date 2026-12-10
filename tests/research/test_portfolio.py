"""Portfolio simulator (research spec 6.6) on hand-built trades with known answers."""
import math

import numpy as np
import pandas as pd
import pytest

from research.portfolio_v1 import random_k, simulate_portfolio

CAL = list(pd.bdate_range("2021-01-04", periods=20))


def closes(**cols):
    """closes(AAA=[...]) -> DataFrame date x ticker; missing tickers flat at 100."""
    df = pd.DataFrame(index=pd.DatetimeIndex(CAL))
    for k, v in cols.items():
        df[k] = v if not isinstance(v, (int, float)) else float(v)
    return df


def trade(sid, ticker, sig, entry=None, exit_=None, ep=100.0, xp=100.0, stop=2.0, end=None, ev=None,
          variant="E1"):
    """entry/exit are calendar positions; entry None = never filled (order live until `end`)."""
    return {"signal_id": sid, "ticker": ticker, "signal_date": CAL[sig], "entry_variant": variant,
            "filled": entry is not None, "entry_date": CAL[entry] if entry is not None else pd.NaT,
            "entry_price": ep if entry is not None else math.nan,
            "exit_date": CAL[exit_] if exit_ is not None else pd.NaT, "exit_price": xp if exit_ is not None else math.nan,
            "stop_distance": stop, "busy_until": CAL[end] if end is not None else (CAL[exit_] if exit_ is not None else pd.NaT),
            "ev_r": ev}


P = {"start_equity": 10000.0, "k": 1, "sector_cap": None, "risk": 0.01, "cost_bps": 0.0}


def test_single_trade_sizing_and_equity():
    t = pd.DataFrame([trade("a", "AAA", 2, 3, 5, ep=100, xp=104)])
    px = closes(AAA=[100.0] * 4 + [103.0] + [104.0] * 15)
    r = simulate_portfolio(t, px, CAL, P, rng=np.random.default_rng(0))
    # risk 1% of 10,000 = 100; stop distance 2 -> 50 shares; notional 5,000 <= equity / K
    assert r["equity"].iloc[-1] == pytest.approx(10200.0)
    assert r["equity"].loc[CAL[4]] == pytest.approx(10000 + 50 * 3)   # marked at day 4's close
    assert r["stats"]["trades"] == 1


def test_costs_per_side():
    t = pd.DataFrame([trade("a", "AAA", 2, 3, 5, ep=100, xp=104)])
    r = simulate_portfolio(t, closes(AAA=100.0), CAL, {**P, "cost_bps": 10.0}, rng=np.random.default_rng(0))
    assert r["equity"].iloc[-1] == pytest.approx(10000 - 50 * 100 * 1.001 + 50 * 104 * 0.999)


def test_notional_cap_equity_over_k():
    t = pd.DataFrame([trade("a", "AAA", 2, 3, 5, ep=100, xp=104, stop=0.5)])   # 200 shares uncapped
    r = simulate_portfolio(t, closes(AAA=100.0), CAL, {**P, "k": 4}, rng=np.random.default_rng(0))
    assert r["equity"].iloc[-1] == pytest.approx(10000 + 25 * 4)              # 2,500 / 100 = 25 shares


def test_slots_limit_and_random_choice():
    t = pd.DataFrame([trade("a", "AAA", 2, 3, 5), trade("b", "BBB", 2, 3, 5)])
    picks = set()
    for s in range(20):
        r = simulate_portfolio(t, closes(AAA=100.0, BBB=100.0), CAL, P, rng=np.random.default_rng(s))
        assert r["stats"]["trades"] == 1 and r["stats"]["skipped_no_slot"] == 1
        picks.add(tuple(r["taken"]))
    assert picks == {("a",), ("b",)}


def test_slot_frees_after_exit_and_pending_resting_order_holds_a_slot():
    t = pd.DataFrame([
        trade("a", "AAA", 2, None, None, end=6, variant="E2"),   # resting order live days 3..6, never fills
        trade("b", "BBB", 4, 5, 7),                              # skipped: slot held by the pending order
        trade("c", "CCC", 6, 7, 9),                              # decided at day 6's close: order gone -> taken
    ])
    r = simulate_portfolio(t, closes(AAA=100.0, BBB=100.0, CCC=100.0), CAL, P, rng=np.random.default_rng(0))
    assert r["taken"] == ["a", "c"] and r["stats"]["skipped_no_slot"] == 1


def test_one_position_per_ticker():
    t = pd.DataFrame([trade("a", "AAA", 2, 3, 8), trade("b", "AAA", 4, 5, 9)])
    r = simulate_portfolio(t, closes(AAA=100.0), CAL, {**P, "k": 5}, rng=np.random.default_rng(0))
    assert r["taken"] == ["a"] and r["stats"]["skipped_ticker_busy"] == 1


def test_sector_cap():
    t = pd.DataFrame([trade("a", "AAA", 2, 3, 5), trade("b", "BBB", 2, 3, 5), trade("c", "CCC", 2, 3, 5)])
    sectors = {"AAA": "tech", "BBB": "tech", "CCC": "energy"}
    r = simulate_portfolio(t, closes(AAA=100.0, BBB=100.0, CCC=100.0), CAL, {**P, "k": 5, "sector_cap": 1},
                           sectors=sectors, rng=np.random.default_rng(0))
    assert len(r["taken"]) == 2 and "c" in r["taken"] and r["stats"]["skipped_sector"] == 1


def test_ev_ranking_takes_best_and_never_non_positive():
    t = pd.DataFrame([trade("a", "AAA", 2, 3, 5, ev=0.1), trade("b", "BBB", 2, 3, 5, ev=0.3),
                      trade("c", "CCC", 2, 3, 5, ev=-0.2), trade("d", "DDD", 2, 3, 5, ev=0.0)])
    px = closes(AAA=100.0, BBB=100.0, CCC=100.0, DDD=100.0)
    r = simulate_portfolio(t, px, CAL, {**P, "k": 1, "select": "ev"}, rng=np.random.default_rng(0))
    assert r["taken"] == ["b"]
    r = simulate_portfolio(t, px, CAL, {**P, "k": 4, "select": "ev"}, rng=np.random.default_rng(0))
    assert sorted(r["taken"]) == ["a", "b"]          # empty slots are never filled with EV <= 0


def test_open_position_at_end_is_marked_to_market():
    t = pd.DataFrame([trade("a", "AAA", 2, 3, None, ep=100)])     # incomplete: never exits in the data
    px = closes(AAA=[100.0] * 19 + [110.0])
    r = simulate_portfolio(t, px, CAL, P, rng=np.random.default_rng(0))
    assert r["equity"].iloc[-1] == pytest.approx(10000 + 50 * 10)


def test_insufficient_cash_rejects():
    """Notional capped at all equity (K = 1) plus costs needs more cash than there is: rejected."""
    t = pd.DataFrame([trade("a", "AAA", 2, 3, 9, ep=100, stop=0.1)])
    r = simulate_portfolio(t, closes(AAA=100.0), CAL, {**P, "risk": 1.0, "cost_bps": 10.0},
                           rng=np.random.default_rng(0))
    assert r["stats"]["trades"] == 0 and r["stats"]["rejected_cash"] == 1
    assert r["equity"].iloc[-1] == pytest.approx(10000.0)


def test_stats_and_drawdown():
    t = pd.DataFrame([trade("a", "AAA", 2, 3, 6, ep=100, xp=96)])
    px = closes(AAA=[100.0] * 4 + [98.0, 96.0] + [96.0] * 14)
    r = simulate_portfolio(t, px, CAL, P, rng=np.random.default_rng(0))
    st = r["stats"]
    assert st["total_return"] == pytest.approx(-0.02)
    assert st["max_drawdown"] == pytest.approx(-0.02)
    assert 0 < st["slot_utilization"] < 1


def test_random_k_distribution_is_deterministic():
    t = pd.DataFrame([trade("a", "AAA", 2, 3, 5, xp=105), trade("b", "BBB", 2, 3, 5, xp=95)])
    px = closes(AAA=100.0, BBB=100.0)
    d1 = random_k(t, px, CAL, P, n_seeds=30, seed=7)
    d2 = random_k(t, px, CAL, P, n_seeds=30, seed=7)
    assert d1["total_return"] == d2["total_return"]
    assert set(np.round(d1["total_return"], 6)) == {0.025, -0.025}
