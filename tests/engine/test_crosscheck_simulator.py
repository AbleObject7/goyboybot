"""The engine's broker must match Gowtham's trade simulator exactly (ENGINE_SPEC M1).

Each scenario: one ticker, random bars, one bracket order submitted at a signal
close. The simulator and the engine must agree on entry/exit dates, prices,
reasons, R multiple and net return.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.orders import Bracket, LimitOrder, MarketOrder, StopOrder

from tests.engine.helpers import make_bars, run_script

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "trade-simulator"))
from trade_simulator import Order, simulate_trade  # noqa: E402

N_SCENARIOS = 300


def random_rows(rng, n):
    rows, close = [], 100.0
    for _ in range(n):
        o = round(close * np.exp(rng.normal(0, 0.012) + (rng.random() < 0.08) * rng.normal(0, 0.04)), 2)
        c = round(o * np.exp(rng.normal(0, 0.015)), 2)
        wick = 0.04 if rng.random() < 0.15 else 0.008  # some wide bars hit both barriers
        h = round(max(o, c) * np.exp(abs(rng.normal(0, wick))), 2)
        l = round(min(o, c) * np.exp(-abs(rng.normal(0, wick))), 2)
        rows.append((o, h, l, c))
        close = c
    return rows


def scenario(seed):
    rng = np.random.default_rng(seed)
    rows = random_rows(rng, 30)
    sig = int(rng.integers(0, 22))
    kind = ["market_open", "limit", "stop"][seed % 3]
    close = rows[sig][3]
    atr = close * 0.02
    stop_d = round(atr * rng.uniform(0.5, 1.5), 2)
    target_d = round(atr * rng.uniform(1.0, 3.0), 2)
    max_hold = int(rng.integers(1, 7))
    valid = int(rng.integers(1, 4))
    price = None
    if kind == "limit":
        price = round(close * (1 - rng.uniform(0, 0.02)), 2)
    elif kind == "stop":
        price = round(close * (1 + rng.uniform(0, 0.02)), 2)
    return rows, sig, kind, price, stop_d, target_d, max_hold, valid


def engine_entry(kind, price, valid):
    if kind == "market_open":
        return MarketOrder("AAA", "buy", 1)
    if kind == "limit":
        return LimitOrder("AAA", "buy", 1, price, tif_days=valid)
    return StopOrder("AAA", "buy", 1, price, tif_days=valid)


@pytest.mark.parametrize("seed", range(N_SCENARIOS))
def test_engine_matches_trade_simulator(tmp_path, seed):
    rows, sig, kind, price, stop_d, target_d, max_hold, valid = scenario(seed)
    df, dates = make_bars(rows)

    bars = df.set_index(pd.DatetimeIndex(pd.to_datetime(df["date"])))[["open", "high", "low", "close"]]
    sim = simulate_trade(bars, Order(signal_date=pd.Timestamp(dates[sig]), order_type=kind,
                                     order_price=price, valid_days=valid, stop_distance=stop_d,
                                     target_distance=target_d, max_hold=max_hold, cost_bps=5.0))

    r, _ = run_script(tmp_path, df, {sig: [Bracket(entry=engine_entry(kind, price, valid),
                                                   stop_distance=stop_d, target_distance=target_d,
                                                   max_hold=max_hold)]})
    trades = r.account.trades

    if sim.exit_reason == "not_filled":
        assert trades == [] and r.fills == []
        return
    if sim.exit_reason == "incomplete":
        assert trades == []  # still open (or unfilled) when the data ran out
        return
    (t,) = trades
    assert pd.Timestamp(t["entry_date"]) == sim.entry_date
    assert t["entry_price"] == sim.entry_price
    assert pd.Timestamp(t["exit_date"]) == sim.exit_date
    assert t["exit_price"] == sim.exit_price
    assert t["exit_reason"] == sim.exit_reason
    assert t["r_multiple"] == sim.r_multiple
    assert t["net_return_pct"] == sim.net_return_pct


def test_scenarios_cover_every_outcome():
    """Guard against a cross-check that silently only tests easy cases."""
    seen = set()
    for seed in range(N_SCENARIOS):
        rows, sig, kind, price, stop_d, target_d, max_hold, valid = scenario(seed)
        df, dates = make_bars(rows)
        bars = df.set_index(pd.DatetimeIndex(pd.to_datetime(df["date"])))[["open", "high", "low", "close"]]
        res = simulate_trade(bars, Order(signal_date=pd.Timestamp(dates[sig]), order_type=kind,
                                         order_price=price, valid_days=valid, stop_distance=stop_d,
                                         target_distance=target_d, max_hold=max_hold, cost_bps=5.0))
        seen.add((kind, res.exit_reason))
    for kind in ("market_open", "limit", "stop"):
        for reason in ("target", "stop", "time"):
            assert (kind, reason) in seen, (kind, reason)
    assert ("limit", "not_filled") in seen and ("stop", "not_filled") in seen
