"""Test helpers: build tiny scripted markets and run the real engine on them."""
from __future__ import annotations

import datetime as dt

import pandas as pd

from engine.feed_temp import DataFeed
from engine.runner import Runner

START = dt.date(2020, 1, 6)  # a Monday


def make_bars(rows, ticker="AAA", start=START, skip=()):
    """rows: list of (open, high, low, close). skip: row positions with no bar.

    Dates are consecutive business days; skipped positions keep their calendar
    day (taken by a filler ticker, so the calendar still contains it).
    """
    dates = pd.bdate_range(start, periods=len(rows)).date
    recs = []
    for i, (o, h, l, c) in enumerate(rows):
        if i in skip:
            continue
        recs.append({"ticker": ticker, "date": dates[i], "open": float(o), "high": float(h),
                     "low": float(l), "close": float(c), "volume": 1000.0, "close_tr": float(c)})
    if skip:  # filler ticker keeps every date in the calendar
        for d in dates:
            recs.append({"ticker": "ZZZ", "date": d, "open": 10.0, "high": 10.0, "low": 10.0,
                         "close": 10.0, "volume": 1.0, "close_tr": 10.0})
    return pd.DataFrame(recs), list(dates)


class Scripted:
    """Strategy that submits pre-planned orders. plan: {day_index: [order, ...]}."""

    def __init__(self, plan, cancels=None):
        self.plan = plan
        self.cancels = cancels or {}
        self.ids = {}
        self.fills = []

    def on_bar(self, ctx):
        i = ctx.state.setdefault("i", 0)
        for key in self.cancels.get(i, []):
            ctx.broker.cancel(self.ids[key])
        for n, order in enumerate(self.plan.get(i, [])):
            self.ids[(i, n)] = ctx.broker.submit(order)
        ctx.state["i"] = i + 1

    def on_fill(self, ctx, fill):
        self.fills.append(fill)


def config(tmp_path, cash=100_000.0, commission_bps=1.0, slippage_bps=4.0, **account):
    return {
        "run": {"seed": 1, "split": "development", "final_evaluation": False},
        "account": {"starting_cash": cash, "fractional_shares": True, "allow_short": False,
                    "credit_dividends": True, **account},
        "costs": {"commission_bps": commission_bps, "slippage_bps": slippage_bps},
        "paths": {"runs": str(tmp_path / "runs")},
    }


def run_script(tmp_path, bars_df, plan, cancels=None, run_id="test", **cfg):
    feed = DataFeed.from_frame(bars_df)
    strat = Scripted(plan, cancels)
    runner = Runner(config(tmp_path, **cfg), strat, params={}, feed=feed, run_id=run_id,
                    strategy_meta={"name": "scripted", "version": 1})
    runner.run()
    return runner, strat
