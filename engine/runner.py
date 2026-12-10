"""Runner: the daily cycle (README section 4).

For each trading day t:
  1. the feed reveals bar t;
  2. the broker processes open orders against bar t;
  3. the account is marked to t's close (then on_fill hooks run);
  4. the strategy's on_bar runs;
  5. orders it submits become active from t+1 (the broker enforces this);
  6. the recorder saves day t.

The runner can be stepped one day at a time (for the live UI, M3) or run to the end (batch).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

from engine import stats as stats_mod
from engine.account import Account
from engine.broker import Broker
from engine.clock import Clock
from engine.config import DEFAULTS, merge
from engine.context import Context
from engine.recorder import Recorder, json_dump

ENGINE_VERSION = "0.2.0-m2"


def make_feed(config):
    """The only place the engine chooses a feed implementation (contract 3.1)."""
    from engine.feed_temp import DataFeed  # swap for engine.data.feed when it exists
    d, r = config["data"], config["run"]
    return DataFeed(d["bars_path"], start=r.get("start_date"), end=r.get("end_date"),
                    warmup=int(d.get("warmup", 300)))


def config_hash(config) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:8]


class _Slot:
    """One strategy on the shared clock and feed, with its own account, broker and context."""

    def __init__(self, name, strategy, params, config, feed, rng):
        a, costs = config["account"], config["costs"]
        self.name, self.strategy, self.params = name, strategy, dict(params)
        self.account = Account(a["starting_cash"], a["fractional_shares"], a["allow_short"],
                               cost_rate=(costs["commission_bps"] + costs["slippage_bps"]) / 10_000.0,
                               credit_dividends=a["credit_dividends"])
        self.broker = Broker(self.account, costs["commission_bps"], costs["slippage_bps"])
        self.rng = rng
        self.ctx = Context(self.params, feed, self.account, self.broker, rng)
        self.equity_curve: list[float] = []
        self.exposed_days = 0

    def start(self):
        if hasattr(self.strategy, "on_start"):
            self.strategy.on_start(self.ctx)

    def step(self, i, date, feed):
        fills = self.broker.process(i, date, feed)                  # 2
        prices = {}
        for t in self.account.held_tickers():                       # 3
            bar = feed.bar(t)
            if bar is not None:
                prices[t] = bar["close"]
        self.account.mark(prices)
        self.ctx.today = date
        if hasattr(self.strategy, "on_fill"):
            for f in fills:
                self.strategy.on_fill(self.ctx, dict(f))
        self.strategy.on_bar(self.ctx)                              # 4 (and 5)
        self.equity_curve.append(self.account.equity)
        self.exposed_days += bool(self.account.positions)
        return fills

    def stats(self):
        return stats_mod.compute(self.equity_curve, self.account.starting_cash, self.account.trades,
                                 self.exposed_days)


class Runner:
    """``baselines``: optional list of (name, strategy instance, params) run on the same clock and
    feed, each with its own account. They add one equity column each and their stats."""

    def __init__(self, config, strategy, params, feed=None, run_id=None, strategy_meta=None, baselines=None,
                 fingerprints=None):
        self.config = merge(DEFAULTS, config)
        self.strategy = strategy
        self.params = dict(params)
        self.strategy_meta = strategy_meta or {"name": type(strategy).__name__, "version": None}
        self.baseline_specs = list(baselines or [])
        self.fingerprints = fingerprints or {}
        self.feed = feed if feed is not None else make_feed(self.config)
        name = self.strategy_meta.get("name") or "strategy"
        names = [name] + [b[0] for b in self.baseline_specs]
        if len(set(names)) != len(names) or any(n in ("date", "cash", "positions_value", "equity") for n in names):
            raise ValueError(f"strategy and baseline names must be unique and not equity columns: {names}")
        self.run_id = run_id or (f"{dt.datetime.now():%Y%m%d-%H%M%S}_{name}_{config_hash(self.config)}")
        self.run_dir = Path(self.config["paths"]["runs"]) / self.run_id
        self.started = self.finished = False

    # ----------------------------------------------------------- lifecycle
    def start(self):
        c = self.config
        seed = c["run"]["seed"]
        name = self.strategy_meta.get("name") or "strategy"
        self.main = _Slot(name, self.strategy, self.params, c, self.feed, np.random.default_rng(seed))
        self.baselines = [_Slot(n, s, p, c, self.feed, np.random.default_rng([seed, k + 1]))
                          for k, (n, s, p) in enumerate(self.baseline_specs)]
        self.account, self.broker, self.ctx, self.rng = self.main.account, self.main.broker, self.main.ctx, self.main.rng
        self.clock = Clock(self.feed.calendar())
        self.recorder = Recorder(self.run_dir, [b.name for b in self.baselines])
        self.fills: list[dict] = []
        self._start_time = dt.datetime.now().isoformat(timespec="seconds")
        for s in [self.main] + self.baselines:
            s.start()
        self.started = True

    @property
    def equity_curve(self):
        return self.main.equity_curve

    def step(self) -> dict:
        """Simulate one trading day. Returns what happened that day."""
        i, date = self.clock.advance()
        self.feed.set_today(date)                                   # 1
        fills = self.main.step(i, date, self.feed)                  # 2-5
        for b in self.baselines:
            b.step(i, date, self.feed)
            b.ctx.drain()                                           # baselines draw nothing
        return self._record_day(date, fills)                        # 6

    def _record_day(self, date, fills) -> dict:
        positions = self.account.positions
        equity = self.account.equity
        eq_row = {"date": date, "cash": self.account.cash,
                  "positions_value": sum(p.market_value for p in positions.values()), "equity": equity}
        for b in self.baselines:
            eq_row[b.name] = b.account.equity
        pos_rows = [{"date": date, "ticker": p.ticker, "qty": p.qty, "avg_price": p.avg_price,
                     "market_value": p.market_value} for p in positions.values()]
        journal, marks, zones = self.ctx.drain()
        trades = self.broker.trades_today
        r = self.recorder
        r.add("equity", [eq_row])
        r.add("fills", fills)
        r.add("positions", pos_rows)
        r.add("journal", journal)
        r.add("marks", marks)
        r.add("zones", zones)
        r.add("trades", trades)
        r.end_day(date)
        self.fills.extend(fills)
        return {"date": date, "equity": eq_row, "fills": fills, "trades": trades, "positions": pos_rows,
                "journal": journal, "marks": marks, "zones": zones}

    def stats(self) -> dict:
        """Statistics so far for the strategy and every baseline (also used live by the UI)."""
        return {s.name: s.stats() for s in [self.main] + self.baselines}

    def finish(self):
        for b in self.baselines:
            if hasattr(b.strategy, "on_end"):
                b.strategy.on_end(b.ctx)
            b.ctx.drain()
        if hasattr(self.strategy, "on_end"):
            self.strategy.on_end(self.ctx)
        journal, marks, zones = self.ctx.drain()
        self.recorder.add("journal", journal)
        self.recorder.add("marks", marks)
        self.recorder.add("zones", zones)
        self.recorder.write_orders([o.record() for o in self.broker.all_orders()])
        self.recorder.close()
        self.final_stats = self.stats()
        json_dump(self.final_stats, self.run_dir / "stats.json")
        cal = self.clock.calendar
        fp = self.fingerprints
        json_dump({
            "run_id": self.run_id,
            "engine_version": ENGINE_VERSION,
            "strategy": self.strategy_meta,
            "strategy_fingerprint": fp.get("strategy"),
            "layer_fingerprints": fp.get("layers", {}),
            "baselines": {b.name: fp.get("baselines", {}).get(b.name) for b in self.baselines},
            "data_version": fp.get("data_version"),
            "config": self.config,
            "params": self.params,
            "date_range": [cal[0], cal[-1]] if cal else None,
            "split": self.config["run"]["split"],
            "seed": self.config["run"]["seed"],
            "start_time": self._start_time,
            "end_time": dt.datetime.now().isoformat(timespec="seconds"),
        }, self.run_dir / "meta.json")
        self.finished = True
        return self.run_dir

    def run(self):
        """Batch mode: run every day at full speed."""
        self.start()
        while self.clock.has_next():
            self.step()
        return self.finish()
