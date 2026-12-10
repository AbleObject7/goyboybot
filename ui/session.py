"""A live simulation session (ENGINE_SPEC M3): one Runner (strategy + baselines) stepped one day at
a time, every computed day kept so the UI can rewind and replay.

- frontier: the number of days computed so far (the feed's today is the last of them);
- cursor: the day the UI is looking at (<= frontier - 1). Stepping from a past cursor replays the
  recording; stepping at the frontier computes a new day with the real pipeline;
- bars are only ever read up to the cursor's date, so nothing after the viewed day can be sent.

Day messages follow the WebSocket protocol in ENGINE_SPEC M3.
"""
from __future__ import annotations

import datetime as dt
import math
import time

from engine.config import load_config, merge
from engine.run import build_runner, check_split, registry_kind, registry_path
from engine.runner import config_hash
from engine.safeguards import log_run


def _num(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


def _iso(d):
    return d.isoformat() if hasattr(d, "isoformat") else d


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float):
        return _num(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


class Session:
    def __init__(self, strategy_path, config, tickers=(), run_id=None, overrides=None, feed=None):
        cfg = load_config(config) if not isinstance(config, dict) else merge({}, config)
        if overrides:
            cfg = merge(cfg, overrides)
        self.runner = build_runner(cfg, strategy_path, run_id=run_id, feed=feed)
        self.split = check_split(self.runner)                    # batch and live: same guard
        self.runner.start()
        self.names = [self.runner.main.name] + [b.name for b in self.runner.baselines]
        self.calendar = list(self.runner.clock.calendar)
        self.frames: list[dict] = []        # one per computed day
        self.cursor = -1
        self.tickers: list[str] = list(dict.fromkeys(tickers))
        self.finished = False
        self.run_dir = None
        self._rate = (time.perf_counter(), 0)

    # ------------------------------------------------------------- state
    @property
    def frontier(self) -> int:
        return len(self.frames)

    @property
    def date(self):
        return self.frames[self.cursor]["date"] if self.cursor >= 0 else None

    def at_end(self) -> bool:
        return self.cursor >= len(self.calendar) - 1

    def status(self, state) -> dict:
        return {"type": "status", "state": state, "date": _iso(self.date),
                "frontier": _iso(self.frames[-1]["date"]) if self.frames else None,
                "first": _iso(self.calendar[0]) if self.calendar else None,
                "last": _iso(self.calendar[-1]) if self.calendar else None,
                "names": self.names, "tickers": self.tickers, "split": self.split}

    # ------------------------------------------------------------- stepping
    def _compute_day(self):
        r = self.runner
        day = r.step()
        slots = [r.main] + r.baselines
        legs = [{"ticker": o.ticker, "kind": o.role.replace("_leg", ""),
                 "price": o.stop_price if o.role == "stop_leg" else o.limit_price}
                for o in r.broker.open_legs() if o.role in ("stop_leg", "target_leg")]
        orders = [o.record() for o in r.broker.open_orders()]
        stats = {s.name: s.stats() for s in slots}
        frame = {"date": day["date"], "equity": {s.name: s.account.equity for s in slots},
                 "cash": r.account.cash, "fills": day["fills"], "trades": day["trades"],
                 "positions": day["positions"], "orders": orders, "legs": legs,
                 "journal": day["journal"], "marks": day["marks"], "zones": day["zones"], "stats": stats}
        self.frames.append(frame)
        if not r.clock.has_next():
            self.run_dir = r.finish()
            self.finished = True
            self._log("ok")

    def step(self) -> dict | None:
        """Advance the cursor one day (replaying or computing). Returns the day message, or None at the end."""
        if self.at_end():
            return None
        if self.cursor + 1 >= self.frontier:
            self._compute_day()
        self.cursor += 1
        t0, n = self._rate
        self._rate = (t0, n + 1)
        return self.day_message(self.cursor)

    def seek(self, date) -> dict:
        """Move the cursor to an already-computed day."""
        d = dt.date.fromisoformat(str(date)[:10])
        idx = [i for i, f in enumerate(self.frames) if f["date"] <= d]
        if not idx:
            raise ValueError("seek: no computed day on or before that date")
        self.cursor = idx[-1]
        return self.day_message(self.cursor)

    def days_per_sec(self) -> float:
        t0, n = self._rate
        el = time.perf_counter() - t0
        return n / el if el > 0 else 0.0

    def reset_rate(self):
        self._rate = (time.perf_counter(), 0)

    # ------------------------------------------------------------- messages
    def _history(self, ticker):
        """All of a ticker's bars up to the frontier, via the feed contract only (history(ticker, n)).
        Cached per frontier; callers always filter to the cursor's date."""
        cache = self.__dict__.setdefault("_hcache", {})
        hit = cache.get(ticker)
        if hit is None or hit[0] != self.frontier:
            hit = cache[ticker] = (self.frontier, self.runner.feed.history(ticker, len(self.calendar) + 1000))
        return hit[1]

    def _bar(self, ticker, date):
        if self.frontier and date == self.frames[-1]["date"]:
            b = self.runner.feed.bar(ticker)
        else:
            h = self._history(ticker)
            h = h[h["date"] == date]
            b = None if h.empty else h.iloc[-1].to_dict()
        if b is None:
            return None
        return {"o": float(b["open"]), "h": float(b["high"]), "l": float(b["low"]), "c": float(b["close"]),
                "v": float(b.get("volume", 0.0) or 0.0)}

    def day_message(self, i) -> dict:
        f = self.frames[i]
        sub = set(self.tickers)
        msg = {"type": "day", "date": f["date"],
               "bars": {t: b for t in self.tickers if (b := self._bar(t, f["date"])) is not None},
               "marks": [m for m in f["marks"] if m["ticker"] in sub],
               "zones": [z for z in f["zones"] if z["ticker"] in sub],
               "legs": [x for x in f["legs"] if x["ticker"] in sub],
               "fills": f["fills"], "orders": f["orders"], "positions": f["positions"],
               "trades": f["trades"], "equity": f["equity"], "stats": f["stats"], "journal": f["journal"],
               "cursor": i, "frontier": self.frontier}
        return _clean(msg)

    def subscribe(self, tickers) -> list[dict]:
        """Set the charted tickers. Returns one history message per ticker: bars, marks, zones, fills
        and exits up to the cursor's date (never beyond)."""
        self.tickers = list(dict.fromkeys(tickers))
        return [self.history_message(t) for t in self.tickers]

    def history_message(self, ticker) -> dict:
        upto = self.date
        out = {"type": "history", "ticker": ticker, "date": _iso(upto), "bars": [], "marks": [], "zones": [],
               "fills": [], "trades": []}
        if upto is None:
            return out
        h = self._history(ticker)
        h = h[h["date"] <= upto]
        out["bars"] = [{"date": r.date, "o": r.open, "h": r.high, "l": r.low, "c": r.close} for r in h.itertuples()]
        for f in self.frames[: self.cursor + 1]:
            out["marks"] += [m for m in f["marks"] if m["ticker"] == ticker]
            out["zones"] += [z for z in f["zones"] if z["ticker"] == ticker]
            out["fills"] += [x for x in f["fills"] if x["ticker"] == ticker]
            out["trades"] += [x for x in f["trades"] if x["ticker"] == ticker]
        return _clean(out)

    # ------------------------------------------------------------- registry
    def _log(self, status, error=None):
        r = self.runner
        try:
            log_run(registry_path(r.config), {
                "run_id": r.run_id, "kind": registry_kind(r), "mode": "live", "split": self.split,
                "strategy_name": r.strategy_meta.get("name"), "strategy_version": r.strategy_meta.get("version"),
                "strategy_fingerprint": r.fingerprints.get("strategy"), "config_hash": config_hash(r.config),
                "data_version": r.fingerprints.get("data_version"), "status": status, "error": error,
                "out": str(self.run_dir) if self.run_dir else None,
                "headline": {n: {k: s.get(k) for k in ("total_return", "max_drawdown", "sharpe", "trades")}
                             for n, s in (r.final_stats if self.finished else {}).items()}})
        except Exception:  # the registry must never crash a live session
            pass

    def close(self):
        """Ending a session before the last day: logged as stopped (failed experiments are kept too)."""
        if not self.finished:
            self._log("stopped")
            self.finished = True


__all__ = ["Session"]
