"""Streaming form of the v1 zone rules for the engine: one bar at a time, same results as
layers.zones.zones_v1.zone_maps on the same bars (tested day by day). Rules: pivots_v1 (3-bar swing
pivots, usable at s + 3), Wilder ATR(14), zones_v1.build_zones over the last 120 sessions.
"""
from __future__ import annotations

import math

import numpy as np

from layers.zones.zones_v1 import DEFAULTS, build_zones


class StreamZones:
    def __init__(self, params=None):
        self.p = {**DEFAULTS, **(params or {})}
        self.dates, self.h, self.l, self.c, self.atr = [], [], [], [], []
        self._first_trs: list[float] = []
        self.pivots: list[dict] = []          # dicts with price, type, pivot_date, pivot_idx, usable_idx, atr

    def _next_atr(self, h, l):
        n, per = len(self.h), self.p["atr_period"]
        tr = h - l if n == 0 else max(h - l, abs(h - self.c[-1]), abs(l - self.c[-1]))
        if n < per:
            self._first_trs.append(tr)
            # same arithmetic as indicators.atr (numpy mean), so results are bit-identical
            return float(np.mean(self._first_trs)) if n == per - 1 else math.nan
        return ((per - 1) * self.atr[-1] + tr) / per

    def update(self, date, o, h, l, c):
        """Add one bar; returns (atr_today, zones_today)."""
        a = self._next_atr(h, l)
        self.dates.append(date)
        self.h.append(h)
        self.l.append(l)
        self.c.append(c)
        self.atr.append(a)
        i, w = len(self.h) - 1, self.p["pivot_window"]
        s = i - w
        if s >= w:
            for kind, x in (("high", self.h), ("low", self.l)):
                before, after = x[s - w:s], x[s + 1:s + w + 1]
                ok = (x[s] > max(before) and x[s] >= max(after)) if kind == "high" else \
                     (x[s] < min(before) and x[s] <= min(after))
                if ok:
                    self.pivots.append({"pivot_date": self.dates[s], "usable_date": date, "type": kind,
                                        "price": float(x[s]), "atr": float(self.atr[s]), "pivot_idx": s,
                                        "usable_idx": i})
        lb = self.p["lookback"]
        self.pivots = [q for q in self.pivots if q["pivot_idx"] > i - lb]   # the window only moves forward
        zones = build_zones(self.pivots, a, self.p)
        for z in zones:
            z["as_of_date"] = date
        return a, zones
