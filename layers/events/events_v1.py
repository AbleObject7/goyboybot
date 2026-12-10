"""Zone-interaction events (research spec 6.3). One active event per ticker.

Each day, in this order:
  1. advance the active event with today's bar (touch / expiry / resolution);
  2. if the ticker is free (also right after a resolution today), activate the best armed zone
     whose distance from today's close is <= activation_atr x ATR_t;
  3. update every zone's arming with today's close.

Arming (beta interpretation, see engine/DEVLOG.md L-decisions):
  - a zone becomes armed after ``arm_closes`` consecutive closes more than arm_distance_atr x ATR_t away;
  - it stays armed (a latch) until a close comes within activation_atr x ATR_t, which disarms it
    whether or not an event starts (an approach is used once);
  - zones are rebuilt daily, so arming is carried across days by overlap: a zone inherits the state
    of yesterday's zones it overlaps (armed only if all of them were armed); a zone overlapping none
    is new and starts unarmed;
  - on activation, every zone overlapping the frozen bounds is disarmed.
"""
from __future__ import annotations

import math

import pandas as pd

DEFAULTS = {
    "arm_distance_atr": 1.0, "arm_closes": 2,
    "activation_atr": 0.75,
    "touch_window": 10,            # sessions counting the activation day
    "expire_far_atr": 1.0, "expire_far_closes": 2,
    "resolution_atr": 1.0, "resolution_window": 10,
}

COLUMNS = ["event_id", "ticker", "zone_id", "lower", "upper", "atr_a", "pivot_count", "n_highs", "n_lows",
           "width_atr", "first_pivot_date", "last_pivot_date", "activation_date", "activation_close", "side",
           "t0", "gap_through", "resolution", "resolution_date"]


def distance(close, lower, upper):
    if close > upper:
        return close - upper
    if close < lower:
        return lower - close
    return 0.0


def _overlaps(a_lo, a_hi, b_lo, b_hi):
    return a_lo <= b_hi and a_hi >= b_lo


class EventMachine:
    """Per-ticker state machine. Feed it one day at a time with that day's zones."""

    def __init__(self, ticker, params=None):
        self.ticker = ticker
        self.p = {**DEFAULTS, **(params or {})}
        self.events: list[dict] = []
        self.active = None
        self._arm = []              # yesterday: list of (lower, upper, armed, count)
        self._prev_close = None
        self._day = -1

    # ---------------------------------------------------------------- daily step
    def step(self, date, o, h, l, c, atr, zones) -> list[dict]:
        """Process one day. Returns the events that changed today (activated, touched or resolved)."""
        self._day += 1
        changed = []
        if self.active is not None and self._advance(date, h, l, c):
            changed.append(self.active)
            if self.active["resolution"] is not None:
                self.active = None

        states = self._inherit(zones)
        valid_atr = atr is not None and math.isfinite(atr) and atr > 0
        if self.active is None and valid_atr:
            ev = self._activate(date, h, l, c, atr, zones, states)
            if ev is not None:
                changed.append(ev)
                for k, z in enumerate(zones):
                    if _overlaps(z["lower"], z["upper"], ev["lower"], ev["upper"]):
                        states[k] = [False, 0]
        if valid_atr:
            p = self.p
            for k, z in enumerate(zones):
                d = distance(c, z["lower"], z["upper"])
                st = states[k]
                if d <= p["activation_atr"] * atr:
                    st[0], st[1] = False, 0
                elif d > p["arm_distance_atr"] * atr:
                    st[1] += 1
                    if st[1] >= p["arm_closes"]:
                        st[0] = True
                else:
                    st[1] = 0
        self._arm = [(z["lower"], z["upper"], st[0], st[1]) for z, st in zip(zones, states)]
        self._prev_close = c
        return [dict(e) for e in changed]

    def _inherit(self, zones):
        out = []
        for z in zones:
            prev = [a for a in self._arm if _overlaps(z["lower"], z["upper"], a[0], a[1])]
            if not prev:
                out.append([False, 0])
            else:
                out.append([all(a[2] for a in prev), min(a[3] for a in prev)])
        return out

    def _activate(self, date, h, l, c, atr, zones, states):
        p = self.p
        cands = []
        for k, z in enumerate(zones):
            d = distance(c, z["lower"], z["upper"])
            if states[k][0] and d <= p["activation_atr"] * atr:
                cands.append((d, -z["pivot_count"], z["lower"], k))
        if not cands:
            return None
        z = zones[min(cands)[3]]
        L, U = z["lower"], z["upper"]
        if c > U:
            side = "support"
        elif c < L:
            side = "resistance"
        else:
            # inside the zone: the side of the previous close (midpoint if that was inside too)
            ref = self._prev_close if self._prev_close is not None else c
            side = "support" if ref > (L + U) / 2 else "resistance"
        ev = {"event_id": f"{self.ticker}:{pd.Timestamp(date).date()}", "ticker": self.ticker,
              "zone_id": z["zone_id"], "lower": L, "upper": U, "atr_a": float(atr),
              "pivot_count": z["pivot_count"], "n_highs": z["n_highs"], "n_lows": z["n_lows"],
              "width_atr": z["width_atr"], "first_pivot_date": z.get("first_pivot_date"),
              "last_pivot_date": z.get("last_pivot_date"), "activation_date": date,
              "activation_close": float(c), "side": side, "t0": None, "gap_through": None,
              "resolution": None, "resolution_date": None,
              "_a": self._day, "_t0": None, "_far": 0}
        self.events.append(ev)
        self.active = ev
        self._touch(ev, date, h, l)  # the activation day can be the touch day
        return ev

    def _touch(self, ev, date, h, l) -> bool:
        L, U = ev["lower"], ev["upper"]
        if ev["side"] == "support":
            hit, gap = l <= U, h < L
        else:
            hit, gap = h >= L, l > U
        if hit:
            ev["t0"], ev["gap_through"], ev["_t0"] = date, bool(gap), self._day
        return hit

    def _advance(self, date, h, l, c) -> bool:
        ev, p = self.active, self.p
        if ev["_t0"] is None:
            if self._touch(ev, date, h, l):
                return True
            far = distance(c, ev["lower"], ev["upper"]) > p["expire_far_atr"] * ev["atr_a"]
            ev["_far"] = ev["_far"] + 1 if far else 0
            if ev["_far"] >= p["expire_far_closes"] or self._day - ev["_a"] >= p["touch_window"] - 1:
                ev["resolution"], ev["resolution_date"] = "expired", date
                return True
            return False
        m = self._day - ev["_t0"]
        r = p["resolution_atr"] * ev["atr_a"]
        up, down = h >= ev["upper"] + r, l <= ev["lower"] - r
        react, brk = (up, down) if ev["side"] == "support" else (down, up)
        if react and brk:
            res = "ambiguous"
        elif react:
            res = "reaction"
        elif brk:
            res = "break"
        elif m >= p["resolution_window"]:
            res = "timeout"
        else:
            return False
        ev["resolution"], ev["resolution_date"] = res, date
        return True

    def table(self) -> pd.DataFrame:
        return events_frame(self.events)


def events_frame(events) -> pd.DataFrame:
    rows = [{k: e[k] for k in COLUMNS} for e in events]
    return pd.DataFrame(rows, columns=COLUMNS)


def event_history(bars: pd.DataFrame, ticker="", zone_params=None, params=None, zone_maps=None) -> pd.DataFrame:
    """Event table for one ticker's bars (indexed by date). ``zone_maps`` lets a caller supply other
    zones (e.g. placebo zones) as an iterable of (date, atr, zones); by default real zones are built."""
    if zone_maps is None:
        from layers.zones.zones_v1 import zone_maps as build_maps
        zone_maps = build_maps(bars, zone_params)
    m = EventMachine(ticker, params)
    o, h, l, c = (bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    for i, (date, atr, zones) in enumerate(zone_maps):
        m.step(date, o[i], h[i], l[i], c[i], atr, zones)
    return m.table()
