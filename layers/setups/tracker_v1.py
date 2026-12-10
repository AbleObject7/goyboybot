"""Streaming form of setups_v1 for the engine: fed one day at a time with the events that changed
that day, it emits exactly the orders make_signals would propose, at the close where they are
decided, plus the cancel instructions for E2 resting orders (tested against make_signals).

Per event (its setup follows its side: support -> S1, resistance -> S2):
  E1: from t0 (counted) to t0 + window - 1, the first day whose low reaches L - 1 ATR_a (only after
      the activation day) ends it; otherwise the first close above U is a signal.
  E2: proposed at the activation close (limit at U for S1, stop at U for S2). Cancel at the close of:
      the invalidation day (low reaches L - 1 ATR_a), t0 + window - 1 once touched, or the expiry
      day of an untouched event. The order's time-in-force covers the longest possible life.
"""
from __future__ import annotations

from layers.events.events_v1 import DEFAULTS as EVENT_DEFAULTS
from layers.setups.setups_v1 import DEFAULTS, SETUP_OF_SIDE


class SetupTracker:
    def __init__(self, params=None, touch_window=EVENT_DEFAULTS["touch_window"]):
        self.p = {**DEFAULTS, **(params or {})}
        self.touch_window = touch_window
        self.live: dict[str, dict] = {}
        self.i = -1

    def max_tif(self, setup):
        window = self.p["s1_window"] if setup == "S1" else self.p["s2_window"]
        return (self.touch_window - 1) + (window - 1)

    def on_day(self, date, low, close, changed_events):
        """Returns {"e1": [signal], "e2_new": [signal], "e2_cancel": [event_id]} for this close."""
        self.i += 1
        i, p = self.i, self.p
        out = {"e1": [], "e2_new": [], "e2_cancel": []}
        for ev in changed_events:
            eid = ev["event_id"]
            st = self.live.get(eid)
            if st is None and ev["activation_date"] == date:
                setup = SETUP_OF_SIDE[ev["side"]]
                if setup not in p["setups"]:
                    continue
                atr = float(ev["atr_a"])
                st = self.live[eid] = {
                    "event": ev, "setup": setup, "L": float(ev["lower"]), "U": float(ev["upper"]), "atr": atr,
                    "floor": float(ev["lower"]) - p["invalid_atr"] * atr, "a": i, "t0": None,
                    "window": p["s1_window"] if setup == "S1" else p["s2_window"],
                    "e1": "E1" in p["entries"], "e2": "E2" in p["entries"], "e2_submitted": False}
            if st is None:
                continue
            if ev.get("t0") is not None and st["t0"] is None:
                st["t0"] = i
            if ev.get("resolution") == "expired":          # only untouched events expire
                st["expired_today"] = True
                st["e1"] = False                           # E1 needs a touch; there won't be one

        for eid in list(self.live):
            st = self.live[eid]
            base = {"event_id": eid, "ticker": st["event"]["ticker"], "setup": st["setup"],
                    "stop_distance": p["stop_atr"] * st["atr"], "target_distance": p["target_atr"] * st["atr"],
                    "max_hold": p["max_hold"], "atr_a": st["atr"], "lower": st["L"], "upper": st["U"],
                    "side": st["event"]["side"], "signal_date": date}
            if st["e1"] and st["t0"] is not None:
                end = st["t0"] + st["window"] - 1
                if i > end:
                    st["e1"] = False
                elif i > st["a"] and low <= st["floor"]:
                    st["e1"] = False
                elif close > st["U"]:
                    out["e1"].append({**base, "entry_variant": "E1", "order_type": "market_open"})
                    st["e1"] = False
            if st["e2"]:
                if i == st["a"]:
                    if st["t0"] is None or st["t0"] + st["window"] - 1 > i:
                        out["e2_new"].append({**base, "entry_variant": "E2", "order_price": st["U"],
                                              "order_type": "limit" if st["setup"] == "S1" else "stop",
                                              "tif_days": self.max_tif(st["setup"])})
                        st["e2_submitted"] = True
                    else:
                        st["e2"] = False
                else:
                    touched_end = st["t0"] is not None and i >= st["t0"] + st["window"] - 1
                    untouched_end = st["t0"] is None and st.get("expired_today")
                    if low <= st["floor"] or touched_end or untouched_end:
                        out["e2_cancel"].append(eid)
                        st["e2"] = False
            st["expired_today"] = False
            if not st["e1"] and not st["e2"]:              # nothing left that this event can do
                del self.live[eid]
        return out
