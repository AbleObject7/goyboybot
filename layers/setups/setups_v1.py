"""Setups and entry variants (research spec 6.5). Events + one ticker's bars -> proposed orders.

S1 support bounce:      support test; first close above U within `s1_window` sessions of t0 (t0 counts).
S2 resistance breakout: resistance test; first close above U within `s2_window` sessions of t0 (t0 counts).
Both are invalidated if the low reaches L - 1 ATR_a first.

E1 confirmation:  market order at the next open after the signal close.
E2 resting order: placed at the activation close at price U; S1 = buy limit (fill min(open, U)),
                  S2 = buy stop (fill max(open, U)). Live until "expiry" (beta, DEVLOG F-decisions):
                  - touched event: the end of the setup's confirmation window (t0 + window - 1);
                  - untouched event: the event's expiry day (or the last bar if it is still open);
                  - cancelled after the day the low reaches L - 1 ATR_a (invalidation).
                  Every cancel takes effect after the close that decides it, so the order on any day
                  depends only on earlier closes.

Invalidation is checked from the day after activation (the approach day itself never invalidates).
On a day where the low reaches L - 1 ATR_a and the close is above U, the invalidation came first
(the low traded before the close): no signal.

Exits (for every variant): stop = entry - 1 ATR_a, target = entry + 2 ATR_a, time exit at the close
of session 5 counting the entry day. Orders follow the trade simulator's Order fields.
"""
from __future__ import annotations

import pandas as pd

DEFAULTS = {"s1_window": 3, "s2_window": 5, "invalid_atr": 1.0, "stop_atr": 1.0, "target_atr": 2.0,
            "max_hold": 5, "setups": ("S1", "S2"), "entries": ("E1", "E2")}

COLUMNS = ["signal_id", "event_id", "ticker", "setup", "entry_variant", "signal_date", "order_type",
           "order_price", "valid_days", "stop_distance", "target_distance", "max_hold",
           "atr_a", "lower", "upper", "side", "activation_date", "t0"]

SETUP_OF_SIDE = {"support": "S1", "resistance": "S2"}


def _signals_for_event(e, idx, low, close, last, p):
    setup = SETUP_OF_SIDE[e["side"]]
    if setup not in p["setups"]:
        return []
    L, U, atr = float(e["lower"]), float(e["upper"]), float(e["atr_a"])
    window = p["s1_window"] if setup == "S1" else p["s2_window"]
    a = idx[pd.Timestamp(e["activation_date"])]
    t0 = None if e["t0"] is None or pd.isna(e["t0"]) else idx.get(pd.Timestamp(e["t0"]))
    floor = L - p["invalid_atr"] * atr

    def first_invalid(lo, hi):
        for d in range(lo, min(hi, last) + 1):
            if low[d] <= floor:
                return d
        return None

    base = {"event_id": e["event_id"], "ticker": e["ticker"], "setup": setup,
            "stop_distance": p["stop_atr"] * atr, "target_distance": p["target_atr"] * atr,
            "max_hold": p["max_hold"], "atr_a": atr, "lower": L, "upper": U, "side": e["side"],
            "activation_date": e["activation_date"], "t0": e["t0"]}
    out = []

    if "E1" in p["entries"] and t0 is not None:
        for d in range(t0, min(t0 + window - 1, last) + 1):
            if d > a and low[d] <= floor:
                break                                   # invalidated first
            if close[d] > U:
                out.append({**base, "entry_variant": "E1", "signal_date": idx.inv[d],
                            "order_type": "market_open", "order_price": None, "valid_days": 1})
                break

    if "E2" in p["entries"]:
        if t0 is not None:
            end = t0 + window - 1
        elif e.get("resolution") == "expired" and e.get("resolution_date") is not None:
            end = idx[pd.Timestamp(e["resolution_date"])]
        else:
            end = last
        end = min(end, last)
        inv = first_invalid(a + 1, end)
        end = min(end, inv) if inv is not None else end
        if end > a:
            out.append({**base, "entry_variant": "E2", "signal_date": idx.inv[a],
                        "order_type": "limit" if setup == "S1" else "stop", "order_price": U,
                        "valid_days": end - a})
    for s in out:
        s["signal_id"] = f"{s['event_id']}:{s['setup']}:{s['entry_variant']}"
    return out


class _Index(dict):
    """date -> position, with .inv for position -> date."""

    def __init__(self, dates):
        super().__init__((pd.Timestamp(d), i) for i, d in enumerate(dates))
        self.inv = list(dates)


def make_signals(bars: pd.DataFrame, events: pd.DataFrame, params=None) -> pd.DataFrame:
    """Signals for one ticker. `bars` is indexed by date (open/high/low/close); `events` is the
    event table for the same ticker (real or placebo)."""
    p = {**DEFAULTS, **(params or {})}
    if events.empty:
        return pd.DataFrame(columns=COLUMNS)
    idx = _Index(bars.index)
    low, close = bars["low"].to_numpy(float), bars["close"].to_numpy(float)
    rows = []
    for e in events.to_dict("records"):
        if pd.Timestamp(e["activation_date"]) not in idx:
            continue
        rows.extend(_signals_for_event(e, idx, low, close, len(bars) - 1, p))
    return pd.DataFrame(rows, columns=COLUMNS)
