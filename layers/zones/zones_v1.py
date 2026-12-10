"""Support/resistance zones (research spec 6.2), rebuilt from scratch for each date t.

1. Take pivots usable by t whose pivot bar is within the last ``lookback`` sessions (t included).
2. Sort all prices, highs and lows together (allows role reversal).
3. A price joins the current cluster if it is within cluster_tol_atr x ATR_t of the previous one.
4. Width cap: a cluster spanning more than max_width_atr x ATR_t is split at its largest gap
   between consecutive prices (ties: the lower gap), repeated until no part exceeds the cap.
5. Discard clusters with fewer than ``min_pivots`` pivots (also after splitting).
6. Bounds = [lowest, highest] pivot price, widened evenly around the midpoint to at least
   min_width_atr x ATR_t.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from layers.common.indicators import atr as atr_fn
from layers.zones.pivots_v1 import find_pivots

DEFAULTS = {"atr_period": 14, "pivot_window": 3, "lookback": 120, "cluster_tol_atr": 0.5,
            "min_pivots": 2, "min_width_atr": 0.5, "max_width_atr": 1.0}

COLUMNS = ["as_of_date", "zone_id", "lower", "upper", "width_atr", "pivot_count", "n_highs", "n_lows",
           "first_pivot_date", "last_pivot_date", "atr"]


def _zone_id(members) -> str:
    key = "|".join(sorted(f"{pd.Timestamp(p['pivot_date']).date()}:{p['type']}" for p in members))
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def _split(cluster, cap):
    """Recursively split a price-sorted cluster at its largest gap until each span <= cap."""
    if len(cluster) < 2 or cluster[-1]["price"] - cluster[0]["price"] <= cap:
        return [cluster]
    gaps = [cluster[k + 1]["price"] - cluster[k]["price"] for k in range(len(cluster) - 1)]
    k = int(np.argmax(gaps))  # argmax returns the first (lowest-priced) maximum on ties
    return _split(cluster[:k + 1], cap) + _split(cluster[k + 1:], cap)


def build_zones(pivots, atr: float, params=None) -> list[dict]:
    """Zones from a list of pivot dicts (price, type, pivot_date), given ATR_t. Sorted by lower."""
    p = {**DEFAULTS, **(params or {})}
    if not pivots or not np.isfinite(atr) or atr <= 0:
        return []
    pts = sorted(pivots, key=lambda q: (q["price"], pd.Timestamp(q["pivot_date"]), q["type"]))
    tol, cap, min_w = p["cluster_tol_atr"] * atr, p["max_width_atr"] * atr, p["min_width_atr"] * atr
    clusters, cur = [], [pts[0]]
    for q in pts[1:]:
        if q["price"] - cur[-1]["price"] <= tol:
            cur.append(q)
        else:
            clusters.append(cur)
            cur = [q]
    clusters.append(cur)
    zones = []
    for cl in clusters:
        for part in _split(cl, cap):
            if len(part) < p["min_pivots"]:
                continue
            lo, hi = part[0]["price"], part[-1]["price"]
            if hi - lo < min_w:
                mid = (lo + hi) / 2
                lo, hi = mid - min_w / 2, mid + min_w / 2
            dates = [pd.Timestamp(q["pivot_date"]) for q in part]
            zones.append({
                "zone_id": _zone_id(part), "lower": lo, "upper": hi, "width_atr": (hi - lo) / atr,
                "pivot_count": len(part), "n_highs": sum(q["type"] == "high" for q in part),
                "n_lows": sum(q["type"] == "low" for q in part),
                "first_pivot_date": min(dates), "last_pivot_date": max(dates), "atr": atr,
            })
    return sorted(zones, key=lambda z: z["lower"])


def _prepare(bars, params):
    p = {**DEFAULTS, **(params or {})}
    a = atr_fn(bars, p["atr_period"])
    piv = find_pivots(bars, p["pivot_window"], p["atr_period"], atr_values=a)
    return p, a.to_numpy(dtype=float), piv


def _zones_at(i, date, p, atr_arr, piv_records, piv_usable, piv_idx):
    ok = (piv_usable <= i) & (piv_idx > i - p["lookback"])
    members = [piv_records[k] for k in np.flatnonzero(ok)]
    zones = build_zones(members, atr_arr[i], p)
    for z in zones:
        z["as_of_date"] = date
    return zones


DTYPES = {"as_of_date": "datetime64[ns]", "zone_id": object, "lower": float, "upper": float,
          "width_atr": float, "pivot_count": "int64", "n_highs": "int64", "n_lows": "int64",
          "first_pivot_date": "datetime64[ns]", "last_pivot_date": "datetime64[ns]", "atr": float}


def _frame(rows):
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.astype(DTYPES)


def zone_history(bars: pd.DataFrame, params=None) -> pd.DataFrame:
    """Zone maps for every date of a one-ticker bars frame (indexed by date, ascending)."""
    p, atr_arr, piv = _prepare(bars, params)
    recs = piv.to_dict("records")
    usable, idx = piv["usable_idx"].to_numpy(), piv["pivot_idx"].to_numpy()
    rows = []
    for i, d in enumerate(bars.index):
        rows.extend(_zones_at(i, d, p, atr_arr, recs, usable, idx))
    return _frame(rows)


def zone_maps(bars: pd.DataFrame, params=None):
    """Yield (date, zones list) for every date: the streaming form used by the event engine."""
    p, atr_arr, piv = _prepare(bars, params)
    recs = piv.to_dict("records")
    usable, idx = piv["usable_idx"].to_numpy(), piv["pivot_idx"].to_numpy()
    for i, d in enumerate(bars.index):
        yield d, atr_arr[i], _zones_at(i, d, p, atr_arr, recs, usable, idx)


def zones_as_of(bars: pd.DataFrame, as_of_date, params=None) -> pd.DataFrame:
    """Zone map for one date, using only bars up to and including that date."""
    bars = bars.loc[: pd.Timestamp(as_of_date)]
    p, atr_arr, piv = _prepare(bars, params)
    i = len(bars) - 1
    if i < 0:
        return _frame([])
    rows = _zones_at(i, bars.index[i], p, atr_arr, piv.to_dict("records"),
                     piv["usable_idx"].to_numpy(), piv["pivot_idx"].to_numpy())
    return _frame(rows)


class ZoneBuilder:
    """Engine layer interface (README 6.6): ``update(bars)`` -> zones for the last day of ``bars``."""

    def __init__(self, params=None):
        self.params = {**DEFAULTS, **(params or {})}

    def update(self, bars: pd.DataFrame) -> pd.DataFrame:
        return zones_as_of(bars, bars.index[-1], self.params)
