"""Placebo zones for the Phase 0 test (research spec 6.4).

Each real zone gets a twin of the same width, shifted by +-U(shift_min_atr, shift_max_atr) x ATR_t.
The sign and size come from a random generator seeded by the zone's pivot set (its zone_id), so a
zone keeps the same twin as long as its pivots don't change. Twins closer than min_gap_atr x ATR_t
to any real zone (or with a non-positive lower bound) are rejected, not re-drawn.
Placebo zones keep the source zone's metadata (pivot count, dates) for stratified comparisons.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np

DEFAULTS = {"shift_min_atr": 1.5, "shift_max_atr": 4.0, "min_gap_atr": 1.0, "seed": 0}


def _gap(a_lo, a_hi, b_lo, b_hi) -> float:
    """Distance between two intervals (0 if they overlap)."""
    return max(0.0, max(a_lo, b_lo) - min(a_hi, b_hi))


@lru_cache(maxsize=200_000)
def _draw(seed, zone_id, lo, hi) -> float:
    """Signed shift in ATR for one zone; depends only on (seed, zone_id), so it is cached."""
    h = hashlib.sha256(f"{seed}|{zone_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return sign * rng.uniform(lo, hi)


def make_twins(zones, atr: float, params=None) -> list[dict]:
    p = {**DEFAULTS, **(params or {})}
    if not np.isfinite(atr) or atr <= 0:
        return []
    out = []
    for z in zones:
        shift = _draw(p["seed"], z["zone_id"], p["shift_min_atr"], p["shift_max_atr"]) * atr
        lo, hi = z["lower"] + shift, z["upper"] + shift
        if lo <= 0:
            continue
        if any(_gap(lo, hi, r["lower"], r["upper"]) < p["min_gap_atr"] * atr for r in zones):
            continue
        t = dict(z)
        t.update({"zone_id": f"P:{z['zone_id']}", "source_zone_id": z["zone_id"], "lower": lo, "upper": hi,
                  "shift_atr": shift / atr})
        out.append(t)
    return sorted(out, key=lambda t: t["lower"])


def placebo_zone_maps(real_maps, params=None):
    """Turn an iterable of (date, atr, real zones) into (date, atr, placebo zones)."""
    for date, atr, zones in real_maps:
        yield date, atr, make_twins(zones, atr, params)
