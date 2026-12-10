"""Experimental zone sources for the overnight factor search (development data only).

Every source follows the zone-source interface (docs/strategy_layer_template.pdf, section 2):
    zone_maps(bars, params) -> yields (date, atr_t, zones) for every bar, using bars up to date only.
A zone is a dict: zone_id, lower, upper, width_atr, pivot_count, n_highs, n_lows, first_pivot_date,
last_pivot_date, atr, source. zone_id must be stable while the zone's inputs don't change (it seeds
the placebo twin). These are research prototypes: a source that survives the search gets a proper
versioned layer file (layers/zones/<source>_v1.py) with handmade-series tests before any gate run.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

from layers.common.indicators import atr as atr_fn
from layers.zones.pivots_v1 import find_pivots
from layers.zones.zones_v1 import build_zones


def _hid(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def _zone(zid, lo, hi, atr, count, d0, d1, src, n_highs=0, n_lows=0):
    return {"zone_id": zid, "lower": float(lo), "upper": float(hi), "width_atr": float((hi - lo) / atr),
            "pivot_count": int(max(1, count)), "n_highs": int(n_highs), "n_lows": int(n_lows),
            "first_pivot_date": d0, "last_pivot_date": d1, "atr": float(atr), "source": src}


def rel_volume(volume: np.ndarray, window=20) -> np.ndarray:
    """RV_t = V_t / median(V_{t-window..t-1}); NaN for the first `window` bars."""
    v = np.nan_to_num(np.asarray(volume, float), nan=0.0)
    out = np.full(len(v), np.nan)
    if len(v) > window:
        med = np.median(np.lib.stride_tricks.sliding_window_view(v[:-1], window), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[window:] = np.where(med > 0, v[window:] / med, np.nan)
    return out


# --------------------------------------------------------------------------- pivots (generalised v1)
PIVOT_DEFAULTS = {"pivot_window": 3, "lookback": 120, "cluster_tol_atr": 0.5, "min_pivots": 2,
                  "min_width_atr": 0.5, "max_width_atr": 1.0, "min_rv": 0.0, "min_span": 0, "atr_period": 14}


def pivot_zone_maps(bars, params=None):
    """zones_v1 with extra knobs: min_rv keeps pivots whose bar had relative volume >= min_rv
    (volume-confirmed swings); min_span keeps zones whose first and last pivot are >= min_span
    sessions apart (levels that held on separate occasions)."""
    p = {**PIVOT_DEFAULTS, **(params or {})}
    a = atr_fn(bars, p["atr_period"])
    piv = find_pivots(bars, p["pivot_window"], p["atr_period"], atr_values=a)
    a = a.to_numpy(float)
    if p["min_rv"] > 0 and len(piv):
        rv = rel_volume(bars["volume"].to_numpy())
        piv = piv[np.nan_to_num(rv[piv["pivot_idx"].to_numpy()]) >= p["min_rv"]]
    recs = piv.to_dict("records")
    usable, idx = piv["usable_idx"].to_numpy(), piv["pivot_idx"].to_numpy()
    pos = {d: i for i, d in enumerate(bars.index)}
    for i, d in enumerate(bars.index):
        ok = (usable <= i) & (idx > i - p["lookback"])
        zones = build_zones([recs[k] for k in np.flatnonzero(ok)], a[i], p) if ok.any() else []
        out = []
        for z in zones:
            if p["min_span"] and pos[z["last_pivot_date"]] - pos[z["first_pivot_date"]] < p["min_span"]:
                continue
            z["source"] = "pivots"
            out.append(z)
        yield d, a[i], out


# --------------------------------------------------------------------------- Donchian levels
DONCHIAN_DEFAULTS = {"periods": (20, 55), "half_width_atr": 0.25, "sides": "both", "atr_period": 14}


def donchian_zone_maps(bars, params=None):
    """Prior N-day highest high / lowest low (excluding today) as zones level +- half_width x ATR.
    zone_id = the bar that set the level, so a level shared by several N is one zone."""
    p = {**DONCHIAN_DEFAULTS, **(params or {})}
    a = atr_fn(bars, p["atr_period"]).to_numpy(float)
    h, l, c = (bars[k].to_numpy(float) for k in ("high", "low", "close"))
    dates = bars.index
    n = len(h)
    setters = []   # per period: arrays of setter index for high and low at each i (or -1)
    for N in p["periods"]:
        hi_idx = np.full(n, -1)
        lo_idx = np.full(n, -1)
        if n > N:
            wh = np.lib.stride_tricks.sliding_window_view(h[:-1], N)   # window ending at i-1 for i = N..n-1
            wl = np.lib.stride_tricks.sliding_window_view(l[:-1], N)
            # last occurrence of the max/min inside the window
            hi_idx[N:] = np.arange(N, n) - N + (N - 1 - np.argmax(wh[:, ::-1], axis=1))
            lo_idx[N:] = np.arange(N, n) - N + (N - 1 - np.argmin(wl[:, ::-1], axis=1))
        setters.append((N, hi_idx, lo_idx))
    for i, d in enumerate(dates):
        if not np.isfinite(a[i]):
            yield d, a[i], []
            continue
        hw = p["half_width_atr"] * a[i]
        seen, out = set(), []
        for N, hi_idx, lo_idx in setters:
            for side, arr, px in (("high", hi_idx, h), ("low", lo_idx, l)):
                if p["sides"] != "both" and p["sides"] != side:
                    continue
                k = arr[i]
                if k < 0 or (side, k) in seen:
                    continue
                seen.add((side, k))
                lev = px[k]
                touches = int(np.sum(np.abs(c[max(0, i - N):i] - lev) <= hw))
                out.append(_zone(_hid("dc", side, dates[k].date()), lev - hw, lev + hw, a[i], touches,
                                 dates[k], dates[k], "donchian", n_highs=side == "high", n_lows=side == "low"))
        yield d, a[i], sorted(out, key=lambda z: z["lower"])


# --------------------------------------------------------------------------- Fibonacci retracements
FIB_DEFAULTS = {"pivot_window": 10, "min_swing_atr": 3.0, "ratios": (0.382, 0.5, 0.618),
                "half_width_atr": 0.25, "atr_period": 14}


def fib_zone_maps(bars, params=None):
    """Retracement levels of the last major swing: the most recent confirmed pivot high and pivot low
    (window `pivot_window`), range >= min_swing_atr x ATR_t. Up-swing (low first): high - r*R."""
    p = {**FIB_DEFAULTS, **(params or {})}
    a_s = atr_fn(bars, p["atr_period"])
    piv = find_pivots(bars, p["pivot_window"], p["atr_period"], atr_values=a_s)
    a = a_s.to_numpy(float)
    dates = bars.index
    highs = piv[piv["type"] == "high"].sort_values("usable_idx")
    lows = piv[piv["type"] == "low"].sort_values("usable_idx")
    hu, hp, hx = highs["usable_idx"].to_numpy(), highs["price"].to_numpy(), highs["pivot_idx"].to_numpy()
    lu, lp, lx = lows["usable_idx"].to_numpy(), lows["price"].to_numpy(), lows["pivot_idx"].to_numpy()
    for i, d in enumerate(dates):
        jh = np.searchsorted(hu, i, side="right") - 1
        jl = np.searchsorted(lu, i, side="right") - 1
        if jh < 0 or jl < 0 or not np.isfinite(a[i]):
            yield d, a[i], []
            continue
        H, L, xh, xl = hp[jh], lp[jl], hx[jh], lx[jl]
        R = H - L
        if R < p["min_swing_atr"] * a[i]:
            yield d, a[i], []
            continue
        up = xl < xh
        hw = p["half_width_atr"] * a[i]
        later = dates[max(xh, xl)]
        out = []
        for r in p["ratios"]:
            lev = H - r * R if up else L + r * R
            out.append(_zone(_hid("fib", dates[xh].date(), dates[xl].date(), r), lev - hw, lev + hw, a[i], 2,
                             dates[min(xh, xl)], later, "fib", n_highs=1, n_lows=1))
        yield d, a[i], sorted(out, key=lambda z: z["lower"])


# --------------------------------------------------------------------------- volume profile
VP_DEFAULTS = {"lookback": 120, "bin_atr": 0.25, "node_mult": 1.5, "grow": 0.7, "min_width_atr": 0.5,
               "max_width_atr": 1.0, "atr_period": 14}


def _nice(x):
    """Round x down to 1, 2 or 5 x 10^k, so the bin grid is stable while ATR drifts."""
    if not np.isfinite(x) or x <= 0:
        return math.nan
    e = 10 ** math.floor(math.log10(x))
    m = x / e
    return e * (5 if m >= 5 else 2 if m >= 2 else 1)


def vprofile_zone_maps(bars, params=None):
    """High-volume nodes of the volume-at-price profile over the last `lookback` sessions. Each bar's
    volume is spread uniformly over its [low, high] range. Bins sit on a fixed grid of width
    nice(bin_atr x ATR_t); a node is a local max (+-2 bins) with volume >= node_mult x the median
    non-empty bin, grown to neighbours >= grow x the node's volume, then width clamped to
    [min_width_atr, max_width_atr] x ATR around the node. pivot_count = round(10 x node volume share)."""
    p = {**VP_DEFAULTS, **(params or {})}
    a = atr_fn(bars, p["atr_period"]).to_numpy(float)
    h, l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    v = np.nan_to_num(bars["volume"].to_numpy(float), nan=0.0)
    dates = bars.index
    L = int(p["lookback"])
    for i, d in enumerate(dates):
        if i + 1 < L or not np.isfinite(a[i]):
            yield d, a[i], []
            continue
        b = _nice(p["bin_atr"] * a[i])
        s = slice(i + 1 - L, i + 1)
        hh, ll, vv = h[s], l[s], v[s]
        k0, k1 = int(math.floor(ll.min() / b)), int(math.floor(hh.max() / b))
        nb = k1 - k0 + 1
        if nb < 5 or nb > 4000 or vv.sum() <= 0:
            yield d, a[i], []
            continue
        edges = (np.arange(k0, k1 + 2)) * b
        rng = np.maximum(hh - ll, 1e-12)
        ov = np.clip(np.minimum(hh[:, None], edges[None, 1:]) - np.maximum(ll[:, None], edges[None, :-1]), 0, None)
        zero = (hh - ll) <= 1e-12                      # flat bar: all volume in its bin
        prof = (ov * (vv / rng)[:, None])[~zero].sum(0)
        if zero.any():
            np.add.at(prof, np.clip(np.floor(ll[zero] / b).astype(int) - k0, 0, nb - 1), vv[zero])
        nz = prof[prof > 0]
        thr = p["node_mult"] * np.median(nz)
        pad = np.pad(prof, 2, constant_values=0)
        win = np.lib.stride_tricks.sliding_window_view(pad, 5)
        nodes = np.flatnonzero((prof >= thr) & (prof >= win.max(1)) & (prof > 0))
        out, used = [], np.zeros(nb, bool)
        total = prof.sum()
        for k in nodes[np.argsort(-prof[nodes])]:
            if used[k]:
                continue
            lo_k = hi_k = k
            while lo_k - 1 >= 0 and prof[lo_k - 1] >= p["grow"] * prof[k] and not used[lo_k - 1]:
                lo_k -= 1
            while hi_k + 1 < nb and prof[hi_k + 1] >= p["grow"] * prof[k] and not used[hi_k + 1]:
                hi_k += 1
            used[lo_k:hi_k + 1] = True
            lo, hi = edges[lo_k], edges[hi_k + 1]
            c = (edges[k] + edges[k + 1]) / 2
            wmin, wmax = p["min_width_atr"] * a[i], p["max_width_atr"] * a[i]
            if hi - lo < wmin:
                lo, hi = c - wmin / 2, c + wmin / 2
            if hi - lo > wmax:
                lo, hi = max(lo, c - wmax / 2), min(hi, c + wmax / 2)
                if hi - lo < wmax:                     # re-centre if one side was clipped
                    lo, hi = c - wmax / 2, c + wmax / 2
            touch = np.flatnonzero((hh >= lo) & (ll <= hi))
            d0 = dates[s][touch[0]] if len(touch) else d
            d1 = dates[s][touch[-1]] if len(touch) else d
            share = prof[lo_k:hi_k + 1].sum() / total
            out.append(_zone(_hid("vp", b, k0 + k), lo, hi, a[i], round(10 * share), d0, d1, "vprofile"))
        # zones must not overlap: keep the stronger of overlapping ones
        out.sort(key=lambda z: -z["pivot_count"])
        keep = []
        for z in out:
            if all(z["upper"] < q["lower"] or z["lower"] > q["upper"] for q in keep):
                keep.append(z)
        yield d, a[i], sorted(keep, key=lambda z: z["lower"])


# --------------------------------------------------------------------------- prior-period highs/lows
PERIOD_DEFAULTS = {"periods": ("M", "Q", "Y"), "half_width_atr": 0.25, "atr_period": 14}


def period_zone_maps(bars, params=None):
    """High and low of the previous completed calendar week/month/quarter/year as zones."""
    p = {**PERIOD_DEFAULTS, **(params or {})}
    a = atr_fn(bars, p["atr_period"]).to_numpy(float)
    h, l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    dates = bars.index
    keys = {"W": dates.to_period("W"), "M": dates.to_period("M"), "Q": dates.to_period("Q"), "Y": dates.to_period("Y")}
    prev = {}
    for per in p["periods"]:
        k = np.asarray(keys[per])
        starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        info = [None] * len(dates)
        for j in range(1, len(starts)):
            a0, a1 = starts[j - 1], starts[j]
            end = starts[j + 1] if j + 1 < len(starts) else len(dates)
            rec = (h[a0:a1].max(), dates[a0 + int(np.argmax(h[a0:a1]))], l[a0:a1].min(),
                   dates[a0 + int(np.argmin(l[a0:a1]))], str(k[a0]), dates[a1 - 1])
            for t in range(a1, end):
                info[t] = rec
        prev[per] = info
    for i, d in enumerate(dates):
        if not np.isfinite(a[i]):
            yield d, a[i], []
            continue
        hw = p["half_width_atr"] * a[i]
        out, seen = [], set()
        for per in p["periods"]:
            r = prev[per][i]
            if r is None:
                continue
            for lev, when, side in ((r[0], r[1], "high"), (r[2], r[3], "low")):
                if (side, when) in seen:
                    continue
                seen.add((side, when))
                out.append(_zone(_hid("per", side, when.date()), lev - hw, lev + hw, a[i], 1, when, r[5],
                                 "period", n_highs=side == "high", n_lows=side == "low"))
        yield d, a[i], sorted(out, key=lambda z: z["lower"])


# --------------------------------------------------------------------------- round numbers
ROUND_DEFAULTS = {"step_atr": 3.0, "half_width_atr": 0.25, "span_atr": 6.0, "atr_period": 14}
_STEPS = (0.5, 1, 2.5, 5, 10, 25, 50, 100, 250, 500, 1000)


def round_zone_maps(bars, params=None):
    """Round-number levels: multiples of the smallest 'round' step >= step_atr x ATR, within
    span_atr x ATR of the close."""
    p = {**ROUND_DEFAULTS, **(params or {})}
    a = atr_fn(bars, p["atr_period"]).to_numpy(float)
    c = bars["close"].to_numpy(float)
    dates = bars.index
    for i, d in enumerate(dates):
        if not np.isfinite(a[i]):
            yield d, a[i], []
            continue
        step = next((s for s in _STEPS if s >= p["step_atr"] * a[i]), _STEPS[-1])
        hw = p["half_width_atr"] * a[i]
        k0, k1 = math.ceil((c[i] - p["span_atr"] * a[i]) / step), math.floor((c[i] + p["span_atr"] * a[i]) / step)
        out = [_zone(_hid("rnd", step, k), k * step - hw, k * step + hw, a[i], 1, d, d, "round")
               for k in range(max(k0, 1), k1 + 1)]
        yield d, a[i], out


# --------------------------------------------------------------------------- moving averages
SMA_DEFAULTS = {"periods": (50, 200), "half_width_atr": 0.25, "atr_period": 14}


def sma_zone_maps(bars, params=None):
    """Simple moving averages as (moving) zones: SMA +- half_width x ATR; zone_id = 'smaN'."""
    p = {**SMA_DEFAULTS, **(params or {})}
    a = atr_fn(bars, p["atr_period"]).to_numpy(float)
    c = bars["close"].astype(float)
    smas = {n: c.rolling(n).mean().to_numpy() for n in p["periods"]}
    dates = bars.index
    for i, d in enumerate(dates):
        if not np.isfinite(a[i]):
            yield d, a[i], []
            continue
        hw = p["half_width_atr"] * a[i]
        out = [_zone(f"sma{n}", s[i] - hw, s[i] + hw, a[i], 1, d, d, "sma") for n, s in smas.items() if np.isfinite(s[i])]
        out.sort(key=lambda z: z["lower"])
        keep = []
        for z in out:                                  # merge overlapping averages into one zone
            if keep and z["lower"] <= keep[-1]["upper"]:
                q = keep[-1]
                q["upper"] = max(q["upper"], z["upper"])
                q["width_atr"] = (q["upper"] - q["lower"]) / a[i]
                q["pivot_count"] += 1
                q["zone_id"] = q["zone_id"] + "+" + z["zone_id"]
            else:
                keep.append(z)
        yield d, a[i], keep


# --------------------------------------------------------------------------- confluence
CONF_DEFAULTS = {"sources": (("pivots", {}), ("vprofile", {}), ("donchian", {})), "min_sources": 2,
                 "gap_atr": 0.25, "max_width_atr": 1.0}


def confluence_zone_maps(bars, params=None):
    """Zones where >= min_sources different sources agree (overlap or within gap_atr x ATR)."""
    p = {**CONF_DEFAULTS, **(params or {})}
    gens = [SOURCES[name](bars, prm) for name, prm in p["sources"]]
    for rows in zip(*gens):
        d, a = rows[0][0], rows[0][1]
        allz = [dict(z, source=f"{k}:{z.get('source', '')}") for k, (_, _, zs) in enumerate(rows) for z in zs]
        if not allz or not np.isfinite(a):
            yield d, a, []
            continue
        allz.sort(key=lambda z: z["lower"])
        groups, cur, hi = [], [allz[0]], allz[0]["upper"]
        for z in allz[1:]:
            if z["lower"] - hi <= p["gap_atr"] * a:
                cur.append(z)
                hi = max(hi, z["upper"])
            else:
                groups.append(cur)
                cur, hi = [z], z["upper"]
        groups.append(cur)
        out = []
        for g in groups:
            srcs = {z["source"].split(":")[0] for z in g}
            if len(srcs) < p["min_sources"]:
                continue
            lo, hi = min(z["lower"] for z in g), max(z["upper"] for z in g)
            c = float(np.mean([(z["lower"] + z["upper"]) / 2 for z in g]))
            cap = p["max_width_atr"] * a
            if hi - lo > cap:
                lo, hi = c - cap / 2, c + cap / 2
            out.append(_zone(_hid("conf", *sorted(z["zone_id"] for z in g)), lo, hi, a, len(srcs),
                             min(z["first_pivot_date"] for z in g), max(z["last_pivot_date"] for z in g),
                             "confluence", n_highs=sum(z["n_highs"] for z in g), n_lows=sum(z["n_lows"] for z in g)))
        yield d, a, out


SOURCES = {"pivots": pivot_zone_maps, "donchian": donchian_zone_maps, "fib": fib_zone_maps,
           "vprofile": vprofile_zone_maps, "period": period_zone_maps, "round": round_zone_maps,
           "sma": sma_zone_maps, "confluence": confluence_zone_maps}
