"""Overnight factor search over zone sources, zone parameters, event parameters and event filters.

DEVELOPMENT DATA ONLY (activations 2011-01-03 .. 2019-12-31; bars cut at 2019-12-31). Validation
and test are never read. Rules fixed before the first run (engine/DEVLOG.md, "Overnight search"):

  screen   600 random liquid tickers ("screen set"). Metric: the frozen Phase 0 delta (propensity
           strata, block bootstrap), computed separately on 2011-2016 ("search") and 2017-2019
           ("holdout"). Every variant gets one row in runs/search/log.csv, failures included.
  promising  delta_search >= +2.0 pp and delta_holdout >= +1.0 pp, with >= 300 / 150 placebo events.
           Only these get a chart card (runs/search/promising/) and go to confirm.
  confirm  the ~other liquid tickers ("confirm set", never used in screening), full development
           2011-2019, plus the day-shuffled null check. "Candidate" = the Gate 1 rule holds there
           (delta >= 3 pp, CI low > 0, null CI contains 0). A candidate is still only a hypothesis
           for the strategy owner: validation is the real test and is not run here.

Usage: python -m research.search.runner --round NAME --plan PLAN [--minutes M]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from engine.ticker_folder import load_bars
from layers.events.events_v1 import event_history
from layers.placebo.placebo_v1 import placebo_zone_maps
from layers.universe.liquidity_v1 import eligible
from research.phase0_v1 import add_features, analyze
from research.search.sources import SOURCES, rel_volume

DATA = "C:/Users/aryac/Downloads/ticker_data/ticker_data"
OUT = Path("runs/search")
DEV_END = pd.Timestamp("2019-12-31")
SEARCH = (pd.Timestamp("2011-01-03"), pd.Timestamp("2016-12-30"))
HOLDOUT = (pd.Timestamp("2017-01-03"), pd.Timestamp("2019-12-31"))
FULL = (pd.Timestamp("2011-01-03"), DEV_END)
PROMISE = {"delta_s": 0.02, "delta_h": 0.01, "n_plac_s": 300, "n_plac_h": 150}
KEEP = ["ticker", "activation_date", "side", "resolution", "pos_in_range", "dist_high_atr", "dist_low_atr",
        "atr_pct", "approach_speed", "pivot_count", "freshness", "width_atr", "inside", "rv_act",
        "mfe_atr", "mae_atr", "sessions_to_resolution"]
FILTERS = {"none": {}, "out": {"outside": True}, "rvhi": {"rv": "hi"}, "rvlo": {"rv": "lo"},
           "out+rvhi": {"outside": True, "rv": "hi"}, "out+rvlo": {"outside": True, "rv": "lo"},
           "sup": {"side": "support"}, "out+sup": {"outside": True, "side": "support"}}

# --------------------------------------------------------------------------- universe and sets
def ticker_sets(seed=0, n_screen=600):
    f = OUT / "ticker_sets.json"
    if f.exists():
        return json.loads(f.read_text())
    bars = load_bars(DATA, end="2019-12-31")
    live = []
    for t, g in bars.groupby("ticker"):
        g = g.sort_values("date")
        ok = eligible(g["close"].to_numpy(), g["volume"].to_numpy(), t)
        d = pd.to_datetime(g["date"]).to_numpy()
        if ok[(d >= np.datetime64(FULL[0])) & (d <= np.datetime64(FULL[1]))].any():
            live.append(t)
    rng = random.Random(seed)
    screen = sorted(rng.sample(sorted(live), n_screen))
    sets = {"screen": screen, "confirm": sorted(set(live) - set(screen)), "n_live": len(live)}
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(sets))
    return sets


# --------------------------------------------------------------------------- worker side
_W = {}


def _init(tickers):
    b = load_bars(DATA, tickers=tickers, end="2019-12-31", workers=1, cache=False)
    b = b[pd.to_datetime(b["date"]) <= DEV_END]
    for t, g in b.groupby("ticker"):
        g = g.drop(columns=["ticker"]).copy()
        g.index = pd.DatetimeIndex(pd.to_datetime(g.pop("date")))
        g = g.sort_index()
        _W[t] = {"bars": g, "elig": eligible(g["close"].to_numpy(), g["volume"].to_numpy(), t),
                 "rv": rel_volume(g["volume"].to_numpy())}


def _shuffle(g, ticker, k=1):
    """Day-shuffled copy (as research.phase0_v1.shuffled_surrogate), seeded by the ticker; k > 1 gives
    further independent shuffles (k = 1 is the shuffle used by confirm)."""
    o, h, l, c = (g[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    gap, body = o[1:] / c[:-1], c[1:] / o[1:]
    up, dn = h[1:] / np.maximum(o, c)[1:], l[1:] / np.minimum(o, c)[1:]
    seed = int.from_bytes(hashlib.sha1(ticker.encode()).digest()[:4], "little") + 7919 * (int(k) - 1)
    perm = np.random.default_rng(seed).permutation(len(gap))
    no, nh, nl, nc = [o[0]], [h[0]], [l[0]], [c[0]]
    for j in perm:
        op = nc[-1] * gap[j]
        cl = op * body[j]
        no.append(op); nc.append(cl); nh.append(max(op, cl) * up[j]); nl.append(min(op, cl) * dn[j])
    s = g.copy()
    s["open"], s["high"], s["low"], s["close"] = no, nh, nl, nc
    return s


def _compact(ev, w, g):
    if ev.empty:
        return pd.DataFrame(columns=KEEP)
    pos = {d: i for i, d in enumerate(g.index)}
    ai = np.array([pos[d] for d in ev["activation_date"]])
    ev = ev[w["elig"][ai]].reset_index(drop=True)          # liquidity universe on the activation day
    if ev.empty:
        return pd.DataFrame(columns=KEEP)
    ai = np.array([pos[d] for d in ev["activation_date"]])
    c = ev["activation_close"].to_numpy(float)
    ev["inside"] = (c >= ev["lower"].to_numpy()) & (c <= ev["upper"].to_numpy())
    ev["rv_act"] = w["rv"][ai]
    return ev[KEEP]


def _job(job):
    zname, zparams, especs, tickers, null = job
    out = {eid: ([], []) for eid, _ in especs}
    for t in tickers:
        w = _W.get(t)
        if w is None or not w["elig"].any():
            continue
        g = _shuffle(w["bars"], t, int(null)) if null else w["bars"]
        maps = list(SOURCES[zname](g, zparams))
        pmaps = list(placebo_zone_maps(maps))
        for eid, eparams in especs:
            r = event_history(g, t, params=eparams, zone_maps=maps)
            p = event_history(g, t, params=eparams, zone_maps=pmaps)
            out[eid][0].append(_compact(add_features(g, r), w, g))
            out[eid][1].append(_compact(add_features(g, p), w, g))
    return {eid: (pd.concat(a, ignore_index=True) if a else pd.DataFrame(columns=KEEP),
                  pd.concat(b, ignore_index=True) if b else pd.DataFrame(columns=KEEP)) for eid, (a, b) in out.items()}


# --------------------------------------------------------------------------- parent side
class _Shards:
    """One single-process executor per shard of tickers: each worker loads only its own shard."""

    def __init__(self, tickers, workers):
        self.shards = [tickers[k::workers] for k in range(workers)]
        self.exs = [ProcessPoolExecutor(1, initializer=_init, initargs=(s,)) for s in self.shards]

    def shutdown(self):
        for e in self.exs:
            e.shutdown()


class Pool:
    def __init__(self, tickers, workers):
        self.tickers, self.workers = tickers, workers
        self.ex = _Shards(tickers, workers)

    def run(self, zname, zparams, especs, null=False, chunk=8):
        futs = []
        for ex, shard in zip(self.ex.exs, self.ex.shards):
            for i in range(0, len(shard), chunk):
                futs.append(ex.submit(_job, (zname, zparams, especs, shard[i:i + chunk], null)))
        acc = {eid: ([], []) for eid, _ in especs}
        for f in futs:
            for eid, (r, p) in f.result().items():
                acc[eid][0].append(r)
                acc[eid][1].append(p)
        return {eid: (pd.concat(a, ignore_index=True), pd.concat(b, ignore_index=True)) for eid, (a, b) in acc.items()}


def apply_filter(df, f):
    if df.empty:
        return df
    m = np.ones(len(df), bool)
    if f.get("outside"):
        m &= ~df["inside"].astype(bool).to_numpy()
    if f.get("side"):
        m &= (df["side"] == f["side"]).to_numpy()
    if f.get("rv") == "hi":
        m &= (df["rv_act"].fillna(0) >= 1.5).to_numpy()
    if f.get("rv") == "lo":
        m &= (df["rv_act"].fillna(9) <= 0.8).to_numpy()
    return df[m]


def period(df, rng):
    d = pd.to_datetime(df["activation_date"])
    return df[(d >= rng[0]) & (d <= rng[1])].reset_index(drop=True)


_CAL = None


def calendar():
    global _CAL
    if _CAL is None:
        spy = load_bars(DATA, tickers=["SPY"], end="2019-12-31", workers=1, cache=False)
        _CAL = [pd.Timestamp(d) for d in sorted(pd.to_datetime(spy["date"]).unique())]
    return _CAL


def evaluate(real, plac, rng, n_boot=300):
    r, p = period(real, rng), period(plac, rng)
    if len(r) < 50 or len(p) < 30:
        return {"delta": math.nan, "ci_low": math.nan, "ci_high": math.nan, "n_real": len(r), "n_placebo": len(p),
                "d_sup": math.nan, "d_res": math.nan, "bal": math.nan}
    rep = analyze(r, p, calendar(), {"n_boot": n_boot})
    sec = rep["secondary"]["by_side"]
    return {"delta": rep["delta"], "ci_low": rep["ci_low"], "ci_high": rep["ci_high"], "n_real": rep["n_real"],
            "n_placebo": rep["n_placebo"], "d_sup": sec.get("support", {}).get("delta", math.nan),
            "d_res": sec.get("resistance", {}).get("delta", math.nan),
            "bal": max(abs(v) for v in rep["balance_after"].values())}


def vid_of(zname, zparams, eparams, fname):
    return hashlib.sha1(json.dumps([zname, zparams, eparams, fname], sort_keys=True, default=str).encode()).hexdigest()[:10]


LOG_COLS = ["vid", "round", "time", "source", "zparams", "eparams", "filter", "delta_s", "ci_lo_s", "ci_hi_s",
            "n_real_s", "n_plac_s", "d_sup_s", "d_res_s", "bal_s", "delta_h", "ci_lo_h", "ci_hi_h", "n_real_h",
            "n_plac_h", "promising", "sec"]


def done_vids():
    f = OUT / "log.csv"
    return set(pd.read_csv(f, usecols=["vid"])["vid"]) if f.exists() else set()


def log_rows(rows):
    f = OUT / "log.csv"
    pd.DataFrame(rows, columns=LOG_COLS).to_csv(f, mode="a", header=not f.exists(), index=False)


def is_promising(s, h):
    return (np.isfinite(s["delta"]) and np.isfinite(h["delta"]) and s["delta"] >= PROMISE["delta_s"]
            and h["delta"] >= PROMISE["delta_h"] and s["n_placebo"] >= PROMISE["n_plac_s"]
            and h["n_placebo"] >= PROMISE["n_plac_h"])


def screen_spec(pool, rnd, zname, zparams, especs, filters, skip):
    t0 = time.time()
    todo = [(eid, ep) for eid, ep in especs if any(vid_of(zname, zparams, ep, fn) not in skip for fn in filters)]
    if not todo:
        return []
    res = pool.run(zname, zparams, todo)
    sec = (time.time() - t0) / max(1, len(todo) * len(filters))
    rows, prom = [], []
    for eid, ep in todo:
        real, plac = res[eid]
        for fn in filters:
            v = vid_of(zname, zparams, ep, fn)
            if v in skip:
                continue
            r, p = apply_filter(real, FILTERS[fn]), apply_filter(plac, FILTERS[fn])
            s, h = evaluate(r, p, SEARCH), evaluate(r, p, HOLDOUT)
            pr = is_promising(s, h)
            rows.append([v, rnd, time.strftime("%Y-%m-%d %H:%M:%S"), zname, json.dumps(zparams, sort_keys=True),
                         json.dumps(ep, sort_keys=True), fn, s["delta"], s["ci_low"], s["ci_high"], s["n_real"],
                         s["n_placebo"], s["d_sup"], s["d_res"], s["bal"], h["delta"], h["ci_low"], h["ci_high"],
                         h["n_real"], h["n_placebo"], pr, round(sec, 2)])
            skip.add(v)
            if pr:
                prom.append((v, zname, zparams, ep, fn, r, p))
    log_rows(rows)
    for item in prom:
        card(*item)
    return rows


# --------------------------------------------------------------------------- charts
def _yearly(r, p):
    out = []
    for y in range(2011, 2020):
        rr = r[pd.to_datetime(r["activation_date"]).dt.year == y]
        pp = p[pd.to_datetime(p["activation_date"]).dt.year == y]
        pr = lambda df: ((df["resolution"] == "reaction").sum() / df["resolution"].isin(["reaction", "break"]).sum()
                         if df["resolution"].isin(["reaction", "break"]).sum() else math.nan)
        out.append((y, pr(rr) - pr(pp) if len(rr) and len(pp) else math.nan))
    return out


def card(vid, zname, zparams, ep, fn, r, p, extra=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = OUT / "promising"
    d.mkdir(parents=True, exist_ok=True)
    yrs = _yearly(r, p)
    fig, ax = plt.subplots(figsize=(5.2, 2.6), dpi=90)
    ys = [y for y, _ in yrs]
    vals = [100 * v if np.isfinite(v) else 0 for _, v in yrs]
    ax.bar(ys, vals, color=["#2f8a4c" if v > 0 else "#c8452c" for v in vals])
    ax.axhline(0, color="#333", lw=0.6)
    ax.axvline(2016.5, color="#999", ls="--", lw=0.8)
    ax.set_ylabel("raw Δ, pp")
    ax.set_title(f"{vid} {zname} [{fn}]  (left of dashed = search, right = holdout)", fontsize=8)
    txt = json.dumps(zparams, sort_keys=True)[:110] + "\n" + json.dumps(ep, sort_keys=True)[:110]
    if extra:
        txt += "\n" + extra
    fig.text(0.01, 0.01, txt, fontsize=5.5, family="monospace")
    fig.subplots_adjust(bottom=0.32, top=0.88)
    fig.savefig(d / f"{vid}.png")
    plt.close(fig)
    (d / f"{vid}.json").write_text(json.dumps({"vid": vid, "source": zname, "zparams": zparams, "eparams": ep,
                                               "filter": fn, "yearly_raw_delta": yrs}, default=str, indent=1))


def dashboard():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = OUT / "log.csv"
    if not f.exists():
        return
    L = pd.read_csv(f)
    L = L[np.isfinite(L["delta_s"]) & np.isfinite(L["delta_h"])]
    if L.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=85, gridspec_kw={"width_ratios": [1.2, 1, 1.25]})
    ax = axes[0]
    for src, g in L.groupby("source"):
        ax.scatter(100 * g["delta_s"], 100 * g["delta_h"], s=6, alpha=0.5, label=f"{src} ({len(g)})")
    ax.axvline(100 * PROMISE["delta_s"], color="#2f8a4c", ls="--", lw=0.8)
    ax.axhline(100 * PROMISE["delta_h"], color="#2f8a4c", ls="--", lw=0.8)
    ax.axvline(0, color="#999", lw=0.5); ax.axhline(0, color="#999", lw=0.5)
    ax.set_xlabel("Δ search 2011-16, pp"); ax.set_ylabel("Δ holdout 2017-19, pp")
    ax.set_title(f"{len(L)} variants (screen set, dev only)", fontsize=9)
    ax.legend(fontsize=6, markerscale=2, loc="lower right")
    ax = axes[1]
    data = [100 * g["delta_s"].to_numpy() for _, g in L.groupby("source")]
    ax.boxplot(data, labels=[s for s, _ in L.groupby("source")], vert=True, showfliers=False)
    ax.axhline(0, color="#999", lw=0.5); ax.axhline(3, color="#2f8a4c", ls="--", lw=0.8)
    ax.set_title("Δ search by source (gate needs ≥ 3)", fontsize=9); ax.tick_params(axis="x", labelsize=7, rotation=30)
    ax = axes[2]
    ax.axis("off")
    L["robust"] = np.minimum(L["delta_s"], L["delta_h"])
    ok = (L["bal_s"] <= 0.15) & (L["n_plac_s"] >= PROMISE["n_plac_s"]) & (L["n_plac_h"] >= PROMISE["n_plac_h"])
    top = L[ok].sort_values("robust", ascending=False).head(12)
    lines = ["top by min(Δ search, Δ holdout); balanced (SMD<=0.15), n>=300/150", ""]
    for _, r in top.iterrows():
        lines.append(f"{r.vid} {r.source[:9]:9s} {r['filter']:8s} s{100*r.delta_s:+5.1f} h{100*r.delta_h:+5.1f} n{int(r.n_plac_s):5d}")
    cf = OUT / "confirm.csv"
    if cf.exists():
        C = pd.read_csv(cf)
        lines += ["", f"confirmed on unseen tickers: {int(C['candidate'].sum())} of {len(C)}"]
        for _, r in C.sort_values("delta", ascending=False).head(5).iterrows():
            lines.append(f"{r.vid} Δ{100*r.delta:+5.2f} [{100*r.ci_low:+.2f},{100*r.ci_high:+.2f}] null{100*r.null_delta:+.2f} {'CAND' if r.candidate else ''}")
    nf = OUT / "nullk.csv"
    if nf.exists():
        N = pd.read_csv(nf).sort_values("excess", ascending=False)
        lines += ["", "excess over mean of 6 shuffled nulls"]
        for _, r in N.head(5).iterrows():
            lines.append(f"{r.vid} {r.source[:5]} Δ{100*r.delta:+5.2f} null{100*r.null_mean:+5.2f} ex{100*r.excess:+5.2f} z{r.z:+.1f}")
    ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=6.6)
    fig.tight_layout()
    fig.savefig(OUT / "dashboard.png")
    plt.close(fig)


# --------------------------------------------------------------------------- confirm
def confirm(vids, workers):
    L = pd.read_csv(OUT / "log.csv").drop_duplicates("vid").set_index("vid")
    cf = OUT / "confirm.csv"
    seen = set(pd.read_csv(cf)["vid"]) if cf.exists() else set()
    vids = [v for v in vids if v not in seen]
    if not vids:
        return
    sets = ticker_sets()
    pool = Pool(sets["confirm"], workers)
    for v in vids:
        r0 = L.loc[v]
        zp, ep, fn = json.loads(r0.zparams), json.loads(r0.eparams), r0["filter"]
        real, plac = pool.run(r0.source, zp, [("e", ep)])["e"]
        nreal, nplac = pool.run(r0.source, zp, [("e", ep)], null=True)["e"]
        real, plac = apply_filter(real, FILTERS[fn]), apply_filter(plac, FILTERS[fn])
        nreal, nplac = apply_filter(nreal, FILTERS[fn]), apply_filter(nplac, FILTERS[fn])
        full = evaluate(real, plac, FULL, n_boot=1000)
        nul = evaluate(nreal, nplac, FULL, n_boot=1000)
        s, h = evaluate(real, plac, SEARCH), evaluate(real, plac, HOLDOUT)
        cand = bool(full["delta"] >= 0.03 and full["ci_low"] > 0 and nul["ci_low"] <= 0 <= nul["ci_high"])
        row = {"vid": v, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": r0.source, "zparams": r0.zparams,
               "eparams": r0.eparams, "filter": fn, "delta": full["delta"], "ci_low": full["ci_low"],
               "ci_high": full["ci_high"], "n_real": full["n_real"], "n_placebo": full["n_placebo"],
               "delta_s": s["delta"], "delta_h": h["delta"], "d_sup": full["d_sup"], "d_res": full["d_res"],
               "bal": full["bal"], "null_delta": nul["delta"], "null_lo": nul["ci_low"], "null_hi": nul["ci_high"],
               "candidate": cand}
        pd.DataFrame([row]).to_csv(cf, mode="a", header=not cf.exists(), index=False)
        extra = (f"CONFIRM (unseen tickers, 2011-19): Δ {100*full['delta']:+.2f} [{100*full['ci_low']:+.2f}, "
                 f"{100*full['ci_high']:+.2f}]  null {100*nul['delta']:+.2f}  {'CANDIDATE' if cand else 'not a candidate'}")
        card(v, r0.source, zp, ep, fn, real, plac, extra)
        print(extra, flush=True)
    pool.ex.shutdown()


def null_seeds(vids, workers, seeds=range(2, 7)):
    """Extra day-shuffled nulls for confirmed variants: one null draw can be large by chance (or by a
    bias of the zone source), so the excess over the mean of several nulls is what matters."""
    C = pd.read_csv(OUT / "confirm.csv").drop_duplicates("vid").set_index("vid")
    nf = OUT / "nullk.csv"
    seen = set(pd.read_csv(nf)["vid"]) if nf.exists() else set()
    vids = [v for v in vids if v not in seen]
    if not vids:
        return
    pool = Pool(ticker_sets()["confirm"], workers)
    for v in vids:
        r0 = C.loc[v]
        zp, ep, fn = json.loads(r0.zparams), json.loads(r0.eparams), r0["filter"]
        nd = [float(r0.null_delta)]
        for k in seeds:
            nr, npl = pool.run(r0.source, zp, [("e", ep)], null=k)["e"]
            nd.append(evaluate(apply_filter(nr, FILTERS[fn]), apply_filter(npl, FILTERS[fn]), FULL, n_boot=50)["delta"])
        nd = np.array(nd)
        row = {"vid": v, "source": r0.source, "zparams": r0.zparams, "eparams": r0.eparams, "filter": fn,
               "delta": r0.delta, "ci_low": r0.ci_low, "null_mean": nd.mean(), "null_sd": nd.std(ddof=1),
               "null_draws": json.dumps([round(x, 4) for x in nd]), "excess": r0.delta - nd.mean(),
               "z": (r0.delta - nd.mean()) / nd.std(ddof=1)}
        pd.DataFrame([row]).to_csv(nf, mode="a", header=not nf.exists(), index=False)
        print(f"NULLK {v} {r0.source} {fn}: delta {100*r0.delta:+.2f}  nulls {np.round(100*nd, 2)}  "
              f"excess {100*row['excess']:+.2f}  z {row['z']:+.2f}", flush=True)
    pool.ex.shutdown()


# --------------------------------------------------------------------------- plans
EV_DEFAULT = {}
EV_SPACE = {"activation_atr": [0.5, 0.75, 1.0], "arm_distance_atr": [1.0, 1.5, 2.0, 3.0], "arm_closes": [1, 2, 3],
            "touch_window": [5, 10, 15]}
Z_SPACE = {
    "pivots": {"pivot_window": [2, 3, 5, 7, 10, 15, 20], "lookback": [60, 120, 250, 500],
               "cluster_tol_atr": [0.25, 0.5, 0.75, 1.0], "min_pivots": [2, 3, 4, 5],
               "min_width_atr": [0.25, 0.5, 1.0], "max_width_atr": [0.75, 1.0, 1.5, 2.0],
               "min_rv": [0.0, 0.0, 1.2, 1.5, 2.0], "min_span": [0, 0, 10, 30]},
    "donchian": {"periods": [[10], [20], [55], [100], [250], [20, 55], [10, 20, 55, 100], [55, 250]],
                 "half_width_atr": [0.1, 0.25, 0.5], "sides": ["both", "high", "low"]},
    "fib": {"pivot_window": [5, 10, 20], "min_swing_atr": [2.0, 3.0, 5.0, 8.0],
            "ratios": [[0.382, 0.5, 0.618], [0.5], [0.618], [0.382], [0.236, 0.382, 0.5, 0.618, 0.786]],
            "half_width_atr": [0.15, 0.25, 0.5]},
    "vprofile": {"lookback": [60, 120, 250], "bin_atr": [0.1, 0.25, 0.5], "node_mult": [1.25, 1.5, 2.0, 3.0],
                 "grow": [0.5, 0.7, 0.9], "min_width_atr": [0.25, 0.5], "max_width_atr": [0.75, 1.0, 1.5]},
    "period": {"periods": [["W"], ["M"], ["Q"], ["Y"], ["M", "Q", "Y"], ["W", "M"], ["Q", "Y"]],
               "half_width_atr": [0.1, 0.25, 0.5]},
    "round": {"step_atr": [1.5, 3.0, 6.0], "half_width_atr": [0.1, 0.25, 0.5], "span_atr": [6.0]},
    "sma": {"periods": [[20], [50], [100], [200], [50, 200], [20, 50, 100, 200]], "half_width_atr": [0.1, 0.25, 0.5]},
}


def sample(space, rng):
    return {k: rng.choice(v) for k, v in space.items()}


def plan_baseline():
    """Every source at its defaults (and v1 pivots = H00), default events, all filters."""
    yield from ((name, {}, [("e0", EV_DEFAULT)]) for name in ["pivots", "donchian", "fib", "vprofile", "period",
                                                                "round", "sma", "confluence"])


def plan_sweep():
    """One factor at a time around each source's defaults; event params swept on v1 pivots."""
    for name, space in Z_SPACE.items():
        for k, vals in space.items():
            for v in dict.fromkeys(map(json.dumps, vals)):
                yield name, {k: json.loads(v)}, [("e0", EV_DEFAULT)]
    for k, vals in EV_SPACE.items():
        yield "pivots", {}, [(f"{k}={v}", {k: v}) for v in vals]


def plan_random(seed, n):
    rng = random.Random(seed)
    names = list(Z_SPACE)
    for _ in range(n):
        name = rng.choice(names)
        zp = sample(Z_SPACE[name], rng)
        if name == "pivots" and zp["min_width_atr"] > zp["max_width_atr"]:
            zp["max_width_atr"] = zp["min_width_atr"]
        eps = [("e0", EV_DEFAULT)] + [(f"r{j}", sample(EV_SPACE, rng)) for j in range(2)]
        yield name, zp, eps


def plan_confluence(seed, n):
    rng = random.Random(seed)
    names = [x for x in Z_SPACE if x != "round"]
    for _ in range(n):
        k = rng.choice([2, 3])
        picked = rng.sample(names, k)
        srcs = [[nm, sample(Z_SPACE[nm], rng) if rng.random() < 0.5 else {}] for nm in picked]
        for s in srcs:
            if s[0] == "pivots" and s[1] and s[1]["min_width_atr"] > s[1]["max_width_atr"]:
                s[1]["max_width_atr"] = s[1]["min_width_atr"]
        zp = {"sources": srcs, "min_sources": rng.choice([2, k]) if k == 3 else 2,
              "gap_atr": rng.choice([0.0, 0.25, 0.5]), "max_width_atr": rng.choice([0.75, 1.0, 1.5])}
        yield "confluence", zp, [("e0", EV_DEFAULT), ("r0", sample(EV_SPACE, rng))]


def plan_evolve(seed, n, top=12):
    """Mutate the most robust variants so far (min of search and holdout delta)."""
    rng = random.Random(seed)
    L = pd.read_csv(OUT / "log.csv")
    L = L[np.isfinite(L["delta_s"]) & np.isfinite(L["delta_h"]) & (L["n_plac_s"] >= 200) & (L["source"] != "confluence")]
    L["robust"] = np.minimum(L["delta_s"], L["delta_h"])
    best = L.sort_values("robust", ascending=False).drop_duplicates(["source", "zparams", "eparams"]).head(top)
    rows = best.to_dict("records")
    for i in range(n):
        r = rows[i % len(rows)]
        name, zp, ep = r["source"], json.loads(r["zparams"]), json.loads(r["eparams"])
        zp = {**zp}
        ep = {**ep}
        for _ in range(rng.choice([1, 2])):
            if rng.random() < 0.7:
                k = rng.choice(list(Z_SPACE[name]))
                zp[k] = rng.choice(Z_SPACE[name][k])
            else:
                k = rng.choice(list(EV_SPACE))
                ep[k] = rng.choice(EV_SPACE[k])
        if name == "pivots" and zp.get("min_width_atr", 0.5) > zp.get("max_width_atr", 1.0):
            zp["max_width_atr"] = zp["min_width_atr"]
        yield name, zp, [("m", ep)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--plan", required=True, help="baseline | sweep | random:SEED:N | confluence:SEED:N | evolve:SEED:N | confirm")
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--filters", default=",".join(FILTERS))
    ap.add_argument("--max-bal", dest="max_bal", type=float, default=0.15)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.plan == "nullk":
        C = pd.read_csv(OUT / "confirm.csv")
        C = C[(C["ci_low"] > 0) & (C["bal"] <= a.max_bal)].sort_values("delta", ascending=False)
        null_seeds(list(C["vid"]), a.workers)
        return
    if a.plan == "confirm":
        L = pd.read_csv(OUT / "log.csv")
        L = L[L["promising"] == True]   # noqa: E712
        L["robust"] = np.minimum(L["delta_s"], L["delta_h"])
        # identical results = same zones under a different spelling of the defaults: confirm once.
        # Badly balanced variants (worst SMD after stratification > max_bal) are not confirmed: their
        # delta compares unlike events, so it is not evidence either way.
        L = L[L["bal_s"] <= a.max_bal].drop_duplicates(["source", "filter", "delta_s", "delta_h"])
        confirm(list(L.sort_values("robust", ascending=False)["vid"]), a.workers)
        dashboard()
        return
    kind, *rest = a.plan.split(":")
    gen = {"baseline": lambda: plan_baseline(), "sweep": lambda: plan_sweep(),
           "random": lambda: plan_random(int(rest[0]), int(rest[1])),
           "confluence": lambda: plan_confluence(int(rest[0]), int(rest[1])),
           "evolve": lambda: plan_evolve(int(rest[0]), int(rest[1]))}[kind]()
    filters = a.filters.split(",")
    sets = ticker_sets()
    pool = Pool(sets["screen"], a.workers)
    skip = done_vids()
    deadline = time.time() + 60 * a.minutes
    n = 0
    for zname, zp, eps in gen:
        if time.time() > deadline:
            break
        try:
            rows = screen_spec(pool, a.round, zname, zp, eps, filters, skip)
        except Exception as e:  # a broken variant is logged and skipped, never stops the night
            print(f"ERROR {zname} {zp}: {e!r}", flush=True)
            continue
        n += len(rows)
        if rows:
            best = max(rows, key=lambda r: (r[7] if np.isfinite(r[7]) else -9))
            print(f"[{time.strftime('%H:%M')}] {zname} {json.dumps(zp)[:80]} -> {len(rows)} rows, best Δs {100*best[7]:+.2f} Δh {100*best[15]:+.2f}", flush=True)
            if n % 40 < len(rows):
                dashboard()
    dashboard()
    pool.ex.shutdown()
    print(f"round {a.round} done: {n} variants", flush=True)


if __name__ == "__main__":
    main()
