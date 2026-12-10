"""Phase 0 diagnostics (descriptive, development data only): reads a Phase 0 run folder's event
tables and asks (1) does a better balancing method change delta, (2) where do real zones do worse
than placebos with the same features, (3) do real and placebo events differ in how they are
selected (distance at activation, touches, gaps).

Not a gate: nothing here changes the frozen metric or the Gate 1 decision.
Usage: python -m research.diagnostics.phase0_diag runs/phase0/dev_2011_2019_liquid
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from research.phase0_v1 import BALANCE, ELIGIBLE, smd

FEATS = BALANCE  # pos_in_range, dist_high_atr, dist_low_atr, atr_pct, approach_speed, side
pp = lambda x: f"{100 * x:+.2f} pp"


def X_of(df):
    X = df[[f for f in FEATS if f != "side"]].astype(float).copy()
    X["support"] = (df["side"] == "support").astype(float)
    X["log_atr_pct"] = np.log(X.pop("atr_pct").clip(lower=1e-4))
    return X


def block_ci(values, dates, blocks=20, n=2000, seed=0):
    """Mean of `values` with a block bootstrap CI over 20-session date blocks (calendar from the dates)."""
    cal = np.sort(pd.unique(dates))
    b = np.searchsorted(cal, dates) // blocks
    s = pd.DataFrame({"b": b, "v": values}).groupby("b")["v"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n, len(s)))
    boots = s["sum"].to_numpy()[idx].sum(1) / s["count"].to_numpy()[idx].sum(1)
    return float(np.mean(values)), *np.quantile(boots, [0.025, 0.975])


def att_strata(er, ep, score_r, score_p, k):
    """Delta with strata = quantiles of a score, weighted by real counts (as the analyzer does)."""
    edges = np.unique(np.quantile(np.concatenate([score_r, score_p]), np.linspace(0, 1, k + 1)[1:-1]))
    sr, sp = np.searchsorted(edges, score_r, "right"), np.searchsorted(edges, score_p, "right")
    yr, yp = (er["resolution"] == "reaction").to_numpy(float), (ep["resolution"] == "reaction").to_numpy(float)
    num = den = 0.0
    bal = {f: [0.0, 0.0] for f in FEATS}
    Xr, Xp = X_of(er), X_of(ep)
    Xr["side"], Xp["side"] = Xr["support"], Xp["support"]
    Xr["atr_pct"], Xp["atr_pct"] = er["atr_pct"].to_numpy(), ep["atr_pct"].to_numpy()
    for s in np.unique(sr):
        mr, mp = sr == s, sp == s
        if mp.sum() == 0:
            continue
        w = mr.sum()
        num += w * (yr[mr].mean() - yp[mp].mean())
        den += w
        for f in FEATS:
            bal[f][0] += w * Xr[f].to_numpy()[mr].mean()
            bal[f][1] += w * Xp[f].to_numpy()[mp].mean()
    after = {}
    for f in FEATS:
        a, b = Xr[f].to_numpy(float), Xp[f].to_numpy(float)
        sd = np.sqrt((a.var() + b.var()) / 2)
        after[f] = (bal[f][0] - bal[f][1]) / den / sd
    covered = den / len(er)
    return num / den, after, covered


def main(folder):
    folder = Path(folder)
    real = pd.read_parquet(folder / "events_real.parquet")
    plac = pd.read_parquet(folder / "events_placebo.parquet")
    er = real[real["resolution"].isin(ELIGIBLE)].reset_index(drop=True)
    ep = plac[plac["resolution"].isin(ELIGIBLE)].reset_index(drop=True)
    yr = (er["resolution"] == "reaction").to_numpy(float)
    yp = (ep["resolution"] == "reaction").to_numpy(float)
    out = []
    w = out.append
    w(f"Phase 0 diagnostics: {folder}")
    w(f"eligible events: real {len(er):,}, placebo {len(ep):,}; raw P(reaction) real {yr.mean():.3f}, placebo {yp.mean():.3f}, raw delta {pp(yr.mean() - yp.mean())}")

    # ------------------------------------------------------------------ 1. balancing robustness
    w("\n1. DOES BETTER BALANCING CHANGE DELTA?")
    Xr, Xp = X_of(er), X_of(ep)
    X = pd.concat([Xr, Xp], ignore_index=True)
    z = np.r_[np.ones(len(Xr)), np.zeros(len(Xp))]
    lin = LogisticRegression(max_iter=2000).fit(X, z)
    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    ps_gbm = cross_val_predict(gbm, X, z, cv=5, method="predict_proba")[:, 1]
    ps_lin = lin.decision_function(X)
    for name, ps in (("linear propensity", ps_lin), ("boosted propensity (5-fold)", ps_gbm)):
        for k in (10, 20, 50):
            d, after, cov = att_strata(er, ep, ps[:len(er)], ps[len(er):], k)
            worst = max(after, key=lambda f: abs(after[f]))
            w(f"  {name:28s} {k:2d} strata: delta {pp(d)}   worst balance after: {worst} {after[worst]:+.3f}")

    # outcome model: P(reaction | features) learned on placebo events, applied to real events.
    # residual = y_real - p_placebo(x): how much more (less) real zones bounce than placebo zones
    # with the same features would.
    om = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                        min_samples_leaf=100, random_state=0)
    om.fit(Xp, yp)
    cv_p = cross_val_predict(om, Xp, yp, cv=5, method="predict_proba")[:, 1]
    p_r = om.predict_proba(Xr)[:, 1]
    resid = yr - p_r
    m, lo, hi = block_ci(resid, er["activation_date"].to_numpy())
    w(f"  outcome model (boosted, fit on placebo): delta {pp(m)}  block CI [{pp(lo)}, {pp(hi)}]")
    w(f"    placebo out-of-fold calibration: mean pred {cv_p.mean():.3f} vs actual {yp.mean():.3f}; "
      f"placebo out-of-fold residual {pp((yp - cv_p).mean())} (should be ~0)")
    lo_m = LogisticRegression(max_iter=2000).fit(Xp, yp)
    m2, lo2, hi2 = block_ci(yr - lo_m.predict_proba(Xr)[:, 1], er["activation_date"].to_numpy())
    w(f"  outcome model (logistic, fit on placebo): delta {pp(m2)}  block CI [{pp(lo2)}, {pp(hi2)}]")
    # common support: real events whose propensity lies inside the placebo range (trim 1%)
    lo_ps, hi_ps = np.quantile(ps_gbm[len(er):], [0.01, 0.99])
    cs = (ps_gbm[:len(er)] >= lo_ps) & (ps_gbm[:len(er)] <= hi_ps)
    w(f"  real events inside placebo propensity range: {cs.mean():.1%}; outcome-model delta there {pp(resid[cs].mean())}")

    # ------------------------------------------------------------------ 2. where
    er = er.assign(resid=resid, year=er["activation_date"].dt.year,
                   dist_act=np.where(er["side"] == "support", er["activation_close"] - er["upper"],
                                     er["lower"] - er["activation_close"]) / er["atr_a"],
                   role=np.where(er["side"] == "support",
                                 np.where(er["n_lows"] >= er["n_highs"], "lows-made", "highs-made (flip)"),
                                 np.where(er["n_highs"] >= er["n_lows"], "highs-made", "lows-made (flip)")))
    w("\n2. WHERE DO REAL ZONES DO WORSE? (real minus placebo-with-same-features, outcome model)")

    def by(col, bins=None, labels=None):
        g = pd.cut(er[col], bins, labels=labels) if bins is not None else er[col]
        t = er.groupby(g, observed=True).agg(n=("resid", "size"), delta=("resid", "mean"),
                                             p_real=("resolution", lambda s: (s == "reaction").mean()))
        w(f"  by {col}:")
        for k, r in t.iterrows():
            w(f"    {str(k):24s} n={int(r.n):7,d}  P(real)={r.p_real:.3f}  delta {pp(r.delta)}")

    by("side")
    by("pos_in_range", [-0.01, .2, .4, .6, .8, 1.01])
    by("approach_speed", [-1, .5, 1, 1.5, 2, 3, 99])
    by("dist_act", [-99, 0, .25, .5, .75, 99])
    by("role")
    by("pivot_count", [1, 2, 3, 5, 99])
    by("freshness", [-1, 5, 20, 60, 999])
    by("width_atr", [0, .5001, .75, 1.01])
    by("gap_through")
    by("year")

    # ------------------------------------------------------------------ 3. selection
    w("\n3. ARE REAL AND PLACEBO EVENTS SELECTED THE SAME WAY? (all events, before eligibility)")

    def sel(df):
        touched = df["t0"].notna()
        gap = df["gap_through"].astype("boolean").fillna(False)
        same_day = touched & (df["t0"] == df["activation_date"])
        res = df["resolution"].fillna("open").value_counts(normalize=True)
        return {"events": len(df), "touched": touched.mean(), "touch on activation day": same_day.mean(),
                "gap_through | touched": gap[touched].mean(), "expired": res.get("expired", 0),
                "timeout": res.get("timeout", 0), "ambiguous": res.get("ambiguous", 0),
                "support share": (df["side"] == "support").mean(),
                "events per ticker-year": len(df) / df.groupby([df["ticker"], df["activation_date"].dt.year]).ngroups}

    a, b = sel(real), sel(plac)
    for k in a:
        fmt = (lambda v: f"{v:,.0f}") if k == "events" else (lambda v: f"{v:.3f}")
        w(f"  {k:26s} real {fmt(a[k]):>10s}   placebo {fmt(b[k]):>10s}")
    w("  standardized differences (eligible events):")
    for f in FEATS + ["width_atr", "pivot_count", "freshness"]:
        ra = (er["side"] == "support").astype(float) if f == "side" else er[f].astype(float)
        pa = (ep["side"] == "support").astype(float) if f == "side" else ep[f].astype(float)
        w(f"    {f:16s} {smd(ra, pa):+.3f}")
    text = "\n".join(out)
    (folder / "diagnostics.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
