"""Phase 0: do algorithmic zones carry information? (research spec 6.4, gate 1)

Real zones and same-width placebo zones run through the same event state machine.
Primary metric (FROZEN):
    delta = P(reaction before break | real) - P(reaction before break | placebo)
pooled across sides; stratified when any balance feature has a standardized difference above 0.1;
ambiguous events excluded and counted.

Stratification method (user decision 2026-12-02, before any real data was seen): deciles of a
propensity score (logistic regression of real vs. placebo on all balance features) instead of the
spec's position-in-range quintiles, which left a +2.3 pp bias on pure random-walk data. The spec's
method stays available as balance_method="position".
Delta criterion (FROZEN): delta >= 3 percentage points and the 95% CI lower bound > 0, with a block
bootstrap over 20-session date blocks. Must hold in development and be confirmed in validation.
Gate 1 (user decision 2026-12-02, before any real data) = delta criterion AND null check: the same
test on day-shuffled copies of the data must give a CI that contains 0. Only run_phase0 decides it.

FROZEN (user-confirmed 2026-12-02, before any real data): "reaction before break" is computed among
events that resolved as reaction or break; timeouts are excluded and counted. The alternative where
timeouts count as no reaction is reported as a descriptive figure only.

Command line (goes through the split guard and logs to the trial registry, research/safeguards.py):
    python -m research.phase0_v1 --bars data/bars --start 2005-01-01 --end 2017-12-31 --out runs/phase0_dev
"""
from __future__ import annotations

import argparse
import json
import math
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from layers.events.events_v1 import event_history
from layers.placebo.placebo_v1 import placebo_zone_maps
from layers.zones.zones_v1 import zone_maps
from research.safeguards import REGISTRY_PATH, SPLITS_PATH, guarded, tracked_run
from engine.ticker_folder import load_bars
from layers.universe.liquidity_v1 import DEFAULTS as UNIVERSE_DEFAULTS
from layers.universe.liquidity_v1 import filter_events, universe_mask

DEFAULTS = {"balance_method": "propensity", "n_strata_propensity": 10, "n_strata": 5, "smd_threshold": 0.1, "block_sessions": 20, "n_boot": 2000, "seed": 0,
            "min_delta": 0.03, "ci": 0.95, "range_lookback": 120, "speed_lookback": 5, "outcome_window": 10,
            "universe": None}   # None: every ticker; a dict: layers/universe/liquidity_v1 params
BALANCE = ["pos_in_range", "dist_high_atr", "dist_low_atr", "atr_pct", "approach_speed", "side"]
ELIGIBLE = ("reaction", "break")


# --------------------------------------------------------------------------- #
# Pipeline: bars -> real and placebo events with features
# --------------------------------------------------------------------------- #
def add_features(bars: pd.DataFrame, events: pd.DataFrame, params=None) -> pd.DataFrame:
    """Balance features as of the activation close (causal) and descriptive outcomes after t0."""
    p = {**DEFAULTS, **(params or {})}
    ev = events.copy()
    if ev.empty:
        for c in BALANCE[:-1] + ["freshness", "mfe_atr", "mae_atr", "sessions_to_resolution"]:
            ev[c] = pd.Series(dtype=float)
        return ev
    pos = {d: i for i, d in enumerate(bars.index)}
    h, l, c = (bars[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    feats = []
    for e in ev.itertuples(index=False):
        a = pos[e.activation_date]
        lo_i = max(0, a - p["range_lookback"] + 1)
        hi_, lo_ = h[lo_i:a + 1].max(), l[lo_i:a + 1].min()
        ca, atr = c[a], e.atr_a
        f = {"pos_in_range": (ca - lo_) / (hi_ - lo_) if hi_ > lo_ else 0.5,
             "dist_high_atr": (hi_ - ca) / atr, "dist_low_atr": (ca - lo_) / atr, "atr_pct": atr / ca,
             "approach_speed": abs(ca - c[max(0, a - p["speed_lookback"])]) / atr,
             "freshness": a - pos[e.last_pivot_date] if e.last_pivot_date in pos else math.nan,
             "mfe_atr": math.nan, "mae_atr": math.nan, "sessions_to_resolution": math.nan}
        if e.t0 is not None and not pd.isna(e.t0):
            t = pos[e.t0]
            w = slice(t + 1, min(len(c), t + 1 + p["outcome_window"]))
            if w.start < w.stop:
                up, down = h[w].max() - e.upper, e.lower - l[w].min()
                f["mfe_atr"], f["mae_atr"] = ((up, down) if e.side == "support" else (down, up))
                f["mfe_atr"], f["mae_atr"] = f["mfe_atr"] / atr, f["mae_atr"] / atr
            if e.resolution in ELIGIBLE:
                f["sessions_to_resolution"] = pos[e.resolution_date] - t
        feats.append(f)
    return pd.concat([ev.reset_index(drop=True), pd.DataFrame(feats)], axis=1)


def run_ticker(bars, ticker, zone_params=None, event_params=None, placebo_params=None, params=None):
    maps = list(zone_maps(bars, zone_params))
    real = event_history(bars, ticker, params=event_params, zone_maps=maps)
    plac = event_history(bars, ticker, params=event_params,
                         zone_maps=placebo_zone_maps(maps, placebo_params))
    return add_features(bars, real, params), add_features(bars, plac, params)


def iter_tickers(bars_df: pd.DataFrame):
    for t, g in bars_df.groupby("ticker", sort=True):
        g = g.drop(columns=["ticker", "year"], errors="ignore").copy()
        g.index = pd.DatetimeIndex(pd.to_datetime(g.pop("date")))
        yield t, g.sort_index()


def _run_ticker_job(job):
    t, g, zp, ep, pp, p = job
    return run_ticker(g, t, zp, ep, pp, p)


def run_universe(bars_df, zone_params=None, event_params=None, placebo_params=None, params=None, mask=None,
                 workers=1):
    """Real and placebo event tables for every ticker, plus the trading calendar. With a universe
    `mask` ({(ticker, date): bool}), only events whose ticker is in the universe on the activation
    day are kept (real and placebo alike); tickers never in the universe are skipped (they could
    contribute no event). `workers` > 1 runs tickers in parallel processes; same result, same order."""
    liquid = None if mask is None else {t for (t, _), ok in mask.items() if ok}
    jobs = ((t, g, zone_params, event_params, placebo_params, params) for t, g in iter_tickers(bars_df)
            if liquid is None or t in liquid)
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(_run_ticker_job, jobs, chunksize=8))
    else:
        results = [_run_ticker_job(j) for j in jobs]
    reals = [filter_events(r, mask) for r, _ in results] or [pd.DataFrame()]
    placs = [filter_events(pl, mask) for _, pl in results] or [pd.DataFrame()]
    cal = sorted(pd.to_datetime(bars_df["date"]).unique())
    return pd.concat(reals, ignore_index=True), pd.concat(placs, ignore_index=True), [pd.Timestamp(d) for d in cal]


def shuffled_surrogate(bars_df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Null data for Phase 0: each ticker's days are shuffled in time.

    Each day is kept as its relative shape (overnight gap, open-to-close move, upper and lower
    wick); the order of days is permuted and prices are rebuilt from the first close. The
    distribution of daily moves stays the same, but any price memory (support and resistance,
    and also volatility clustering) is destroyed, so real zones should show no edge over placebos.
    """
    out = []
    for k, (t, g) in enumerate(bars_df.sort_values(["ticker", "date"]).groupby("ticker", sort=True)):
        o, h, l, c = (g[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
        gap, body = o[1:] / c[:-1], c[1:] / o[1:]
        up, dn = h[1:] / np.maximum(o, c)[1:], l[1:] / np.minimum(o, c)[1:]
        rng = np.random.default_rng([seed, k])
        perm = rng.permutation(len(gap))
        no, nh, nl, nc = [o[0]], [h[0]], [l[0]], [c[0]]
        for j in perm:
            op = nc[-1] * gap[j]
            cl = op * body[j]
            no.append(op)
            nc.append(cl)
            nh.append(max(op, cl) * up[j])
            nl.append(min(op, cl) * dn[j])
        s = g[["ticker", "date"]].copy()
        s["open"], s["high"], s["low"], s["close"] = no, nh, nl, nc
        s["volume"] = g["volume"].to_numpy() if "volume" in g else 0.0
        s["close_tr"] = nc
        out.append(s)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def smd(a, b) -> float:
    """Standardized mean difference: (mean_a - mean_b) / sqrt((var_a + var_b) / 2)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return math.nan
    sd = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    diff = a.mean() - b.mean()
    if sd == 0:
        return 0.0 if diff == 0 else math.copysign(math.inf, diff)
    return float(diff / sd)


def _feature(df, name):
    return (df["side"] == "support").astype(float) if name == "side" else df[name].astype(float)


def _delta_from_totals(tot):
    """tot[..., S, 4] with columns n_real, k_real, n_placebo, k_placebo -> weighted delta."""
    nr, kr, npl, kp = tot[..., 0], tot[..., 1], tot[..., 2], tot[..., 3]
    valid = (nr > 0) & (npl > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(valid, kr / np.where(nr > 0, nr, 1) - kp / np.where(npl > 0, npl, 1), 0.0)
        w = np.where(valid, nr, 0.0)
        return (d * w).sum(-1) / w.sum(-1)


def _strata(values, edges):
    return np.searchsorted(edges, values, side="right") if len(edges) else np.zeros(len(values), int)


def _fit_propensity(er, ep, ridge=1.0, iters=30):
    """Logistic regression (IRLS) of real (1) vs placebo (0) on the balance features.
    Returns a function df -> linear score (monotone in the propensity, so fine for binning)."""
    X = np.vstack([np.column_stack([_feature(d, f) for f in BALANCE]) for d in (er, ep)])
    y = np.concatenate([np.ones(len(er)), np.zeros(len(ep))])
    mu, sd = X.mean(0), X.std(0)
    keep = sd > 0
    mu, sd = mu[keep], sd[keep]

    def design(df):
        Z = np.column_stack([_feature(df, f) for f in BALANCE])[:, keep]
        return np.column_stack([np.ones(len(Z)), (Z - mu) / sd])

    A = design(pd.concat([er, ep], ignore_index=True))
    w = np.zeros(A.shape[1])
    pen = ridge * np.eye(len(w))
    pen[0, 0] = 0.0
    for _ in range(iters):
        prob = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
        W = prob * (1 - prob)
        step = np.linalg.solve(A.T @ (A * W[:, None]) + pen, A.T @ (y - prob) - pen @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return lambda df: design(df) @ w if len(df) else np.zeros(0)


def _balance_after(er, ep, edges):
    """Standardized differences after reweighting placebo events to the real stratum shares."""
    sr, sp = _strata(er["_key"].to_numpy(float), edges), _strata(ep["_key"].to_numpy(float), edges)
    out = {}
    for f in BALANCE:
        a, b = _feature(er, f).to_numpy(float), _feature(ep, f).to_numpy(float)
        sd = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else 0.0
        num = den = wsum_b = 0.0
        for s in np.unique(sr):
            mb = sp == s
            if not mb.any():
                continue
            w = (sr == s).sum()
            num += w * a[sr == s].mean()
            wsum_b += w * b[mb].mean()
            den += w
        out[f] = float((num / den - wsum_b / den) / sd) if den and sd > 0 else 0.0
    return out


def _table(real, plac, edges, y_real, y_plac, block_of, n_strata):
    """counts[block, stratum, 4]; strata from the `_key` column (position or propensity score)."""
    br = np.array([block_of[d] for d in real["activation_date"]], int)
    bp = np.array([block_of[d] for d in plac["activation_date"]], int)
    blocks = np.unique(np.concatenate([br, bp]))
    bi = {b: i for i, b in enumerate(blocks)}
    out = np.zeros((len(blocks), n_strata, 4))
    for blk, s, y, col in ((br, _strata(real["_key"].to_numpy(float), edges), y_real, 0),
                           (bp, _strata(plac["_key"].to_numpy(float), edges), y_plac, 2)):
        for b, st, yy in zip(blk, s, y):
            out[bi[b], st, col] += 1
            out[bi[b], st, col + 1] += yy
    return out


def _estimate(real, plac, edges, block_of, n_strata, y_real=None, y_plac=None):
    y_real = (real["resolution"] == "reaction").to_numpy(float) if y_real is None else y_real
    y_plac = (plac["resolution"] == "reaction").to_numpy(float) if y_plac is None else y_plac
    if len(real) == 0 or len(plac) == 0:
        return math.nan, None
    tab = _table(real, plac, edges, y_real, y_plac, block_of, n_strata)
    return float(_delta_from_totals(tab.sum(0))), tab


def analyze(real: pd.DataFrame, placebo: pd.DataFrame, calendar, params=None) -> dict:
    p = {**DEFAULTS, **(params or {})}
    cal_pos = {pd.Timestamp(d): i for i, d in enumerate(calendar)}
    block_of = {d: cal_pos[pd.Timestamp(d)] // p["block_sessions"]
                for d in pd.concat([real["activation_date"], placebo["activation_date"]]).unique()}
    block_of = {**block_of, **{pd.Timestamp(k): v for k, v in block_of.items()}}

    def counts(df):
        return df["resolution"].fillna("open").value_counts().to_dict()

    er = real[real["resolution"].isin(ELIGIBLE)].reset_index(drop=True)
    ep = placebo[placebo["resolution"].isin(ELIGIBLE)].reset_index(drop=True)
    balance = {f: smd(_feature(er, f), _feature(ep, f)) for f in BALANCE}
    stratified = any(abs(v) > p["smd_threshold"] for v in balance.values() if not math.isnan(v))
    method = p["balance_method"]
    if method not in ("propensity", "position"):
        raise ValueError(f"balance_method must be 'propensity' or 'position', got {method!r}")
    if stratified and len(er) and len(ep):
        if method == "propensity":
            key, n_req = _fit_propensity(er, ep), p["n_strata_propensity"]
        else:
            key, n_req = (lambda df: df["pos_in_range"].to_numpy(float)), p["n_strata"]
        real, placebo = real.assign(_key=key(real)), placebo.assign(_key=key(placebo))
        er = real[real["resolution"].isin(ELIGIBLE)].reset_index(drop=True)
        ep = placebo[placebo["resolution"].isin(ELIGIBLE)].reset_index(drop=True)
        pooled = np.concatenate([er["_key"].to_numpy(float), ep["_key"].to_numpy(float)])
        edges = np.unique(np.quantile(pooled, np.linspace(0, 1, n_req + 1)[1:-1]))
    else:
        stratified = False
        real, placebo = real.assign(_key=0.0), placebo.assign(_key=0.0)
        er, ep = er.assign(_key=0.0), ep.assign(_key=0.0)
        edges = np.array([])
    n_s = len(edges) + 1
    balance_after = _balance_after(er, ep, edges) if stratified else dict(balance)

    delta, tab = _estimate(er, ep, edges, block_of, n_s)
    delta_unstrat, _ = _estimate(er, ep, np.array([]), block_of, 1)

    # block bootstrap over 20-session date blocks
    ci_low = ci_high = math.nan
    n_blocks = 0 if tab is None else tab.shape[0]
    if tab is not None:
        rng = np.random.default_rng(p["seed"])
        draws = rng.integers(0, n_blocks, size=(p["n_boot"], n_blocks))
        mult = np.stack([np.bincount(r, minlength=n_blocks) for r in draws]).astype(float)
        tot = (mult @ tab.reshape(n_blocks, -1)).reshape(p["n_boot"], n_s, 4)
        boots = _delta_from_totals(tot)
        a = (1 - p["ci"]) / 2
        ci_low, ci_high = (float(x) for x in np.nanquantile(boots, [a, 1 - a]))

    # alternative definition: timeouts count as no reaction (not the primary metric)
    tr = real[real["resolution"].isin(ELIGIBLE + ("timeout",))].reset_index(drop=True)
    tp = placebo[placebo["resolution"].isin(ELIGIBLE + ("timeout",))].reset_index(drop=True)
    alt_delta, _ = _estimate(tr, tp, edges, block_of, n_s)

    def p_of(df):
        return float((df["resolution"] == "reaction").mean()) if len(df) else math.nan

    secondary = {"by_side": {}, "by_pivot_count": {}, "by_freshness": {}}
    for side in ("support", "resistance"):
        r_, p_ = er[er["side"] == side], ep[ep["side"] == side]
        secondary["by_side"][side] = {"delta": _estimate(r_, p_, edges, block_of, n_s)[0],
                                      "n_real": len(r_), "n_placebo": len(p_)}
    for name, lo, hi in (("2", 2, 2), ("3", 3, 3), ("4+", 4, 10**9)):
        r_ = er[er["pivot_count"].between(lo, hi)]
        p_ = ep[ep["pivot_count"].between(lo, hi)]
        secondary["by_pivot_count"][name] = {"delta": _estimate(r_, p_, edges, block_of, n_s)[0],
                                             "n_real": len(r_), "n_placebo": len(p_)}
    for name, lo, hi in (("<=20", 0, 20), ("21-60", 21, 60), (">60", 61, 10**9)):
        r_ = er[er["freshness"].between(lo, hi)]
        p_ = ep[ep["freshness"].between(lo, hi)]
        secondary["by_freshness"][name] = {"delta": _estimate(r_, p_, edges, block_of, n_s)[0],
                                           "n_real": len(r_), "n_placebo": len(p_)}
    for col in ("mfe_atr", "mae_atr", "sessions_to_resolution"):
        secondary[col] = {"real": float(er[col].mean()) if len(er) else math.nan,
                          "placebo": float(ep[col].mean()) if len(ep) else math.nan}

    return {
        "delta": delta, "ci_low": ci_low, "ci_high": ci_high,
        "passes_delta_criterion": bool(delta >= p["min_delta"] and ci_low > 0) if not math.isnan(delta) else False,
        "p_real": p_of(er), "p_placebo": p_of(ep), "delta_unstratified": delta_unstrat,
        "n_real": len(er), "n_placebo": len(ep),
        "ambiguous_real": int((real["resolution"] == "ambiguous").sum()),
        "ambiguous_placebo": int((placebo["resolution"] == "ambiguous").sum()),
        "counts_real": counts(real), "counts_placebo": counts(placebo),
        "balance": balance, "balance_after": balance_after, "balance_method": method, "stratified": stratified, "strata_edges": [float(x) for x in edges],
        "n_blocks": n_blocks, "params": p,
        "alt_timeout_as_no_reaction": {"delta": alt_delta, "p_real": p_of(tr), "p_placebo": p_of(tp)},
        "secondary": secondary,
    }


def format_report(rep: dict) -> str:
    pct = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:+.2f} pp"
    lines = [
        "Phase 0: real vs placebo zones",
        f"  delta = {pct(rep['delta'])}   95% CI [{pct(rep['ci_low'])}, {pct(rep['ci_high'])}]   "
        f"({rep['n_blocks']} date blocks)",
        f"  P(reaction | real) = {rep['p_real']:.3f} (n={rep['n_real']})   "
        f"P(reaction | placebo) = {rep['p_placebo']:.3f} (n={rep['n_placebo']})",
        f"  ambiguous excluded: real {rep['ambiguous_real']}, placebo {rep['ambiguous_placebo']}",
        f"  stratified ({rep['balance_method']}): {rep['stratified']}   (unstratified delta {pct(rep['delta_unstratified'])})",
        "  balance before (standardized differences): " + ", ".join(f"{k} {v:+.3f}" for k, v in rep["balance"].items()),
        "  balance after stratification: " + ", ".join(f"{k} {v:+.3f}" for k, v in rep["balance_after"].items()),
        f"  delta criterion (delta >= 3 pp and CI low > 0): {'PASS' if rep['passes_delta_criterion'] else 'FAIL'}",
        f"  alternative, timeouts as no reaction: delta {pct(rep['alt_timeout_as_no_reaction']['delta'])}",
    ]
    if "null_check" in rep:
        n = rep["null_check"]
        lines.append(f"  NULL CHECK (day-shuffled data, CI must contain 0): delta {pct(n['delta'])} "
                     f"CI [{pct(n['ci_low'])}, {pct(n['ci_high'])}] -> "
                     f"{'OK' if n['contains_zero'] else 'FAIL: the design finds an edge in shuffled data'}")
        lines.append(f"  GATE 1 (delta criterion AND null check): {'PASS' if rep['passes_gate'] else 'FAIL'}")
    else:
        lines.append("  GATE 1: not decided (null check not run; use run_phase0)")
    for group, rows in rep["secondary"].items():
        if group.startswith("by_"):
            lines.append(f"  {group}: " + ", ".join(f"{k} {pct(v['delta'])} (n={v['n_real']}/{v['n_placebo']})"
                                                      for k, v in rows.items()))
        else:
            lines.append(f"  {group}: real {rows['real']:.2f}, placebo {rows['placebo']:.2f}")
    return "\n".join(lines)


def combine_gate(rep: dict, null_rep: dict) -> dict:
    """Gate 1 = delta criterion AND the null check (user decision 2026-12-02, before real data):
    on day-shuffled data the same design must find nothing, i.e. its CI must contain 0."""
    contains = bool(null_rep["ci_low"] <= 0 <= null_rep["ci_high"])
    rep["null_check"] = {"delta": null_rep["delta"], "ci_low": null_rep["ci_low"],
                         "ci_high": null_rep["ci_high"], "contains_zero": contains}
    rep["passes_gate"] = bool(rep["passes_delta_criterion"] and contains)
    return rep


def run_phase0(bars: pd.DataFrame, start, end, params=None, null_seed: int = 0, workers: int = 1):
    """Full Phase 0 on one period: real vs placebo, plus the null check. Returns (report, real, placebo)."""
    bars = bars[pd.to_datetime(bars["date"]) <= pd.Timestamp(end)]  # never use data after the period
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    keep = lambda df: df[(df["activation_date"] >= lo) & (df["activation_date"] <= hi)].reset_index(drop=True)
    p = {**DEFAULTS, **(params or {})}
    # the universe comes from the real bars and is applied to the null data too (same tickers, same days)
    mask = universe_mask(bars, p["universe"]) if p["universe"] else None
    real, plac, cal = run_universe(bars, mask=mask, workers=workers)
    real, plac = keep(real), keep(plac)
    rep = analyze(real, plac, cal, params)
    nr, npl, ncal = run_universe(shuffled_surrogate(bars, seed=null_seed), mask=mask, workers=workers)
    nrep = analyze(keep(nr), keep(npl), ncal, params)
    return combine_gate(rep, nrep), real, plac


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m research.phase0_v1")
    ap.add_argument("--bars", required=True)
    ap.add_argument("--start", required=True, help="first activation date analysed")
    ap.add_argument("--end", required=True, help="last activation date analysed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=DEFAULTS["n_boot"])
    ap.add_argument("--workers", type=int, default=1, help="parallel processes over tickers (same result)")
    add_safeguard_args(ap)
    a = ap.parse_args(argv)
    params = {**DEFAULTS, "n_boot": a.n_boot, "universe": universe_arg(a.universe)}
    split, rec = guarded("phase0", a.bars, a.start, a.end, params, a.final_evaluation, a.splits, a.registry,
                         a.notes)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    with tracked_run(a.registry, {**rec, "out": str(out)}) as rec:
        rep, real, plac = run_phase0(load_bars(a.bars), a.start, a.end, params, workers=a.workers)
        rep["split"], rep["run_id"] = split, rec.setdefault("run_id", uuid.uuid4().hex[:12])
        real.to_parquet(out / "events_real.parquet")
        plac.to_parquet(out / "events_placebo.parquet")
        (out / "report.json").write_text(json.dumps(rep, indent=2, default=str, sort_keys=True))
        text = format_report(rep)
        (out / "report.txt").write_text(text, encoding="utf-8")
        rec["headline"] = {k: rep[k] for k in ("delta", "ci_low", "ci_high", "passes_delta_criterion", "passes_gate")}
        rec["headline"]["null_delta"] = rep["null_check"]["delta"]
    print(text)
    return rep


def universe_arg(name):
    """--universe liquid (default): layers/universe/liquidity_v1 with its defaults; all: every ticker."""
    return dict(UNIVERSE_DEFAULTS) if name == "liquid" else None


def add_safeguard_args(ap):
    ap.add_argument("--universe", choices=("liquid", "all"), default="liquid",
                    help="liquid: 60-day median dollar volume >= $20M and close >= $5 on the activation day")
    ap.add_argument("--final-evaluation", action="store_true",
                    help="allow the locked test split (used once per analysis)")
    ap.add_argument("--splits", default=str(SPLITS_PATH))
    ap.add_argument("--registry", default=str(REGISTRY_PATH))
    ap.add_argument("--notes", default="")


if __name__ == "__main__":
    main()
