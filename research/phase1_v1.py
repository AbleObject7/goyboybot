"""Phase 1: does a simple rule strategy work? (research spec 6.5-6.6, Gate 2)

Pipeline, per ticker: bars -> zones -> real and placebo events -> signals (S1/S2 x E1/E2)
-> each signal simulated once with Gowtham's trade simulator (fills and exits don't depend on size).

Controls:
  - matched random entries: for every trade, `n_random` market entries on the same ticker, drawn
    without replacement, with the same stop and target distances (1 and 2 ATR_a), 5-session hold and
    costs. Seeded by the trade's signal ID, so reproducible. Where the entry days come from
    (`random_mode`):
      "period" (beta default): anywhere in the test period, more than `random_window` sessions from
          the trade's entry day;
      "spec": within +-`random_window` sessions (the research spec's wording). Biased: randoms
          before the trade share the path the signal was conditioned on (on pure noise S1/E1 shows
          about +0.3% and S2/E1 about -0.8%, CIs far from 0);
      "forward": the `random_window` sessions after the trade. Less biased, but it absorbs part of a
          real level's effect and gave a false pass on noise.
    Evidence: engine/DEVLOG.md, "Finding: the spec's random control is biased".
  - placebo strategy: the same setups run on placebo-zone events.

Edge of a trade = its net return - the mean net return of its matched random entries (trades with
no complete random entry are dropped and counted). Mean edge with a block bootstrap CI over
20-session blocks of the signal date (as in Phase 0).

Gate 2 (FROZEN criteria, spec 6.5), for one strategy, on one period:
  - mean edge > 0 with CI lower bound > 0 at 5 bps;
  - mean edge >= 0 at 10 bps;
  - the real strategy's mean edge beats the placebo strategy's (point estimates, 5 bps);
  - all of this in development and in validation (two separate runs).
Positive returns alone are never enough (long-only drift).

Primary strategy (beta default, the user's to confirm before real data): S1+S2 with E1. The other
five variants are reported as secondary; looking at six and picking the best would be data mining.

Portfolio (spec 6.6): every strategy also runs through the $10k / K = 6 portfolio with random
selection among same-day signals, `n_seeds` seeds (200 by default): the baseline for Phase 2.

Command line:
    python -m research.phase1_v1 --bars data/bars --start 2005-01-01 --end 2017-12-31 --out runs/phase1_dev
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from layers.setups.setups_v1 import make_signals
from layers.universe.liquidity_v1 import filter_events, universe_mask
from research.phase0_v1 import add_safeguard_args, iter_tickers, run_ticker, universe_arg
from research.portfolio_v1 import random_k
from research.safeguards import guarded, tracked_run
from engine.ticker_folder import load_bars

_ts_path = Path(__file__).resolve().parents[1] / "trade-simulator" / "trade_simulator.py"
_spec = importlib.util.spec_from_file_location("trade_simulator", _ts_path)
ts = sys.modules.get("trade_simulator") or importlib.util.module_from_spec(_spec)
if "trade_simulator" not in sys.modules:
    sys.modules["trade_simulator"] = ts
    _spec.loader.exec_module(ts)

DEFAULTS = {"costs": (2, 5, 10, 20), "gate_cost": 5, "gate_cost_hi": 10, "n_random": 10, "random_window": 10,
            "random_mode": "period",
            "block_sessions": 20, "n_boot": 2000, "seed": 0, "ci": 0.95, "n_seeds": 200,
            "primary": "S1+S2/E1", "portfolio": {},
            "universe": None}   # None: every ticker; a dict: layers/universe/liquidity_v1 params

STRATEGIES = {
    "S1+S2/E1": (("S1", "S2"), "E1"), "S1+S2/E2": (("S1", "S2"), "E2"),
    "S1/E1": (("S1",), "E1"), "S1/E2": (("S1",), "E2"),
    "S2/E1": (("S2",), "E1"), "S2/E2": (("S2",), "E2"),
}

TRADE_COLS = ["filled", "entry_date", "entry_price", "exit_date", "exit_price", "exit_reason", "r_multiple",
              "busy_until"]


def net_return(entry, exit_, cost_bps):
    c = cost_bps / 1e4
    return np.asarray(exit_, float) * (1 - c) / (np.asarray(entry, float) * (1 + c)) - 1


# --------------------------------------------------------------------------- #
# Signals -> trades
# --------------------------------------------------------------------------- #
def _simulate(bars, idx, o):
    """o: dict with the Order fields. Simulates on the slice the order can reach (same result, faster)."""
    i = idx[pd.Timestamp(o["signal_date"])]
    n = int(o.get("valid_days") or 1) if o["order_type"] != "market_open" else 1
    sl = bars.iloc[i: i + n + int(o["max_hold"]) + 1]
    order = ts.Order(signal_date=sl.index[0], order_type=o["order_type"], stop_distance=float(o["stop_distance"]),
                     target_distance=float(o["target_distance"]),
                     order_price=None if o["order_type"] == "market_open" else float(o["order_price"]),
                     valid_days=n, max_hold=int(o["max_hold"]), cost_bps=0.0)
    r = ts.simulate_trade(sl, order, validate=False)
    if r.filled and r.exit_reason != ts.INCOMPLETE:
        busy = r.exit_date
    elif r.exit_reason == ts.NOT_FILLED:
        busy = bars.index[i + n]
    else:
        busy = pd.NaT
    return {"filled": r.filled, "entry_date": r.entry_date if r.filled else pd.NaT, "entry_price": r.entry_price,
            "exit_date": r.exit_date if r.exit_date is not None else pd.NaT, "exit_price": r.exit_price,
            "exit_reason": r.exit_reason, "r_multiple": r.r_multiple, "busy_until": busy}


def simulate_signals(bars: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    """One ticker's signals -> the signal rows plus trade outcomes (gross prices; costs applied later)."""
    if signals.empty:
        return signals.assign(**{c: pd.Series(dtype=object) for c in TRADE_COLS})
    idx = {pd.Timestamp(d): i for i, d in enumerate(bars.index)}
    rows = [_simulate(bars, idx, o) for o in signals.to_dict("records")]
    out = pd.concat([signals.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    for c in ("entry_date", "exit_date", "busy_until"):
        out[c] = pd.to_datetime(out[c])
    return out


def one_per_ticker(trades: pd.DataFrame) -> pd.DataFrame:
    """Spec 6.5: one position per ticker; a signal while the previous trade (or its resting order)
    is still live is ignored. A signal on the exit day is allowed (the position closed during the day)."""
    keep = []
    for _, g in trades.sort_values(["ticker", "signal_date", "signal_id"]).groupby("ticker", sort=False):
        busy = None
        for i, r in g.iterrows():
            if busy is not None and (pd.isna(busy) or r["signal_date"] < busy):
                continue
            keep.append(i)
            busy = r["busy_until"]
    return trades.loc[sorted(keep)]


def _seed_for(seed, sid):
    return int.from_bytes(hashlib.sha256(f"{seed}|{sid}".encode()).digest()[:8], "little")


def matched_random(bars: pd.DataFrame, trades: pd.DataFrame, params=None) -> pd.DataFrame:
    """Matched random market entries for every filled trade of one ticker (complete ones only)."""
    p = {**DEFAULTS, **(params or {})}
    mode = p["random_mode"]
    if mode not in ("forward", "spec", "period"):
        raise ValueError(f"random_mode must be 'forward', 'spec' or 'period', got {mode!r}")
    idx = {pd.Timestamp(d): i for i, d in enumerate(bars.index)}
    lo_period = 1
    if p.get("random_start") is not None:
        lo_period = max(1, int(np.searchsorted(bars.index.to_numpy(), np.datetime64(pd.Timestamp(p["random_start"])))))
    rows = []
    for t in trades[trades["filled"].astype(bool)].to_dict("records"):
        e = idx[pd.Timestamp(t["entry_date"])]
        w = p["random_window"]
        if mode == "forward":
            cands = list(range(e + 1, min(len(bars) - 1, e + w) + 1))
        elif mode == "spec":
            cands = [j for j in range(max(1, e - w), min(len(bars) - 1, e + w) + 1) if j != e]
        else:   # anywhere on the ticker within the period, at least w sessions away from the trade
            cands = [j for j in range(lo_period, len(bars)) if abs(j - e) > w]
        rng = np.random.default_rng(_seed_for(p["seed"], t["signal_id"]))
        pick = sorted(rng.choice(cands, size=min(p["n_random"], len(cands)), replace=False)) if cands else []
        for j in pick:
            o = {"signal_date": bars.index[j - 1], "order_type": "market_open", "order_price": None, "valid_days": 1,
                 "stop_distance": t["stop_distance"], "target_distance": t["target_distance"],
                 "max_hold": t["max_hold"]}
            r = _simulate(bars, idx, o)
            if r["filled"] and r["exit_reason"] != ts.INCOMPLETE:
                rows.append({"parent": t["signal_id"], "ticker": t["ticker"], **o, **r})
    cols = ["parent", "ticker", "signal_date", "order_type", "order_price", "valid_days", "stop_distance",
            "target_distance", "max_hold"] + TRADE_COLS
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def block_ci(values, blocks, n_boot=2000, seed=0, ci=0.95):
    """Mean and percentile CI of `values`, resampling whole blocks with replacement."""
    values, blocks = np.asarray(values, float), np.asarray(blocks)
    if len(values) == 0:
        return math.nan, math.nan, math.nan
    ub, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(ub))
    cnts = np.bincount(inv, minlength=len(ub)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ub), size=(n_boot, len(ub)))
    mult = np.stack([np.bincount(r, minlength=len(ub)) for r in draws]).astype(float)
    boots = (mult @ sums) / (mult @ cnts)
    a = (1 - ci) / 2
    lo, hi = np.quantile(boots, [a, 1 - a])
    return float(values.mean()), float(lo), float(hi)


def edges_at(trades, randoms, cost):
    """Per-trade edge at `cost` bps: net return - mean net return of its matched random entries."""
    if trades.empty or randoms.empty:
        return pd.Series(dtype=float)
    rn = randoms.assign(net=net_return(randoms["entry_price"], randoms["exit_price"], cost))
    base = rn.groupby("parent")["net"].mean()
    t = trades.set_index("signal_id")
    t = t[t.index.isin(base.index)]
    return pd.Series(net_return(t["entry_price"], t["exit_price"], cost) - base.loc[t.index].to_numpy(),
                     index=t.index)


def gate2(s: dict, gate_cost=5, hi_cost=10) -> dict:
    m5, lo5, _ = s["edge"][gate_cost]
    m10 = s["edge"][hi_cost][0]
    pl = s["placebo_edge"].get(gate_cost)
    checks = {"edge_ci_above_0_at_5bps": bool(m5 > 0 and lo5 > 0),
              "edge_non_negative_at_10bps": bool(m10 >= 0),
              "beats_placebo_strategy": bool(pl is not None and not math.isnan(pl) and m5 > pl)}
    return {**checks, "passes": all(checks.values())}


def _summary(trades, randoms, cal_pos, p):
    complete = trades[trades["filled"].astype(bool) & (trades["exit_reason"] != ts.INCOMPLETE)]
    out = {"n_signals": len(trades), "n_trades": len(complete),
           "n_unfilled": int((trades["exit_reason"] == ts.NOT_FILLED).sum()),
           "n_incomplete": int((trades["exit_reason"] == ts.INCOMPLETE).sum()),
           "n_random": int(randoms["parent"].isin(complete["signal_id"]).sum()) if len(randoms) else 0,
           "exit_reasons": complete["exit_reason"].value_counts().to_dict(),
           "mean_r": float(complete["r_multiple"].mean()) if len(complete) else math.nan,
           "edge": {}, "mean_net": {}}
    blocks_of = lambda sids: np.array([cal_pos[pd.Timestamp(d)] // p["block_sessions"] for d in
                                       complete.set_index("signal_id").loc[sids, "signal_date"]], int)
    for c in p["costs"]:
        e = edges_at(complete, randoms, c)
        out["edge"][c] = block_ci(e.to_numpy(), blocks_of(e.index), p["n_boot"], p["seed"], p["ci"]) \
            if len(e) else (math.nan, math.nan, math.nan)
        out["mean_net"][c] = float(net_return(complete["entry_price"], complete["exit_price"], c).mean()) \
            if len(complete) else math.nan
        if c == p["gate_cost"]:
            out["n_with_random"] = len(e)
            out["win_rate"] = float((net_return(complete["entry_price"], complete["exit_price"], c) > 0).mean()) \
                if len(complete) else math.nan
    return out


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def _tables_job(job):
    """One ticker: real and placebo signals simulated, plus their matched random entries."""
    tkr, g, mask, p, setup_params = job
    real_ev, plac_ev = run_ticker(g, tkr)
    real_ev, plac_ev = filter_events(real_ev, mask), filter_events(plac_ev, mask)
    out = {}
    for kind, ev in (("real", real_ev), ("placebo", plac_ev)):
        sigs = make_signals(g, ev, setup_params)
        if kind == "placebo":
            sigs = sigs.assign(signal_id="P:" + sigs["signal_id"].astype(str))
        tr = simulate_signals(g, sigs)
        out[f"trades_{kind}"] = tr
        out[f"random_{kind}"] = matched_random(g, tr, p)
    return out


def build_tables(bars_df, params=None, setup_params=None):
    """All tickers: real and placebo signals simulated, plus matched random entries for every
    filled trade. Returns dict of DataFrames and the calendar. `params["workers"]` > 1 runs tickers
    in parallel processes (same result, same order); tickers never in the universe are skipped
    (they could contribute no event)."""
    p = {**DEFAULTS, **(params or {})}
    out = {k: [] for k in ("trades_real", "trades_placebo", "random_real", "random_placebo")}
    mask = universe_mask(bars_df, p["universe"]) if p["universe"] else None
    liquid = None if mask is None else {t for (t, _), ok in mask.items() if ok}

    def jobs():
        for tkr, g in iter_tickers(bars_df):
            if liquid is not None and tkr not in liquid:
                continue
            yield tkr, g, mask, p, setup_params

    if p.get("workers", 1) > 1:
        from concurrent.futures import ProcessPoolExecutor
        by_t = {}                                        # send each worker only its ticker's mask
        for (t, d), ok in (mask or {}).items():
            by_t.setdefault(t, {})[(t, d)] = ok
        js = ((t, g, None if mask is None else by_t.get(t, {}), p_, sp) for t, g, _, p_, sp in jobs())
        with ProcessPoolExecutor(p["workers"]) as ex:
            results = list(ex.map(_tables_job, js, chunksize=4))
    else:
        results = [_tables_job(j) for j in jobs()]
    for r in results:
        for k, v in r.items():
            out[k].append(v)
    tables = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in out.items()}
    cal = [pd.Timestamp(d) for d in sorted(pd.to_datetime(bars_df["date"]).unique())]
    return tables, cal


def _strategy_trades(trades, setups, entry):
    t = trades[trades["setup"].isin(setups) & (trades["entry_variant"] == entry)]
    return t


def run_phase1(bars: pd.DataFrame, start, end, params=None, sectors=None, setup_params=None):
    """Phase 1 on one period. Returns (report, tables)."""
    p = {**DEFAULTS, **(params or {}), "random_start": str(pd.Timestamp(start).date())}
    bars = bars[pd.to_datetime(bars["date"]) <= pd.Timestamp(end)]       # never use data after the period
    tables, cal = build_tables(bars, p, setup_params)
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    for k in ("trades_real", "trades_placebo"):
        t = tables[k]
        tables[k] = t[(t["signal_date"] >= lo) & (t["signal_date"] <= hi)].reset_index(drop=True)
    cal_pos = {d: i for i, d in enumerate(cal)}
    closes = bars.assign(date=pd.to_datetime(bars["date"])).pivot(index="date", columns="ticker", values="close")
    period_cal = [d for d in cal if lo <= d <= hi]

    rep = {"period": {"start": str(lo.date()), "end": str(hi.date())}, "primary": p["primary"],
           "params": {k: v for k, v in p.items()}, "strategies": {}}
    for name, (setups, entry) in STRATEGIES.items():
        real = one_per_ticker(_strategy_trades(tables["trades_real"], setups, entry))
        plac = one_per_ticker(_strategy_trades(tables["trades_placebo"], setups, entry))
        s = _summary(real, tables["random_real"], cal_pos, p)
        ps = _summary(plac, tables["random_placebo"], cal_pos, p)
        s["placebo_edge"] = {c: ps["edge"][c][0] for c in p["costs"]}
        s["placebo_n_trades"] = ps["n_trades"]
        s["gate2"] = gate2(s, p["gate_cost"], p["gate_cost_hi"])
        all_sig = _strategy_trades(tables["trades_real"], setups, entry)
        rk = random_k(all_sig.assign(ev_r=None), closes, period_cal,
                      {**p["portfolio"], "cost_bps": p["gate_cost"]}, n_seeds=p["n_seeds"], seed=p["seed"],
                      sectors=sectors)
        s["portfolio"] = {"random_k": rk, "sector_cap_applied": sectors is not None,
                          "summary": {k: _dist(v) for k, v in rk.items()}}
        rep["strategies"][name] = s
    rep["gate2_primary"] = rep["strategies"][p["primary"]]["gate2"]
    return rep, tables


def _dist(v):
    a = np.asarray(v, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"median": math.nan, "p05": math.nan, "p95": math.nan}
    return {"median": float(np.median(a)), "p05": float(np.quantile(a, 0.05)), "p95": float(np.quantile(a, 0.95))}


def format_report(rep: dict) -> str:
    pc = lambda x: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:+.3f}%"
    lines = [f"Phase 1: rule strategies vs matched random entries ({rep['period']['start']} to {rep['period']['end']})",
             f"  primary strategy (Gate 2): {rep['primary']}"]
    for name, s in rep["strategies"].items():
        g = s["gate2"]
        lines.append(f"  [{name}] trades {s['n_trades']} (unfilled {s['n_unfilled']}, incomplete {s['n_incomplete']}), "
                     f"randoms {s['n_random']}, placebo trades {s['placebo_n_trades']}, mean R {s['mean_r']:.3f}")
        lines.append("      edge vs random: " + ", ".join(
            f"{c} bps {pc(m)} [{pc(lo)}, {pc(hi)}]" for c, (m, lo, hi) in s["edge"].items()))
        lines.append("      placebo strategy edge: " + ", ".join(f"{c} bps {pc(v)}" for c, v in s["placebo_edge"].items()))
        lines.append("      mean net return per trade: " + ", ".join(f"{c} bps {pc(v)}" for c, v in s["mean_net"].items()))
        ps = s["portfolio"]["summary"]
        lines.append(f"      portfolio, random-K x {len(s['portfolio']['random_k']['total_return'])}: "
                     f"return median {pc(ps['total_return']['median'])} [{pc(ps['total_return']['p05'])}, "
                     f"{pc(ps['total_return']['p95'])}], max DD median {pc(ps['max_drawdown']['median'])}, "
                     f"Sharpe median {ps['sharpe']['median']:.2f}, slot use {ps['slot_utilization']['median']:.2f}, "
                     f"skipped (no slot) median {ps['skipped_no_slot']['median']:.0f}"
                     + ("" if s["portfolio"]["sector_cap_applied"] else "  [no sector data: cap not applied]"))
        lines.append(f"      GATE 2 checks: " + ", ".join(f"{k} {'ok' if v else 'NO'}" for k, v in g.items()
                                                       if k != "passes")
                     + f" -> {'PASS' if g['passes'] else 'FAIL'}" + ("   <== PRIMARY" if name == rep["primary"] else ""))
    lines.append("  Gate 2 must pass in development AND validation (two runs).")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m research.phase1_v1")
    ap.add_argument("--bars", required=True)
    ap.add_argument("--start", required=True, help="first signal date analysed")
    ap.add_argument("--end", required=True, help="last signal date analysed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sectors", help="optional CSV/Parquet with ticker,sector columns")
    ap.add_argument("--n-boot", type=int, default=DEFAULTS["n_boot"])
    ap.add_argument("--n-seeds", type=int, default=DEFAULTS["n_seeds"])
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (same result)")
    add_safeguard_args(ap)
    a = ap.parse_args(argv)
    sectors = None
    if a.sectors:
        sd = pd.read_csv(a.sectors) if a.sectors.endswith(".csv") else pd.read_parquet(a.sectors)
        sectors = dict(zip(sd["ticker"], sd["sector"]))
    params = {**DEFAULTS, "n_boot": a.n_boot, "n_seeds": a.n_seeds, "universe": universe_arg(a.universe),
              "workers": a.workers}
    split, rec = guarded("phase1", a.bars, a.start, a.end, params, a.final_evaluation, a.splits, a.registry,
                         a.notes)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    with tracked_run(a.registry, {**rec, "out": str(out), "sectors": a.sectors}) as rec:
        rep, tables = run_phase1(load_bars(a.bars), a.start, a.end, params, sectors=sectors)
        rep["split"], rep["run_id"] = split, rec.setdefault("run_id", uuid.uuid4().hex[:12])
        for k, v in tables.items():
            v.to_parquet(out / f"{k}.parquet")
        (out / "report.json").write_text(json.dumps(rep, indent=2, default=str, sort_keys=True))
        text = format_report(rep)
        (out / "report.txt").write_text(text, encoding="utf-8")
        rec["headline"] = {k: {"edge_5bps": s["edge"][p_cost][0], "gate2": s["gate2"]["passes"]}
                           for k, s in rep["strategies"].items() for p_cost in [params["gate_cost"]]}
    print(text)
    return rep


if __name__ == "__main__":
    main()
