"""Portfolio simulator (research spec 6.6, component 11).

Works on trades simulated once per signal (their fills and exits don't depend on position size),
so 200 random-K seeds only rerun this cheap selection loop.

Each trading day t:
  1. fills at t's open: selected orders whose entry_date is t become positions
     (shares sized with the equity at the decision close; buys that don't fit in cash are rejected);
  2. exits during t: positions whose exit_date is t are sold at their exit price;
     resting orders whose last live day is t without a fill are cancelled;
  3. mark to market at t's close (last known close for a ticker without a bar);
  4. decide at t's close: free slots = K - open positions - pending orders. Today's signals are
     ordered (random, or by EV_R with EV_R > 0 only) and fill free slots, skipping tickers that
     already have a position or order and sectors at their cap. Empty slots are never filled
     just because they are empty: in EV mode a signal with EV_R <= 0 is never taken.

Sizing: shares = risk x equity / stop distance, capped so notional <= equity / K. Fractional shares.
Costs: cost_bps per side, paid in cash (buy at entry x (1 + c), sell at exit x (1 - c)).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

DEFAULTS = {"start_equity": 10_000.0, "k": 6, "sector_cap": 2, "risk": 0.01, "cost_bps": 5.0,
            "select": "random"}


def _ts(x):
    return None if x is None or pd.isna(x) else pd.Timestamp(x)


def simulate_portfolio(trades: pd.DataFrame, closes: pd.DataFrame, calendar, params=None, sectors=None,
                       rng=None) -> dict:
    """trades: one row per signal (signal_id, ticker, signal_date, filled, entry_date, entry_price,
    exit_date, exit_price, stop_distance, busy_until, optional ev_r). closes: date x ticker."""
    p = {**DEFAULTS, **(params or {})}
    rng = rng if rng is not None else np.random.default_rng(0)
    c = p["cost_bps"] / 1e4
    cal = [pd.Timestamp(d) for d in calendar]
    pos_of = {d: i for i, d in enumerate(cal)}
    px = closes.reindex(pd.DatetimeIndex(cal)).ffill()
    col = {t: j for j, t in enumerate(px.columns)}
    pxv = px.to_numpy(float)
    cap = p["sector_cap"] if sectors is not None else None

    by_day: dict[int, list] = {}
    for r in trades.to_dict("records"):
        d = pos_of.get(pd.Timestamp(r["signal_date"]))
        if d is not None:
            by_day.setdefault(d, []).append(r)
    for d in by_day:
        by_day[d].sort(key=lambda r: r["signal_id"])  # fixed base order, then shuffled / ranked

    cash = float(p["start_equity"])
    pending = {}    # ticker -> (trade, equity at decision)
    open_ = {}      # ticker -> dict(trade, shares)
    equity = np.empty(len(cal))
    taken, n_trades = [], 0
    skipped = {"skipped_no_slot": 0, "skipped_ticker_busy": 0, "skipped_sector": 0, "rejected_cash": 0,
               "skipped_non_positive_ev": 0}
    used_slots = 0

    for t, day in enumerate(cal):
        # 1. fills at the open
        for tk in sorted(pending):
            tr, eq = pending[tk]
            if tr["filled"] and _ts(tr["entry_date"]) == day:
                del pending[tk]
                ep = float(tr["entry_price"])
                shares = min(p["risk"] * eq / float(tr["stop_distance"]), (eq / p["k"]) / ep)
                cost = shares * ep * (1 + c)
                if cost > cash + 1e-9:
                    skipped["rejected_cash"] += 1
                    continue
                cash -= cost
                open_[tk] = {"trade": tr, "shares": shares}
                n_trades += 1
        # 2. exits and cancellations
        for tk in sorted(open_):
            tr = open_[tk]["trade"]
            if _ts(tr["exit_date"]) == day:
                cash += open_[tk]["shares"] * float(tr["exit_price"]) * (1 - c)
                del open_[tk]
        for tk in sorted(pending):
            tr, _ = pending[tk]
            if not tr["filled"] and _ts(tr["busy_until"]) == day:
                del pending[tk]
        # 3. mark to market
        eq = cash + sum(o["shares"] * pxv[t, col[tk]] for tk, o in open_.items())
        equity[t] = eq
        used_slots += len(open_)
        # 4. decisions at the close
        today = by_day.get(t, [])
        if today:
            if p["select"] == "ev":
                order = sorted(today, key=lambda r: (-(r["ev_r"] if r["ev_r"] is not None else -math.inf),
                                                     r["signal_id"]))
            else:
                order = [today[i] for i in rng.permutation(len(today))]
            for r in order:
                tk = r["ticker"]
                if p["select"] == "ev" and not (r["ev_r"] is not None and r["ev_r"] > 0):
                    skipped["skipped_non_positive_ev"] += 1
                    continue
                if tk in open_ or tk in pending:
                    skipped["skipped_ticker_busy"] += 1
                    continue
                if len(open_) + len(pending) >= p["k"]:
                    skipped["skipped_no_slot"] += 1
                    continue
                if cap is not None:
                    sec = sectors.get(tk)
                    n_sec = sum(1 for x in list(open_) + list(pending) if sectors.get(x) == sec)
                    if sec is not None and n_sec >= cap:
                        skipped["skipped_sector"] += 1
                        continue
                pending[tk] = (r, eq)
                taken.append(r["signal_id"])

    eq_s = pd.Series(equity, index=pd.DatetimeIndex(cal), name="equity")
    stats = portfolio_stats(eq_s, p["start_equity"])
    stats.update({"trades": n_trades, "slot_utilization": used_slots / (len(cal) * p["k"]) if len(cal) else 0.0,
                  **skipped})
    return {"equity": eq_s, "stats": stats, "taken": taken}


def portfolio_stats(equity: pd.Series, start_equity: float) -> dict:
    e = equity.to_numpy(float)
    if len(e) == 0:
        return {"total_return": 0.0, "cagr": 0.0, "max_drawdown": 0.0, "sharpe": math.nan}
    rets = np.diff(np.concatenate([[start_equity], e])) / np.concatenate([[start_equity], e[:-1]])
    peak = np.maximum.accumulate(np.concatenate([[start_equity], e]))
    dd = (np.concatenate([[start_equity], e]) / peak - 1).min()
    sd = rets.std(ddof=1) if len(rets) > 1 else 0.0
    return {"total_return": float(e[-1] / start_equity - 1),
            "cagr": float((e[-1] / start_equity) ** (252 / len(e)) - 1),
            "max_drawdown": float(dd),
            "sharpe": float(rets.mean() / sd * math.sqrt(252)) if sd > 0 else math.nan}


def random_k(trades, closes, calendar, params=None, n_seeds=200, seed=0, sectors=None) -> dict:
    """Distribution of portfolio stats over `n_seeds` random selections among same-day signals."""
    out: dict[str, list] = {}
    for s in range(n_seeds):
        r = simulate_portfolio(trades, closes, calendar, {**(params or {}), "select": "random"}, sectors,
                               rng=np.random.default_rng([seed, s]))
        for k, v in r["stats"].items():
            out.setdefault(k, []).append(v)
    return out


def percentile_of(value: float, dist) -> float:
    """Share of the distribution strictly below `value` (ties count half)."""
    d = np.asarray(dist, float)
    return float(((d < value).sum() + 0.5 * (d == value).sum()) / len(d)) if len(d) else math.nan
