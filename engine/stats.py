"""Run statistics (definitions in ENGINE_SPEC M4)."""
from __future__ import annotations

import math

import numpy as np


def compute(equity: list[float], starting_cash: float, trades: list[dict],
            exposed_days: int | None = None) -> dict:
    eq = np.asarray(equity, dtype=float)
    days = len(eq)
    out = {"total_return": math.nan, "cagr": math.nan, "max_drawdown": math.nan, "sharpe": math.nan,
           "trades": len(trades), "win_rate": math.nan, "avg_r": math.nan, "exposure": math.nan}
    if days:
        out["total_return"] = float(eq[-1] / starting_cash - 1)
        out["cagr"] = float((eq[-1] / starting_cash) ** (252 / days) - 1) if eq[-1] > 0 else -1.0
        peak = np.maximum.accumulate(np.concatenate([[starting_cash], eq]))
        out["max_drawdown"] = float((np.concatenate([[starting_cash], eq]) / peak - 1).min())
        rets = np.diff(np.concatenate([[starting_cash], eq])) / np.concatenate([[starting_cash], eq[:-1]])
        sd = rets.std(ddof=1) if len(rets) > 1 else 0.0
        out["sharpe"] = float(rets.mean() / sd * math.sqrt(252)) if sd > 0 else math.nan
        if exposed_days is not None:
            out["exposure"] = exposed_days / days
    if trades:
        out["win_rate"] = sum(t["pnl"] > 0 for t in trades) / len(trades)
        rs = [t["r_multiple"] for t in trades if not math.isnan(t["r_multiple"])]
        out["avg_r"] = float(np.mean(rs)) if rs else math.nan
    return out
