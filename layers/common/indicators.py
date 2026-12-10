"""Shared indicators. Causal: the value on bar t uses bars up to t only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(bars: pd.DataFrame) -> pd.Series:
    """max(high - low, |high - prev close|, |low - prev close|); first bar: high - low."""
    h, l, c = (bars[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    tr = h - l
    if len(c) > 1:
        pc = c[:-1]
        tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - pc), np.abs(l[1:] - pc)])
    return pd.Series(tr, index=bars.index, name="tr")


def atr(bars: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder ATR: first value on bar ``period`` = mean of the first ``period`` TRs,
    then ATR_t = ((period - 1) * ATR_{t-1} + TR_t) / period. NaN before that."""
    tr = true_range(bars).to_numpy()
    out = np.full(len(tr), np.nan)
    if len(tr) >= period:
        out[period - 1] = tr[:period].mean()
        for i in range(period, len(tr)):
            out[i] = ((period - 1) * out[i - 1] + tr[i]) / period
    return pd.Series(out, index=bars.index, name="atr")
