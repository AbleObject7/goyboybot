"""Swing pivots (research spec 6.1).

Swing high on bar s: high_s is strictly greater than each of the ``window`` highs
before it and >= each of the ``window`` highs after it. Swing low: the mirror.
Usable from the close of bar s + window (confirmation lag), never earlier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from layers.common.indicators import atr as atr_fn

COLUMNS = ["pivot_date", "usable_date", "type", "price", "atr", "pivot_idx", "usable_idx"]


def find_pivots(bars: pd.DataFrame, window: int = 3, atr_period: int = 14, atr_values=None) -> pd.DataFrame:
    """Pivot table for one ticker: pivot_date, usable_date, type, price, atr (on the pivot bar),
    and the bar positions pivot_idx / usable_idx. Sorted by usable_date, then type, then pivot_date."""
    h = bars["high"].to_numpy(dtype=float)
    l = bars["low"].to_numpy(dtype=float)
    a = (atr_fn(bars, atr_period) if atr_values is None else atr_values).to_numpy(dtype=float)
    n, w = len(h), window
    rows = []
    for s in range(w, n - w):
        for kind, x in (("high", h), ("low", l)):
            before, after = x[s - w:s], x[s + 1:s + w + 1]
            if kind == "high":
                ok = x[s] > before.max() and x[s] >= after.max()
            else:
                ok = x[s] < before.min() and x[s] <= after.min()
            if ok:
                rows.append((bars.index[s], bars.index[s + w], kind, float(x[s]), float(a[s]), s, s + w))
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.sort_values(["usable_idx", "type", "pivot_idx"], kind="mergesort").reset_index(drop=True)
