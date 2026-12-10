"""Synthetic prices with planted support/resistance, for testing the Phase 0 pipeline.

A random walk in log price with hidden horizontal levels. When a day's move would cross a level,
with probability ``bounce_prob`` it bounces instead: the bar's wick touches the level and the close
ends back on the same side. bounce_prob = 0 is a plain random walk (no signal).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def sticky_bars(n_days=1500, bounce_prob=0.8, seed=0, ticker="SYN", spacing=0.06, sigma=0.015,
                start="2010-01-04") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    offset = rng.uniform(0, spacing)
    x = math.log(100.0)
    dates = pd.bdate_range(start, periods=n_days)
    rows = []
    for d in dates:
        o_x = x + rng.normal(0, sigma * 0.2)
        x_new = o_x + rng.normal(0, sigma)
        wick_to = None
        lo_lvl = math.floor((min(o_x, x_new) - offset) / spacing)
        hi_lvl = math.floor((max(o_x, x_new) - offset) / spacing)
        if hi_lvl > lo_lvl and rng.random() < bounce_prob:          # the move crosses a level
            if x_new < o_x:   # falling: support holds at the highest level crossed
                lvl = offset + hi_lvl * spacing
                x_new = lvl + abs(rng.normal(0, sigma * 0.5))
            else:             # rising: resistance holds at the lowest level crossed
                lvl = offset + (lo_lvl + 1) * spacing
                x_new = lvl - abs(rng.normal(0, sigma * 0.5))
            wick_to = lvl
        o, c = math.exp(o_x), math.exp(x_new)
        h = max(o, c) * math.exp(abs(rng.normal(0, sigma * 0.3)))
        l = min(o, c) * math.exp(-abs(rng.normal(0, sigma * 0.3)))
        if wick_to is not None:
            h, l = max(h, math.exp(wick_to)), min(l, math.exp(wick_to))
        rows.append((ticker, d, o, h, l, c, 1e6, c))
        x = x_new
    return pd.DataFrame(rows, columns=["ticker", "date", "open", "high", "low", "close", "volume", "close_tr"])


def sticky_universe(n_tickers=12, **kw) -> pd.DataFrame:
    seed = kw.pop("seed", 0)
    return pd.concat([sticky_bars(ticker=f"S{k:02d}", seed=seed * 1000 + k, **kw) for k in range(n_tickers)],
                     ignore_index=True)
