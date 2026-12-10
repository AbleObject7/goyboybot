"""Point-in-time liquidity universe, v1 (user decision 2026-12-03: a liquidity filter, because the
data has no S&P 500 membership).

A ticker is in the universe on day t if, as of t's close (data up to t only, so no look-ahead):
  - the median dollar volume (close x volume) of its last `window` sessions is >= min_dollar_volume;
  - its close is >= min_price;
  - it isn't in `exclude` (SPY is the benchmark, not a stock).
A missing volume counts as 0. Fewer than `window` sessions of history: not in the universe.

Research and the engine apply it the same way: an event counts only if its ticker is in the
universe on the event's activation day.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

DEFAULTS = {"window": 60, "min_dollar_volume": 20e6, "min_price": 5.0, "exclude": ("SPY",)}


def eligible(close, volume, ticker, params=None) -> np.ndarray:
    """Eligibility of one ticker's bars (oldest first), one bool per bar."""
    p = {**DEFAULTS, **(params or {})}
    close = np.asarray(close, dtype=float)
    dv = close * np.nan_to_num(np.asarray(volume, dtype=float), nan=0.0)
    out = np.zeros(len(close), dtype=bool)
    w = int(p["window"])
    if ticker.upper() in {x.upper() for x in p["exclude"]} or len(close) < w:
        return out
    med = np.median(np.lib.stride_tricks.sliding_window_view(dv, w), axis=1)
    out[w - 1:] = (med >= p["min_dollar_volume"]) & (close[w - 1:] >= p["min_price"])
    return out


class LiquidityTracker:
    """Streaming form of `eligible` for the engine: one bar at a time, same answers."""

    def __init__(self, ticker, params=None):
        self.p = {**DEFAULTS, **(params or {})}
        self.excluded = ticker.upper() in {x.upper() for x in self.p["exclude"]}
        self.dv = deque(maxlen=int(self.p["window"]))

    def update(self, close, volume) -> bool:
        v = 0.0 if volume is None or np.isnan(volume) else float(volume)
        self.dv.append(float(close) * v)
        if self.excluded or len(self.dv) < self.dv.maxlen:
            return False
        return bool(np.median(np.fromiter(self.dv, float)) >= self.p["min_dollar_volume"]
                    and close >= self.p["min_price"])

    def prime(self, closes, volumes) -> np.ndarray:
        """Feed history in one go; returns its eligibility (equal to calling update per bar)."""
        return np.array([self.update(c, v) for c, v in zip(closes, volumes)], dtype=bool)


def universe_mask(bars_df: pd.DataFrame, params=None) -> dict:
    """{(ticker, Timestamp date): bool} for every bar of a long bars table."""
    out = {}
    for t, g in bars_df.sort_values(["ticker", "date"]).groupby("ticker", sort=True):
        e = eligible(g["close"].to_numpy(), g["volume"].to_numpy(), t, params)
        out.update(zip(zip([t] * len(g), pd.to_datetime(g["date"])), e))
    return out


def filter_events(events: pd.DataFrame, mask) -> pd.DataFrame:
    """Events whose ticker is in the universe on the activation day (all of them if mask is None)."""
    if mask is None or events.empty:
        return events
    keep = [bool(mask.get((t, pd.Timestamp(d)), False)) for t, d in zip(events["ticker"], events["activation_date"])]
    return events[keep].reset_index(drop=True)
