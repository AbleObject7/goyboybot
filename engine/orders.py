"""Order types a strategy can submit (README section 7.1).

These are plain requests. The broker decides when and at what price they fill.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Union

SIDES = ("buy", "sell")


def _check_common(ticker, side, qty):
    if not isinstance(ticker, str) or not ticker:
        raise ValueError("ticker must be a non-empty string")
    if side not in SIDES:
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    if not (isinstance(qty, (int, float)) and math.isfinite(qty) and qty > 0):
        raise ValueError("qty must be a positive number")


def _check_price(name, value):
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive number")


def _check_tif(tif):
    if not (isinstance(tif, int) and not isinstance(tif, bool) and tif >= 1):
        raise ValueError("tif_days must be an integer >= 1")


@dataclass(frozen=True)
class MarketOrder:
    """Fills at the next session's open, or expires if the ticker has no bar then."""
    ticker: str
    side: str
    qty: float

    def __post_init__(self):
        _check_common(self.ticker, self.side, self.qty)


@dataclass(frozen=True)
class LimitOrder:
    """Buy: low <= limit, fill min(open, limit). Sell: high >= limit, fill max(open, limit)."""
    ticker: str
    side: str
    qty: float
    limit_price: float
    tif_days: int = 1

    def __post_init__(self):
        _check_common(self.ticker, self.side, self.qty)
        _check_price("limit_price", self.limit_price)
        _check_tif(self.tif_days)


@dataclass(frozen=True)
class StopOrder:
    """Buy: high >= stop, fill max(open, stop). Sell: low <= stop, fill min(open, stop)."""
    ticker: str
    side: str
    qty: float
    stop_price: float
    tif_days: int = 1

    def __post_init__(self):
        _check_common(self.ticker, self.side, self.qty)
        _check_price("stop_price", self.stop_price)
        _check_tif(self.tif_days)


EntryOrder = Union[MarketOrder, LimitOrder, StopOrder]


@dataclass(frozen=True)
class Bracket:
    """A long entry plus, once filled, a stop-loss and a take-profit (one cancels the other)
    and a time exit at the close of session ``max_hold`` (entry day = session 1).

    Distances are measured from the actual entry fill price.
    """
    entry: EntryOrder
    stop_distance: float
    target_distance: float
    max_hold: int

    def __post_init__(self):
        if not isinstance(self.entry, (MarketOrder, LimitOrder, StopOrder)):
            raise ValueError("entry must be a MarketOrder, LimitOrder or StopOrder")
        if self.entry.side != "buy":
            raise ValueError("bracket entries must be buys (no shorting in v1)")
        _check_price("stop_distance", self.stop_distance)
        _check_price("target_distance", self.target_distance)
        if not (isinstance(self.max_hold, int) and not isinstance(self.max_hold, bool) and self.max_hold >= 1):
            raise ValueError("max_hold must be an integer >= 1")
