"""Trade simulator: what actually happens to one long-only order on daily bars.

Public API
----------
``simulate_trade(bars, order)`` takes a one-stock DataFrame of daily bars and a
single :class:`Order` (or a plain dict with the same keys) and returns a
:class:`TradeResult`.

The seven rules of the task brief are implemented as follows (``bars`` rows are
"sessions"; ``i`` is the position of ``signal_date``):

1. Market orders fill at the open of session ``i + 1``.
2. Limit / stop orders are active on sessions ``i + 1 .. i + valid_days``.
   Buy limit: first day with ``low <= limit``, fill ``min(open, limit)``.
   Buy stop:  first day with ``high >= stop``, fill ``max(open, stop)``.
3. Gap rule: a day that opens at or below the stop exits at the open (stop);
   a day that opens at or above the target exits at the open (target);
   otherwise a barrier reached by the day's range exits at the barrier price.
4. Both barriers inside one day's range -> stop.
5. Limit / stop fill day: only the stop is checked (``low <= stop``), the
   target is ignored, and the exit is at the stop price (never the open,
   because the open came before the fill).
6. Time exit at the close of session ``max_hold`` (entry day = session 1).
7. ``net = exit * (1 - c) / (entry * (1 + c)) - 1`` with ``c = cost_bps / 1e4``.

Every choice made where the brief is silent is listed in README.md.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from numbers import Integral
from typing import Any, Mapping, Optional, Union

import pandas as pd

__all__ = [
    "Order",
    "TradeResult",
    "simulate_trade",
    "MARKET_OPEN",
    "LIMIT",
    "STOP",
    "TARGET",
    "STOP_LOSS",
    "TIME",
    "NOT_FILLED",
    "INCOMPLETE",
]

# Order types
MARKET_OPEN = "market_open"
LIMIT = "limit"
STOP = "stop"
ORDER_TYPES = (MARKET_OPEN, LIMIT, STOP)

# Exit reasons. STOP_LOSS is the exit reason "stop" (the name STOP is taken by
# the order type of the same spelling).
TARGET = "target"
STOP_LOSS = "stop"
TIME = "time"
NOT_FILLED = "not_filled"
INCOMPLETE = "incomplete"  # the price series ended before the outcome was known

_PRICE_DECIMALS = 10  # strips float noise like 100.1 - 2 != 98.1 from barrier prices


@dataclass(frozen=True, kw_only=True)
class Order:
    """One proposed long trade, decided at the close of ``signal_date``."""

    signal_date: Any
    order_type: str
    stop_distance: float
    target_distance: float
    order_price: Optional[float] = None  # limit / stop price; ignored for market_open
    valid_days: int = 1  # sessions a limit / stop order stays active; ignored for market_open
    max_hold: int = 5
    cost_bps: float = 5.0


@dataclass(frozen=True)
class TradeResult:
    """What happened to the order. Fields that do not apply are ``None``.

    ``net_return_pct`` is a fraction as defined by rule 7 (0.039 means +3.9%).
    ``exit_reason`` is one of ``target``, ``stop``, ``time``, ``not_filled``, or
    ``incomplete`` (price series ended before the outcome was known).
    """

    filled: bool
    entry_date: Any = None
    entry_price: Optional[float] = None
    stop_price: Optional[float] = None
    target_price: Optional[float] = None
    exit_date: Any = None
    exit_price: Optional[float] = None
    exit_reason: str = NOT_FILLED
    r_multiple: Optional[float] = None
    net_return_pct: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:  # allows result["exit_reason"]
        if key not in {f.name for f in fields(self)}:
            raise KeyError(key)
        return getattr(self, key)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _coerce_order(order: Union[Order, Mapping[str, Any]]) -> Order:
    if isinstance(order, Order):
        return order
    if isinstance(order, Mapping):
        return Order(**order)
    raise TypeError(f"order must be an Order or a mapping, got {type(order).__name__}")


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, Integral))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _positive_int(value: Any) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 1


def _validate_order(o: Order) -> None:
    if o.order_type not in ORDER_TYPES:
        raise ValueError(f"order_type must be one of {ORDER_TYPES}, got {o.order_type!r}")
    if not (_finite_number(o.stop_distance) and o.stop_distance > 0):
        raise ValueError("stop_distance must be a positive number")
    if not (_finite_number(o.target_distance) and o.target_distance > 0):
        raise ValueError("target_distance must be a positive number")
    if not _positive_int(o.max_hold):
        raise ValueError("max_hold must be an integer >= 1")
    if not (_finite_number(o.cost_bps) and o.cost_bps >= 0):
        raise ValueError("cost_bps must be a number >= 0")
    if o.order_type != MARKET_OPEN:
        if not (_finite_number(o.order_price) and o.order_price > 0):
            raise ValueError(f"a {o.order_type} order needs a positive order_price")
        if not _positive_int(o.valid_days):
            raise ValueError("valid_days must be an integer >= 1")


def _validate_bars(bars: pd.DataFrame) -> None:
    if not isinstance(bars, pd.DataFrame):
        raise TypeError("bars must be a pandas DataFrame")
    missing = {"open", "high", "low", "close"} - set(bars.columns)
    if missing:
        raise ValueError(f"bars is missing columns: {sorted(missing)}")
    if not (bars.index.is_unique and bars.index.is_monotonic_increasing):
        raise ValueError("bars index must be unique and in ascending date order")
    ohlc = bars[["open", "high", "low", "close"]]
    if ohlc.isna().any().any():
        raise ValueError("bars contains NaN prices")
    if (ohlc <= 0).any().any():
        raise ValueError("bars contains non-positive prices")
    if (bars["high"] < bars["low"]).any():
        raise ValueError("bars contains a row with high < low")


def _locate(bars: pd.DataFrame, signal_date: Any) -> int:
    key = pd.Timestamp(signal_date) if isinstance(bars.index, pd.DatetimeIndex) else signal_date
    try:
        loc = bars.index.get_loc(key)
    except KeyError:
        raise ValueError(f"signal_date {signal_date!r} is not in the bars index") from None
    if not isinstance(loc, Integral):
        raise ValueError("bars index must be unique")
    return int(loc)


# --------------------------------------------------------------------------- #
# Rule helpers
# --------------------------------------------------------------------------- #
def _fill_price(order: Order, open_: float, high: float, low: float) -> Optional[float]:
    """Rule 2: fill price on one active day, or None if the order does not fill."""
    price = float(order.order_price)
    if order.order_type == LIMIT:
        return min(open_, price) if low <= price else None
    return max(open_, price) if high >= price else None  # buy stop


def _barrier_exit(open_, high, low, stop, target):
    """Rules 3 and 4 for a day that is fully after the entry.

    Checked in this order, because the open is the first price of the day:
    gap through the stop, gap through the target, then the range.
    A range that reaches both barriers is a stop (rule 4).
    """
    if open_ <= stop:
        return STOP_LOSS, open_
    if open_ >= target:
        return TARGET, open_
    if low <= stop:
        return STOP_LOSS, stop
    if high >= target:
        return TARGET, target
    return None


def _result(bars, entry_idx, entry_price, stop, target, exit_idx, exit_price, reason, o):
    c = o.cost_bps / 10_000.0
    return TradeResult(
        filled=True,
        entry_date=bars.index[entry_idx],
        entry_price=float(entry_price),
        stop_price=float(stop),
        target_price=float(target),
        exit_date=bars.index[exit_idx],
        exit_price=float(exit_price),
        exit_reason=reason,
        r_multiple=float((exit_price - entry_price) / o.stop_distance),
        net_return_pct=float(exit_price * (1 - c) / (entry_price * (1 + c)) - 1),
    )


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def simulate_trade(
    bars: pd.DataFrame,
    order: Union[Order, Mapping[str, Any]],
    *,
    validate: bool = True,
) -> TradeResult:
    """Simulate one long order on daily bars and return what happened.

    ``bars``: DataFrame indexed by ascending trading date with columns
    open, high, low, close. ``validate=False`` skips the (whole-frame) bar
    checks for speed once the data has been cleaned; order checks always run.
    """
    o = _coerce_order(order)
    _validate_order(o)
    if validate:
        _validate_bars(bars)
    sig = _locate(bars, o.signal_date)

    opens = bars["open"].to_numpy(dtype=float)
    highs = bars["high"].to_numpy(dtype=float)
    lows = bars["low"].to_numpy(dtype=float)
    closes = bars["close"].to_numpy(dtype=float)
    last = len(bars) - 1

    # ---- Entry (rules 1 and 2) ------------------------------------------- #
    if o.order_type == MARKET_OPEN:
        entry_idx = sig + 1
        if entry_idx > last:  # signal on the final bar: no next session exists
            return TradeResult(filled=False, exit_reason=INCOMPLETE)
        entry_price = opens[entry_idx]
    else:
        window_end = sig + o.valid_days
        entry_idx = None
        entry_price = None
        for j in range(sig + 1, min(window_end, last) + 1):
            fill = _fill_price(o, opens[j], highs[j], lows[j])
            if fill is not None:
                entry_idx, entry_price = j, fill
                break
        if entry_idx is None:
            # Not filled in the data we have. Only call it not_filled when the
            # whole validity window is covered by the data.
            reason = INCOMPLETE if window_end > last else NOT_FILLED
            return TradeResult(filled=False, exit_reason=reason)

    stop = round(entry_price - o.stop_distance, _PRICE_DECIMALS)
    target = round(entry_price + o.target_distance, _PRICE_DECIMALS)
    resting_order = o.order_type != MARKET_OPEN

    # ---- Exit (rules 3 to 6) --------------------------------------------- #
    for session in range(1, o.max_hold + 1):
        j = entry_idx + session - 1
        if j > last:  # price series ended before the trade finished
            return TradeResult(
                filled=True,
                entry_date=bars.index[entry_idx],
                entry_price=float(entry_price),
                stop_price=float(stop),
                target_price=float(target),
                exit_reason=INCOMPLETE,
            )

        if session == 1 and resting_order:
            # Rule 5: on the fill day only the stop counts, at the stop price.
            hit = (STOP_LOSS, stop) if lows[j] <= stop else None
        else:
            hit = _barrier_exit(opens[j], highs[j], lows[j], stop, target)

        if hit is None and session == o.max_hold:
            hit = (TIME, closes[j])  # rule 6

        if hit is not None:
            reason, price = hit
            return _result(bars, entry_idx, entry_price, stop, target, j, price, reason, o)

    raise AssertionError("unreachable: the loop always returns")  # pragma: no cover
