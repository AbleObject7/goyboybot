"""Simulated broker: order book, fill rules, brackets, costs (README section 7).

Processing order on each day (DEVLOG D1):
    dividends -> exits and sells (by order id) -> entries and buys (by order id) -> expiries
Orders submitted on day i are active from day i+1.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Callable, Optional

from engine.account import Account
from engine.orders import Bracket, LimitOrder, MarketOrder, StopOrder

PRICE_DECIMALS = 10  # same rounding as the trade simulator, strips float noise from barriers

OPEN, FILLED, CANCELLED, EXPIRED, REJECTED = "open", "filled", "cancelled", "expired", "rejected"


@dataclass
class OrderState:
    order_id: int
    ticker: str
    side: str
    type: str                      # market | limit | stop | time_exit
    qty: float
    date_submitted: object
    active_from: int               # calendar index of the first day it can fill
    expires: int                   # last calendar index it can fill
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    tif_days: Optional[int] = None
    parent_id: Optional[int] = None
    role: str = "plain"            # plain | entry | stop_leg | target_leg | time_leg
    status: str = OPEN
    status_date: object = None
    reject_reason: Optional[str] = None
    bracket: Optional[Bracket] = None

    def record(self) -> dict:
        return {k: getattr(self, k) for k in (
            "order_id", "date_submitted", "ticker", "side", "type", "qty", "limit_price",
            "stop_price", "tif_days", "parent_id", "status", "status_date", "reject_reason")}


@dataclass
class _BracketPos:
    """A filled bracket: its lot and its three exit legs."""
    entry_id: int
    lot_id: int
    ticker: str
    entry_i: int
    max_hold: int
    stop: float
    target: float
    legs: dict                      # role -> order_id


def barrier_exit(open_, high, low, stop, target):
    """Gap through the stop, gap through the target, then the range; both in range -> stop."""
    if open_ <= stop:
        return "stop", open_
    if open_ >= target:
        return "target", open_
    if low <= stop:
        return "stop", stop
    if high >= target:
        return "target", target
    return None


class Broker:
    def __init__(self, account: Account, commission_bps: float = 0.0, slippage_bps: float = 0.0):
        self.account = account
        self.commission_rate = commission_bps / 10_000.0
        self.slippage_rate = slippage_bps / 10_000.0
        self._orders: dict[int, OrderState] = {}
        self._brackets: dict[int, _BracketPos] = {}   # entry order id -> filled bracket
        self._open: set[int] = set()                   # ids of orders with status open
        self._next_id = 1
        self._next_fill_id = 1
        self.today_i: int = -1
        self.today = None
        self.fills_today: list[dict] = []
        self.trades_today: list[dict] = []
        self.on_fill: Optional[Callable[[dict], None]] = None

    # ------------------------------------------------------------- queries
    def order(self, order_id: int) -> OrderState:
        return self._orders[order_id]

    def all_orders(self) -> list[OrderState]:
        return [self._orders[k] for k in sorted(self._orders)]

    def open_orders(self) -> list[OrderState]:
        """Pending orders, excluding exit legs of filled brackets (DEVLOG D9). Copies."""
        return [copy.copy(self._orders[k]) for k in sorted(self._open)
                if self._orders[k].role in ("plain", "entry")]

    def open_legs(self, ticker: Optional[str] = None) -> list[OrderState]:
        return [copy.copy(o) for o in (self._orders[k] for k in sorted(self._open))
                if o.role.endswith("_leg") and (ticker is None or o.ticker == ticker)]

    # ---------------------------------------------------------- submission
    def _new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def submit(self, order) -> int:
        """Accept an order during on_bar of the current day. Returns its order id."""
        bracket = None
        if isinstance(order, Bracket):
            bracket, order = order, order.entry
        oid = self._new_id()
        i = self.today_i
        if isinstance(order, MarketOrder):
            st = OrderState(oid, order.ticker, order.side, "market", float(order.qty), self.today, i + 1, i + 1)
        elif isinstance(order, LimitOrder):
            st = OrderState(oid, order.ticker, order.side, "limit", float(order.qty), self.today, i + 1,
                            i + order.tif_days, limit_price=float(order.limit_price), tif_days=order.tif_days)
        elif isinstance(order, StopOrder):
            st = OrderState(oid, order.ticker, order.side, "stop", float(order.qty), self.today, i + 1,
                            i + order.tif_days, stop_price=float(order.stop_price), tif_days=order.tif_days)
        else:
            raise TypeError(f"unsupported order type: {type(order).__name__}")
        st.role = "entry" if bracket else "plain"
        st.bracket = bracket
        self._orders[oid] = st
        self._open.add(oid)
        if not self.account.fractional_shares and not float(st.qty).is_integer():
            self._finish(st, REJECTED, "fractional_not_allowed")
        return oid

    def cancel(self, order_id: int) -> bool:
        """Cancel an open order. For a filled bracket (entry or any leg id), cancels its exit
        legs and frees the shares. Returns True if anything was cancelled."""
        st = self._orders.get(order_id)
        if st is None:
            return False
        entry_id = st.parent_id if st.role.endswith("_leg") else order_id
        if entry_id in self._brackets:
            bp = self._brackets.pop(entry_id)
            for leg in bp.legs.values():
                self._finish(self._orders[leg], CANCELLED)
            self.account.lots[bp.lot_id].bracket_id = None
            return True
        if st.status == OPEN:
            self._finish(st, CANCELLED)
            return True
        return False

    # ---------------------------------------------------------- processing
    def process(self, day_i: int, date, feed) -> list[dict]:
        """Process all active orders against day ``day_i``'s bars. Returns today's fills."""
        self.today_i, self.today = day_i, date
        self.fills_today, self.trades_today = [], []
        self._credit_dividends(feed)

        work = []  # (order id, kind, key)
        for entry_id, bp in self._brackets.items():
            work.append((min(bp.legs.values()), "bracket", entry_id))
        for o in [self._orders[k] for k in sorted(self._open)]:
            if o.role == "plain" and o.side == "sell" and o.active_from <= day_i:
                work.append((o.order_id, "sell", o.order_id))
        for _, kind, key in sorted(work):
            if kind == "bracket":
                self._process_bracket(key, day_i, feed)
            else:
                self._process_plain(self._orders[key], day_i, feed)

        for o in [self._orders[k] for k in sorted(self._open)]:
            if o.status == OPEN and o.side == "buy" and o.active_from <= day_i:
                self._process_plain(o, day_i, feed)
        return self.fills_today

    def _credit_dividends(self, feed):
        if not getattr(self.account, "credit_dividends", False):
            return
        for t in self.account.held_tickers():
            bar = feed.bar(t)
            div = bar.get("dividend") if bar else None
            if div and not math.isnan(div) and div > 0:
                self.account.credit(self.account.qty(t) * div)

    def _process_bracket(self, entry_id, day_i, feed):
        bp = self._brackets[entry_id]
        if self._orders[bp.legs["stop_leg"]].active_from > day_i:
            return
        bar = feed.bar(bp.ticker)
        if bar is None:
            return  # no bar, no exit; session count continues (DEVLOG D5)
        hit = barrier_exit(bar["open"], bar["high"], bar["low"], bp.stop, bp.target)
        if hit is None and day_i - bp.entry_i + 1 >= bp.max_hold:
            hit = ("time", bar["close"])
        if hit is not None:
            self._exit_bracket(bp, hit[0], hit[1])

    def _exit_bracket(self, bp: _BracketPos, reason: str, price: float):
        leg_role = {"stop": "stop_leg", "target": "target_leg", "time": "time_leg"}[reason]
        leg = self._orders[bp.legs[leg_role]]
        lot = self.account.lots[bp.lot_id]
        fill = self._fill(leg, price, lot.qty)
        self.trades_today.append(self.account.close_lot(bp.lot_id, lot.qty, price,
                                                        fill["commission"] + fill["slippage"],
                                                        self.today, reason))
        for role, oid in bp.legs.items():
            if role != leg_role:
                self._finish(self._orders[oid], CANCELLED)
        del self._brackets[bp.entry_id]

    def _fill_price(self, o: OrderState, bar) -> Optional[float]:
        op, hi, lo = bar["open"], bar["high"], bar["low"]
        if o.type == "market":
            return op
        if o.type == "limit":
            if o.side == "buy":
                return min(op, o.limit_price) if lo <= o.limit_price else None
            return max(op, o.limit_price) if hi >= o.limit_price else None
        if o.side == "buy":  # stop
            return max(op, o.stop_price) if hi >= o.stop_price else None
        return min(op, o.stop_price) if lo <= o.stop_price else None

    def _process_plain(self, o: OrderState, day_i, feed):
        bar = feed.bar(o.ticker)
        price = self._fill_price(o, bar) if bar is not None else None
        if price is None:
            if day_i >= o.expires:
                self._finish(o, EXPIRED, "no_bar" if (bar is None and o.type == "market") else None)
            return
        if o.side == "sell":
            self._sell(o, price)
        else:
            self._buy(o, price, bar, day_i)

    def _costs(self, value):
        return value * self.commission_rate, value * self.slippage_rate

    def _sell(self, o: OrderState, price):
        acct = self.account
        if acct.free_qty(o.ticker) + 1e-12 < o.qty:
            reason = "no_shorting" if acct.qty(o.ticker) + 1e-12 < o.qty else "shares_held_by_bracket"
            self._finish(o, REJECTED, reason)
            return
        fill = self._fill(o, price, o.qty)
        costs = fill["commission"] + fill["slippage"]
        remaining = o.qty
        for lot in sorted([l for l in acct.lots.values() if l.ticker == o.ticker and l.bracket_id is None],
                          key=lambda l: l.lot_id):
            if remaining <= 1e-12:
                break
            q = min(lot.qty, remaining)
            self.trades_today.append(acct.close_lot(lot.lot_id, q, price, costs * q / o.qty,
                                                    self.today, "manual"))
            remaining -= q

    def _buy(self, o: OrderState, price, bar, day_i):
        comm, slip = self._costs(price * o.qty)
        if not self.account.can_afford(price * o.qty, comm + slip):
            self._finish(o, REJECTED, "insufficient_cash")
            return
        fill = self._fill(o, price, o.qty)
        b = o.bracket
        self.account.open_lot(o.order_id, o.ticker, o.qty, price, fill["commission"] + fill["slippage"],
                              self.today, stop_distance=b.stop_distance if b else None,
                              bracket_id=o.order_id if b else None)
        if b is None:
            return
        stop = round(price - b.stop_distance, PRICE_DECIMALS)
        target = round(price + b.target_distance, PRICE_DECIMALS)
        legs = {}
        for role, typ, kw in (("stop_leg", "stop", {"stop_price": stop}),
                              ("target_leg", "limit", {"limit_price": target}),
                              ("time_leg", "time_exit", {})):
            lid = self._new_id()
            self._orders[lid] = OrderState(lid, o.ticker, "sell", typ, o.qty, self.today, day_i + 1,
                                           10**9, parent_id=o.order_id, role=role, **kw)
            self._open.add(lid)
            legs[role] = lid
        bp = _BracketPos(o.order_id, o.order_id, o.ticker, day_i, b.max_hold, stop, target, legs)
        self._brackets[o.order_id] = bp
        # Same-day exits (README 7.3 rule 3)
        if o.type == "market":
            hit = barrier_exit(bar["open"], bar["high"], bar["low"], stop, target)
        else:
            hit = ("stop", stop) if bar["low"] <= stop else None  # fill day: stop counts, target doesn't
        if hit is None and b.max_hold == 1:
            hit = ("time", bar["close"])
        if hit is not None:
            self._exit_bracket(bp, *hit)

    def _fill(self, o: OrderState, price, qty) -> dict:
        comm, slip = self._costs(price * qty)
        fill = {"fill_id": self._next_fill_id, "order_id": o.order_id, "date": self.today,
                "ticker": o.ticker, "side": o.side, "qty": qty, "price": float(price),
                "commission": comm, "slippage": slip}
        self._next_fill_id += 1
        self.fills_today.append(fill)
        self._finish(o, FILLED)
        return fill

    def _finish(self, o: OrderState, status, reason=None):
        o.status, o.status_date, o.reject_reason = status, self.today, reason
        self._open.discard(o.order_id)
