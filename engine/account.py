"""Account: cash, lots, positions, equity and closed trades (README sections 4 and 7.4).

Every buy fill opens a *lot*. A bracket's exit sells its own lot; plain sells
take free lots first-in-first-out (DEVLOG D8). Closing all or part of a lot
records a trade.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class Lot:
    lot_id: int
    ticker: str
    qty: float
    entry_date: object
    entry_price: float
    entry_costs: float            # commission + slippage paid on entry, for the remaining qty
    stop_distance: Optional[float] = None
    bracket_id: Optional[int] = None  # entry order id while the bracket's exit legs are active


@dataclass(frozen=True)
class Position:
    ticker: str
    qty: float
    avg_price: float
    market_value: float


class Account:
    def __init__(self, starting_cash: float, fractional_shares: bool = True,
                 allow_short: bool = False, cost_rate: float = 0.0,
                 credit_dividends: bool = True):
        self.starting_cash = float(starting_cash)
        self.cash = float(starting_cash)
        self.fractional_shares = fractional_shares
        self.allow_short = allow_short
        self.cost_rate = cost_rate          # total cost per side as a fraction
        self.credit_dividends = credit_dividends
        self.lots: dict[int, Lot] = {}
        self.last_close: dict[str, float] = {}
        self.trades: list[dict] = []
        self._next_trade_id = 1

    # ----------------------------------------------------------------- state
    def held_tickers(self) -> list[str]:
        return sorted({lot.ticker for lot in self.lots.values()})

    def qty(self, ticker: str) -> float:
        return sum(l.qty for l in self.lots.values() if l.ticker == ticker)

    def free_qty(self, ticker: str) -> float:
        return sum(l.qty for l in self.lots.values() if l.ticker == ticker and l.bracket_id is None)

    @property
    def positions(self) -> dict[str, Position]:
        out = {}
        for t in self.held_tickers():
            lots = [l for l in self.lots.values() if l.ticker == t]
            q = sum(l.qty for l in lots)
            avg = sum(l.qty * l.entry_price for l in lots) / q
            out[t] = Position(t, q, avg, q * self.last_close.get(t, avg))
        return out

    @property
    def positions_value(self) -> float:
        return sum(p.market_value for p in self.positions.values())

    @property
    def equity(self) -> float:
        return self.cash + self.positions_value

    def mark(self, prices: dict[str, float]) -> None:
        """Update last known closes (tickers without a bar today keep their last close)."""
        self.last_close.update(prices)

    # ------------------------------------------------------------- cash flow
    def can_afford(self, value: float, costs: float) -> bool:
        return value + costs <= self.cash + 1e-9 * max(1.0, self.cash)

    def open_lot(self, lot_id, ticker, qty, price, costs, date, stop_distance=None, bracket_id=None):
        self.cash -= price * qty + costs
        self.lots[lot_id] = Lot(lot_id, ticker, qty, date, price, costs, stop_distance, bracket_id)
        self.last_close.setdefault(ticker, price)

    def close_lot(self, lot_id, qty, price, costs, date, reason) -> dict:
        lot = self.lots[lot_id]
        frac = qty / lot.qty
        entry_costs = lot.entry_costs * frac
        self.cash += price * qty - costs
        c = self.cost_rate
        trade = {
            "trade_id": self._next_trade_id,
            "ticker": lot.ticker,
            "entry_date": lot.entry_date,
            "entry_price": lot.entry_price,
            "exit_date": date,
            "exit_price": price,
            "qty": qty,
            "exit_reason": reason,
            "r_multiple": ((price - lot.entry_price) / lot.stop_distance
                           if lot.stop_distance else math.nan),
            "pnl": price * qty - costs - (lot.entry_price * qty + entry_costs),
            "net_return_pct": price * (1 - c) / (lot.entry_price * (1 + c)) - 1,
        }
        self._next_trade_id += 1
        self.trades.append(trade)
        if math.isclose(qty, lot.qty, rel_tol=1e-12, abs_tol=1e-12):
            del self.lots[lot_id]
        else:
            lot.qty -= qty
            lot.entry_costs -= entry_costs
        return trade

    def credit(self, amount: float) -> None:
        self.cash += amount
