"""Baseline: buy SPY with (almost) all cash on the first day and hold. Never changes."""
from engine.orders import MarketOrder

STRATEGY = {"name": "buy_and_hold_spy", "version": 1, "parent": None,
            "description": "Buy SPY with all cash (minus a small buffer for the next open) and hold"}
# cash_buffer: the order is sized at today's close but fills at tomorrow's open; the buffer keeps
# a gap up from being rejected for insufficient cash. A rejected order is retried the next day.
PARAMS = {"ticker": "SPY", "cash_buffer": 0.02}


class Strategy:
    def on_bar(self, ctx):
        p = ctx.params
        if ctx.account.positions or ctx.account.open_orders:
            return
        bar = ctx.data.bar(p["ticker"])
        if bar is None:
            return
        qty = ctx.account.cash * (1 - p["cash_buffer"]) / bar["close"]
        if qty > 0:
            ctx.broker.submit(MarketOrder(p["ticker"], "buy", qty))
