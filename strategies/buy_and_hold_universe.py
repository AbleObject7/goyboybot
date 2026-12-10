"""Baseline: on the first day, split cash equally across every ticker trading that day; hold, no
rebalancing. Index ETFs listed in PARAMS["exclude"] are left out (they aren't stocks)."""
from engine.orders import MarketOrder

STRATEGY = {"name": "buy_and_hold_universe", "version": 1, "parent": None,
            "description": "Equal-weight buy and hold of the universe on the first day"}
PARAMS = {"cash_buffer": 0.02, "exclude": ["SPY"]}


class Strategy:
    def on_bar(self, ctx):
        if ctx.state.get("bought"):
            return
        p = ctx.params
        tickers = [t for t in sorted(ctx.data.universe()) if t not in set(p["exclude"])]
        if not tickers:
            return
        budget = ctx.account.cash * (1 - p["cash_buffer"]) / len(tickers)
        for t in tickers:
            ctx.broker.submit(MarketOrder(t, "buy", budget / ctx.data.bar(t)["close"]))
        ctx.state["bought"] = True
