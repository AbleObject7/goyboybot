"""Trivial test strategy: random bracket orders of every type. Not a real strategy."""
from engine.orders import Bracket, LimitOrder, MarketOrder, StopOrder

STRATEGY = {"name": "random_brackets", "version": 1,
            "description": "M1 test strategy: random brackets", "parent": None}
PARAMS = {"max_positions": 6, "orders_per_day": 2, "risk_fraction": 0.1}


class Strategy:
    def on_start(self, ctx):
        ctx.state["fills"] = 0

    def on_bar(self, ctx):
        p = ctx.params
        tickers = sorted(ctx.data.universe())
        busy = set(ctx.account.positions) | {o.ticker for o in ctx.account.open_orders}
        free = p["max_positions"] - len(ctx.account.positions) - len(ctx.account.open_orders)
        for _ in range(min(free, p["orders_per_day"])):
            t = tickers[int(ctx.rng.integers(len(tickers)))]
            if t in busy:
                ctx.journal.log("skip", t, "already busy")
                continue
            h = ctx.data.history(t, 15)
            if len(h) < 15:
                continue
            atr = float((h["high"] - h["low"]).mean())
            close = float(h["close"].iloc[-1])
            qty = ctx.account.equity * p["risk_fraction"] / close
            kind = int(ctx.rng.integers(3))
            if kind == 0:
                entry = MarketOrder(t, "buy", qty)
            elif kind == 1:
                entry = LimitOrder(t, "buy", qty, round(close - 0.3 * atr, 2), tif_days=3)
            else:
                entry = StopOrder(t, "buy", qty, round(close + 0.3 * atr, 2), tif_days=3)
            ctx.broker.submit(Bracket(entry=entry, stop_distance=atr, target_distance=2 * atr, max_hold=5))
            ctx.mark(t, "trigger", close, f"signal {kind}")
            ctx.draw_zone(t, f"{t}-z", close - atr, close)
            ctx.journal.log("take", t, "random entry", kind=kind)
            busy.add(t)

    def on_fill(self, ctx, fill):
        ctx.state["fills"] += 1

    def on_end(self, ctx):
        ctx.journal.log("end", None, f"fills={ctx.state['fills']}")
