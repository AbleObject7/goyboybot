"""Demo strategy for the UI (ENGINE_SPEC M2). Exercises every platform feature. It is not meant to
make money and is not part of the research.

Each day: a ticker whose close breaks above its prior 20-day high is a signal. Signals are taken
strongest breakout first, up to 6 positions (positions + open orders), with a bracket: market
entry, stop 1 ATR, target 2 ATR, 5-session max hold. Size: 1% of equity at risk, notional capped
at equity / max_positions. The prior 20-day high is drawn as a thin zone; signals are marked.
"""
from engine.orders import Bracket, MarketOrder
from layers.common.indicators import atr

STRATEGY = {"name": "demo", "version": 1, "parent": None,
            "description": "20-day high breakout with a bracket; UI demo only"}
PARAMS = {"lookback": 20, "atr_period": 14, "stop_atr": 1.0, "target_atr": 2.0, "max_hold": 5,
          "max_positions": 6, "risk_per_trade": 0.01, "zone_width_atr": 0.1}


class Strategy:
    def on_bar(self, ctx):
        p = ctx.params
        positions, orders = ctx.account.positions, ctx.account.open_orders
        busy = set(positions) | {o.ticker for o in orders}
        need = p["lookback"] + p["atr_period"] + 1
        signals = []
        for t in sorted(ctx.data.universe()):
            h = ctx.data.history(t, need)
            if len(h) < need:
                continue
            a = float(atr(h, p["atr_period"]).iloc[-1])
            prior_high = float(h["high"].iloc[-p["lookback"] - 1:-1].max())
            close = float(h["close"].iloc[-1])
            ctx.draw_zone(t, f"{t}:high{p['lookback']}", prior_high - p["zone_width_atr"] * a, prior_high)
            if close > prior_high and a > 0 and t not in busy:
                signals.append((close / prior_high - 1, t, close, a))
        free = p["max_positions"] - len(positions) - len(orders)
        signals.sort(key=lambda s: (-s[0], s[1]))
        equity = ctx.account.equity
        for k, (strength, t, close, a) in enumerate(signals):
            if k >= max(free, 0):
                ctx.journal.log("skip", t, "no free slot", strength=round(strength, 4))
                continue
            qty = min(p["risk_per_trade"] * equity / (p["stop_atr"] * a), equity / p["max_positions"] / close)
            ctx.broker.submit(Bracket(entry=MarketOrder(t, "buy", qty), stop_distance=p["stop_atr"] * a,
                                      target_distance=p["target_atr"] * a, max_hold=p["max_hold"]))
            ctx.mark(t, "trigger", close, f"breakout {p['lookback']}d")
            ctx.journal.log("take", t, "breakout taken", strength=round(strength, 4), atr=round(a, 4))
