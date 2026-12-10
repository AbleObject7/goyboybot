"""S/R rules strategy, v1 (research spec 6.1-6.6; ENGINE_SPEC M6): the Phase 1 strategy as an engine
strategy you can watch live.

Per ticker, each day: zones (layers/zones/stream_v1, = zones_v1) -> events (events_v1) -> setups
(layers/setups/tracker_v1, = setups_v1). Entry variant per PARAMS["entry"]: E1 (market order at the
next open after the signal) or E2 (resting order at U from the activation close, cancelled when the
setup ends). Exits: bracket with stop 1 ATR_a, target 2 ATR_a, time exit at session 5.

Universe: only events whose ticker is in the liquidity universe (layers/universe/liquidity_v1) on
the activation day can trade; the same rule as the research (research/phase0_v1, phase1_v1).

Portfolio (spec 6.6): K = 6 slots (positions + open entry orders); same-day signals are taken in a
random order (ctx.rng: Phase 1 has no model); one position or order per ticker; max 2 per sector
when the feed provides sectors; 1% of equity at risk, notional capped at equity / K.
"""
from engine.orders import Bracket, LimitOrder, MarketOrder, StopOrder
from layers.events.events_v1 import EventMachine
from layers.setups.tracker_v1 import SetupTracker
from layers.universe.liquidity_v1 import DEFAULTS as LIQUIDITY
from layers.universe.liquidity_v1 import LiquidityTracker
from layers.zones.stream_v1 import StreamZones

STRATEGY = {"name": "sr_rules", "version": 1, "parent": None,
            "description": "S/R zones, events, S1/S2 setups, E1 or E2 entries, random selection, fixed risk"}
PARAMS = {"entry": "E1", "setups": ["S1", "S2"], "max_positions": 6, "sector_cap": 2,
          "risk_per_trade": 0.01, "draw": True,
          # liquidity universe (layers/universe/liquidity_v1); None = every ticker
          "universe": {**LIQUIDITY, "exclude": list(LIQUIDITY["exclude"])}}


class _Ticker:
    def __init__(self, ticker, setup_params):
        self.zones = StreamZones()
        self.events = EventMachine(ticker)
        self.setups = SetupTracker(setup_params)
        self.last_date = None


class Strategy:
    def on_start(self, ctx):
        p = ctx.params
        self.setup_params = {"setups": tuple(p["setups"]), "entries": (p["entry"],)}
        self.tk: dict[str, _Ticker] = {}
        self.e2_orders: dict[str, tuple[str, int]] = {}     # event_id -> (ticker, order id)
        self.liq: dict[str, LiquidityTracker] = {}
        self.liquid_days: dict[str, set] = {}               # ticker -> dates it was in the universe
        self.event_ok: dict[str, bool] = {}                  # event_id -> ticker in the universe on activation

    def _liquid_today(self, ctx, t, bar) -> bool:
        """Update the ticker's liquidity (all history on first sight); True if in the universe today."""
        u = ctx.params["universe"]
        if u is None:
            return True
        lt = self.liq.get(t)
        if lt is None:
            lt = self.liq[t] = LiquidityTracker(t, u)
            h = ctx.data.history(t, 100_000)
            ok = lt.prime(h["close"].to_numpy(), h["volume"].to_numpy())
            self.liquid_days[t] = set(h["date"][ok])
            return bool(ok[-1])
        if lt.update(bar["close"], bar["volume"]):
            self.liquid_days[t].add(bar["date"])
            return True
        return False

    def _advance(self, ctx, t):
        """Feed the ticker's new bars through the layers. A ticker is tracked from its first day in
        the universe, primed with all its history then (streaming = batch, so this equals tracking it
        all along). Returns today's setup output, or None (no bar today, or not tracked yet)."""
        b = ctx.data.bar(t)
        if b is None:
            return None
        liquid = self._liquid_today(ctx, t, b)
        st = self.tk.get(t)
        if st is None:
            if not liquid:
                return None
            st = self.tk[t] = _Ticker(t, self.setup_params)
            h = ctx.data.history(t, 100_000)
            rows = list(zip(h["date"], h["open"], h["high"], h["low"], h["close"]))
        else:
            rows = [(b["date"], b["open"], b["high"], b["low"], b["close"])]
        u = ctx.params["universe"]
        days = self.liquid_days.get(t)
        out = None
        for date, o, h, l, c in rows:
            if st.last_date is not None and date <= st.last_date:
                continue
            atr, zones = st.zones.update(date, o, h, l, c)
            changed = st.events.step(date, o, h, l, c, atr, zones)
            for ev in changed:
                if ev["activation_date"] == date:
                    self.event_ok[ev["event_id"]] = u is None or date in days
            out = st.setups.on_day(date, l, c, changed)
            out["changed"] = changed
            st.last_date = date
        return out if st.last_date == ctx.today else None

    def on_bar(self, ctx):
        p = ctx.params
        candidates = []
        for t in sorted(ctx.data.universe()):
            out = self._advance(ctx, t)
            if out is None:
                continue
            for eid in out["e2_cancel"]:
                tk_oid = self.e2_orders.pop(eid, None)
                if tk_oid and any(o.order_id == tk_oid[1] for o in ctx.account.open_orders):
                    ctx.broker.cancel(tk_oid[1])          # still resting: cancel (never a filled bracket)
            new = out["e1"] if p["entry"] == "E1" else out["e2_new"]
            candidates += [sig for sig in new if self.event_ok.get(sig["event_id"], False)]
            if p["draw"]:
                self._draw(ctx, t, out)

        positions, orders = ctx.account.positions, ctx.account.open_orders
        busy = set(positions) | {o.ticker for o in orders}
        sector = getattr(ctx.data, "sector", None)
        per_sector = {}
        if sector is not None:
            for x in busy:
                s = sector(x)
                per_sector[s] = per_sector.get(s, 0) + 1
        used = len(positions) + len(orders)
        equity = ctx.account.equity
        order = [candidates[i] for i in ctx.rng.permutation(len(candidates))] if candidates else []
        for sig in order:
            t = sig["ticker"]
            if t in busy:
                ctx.journal.log("skip", t, "ticker busy", setup=sig["setup"], event=sig["event_id"])
                continue
            if used >= p["max_positions"]:
                ctx.journal.log("skip", t, "no free slot", setup=sig["setup"], event=sig["event_id"])
                continue
            sec = sector(t) if sector is not None else None
            if sec is not None and per_sector.get(sec, 0) >= p["sector_cap"]:
                ctx.journal.log("skip", t, "sector cap", setup=sig["setup"], sector=sec)
                continue
            price = sig.get("order_price") or ctx.data.bar(t)["close"]
            qty = min(p["risk_per_trade"] * equity / sig["stop_distance"], equity / p["max_positions"] / price)
            if sig["entry_variant"] == "E1":
                entry = MarketOrder(t, "buy", qty)
            elif sig["order_type"] == "limit":
                entry = LimitOrder(t, "buy", qty, float(sig["order_price"]), tif_days=int(sig["tif_days"]))
            else:
                entry = StopOrder(t, "buy", qty, float(sig["order_price"]), tif_days=int(sig["tif_days"]))
            oid = ctx.broker.submit(Bracket(entry=entry, stop_distance=sig["stop_distance"],
                                            target_distance=sig["target_distance"], max_hold=int(sig["max_hold"])))
            if sig["entry_variant"] == "E2":
                self.e2_orders[sig["event_id"]] = (t, oid)
            busy.add(t)
            used += 1
            if sec is not None:
                per_sector[sec] = per_sector.get(sec, 0) + 1
            ctx.mark(t, "trigger", price, f"{sig['setup']} {sig['entry_variant']}")
            ctx.journal.log("take", t, "signal taken", setup=sig["setup"], entry=sig["entry_variant"],
                            event=sig["event_id"])

    def _draw(self, ctx, t, out):
        for ev in out["changed"]:
            if ev["activation_date"] == ctx.today:
                ctx.draw_zone(t, ev["event_id"], ev["lower"], ev["upper"])
                ctx.mark(t, "trigger", ev["activation_close"], f"activate {ev['side']}")
            elif ev.get("resolution") and ev.get("resolution_date") == ctx.today:
                ctx.mark(t, "trigger", ev["activation_close"], ev["resolution"])
            elif ev.get("t0") == ctx.today:
                ctx.mark(t, "trigger", ev["lower"] if ev["side"] == "support" else ev["upper"], "touch")
