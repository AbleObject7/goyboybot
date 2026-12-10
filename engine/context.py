"""The ``ctx`` object: a strategy's only window to the platform (ENGINE_SPEC contract 3.2).

M1 builds the members the core needs; M2 adds the strategy loader and fingerprints.
"""
from __future__ import annotations

import json


class DataView:
    """Read-only access to the feed. Strategies can't move the clock."""

    def __init__(self, feed):
        self._feed = feed

    def bar(self, ticker):
        return self._feed.bar(ticker)

    def history(self, ticker, n):
        return self._feed.history(ticker, n)

    def history_all(self, n):
        return self._feed.history_all(n)

    def universe(self):
        return self._feed.universe()


class AccountView:
    def __init__(self, account, broker):
        self._a, self._b = account, broker

    @property
    def cash(self):
        return self._a.cash

    @property
    def equity(self):
        return self._a.equity

    @property
    def positions(self):
        return self._a.positions

    @property
    def open_orders(self):
        return self._b.open_orders()

    @property
    def trades(self):
        return [dict(t) for t in self._a.trades]


class BrokerView:
    def __init__(self, broker):
        self._b = broker

    def submit(self, order) -> int:
        return self._b.submit(order)

    def cancel(self, order_id) -> bool:
        return self._b.cancel(order_id)

    def open_legs(self, ticker=None):
        """Exit legs (stop / target / time) of filled brackets, e.g. to draw stop and target lines."""
        return self._b.open_legs(ticker)


class Journal:
    def __init__(self, ctx):
        self._ctx = ctx
        self.rows: list[dict] = []

    def log(self, kind, ticker, message, /, **fields):
        self.rows.append({"date": self._ctx.today, "kind": kind, "ticker": ticker, "message": message,
                          "fields": json.dumps(fields, sort_keys=True, default=str)})


class Context:
    def __init__(self, params, feed, account, broker, rng):
        self.today = None
        self.params = params
        self.data = DataView(feed)
        self.account = AccountView(account, broker)
        self.broker = BrokerView(broker)
        self.journal = Journal(self)
        self.rng = rng
        self.state: dict = {}
        self.marks: list[dict] = []
        self.zones: list[dict] = []
        self._zone_last: dict = {}

    def mark(self, ticker, kind, price, label=""):
        self.marks.append({"date": self.today, "ticker": ticker, "kind": kind,
                           "price": float(price), "label": label})

    def draw_zone(self, ticker, zone_id, low, high):
        """Draw or update a zone; recorded only when it changes."""
        key = (ticker, zone_id)
        val = (float(low), float(high))
        if self._zone_last.get(key) != val:
            self._zone_last[key] = val
            self.zones.append({"date": self.today, "ticker": ticker, "zone_id": zone_id,
                               "low": val[0], "high": val[1]})

    def drain(self):
        """Hand today's journal, marks and zones to the recorder."""
        out = (self.journal.rows, self.marks, self.zones)
        self.journal.rows, self.marks, self.zones = [], [], []
        return out
