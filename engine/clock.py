"""Clock: steps through the trading calendar, one completed daily bar at a time."""
from __future__ import annotations


class Clock:
    def __init__(self, calendar):
        self.calendar = list(calendar)
        self.i = -1

    @property
    def today(self):
        return self.calendar[self.i] if self.i >= 0 else None

    def has_next(self) -> bool:
        return self.i + 1 < len(self.calendar)

    def advance(self):
        if not self.has_next():
            raise StopIteration("calendar finished")
        self.i += 1
        return self.i, self.calendar[self.i]
