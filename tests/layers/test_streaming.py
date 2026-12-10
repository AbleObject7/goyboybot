"""The engine's streaming layers must equal the batch layers the research uses, exactly."""
import math

import numpy as np
import pandas as pd
import pytest

from layers.events.events_v1 import EventMachine
from layers.setups.setups_v1 import make_signals
from layers.setups.tracker_v1 import SetupTracker
from layers.zones.stream_v1 import StreamZones
from layers.zones.zones_v1 import zone_maps
from research.synthetic_sr import sticky_bars

KEYS = ["zone_id", "lower", "upper", "pivot_count", "n_highs", "n_lows", "width_atr"]


def bars_of(seed, n=900, bp=0.8):
    b = sticky_bars(n_days=n, bounce_prob=bp, seed=seed)
    b.index = pd.DatetimeIndex(b.pop("date"))
    return b.drop(columns="ticker")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_stream_zones_equal_batch_every_day(seed):
    b = bars_of(seed)
    sz = StreamZones()
    for (d, atr_b, zb), row in zip(zone_maps(b), b.itertuples()):
        atr_s, zs = sz.update(d, row.open, row.high, row.low, row.close)
        assert (math.isnan(atr_b) and math.isnan(atr_s)) or atr_s == atr_b        # bit-identical
        assert [[z[k] for k in KEYS] for z in zs] == [[z[k] for k in KEYS] for z in zb]


def stream_signals(b, ticker="SYN", params=None):
    """Run zones -> events -> tracker day by day; rebuild make_signals-style rows."""
    sz, em, tr = StreamZones(), EventMachine(ticker), SetupTracker(params)
    e1, e2 = [], {}
    dates = list(b.index)
    for i, row in enumerate(b.itertuples()):
        atr, zones = sz.update(row.Index, row.open, row.high, row.low, row.close)
        changed = em.step(row.Index, row.open, row.high, row.low, row.close, atr, zones)
        out = tr.on_day(row.Index, row.low, row.close, changed)
        e1 += [(s["event_id"], s["setup"], s["signal_date"]) for s in out["e1"]]
        for s in out["e2_new"]:
            e2[s["event_id"]] = {"setup": s["setup"], "a": i, "tif": s["tif_days"], "end": None,
                                 "type": s["order_type"], "price": s["order_price"]}
        for eid in out["e2_cancel"]:
            e2[eid]["end"] = i
    last = len(b) - 1
    e2_rows = {(eid, v["setup"], dates[v["a"]], v["type"], v["price"],
                (v["end"] if v["end"] is not None else min(v["a"] + v["tif"], last)) - v["a"])
               for eid, v in e2.items()}
    return set(e1), e2_rows, em.table()


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_tracker_equals_make_signals(seed):
    b = bars_of(seed, n=1200)
    e1, e2, events = stream_signals(b)
    ref = make_signals(b, events)
    r1 = ref[ref.entry_variant == "E1"]
    r2 = ref[ref.entry_variant == "E2"]
    assert e1 == {(r.event_id, r.setup, r.signal_date) for r in r1.itertuples()}
    assert e2 == {(r.event_id, r.setup, r.signal_date, r.order_type, r.order_price, r.valid_days)
                  for r in r2.itertuples()}
    assert len(r1) > 20 and len(r2) > 50


def test_tracker_respects_setup_and_entry_params():
    b = bars_of(5, n=800)
    e1, e2, events = stream_signals(b, params={"setups": ("S2",), "entries": ("E1",)})
    ref = make_signals(b, events, {"setups": ("S2",), "entries": ("E1",)})
    assert e2 == set() and e1 == {(r.event_id, r.setup, r.signal_date) for r in ref.itertuples()}
    assert {s for _, s, _ in e1} <= {"S2"}
