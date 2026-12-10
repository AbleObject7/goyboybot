"""Phase 0 diagnostic (development only, 500-ticker sample): room from each event zone to the nearest other real zone."""
import os
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from engine.ticker_folder import load_bars
from layers.zones.zones_v1 import zone_maps
from research.phase0_v1 import ELIGIBLE, iter_tickers
F="runs/phase0/dev_2011_2019_liquid/"

def room(job):
    t, g, evs = job
    want = {}
    for e in evs: want.setdefault(e["activation_date"], []).append(e)
    out = []
    for d, atr, zones in zone_maps(g):
        if d not in want: continue
        for e in want[d]:
            lo, hi, a = e["lower"], e["upper"], e["atr_a"]
            others = [(z["lower"], z["upper"]) for z in zones if z["upper"] < lo or z["lower"] > hi]
            above = min([zl - hi for zl, zu in others if zl > hi], default=np.inf) / a
            below = min([lo - zu for zl, zu in others if zu < lo], default=np.inf) / a
            sup = e["side"] == "support"
            out.append({"event_id": e["event_id"], "kind": e["kind"],
                        "room_react": above if sup else below, "room_break": below if sup else above})
    return out

if __name__ == "__main__":
    r = pd.read_parquet(F+"events_real.parquet").assign(kind="real")
    p = pd.read_parquet(F+"events_placebo.parquet").assign(kind="placebo")
    ev = pd.concat([r, p]); ev = ev[ev.resolution.isin(ELIGIBLE)]
    rng = np.random.default_rng(0)
    tick = sorted(rng.choice(sorted(ev.ticker.unique()), 500, replace=False))
    ev = ev[ev.ticker.isin(tick)]
    bars = load_bars(os.environ.get("TICKER_DATA", "../ticker_data/ticker_data"), tickers=tick)
    bars = bars[pd.to_datetime(bars.date) <= pd.Timestamp("2019-12-31")]
    cols = ["event_id","kind","lower","upper","atr_a","side","activation_date"]
    by_t = {t: g[cols].to_dict("records") for t, g in ev.groupby("ticker")}
    jobs = [(t, g, by_t[t]) for t, g in iter_tickers(bars) if t in by_t]
    with ProcessPoolExecutor(8) as ex: res = [x for o in ex.map(room, jobs, chunksize=4) for x in o]
    rm = pd.DataFrame(res)
    m = ev.merge(rm, on=["event_id","kind"]).drop_duplicates(["event_id","kind"])
    m["y"] = (m.resolution=="reaction").astype(float)
    print("sample: 500 tickers; events", m.groupby("kind").size().to_dict())
    b = [-0.01, 0.5, 1, 2, 4, np.inf]
    for col in ("room_react","room_break"):
        print(f"\nP(reaction) by {col} (ATR to the nearest other real zone):")
        t = m.groupby(["kind", pd.cut(m[col], b)], observed=True).y.agg(["mean","size"]).unstack(0)
        t[("delta","pp")] = 100*(t[("mean","real")]-t[("mean","placebo")]); print(t.round(3).to_string())
    print("\nshare with a real zone within 1 ATR on the reaction side:", m.groupby("kind").room_react.apply(lambda s:(s<=1).mean()).round(3).to_dict())
    print("share with a real zone within 1 ATR on the break side:", m.groupby("kind").room_break.apply(lambda s:(s<=1).mean()).round(3).to_dict())
    # delta among events with clear room on BOTH sides (> 1 ATR): both barriers in open air
    c = m[(m.room_react>1)&(m.room_break>1)]
    for side in ("support","resistance",None):
        cc = c if side is None else c[c.side==side]
        g = cc.groupby("kind").y.agg(["mean","size"]); print("clear both sides", side or "all", g.round(3).to_dict("index"), "delta %+.2f pp"%(100*(g.loc["real","mean"]-g.loc["placebo","mean"])))
    m[["event_id","kind","room_react","room_break"]].to_parquet(F+"diag_room_sample.parquet")
