"""Synthetic training tables where the right answer is known (section 5 of the brief).

    python -m ml.synthetic --rows 20000 --start 2010-01-01 --end 2024-12-31 --signal planted --seed 1 --out synthetic_planted.parquet
    python -m ml.synthetic ... --signal none --out synthetic_null.parquet
    python -m ml.synthetic ... --schema alt --out synthetic_alt.parquet     # other column and feature names

What is planted (``--signal planted``)
--------------------------------------
Outcome probabilities come from a multinomial logit with logits ``[target, stop, timeout] =
[b_t + s, b_s - s, 0]`` where ``s`` is a standardised score of five features:

  1. ``f_zone_width``     NON-LINEAR: a bell around 0.75 ATR (mid-width zones work best)
  2. ``f_approach_speed`` linear, positive
  3. ``f_dist_next_zone`` saturating (tanh) room-to-run effect, positive
  4. ``f_approach_speed`` x ``f_rel_volume``  INTERACTION: ``f_rel_volume`` has no effect on its own
  5. ``f_market_trend``   DRIFTING EFFECT: its weight goes linearly from +0.8 (first year) to -0.2 (last year)

All other features (15 of 20) are noise, some correlated with each other. ``--signal none`` uses the
same features but ``s = 0``: labels are independent of every feature. The intercepts ``b_t, b_s`` are
solved so the overall mix is about 30% target / 45% stop / 25% timeout.

Structure: many trades on busy days (lognormal day weights); entry the trading day after the signal;
target/stop exit 1-5 sessions after entry, timeout exits at session 5 (entry day = session 1);
about 5% missing values spread over the features; setup S1 (60%) / S2 (40%).
``r_realized`` = +2 - cost_r (target), -1 - cost_r (stop), clip(N(0.1, 0.55), -1, 2) - cost_r (timeout),
``cost_r`` = 0.05 for every trade (10 bps round trip on a 2% stop). It is constant on purpose: ``r_realized`` includes it and the EV
ranking subtracts it, so a cost that varied with a feature would be a genuine edge even in the null table. Setup S2 has a
slightly lower target rate in the planted table only. Business days only (no holidays).
Deterministic for a given seed. A ``<out>.meta.json`` file next to the table repeats this description.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PLANTED_FEATURES = ["f_zone_width", "f_approach_speed", "f_dist_next_zone", "f_rel_volume", "f_market_trend"]

ALT_COLUMNS = {
    "signal_id": "id", "ticker": "symbol", "signal_date": "date_signal", "entry_date": "date_entry",
    "exit_date": "date_exit", "setup": "kind", "label": "outcome", "r_realized": "r_net", "cost_r": "cost_in_r",
}
ALT_FEATURES = {
    "f_zone_width": "f_width", "f_zone_age": "f_age", "f_pivot_count": "f_pivots", "f_approach_speed": "f_speed",
    "f_dist_next_zone": "f_room", "f_atr_pct": "f_atrp", "f_vol_ratio": "f_volratio", "f_rel_volume": "f_relvol",
    "f_ret_5d": "f_mom5", "f_ret_20d": "f_mom20", "f_rel_strength": "f_rs", "f_market_trend": "f_trend",
    "f_gap_pct": "f_gap", "f_range_pos": "f_posrange",
}
TARGET_MIX = {"target": 0.30, "stop": 0.45, "timeout": 0.25}


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-12)


def generate(rows: int, start: str, end: str, signal: str = "planted", seed: int = 1, schema: str = "default"):
    """Return ``(table, meta)``. ``signal`` is ``planted`` or ``none``; ``schema`` is ``default`` or ``alt``."""
    if signal not in ("planted", "none"):
        raise ValueError("signal must be 'planted' or 'none'")
    if schema not in ("default", "alt"):
        raise ValueError("schema must be 'default' or 'alt'")
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    days = days[:-8] if len(days) > 40 else days  # leave room for exits inside the range
    n_days = len(days)
    # busy days: smoothed lognormal activity so signals cluster
    act = np.exp(rng.normal(0, 0.7, n_days))
    act = np.convolve(act, np.ones(5) / 5, mode="same")
    day_idx = np.sort(rng.choice(n_days, size=rows, p=act / act.sum()))
    signal_date = days[day_idx]

    market = np.convolve(rng.normal(0, 1, n_days), np.ones(20) / 8, mode="same")
    market = np.clip(market / max(market.std(), 1e-9) * 0.5, -1.5, 1.5)
    f: dict[str, np.ndarray] = {}
    f["f_zone_width"] = rng.uniform(0.5, 1.0, rows)
    f["f_zone_age"] = rng.integers(1, 121, rows).astype(float)
    f["f_touch_count"] = (2 + rng.poisson(1.2, rows)).astype(float)
    f["f_pivot_count"] = (2 + rng.poisson(1.0, rows)).astype(float)
    f["f_approach_speed"] = rng.normal(0, 1, rows)
    f["f_dist_next_zone"] = rng.exponential(1.5, rows)
    f["f_atr_pct"] = np.clip(np.exp(rng.normal(0.65, 0.4, rows)), 0.5, 6.0)
    f["f_vol_ratio"] = np.exp(rng.normal(0, 0.3, rows))
    f["f_rel_volume"] = np.exp(rng.normal(0, 0.4, rows))
    common = rng.normal(0, 1, rows)
    f["f_ret_1d"] = 1.2 * (0.4 * common + 0.9 * rng.normal(0, 1, rows))
    f["f_ret_5d"] = 2.5 * (0.5 * common + 0.85 * rng.normal(0, 1, rows))
    f["f_ret_20d"] = 5.0 * (0.6 * common + 0.8 * rng.normal(0, 1, rows))
    f["f_rel_strength"] = 0.5 * _z(f["f_ret_20d"]) + 0.85 * rng.normal(0, 1, rows)
    f["f_market_trend"] = np.clip(market[day_idx] + rng.normal(0, 0.15, rows), -2, 2)
    f["f_gap_pct"] = rng.normal(0, 0.8, rows)
    f["f_dist_high_120"] = np.abs(rng.normal(0, 6, rows))
    f["f_dist_low_120"] = np.abs(rng.normal(0, 8, rows))
    f["f_sector_rs"] = rng.normal(0, 1, rows)
    f["f_day_of_week"] = signal_date.dayofweek.to_numpy().astype(float)
    f["f_range_pos"] = rng.uniform(0, 1, rows)

    span = max((days[-1] - days[0]).days, 1)
    t = ((signal_date - days[0]).days.to_numpy() / span)
    drift = 0.8 - 1.0 * t  # +0.8 -> -0.2 across the years
    bell = np.exp(-(((f["f_zone_width"] - 0.75) / 0.12) ** 2))
    score = (1.2 * _z(bell) + 0.6 * f["f_approach_speed"] + 0.7 * _z(np.tanh(f["f_dist_next_zone"] - 1.5))
             + 0.5 * _z(f["f_approach_speed"] * _z(np.log(f["f_rel_volume"]))) + drift * f["f_market_trend"])
    s = _z(score) if signal == "planted" else np.zeros(rows)

    setup = np.where(rng.random(rows) < 0.6, "S1", "S2")
    shift_setup = np.where(setup == "S2", -0.1, 0.0) if signal == "planted" else np.zeros(rows)
    bt, bs = 0.0, 0.0
    for _ in range(60):  # solve intercepts for the target mix
        lt, ls = bt + s + shift_setup, bs - s
        e = np.exp(np.stack([lt, ls, np.zeros(rows)], 1))
        p = e / e.sum(1, keepdims=True)
        bt += np.log(TARGET_MIX["target"] / p[:, 0].mean())
        bs += np.log(TARGET_MIX["stop"] / p[:, 1].mean())
    cum = np.cumsum(p, axis=1)
    pick = (rng.random(rows)[:, None] > cum).sum(1)
    label = np.array(["target", "stop", "timeout"])[np.minimum(pick, 2)]

    entry = np.busday_offset(signal_date.values.astype("datetime64[D]"), 1, roll="forward")
    k = np.where(label == "timeout", 5, rng.choice([1, 2, 3, 4, 5], size=rows, p=[.30, .25, .20, .15, .10]))
    exit_ = np.busday_offset(entry, k - 1)
    cost_r = np.full(rows, 0.05)  # constant: a cost that varied with a feature would be exploitable even in the null table
    r_to = np.clip(rng.normal(0.1, 0.55, rows), -1, 2)
    r = np.where(label == "target", 2.0, np.where(label == "stop", -1.0, r_to)) - cost_r

    miss_rate = {name: (rng.uniform(0.02, 0.08) if name in PLANTED_FEATURES else rng.uniform(0.0, 0.1)) for name in f}
    miss_rate["f_day_of_week"] = 0.0
    for name, rate in miss_rate.items():
        f[name] = np.where(rng.random(rows) < rate, np.nan, f[name])

    table = pd.DataFrame({
        "signal_id": [f"SYN-{i:07d}" for i in range(rows)],
        "ticker": [f"T{j:03d}" for j in rng.integers(0, 300, rows)],
        "signal_date": signal_date.values.astype("datetime64[ns]"),
        "entry_date": entry.astype("datetime64[ns]"),
        "exit_date": exit_.astype("datetime64[ns]"),
        "setup": setup,
        **{name: f[name] for name in f},
        "label": label, "r_realized": r, "cost_r": cost_r,
    })
    colmap: dict[str, str] = {}
    if schema == "alt":
        keep = list(ALT_FEATURES)
        table = table[[c for c in table.columns if not c.startswith("f_") or c in keep]]
        rename = {**ALT_COLUMNS, **ALT_FEATURES}
        table = table.rename(columns=rename)
        colmap = {v: k for k, v in ALT_COLUMNS.items()}  # feature names stay as they are
    for col in [c for c in table.columns if "date" in c or c in ALT_COLUMNS.values() and "date" in c]:
        table[col] = pd.to_datetime(table[col]).dt.date
    meta = {
        "rows": rows, "start": start, "end": end, "signal": signal, "seed": seed, "schema": schema,
        "label_mix": {k: round(float((label == k).mean()), 4) for k in TARGET_MIX},
        "planted_features": PLANTED_FEATURES if signal == "planted" else [],
        "planted_detail": {
            "f_zone_width": "non-linear bell around 0.75 ATR", "f_approach_speed": "linear, positive",
            "f_dist_next_zone": "saturating tanh, positive", "f_rel_volume": "only through its interaction with f_approach_speed",
            "f_market_trend": "weight drifts from +0.8 to -0.2 over the date range"} if signal == "planted" else {},
        "missing_share": round(float(np.mean([np.isnan(f[n]).mean() for n in f])), 4),
        "column_map_for_config": colmap,
        "feature_names": [c for c in table.columns if c.startswith("f_")],
    }
    return table, meta


def write(table: pd.DataFrame, meta: dict, out: str) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m ml.synthetic", description="Generate a synthetic training table.")
    p.add_argument("--rows", type=int, default=20000)
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--signal", choices=["planted", "none"], default="planted")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--schema", choices=["default", "alt"], default="default")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    table, meta = generate(a.rows, a.start, a.end, a.signal, a.seed, a.schema)
    write(table, meta, a.out)
    print(f"wrote {a.out}: {len(table)} rows, {len(meta['feature_names'])} features, mix {meta['label_mix']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
