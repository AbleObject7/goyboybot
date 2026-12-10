"""strategies/sr_rules_v1 run in the engine must take exactly the trades the Phase 1 research
pipeline computes (make_signals -> simulate_signals -> one_per_ticker), when slots and cash
never bind (ENGINE_SPEC M6 cross-check)."""
from pathlib import Path

import pandas as pd
import pytest

from engine.feed_temp import DataFeed
from engine.runner import Runner
from engine.strategy_loader import load_strategy
from layers.events.events_v1 import event_history
from layers.setups.setups_v1 import make_signals
from layers.universe.liquidity_v1 import filter_events, universe_mask
from research.phase1_v1 import one_per_ticker, simulate_signals
from research.synthetic_sr import sticky_universe
from tests.engine.helpers import config

ROOT = Path(__file__).resolve().parents[2]


def research_trades(df, entry, universe=None):
    out = []
    mask = universe_mask(df, universe) if universe else None
    for tkr, g in df.groupby("ticker"):
        b = g.set_index(pd.DatetimeIndex(pd.to_datetime(g["date"])))[["open", "high", "low", "close"]]
        ev = filter_events(event_history(b, tkr), mask)
        sigs = make_signals(b, ev, {"entries": (entry,)})
        tr = simulate_signals(b, sigs)
        tr = one_per_ticker(tr)
        out.append(tr[tr["filled"] & (tr["exit_reason"] != "incomplete")])
    t = pd.concat(out, ignore_index=True)
    return {(r.ticker, pd.Timestamp(r.entry_date), round(float(r.entry_price), 10),
             pd.Timestamp(r.exit_date), round(float(r.exit_price), 10), r.exit_reason) for r in t.itertuples()}


def engine_trades(tmp_path, df, entry, universe=None):
    s = load_strategy(ROOT / "strategies" / "sr_rules_v1.py")
    params = {**s.params, "entry": entry, "max_positions": 10_000, "risk_per_trade": 1e-6, "draw": False,
              "universe": universe}
    cfg = config(tmp_path, cash=1e9, commission_bps=0.0, slippage_bps=0.0)
    r = Runner(cfg, s.instance(), params=params, feed=DataFeed.from_frame(df), run_id=f"sr_{entry}",
               strategy_meta=s.meta)
    r.run()
    return {(t["ticker"], pd.Timestamp(t["entry_date"]), round(float(t["entry_price"]), 10),
             pd.Timestamp(t["exit_date"]), round(float(t["exit_price"]), 10), t["exit_reason"])
            for t in r.account.trades}


@pytest.mark.parametrize("entry", ["E1", "E2"])
def test_engine_strategy_matches_research_trades(tmp_path, entry):
    df = sticky_universe(n_tickers=3, n_days=700, bounce_prob=0.8, seed=7)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    ref = research_trades(df, entry)
    got = engine_trades(tmp_path, df, entry)
    assert len(ref) > 15
    assert got == ref


U = {"window": 20, "min_dollar_volume": 5e7, "min_price": 5.0, "exclude": ["S02"]}


@pytest.mark.parametrize("entry", ["E1", "E2"])
def test_engine_universe_matches_research(tmp_path, entry):
    """S01 drops out of the universe for a stretch, S02 is excluded: both must agree on which events trade."""
    df = sticky_universe(n_tickers=3, n_days=700, bounce_prob=0.8, seed=7)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    s01 = df.ticker == "S01"
    idx = df.index[s01]
    df.loc[idx[:300], "volume"] = 1e3                          # illiquid at first: tracked from day ~300
    df.loc[idx[450:520], "volume"] = 1e3                       # and illiquid again for a stretch
    ref = research_trades(df, entry, U)
    got = engine_trades(tmp_path, df, entry, U)
    assert got == ref
    assert {t for t, *_ in ref} == {"S00", "S01"}
    assert len(ref) < len(research_trades(df, entry)) and len(ref) > 5
