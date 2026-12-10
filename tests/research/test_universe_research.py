"""The liquidity universe in Phase 0 and Phase 1: only events whose ticker is in the universe on the
activation day count, real and placebo alike (and the null check uses the real data's universe)."""
import pandas as pd

from layers.universe.liquidity_v1 import universe_mask
from research.phase0_v1 import run_phase0
from research.phase1_v1 import build_tables
from research.synthetic_sr import sticky_universe


def bars():
    b = sticky_universe(n_tickers=3, n_days=600, bounce_prob=0.8, seed=5)
    b.loc[b.ticker == "S01", "volume"] = 10.0              # S01 never liquid enough
    return b


U = {"window": 20, "min_dollar_volume": 1e6, "min_price": 5.0, "exclude": ("S02",)}


def test_phase0_keeps_only_universe_events():
    b = bars()
    _, real_all, plac_all = run_phase0(b, "2010-06-01", "2012-04-30", {"n_boot": 50})
    rep, real, plac = run_phase0(b, "2010-06-01", "2012-04-30", {"n_boot": 50, "universe": U})
    assert set(real_all.ticker) == {"S00", "S01", "S02"} and set(real.ticker) == {"S00"}
    assert set(plac.ticker) <= {"S00"}
    m = universe_mask(b, U)
    assert all(m[(t, pd.Timestamp(d))] for t, d in zip(real.ticker, real.activation_date))
    assert len(real) == (real_all.ticker == "S00").sum() - sum(
        not m[(t, pd.Timestamp(d))] for t, d in zip(real_all.ticker, real_all.activation_date) if t == "S00")


def test_phase1_signals_only_from_universe_events():
    b = bars()
    tables, _ = build_tables(b, {"universe": U, "n_random": 2})
    assert set(tables["trades_real"].ticker) == {"S00"} and set(tables["trades_placebo"].ticker) <= {"S00"}
    tables_all, _ = build_tables(b, {"n_random": 2})
    assert set(tables_all["trades_real"].ticker) == {"S00", "S01", "S02"}


def test_phase0_skip_and_workers_change_nothing():
    """Skipping never-liquid tickers and running tickers in parallel give exactly the same events."""
    from layers.universe.liquidity_v1 import filter_events
    from research.phase0_v1 import iter_tickers, run_ticker, run_universe
    b = bars()
    m = universe_mask(b, U)
    ref_r, ref_p = [], []
    for t, g in iter_tickers(b):                           # plain loop over every ticker, then filter
        r, p = run_ticker(g, t)
        ref_r.append(filter_events(r, m))
        ref_p.append(filter_events(p, m))
    ref_r, ref_p = pd.concat(ref_r, ignore_index=True), pd.concat(ref_p, ignore_index=True)
    for w in (1, 2):
        r, p, _ = run_universe(b, mask=m, workers=w)
        pd.testing.assert_frame_equal(r, ref_r)
        pd.testing.assert_frame_equal(p, ref_p)
    assert len(ref_r) > 0


def test_phase1_workers_change_nothing():
    """Phase 1 tables are identical with tickers run in parallel processes."""
    b = bars()
    U2 = {**U, "exclude": ()}
    ref, cal = build_tables(b, {"universe": U2, "n_random": 2})
    par, cal2 = build_tables(b, {"universe": U2, "n_random": 2, "workers": 2})
    assert cal == cal2
    for k in ref:
        pd.testing.assert_frame_equal(par[k], ref[k])
    assert len(ref["trades_real"]) > 0
