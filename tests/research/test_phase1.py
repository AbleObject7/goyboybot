"""Phase 1 (research spec 6.5): signals -> trades, matched random entries, edge, Gate 2."""
import numpy as np
import pandas as pd
import pytest

from research.phase1_v1 import (STRATEGIES, block_ci, gate2, matched_random, net_return, one_per_ticker,
                                run_phase1, simulate_signals)
from research.synthetic_sr import sticky_universe

DATES = list(pd.bdate_range("2021-01-04", periods=40))


def flat(n=40, px=100.0):
    return pd.DataFrame({"open": px, "high": px + 0.5, "low": px - 0.5, "close": px},
                        index=pd.DatetimeIndex(DATES[:n]))


def signal(sid, day, order_type="market_open", price=None, valid=1, ticker="AAA", setup="S1", entry="E1"):
    return {"signal_id": sid, "event_id": sid, "ticker": ticker, "setup": setup, "entry_variant": entry,
            "signal_date": DATES[day], "order_type": order_type, "order_price": price, "valid_days": valid,
            "stop_distance": 1.0, "target_distance": 2.0, "max_hold": 5, "atr_a": 1.0}


def test_net_return_formula():
    assert net_return(100, 110, 0) == pytest.approx(0.10)
    assert net_return(100, 110, 5) == pytest.approx(110 * 0.9995 / (100 * 1.0005) - 1)


def test_simulate_signals_matches_trade_simulator_rules():
    b = flat()
    b.iloc[3, b.columns.get_loc("high")] = 102.6      # target hit on day 3 (entry day 2 at 100)
    t = simulate_signals(b, pd.DataFrame([signal("a", 1)]))
    r = t.iloc[0]
    assert r["filled"] and r["entry_date"] == DATES[2] and r["entry_price"] == 100
    assert (r["exit_date"], r["exit_price"], r["exit_reason"]) == (DATES[3], 102.0, "target")
    assert r["busy_until"] == DATES[3]


def test_unfilled_resting_order_is_busy_until_its_last_live_day():
    t = simulate_signals(flat(), pd.DataFrame([signal("a", 1, "limit", 90.0, valid=4)]))
    r = t.iloc[0]
    assert not r["filled"] and r["exit_reason"] == "not_filled" and r["busy_until"] == DATES[5]


def test_incomplete_trades_are_flagged_not_dropped():
    t = simulate_signals(flat(8), pd.DataFrame([signal("a", 5)]))
    assert t.iloc[0]["exit_reason"] == "incomplete" and pd.isna(t.iloc[0]["busy_until"])


def test_one_per_ticker_ignores_signals_while_busy():
    b = flat()
    sigs = pd.DataFrame([signal("a", 1), signal("b", 3), signal("c", 7), signal("d", 3, ticker="BBB")])
    t = simulate_signals(b, sigs[sigs.ticker == "AAA"])
    t = pd.concat([t, simulate_signals(b, sigs[sigs.ticker == "BBB"])], ignore_index=True)
    kept = one_per_ticker(t)
    # a: entry day 2, time exit at close of day 6 -> b (day 3) ignored, c (day 7) kept; BBB independent
    assert sorted(kept["signal_id"]) == ["a", "c", "d"]


def test_signal_on_the_exit_day_is_allowed():
    t = simulate_signals(flat(), pd.DataFrame([signal("a", 1), signal("b", 6)]))
    assert sorted(one_per_ticker(t)["signal_id"]) == ["a", "b"]


SPEC = {"n_random": 10, "random_window": 10, "seed": 0, "random_mode": "spec"}


def test_matched_random_entries_spec_window():
    """Spec: entry days within +-10 sessions of the trade's entry day (16), never the same day."""
    b = flat()
    t = simulate_signals(b, pd.DataFrame([signal("a", 15)]))
    r = matched_random(b, t, SPEC)
    assert len(r) == 10 and (r["parent"] == "a").all()
    days = [DATES.index(d) for d in r["signal_date"]]           # random signal day = entry day - 1
    assert all(5 <= d <= 25 and d != 15 for d in days) and len(set(days)) == 10
    assert (r["stop_distance"] == 1.0).all() and (r["order_type"] == "market_open").all()
    pd.testing.assert_frame_equal(r, matched_random(b, t, SPEC))
    assert not r.equals(matched_random(b, t, {**SPEC, "seed": 1}))


def test_matched_random_forward_window():
    """Forward: entry days in the 10 sessions after the trade's entry day."""
    b = flat()
    t = simulate_signals(b, pd.DataFrame([signal("a", 15)]))
    r = matched_random(b, t, {"n_random": 10, "random_window": 10, "seed": 0, "random_mode": "forward"})
    days = [DATES.index(d) for d in r["signal_date"]]
    assert sorted(days) == list(range(16, 26))                 # entry days 17..26, all ten of them


def test_matched_random_period_is_the_default():
    """Period (default): entry days anywhere from the period start, more than 10 sessions from the
    trade's entry day (16), so the control never shares the path the signal was conditioned on."""
    b = flat()
    t = simulate_signals(b, pd.DataFrame([signal("a", 15)]))
    r = matched_random(b, t, {"n_random": 10, "random_window": 10, "seed": 0,
                              "random_start": str(DATES[3].date())})
    entry_days = [DATES.index(d) + 1 for d in r["signal_date"]]
    assert 5 <= len(r) <= 10 and len(set(entry_days)) == len(r)   # randoms that run past the data are dropped
    assert all(d >= 3 and abs(d - 16) > 10 for d in entry_days)


def test_matched_random_near_data_start_uses_available_days():
    t = simulate_signals(flat(), pd.DataFrame([signal("a", 2)]))
    r = matched_random(flat(), t, SPEC)
    days = [DATES.index(d) for d in r["signal_date"]]
    assert min(days) >= 0 and 2 not in days and len(r) == 10


@pytest.mark.slow
def test_default_control_shows_no_edge_on_random_walk():
    """No S/R in the data: the edge over random entries must not be significant. The spec's
    symmetric window fails this (S2/E1 about -0.8%, CI far below 0)."""
    bars = sticky_universe(n_tickers=40, n_days=2000, bounce_prob=0.0, seed=1, spacing=0.12)
    rep, _ = run_phase1(bars, "2011-01-03", "2017-08-31", {"n_boot": 1000, "n_seeds": 2})
    for k in ("S1+S2/E1", "S1/E1", "S2/E1"):
        m, lo, hi = rep["strategies"][k]["edge"][5]
        assert lo < 0 < hi, (k, m, lo, hi)
    spec, _ = run_phase1(bars, "2011-01-03", "2017-08-31", {"n_boot": 1000, "n_seeds": 2, "random_mode": "spec"})
    assert spec["strategies"]["S2/E1"]["edge"][5][2] < 0     # the bias the default control removes


def test_block_ci():
    vals = np.array([1.0] * 10 + [3.0] * 10)
    blocks = np.array([0] * 10 + [1] * 10)
    m, lo, hi = block_ci(vals, blocks, n_boot=500, seed=0)
    assert m == pytest.approx(2.0) and lo == pytest.approx(1.0) and hi == pytest.approx(3.0)
    m, lo, hi = block_ci(np.full(5, 0.2), np.zeros(5, int), n_boot=50, seed=0)
    assert lo == hi == pytest.approx(0.2)


def test_gate2_rules():
    ok = {"edge": {5: (0.004, 0.001, 0.007), 10: (0.001, -0.002, 0.004)}, "placebo_edge": {5: 0.0}}
    assert gate2(ok)["passes"]
    assert not gate2({**ok, "edge": {5: (0.004, -0.0001, 0.007), 10: ok["edge"][10]}})["passes"]  # CI
    assert not gate2({**ok, "edge": {5: ok["edge"][5], 10: (-0.0001, -0.003, 0.002)}})["passes"]  # 10 bps
    assert not gate2({**ok, "placebo_edge": {5: 0.005}})["passes"]                                   # placebo
    assert not gate2({**ok, "placebo_edge": {5: None}})["passes"]       # no placebo trades: can't pass


def test_strategies_cover_spec_variants():
    assert set(STRATEGIES) >= {"S1+S2/E1", "S1+S2/E2", "S1/E1", "S1/E2", "S2/E1", "S2/E2"}


@pytest.fixture(scope="module")
def small_run():
    bars = sticky_universe(n_tickers=4, n_days=800, bounce_prob=0.8, seed=3)
    return bars, run_phase1(bars, "2010-09-01", "2013-01-31", {"n_boot": 100, "n_seeds": 5})


def test_run_phase1_smoke(small_run):
    bars, (rep, tables) = small_run
    assert set(rep["strategies"]) == set(STRATEGIES)
    s = rep["strategies"]["S1+S2/E1"]
    assert s["n_trades"] > 10 and s["n_random"] >= 5 * s["n_trades"]
    assert set(s["edge"]) == {2, 5, 10, 20}
    assert "passes" in s["gate2"] and rep["primary"] == "S1+S2/E1"
    t = tables["trades_real"]
    assert t["signal_date"].between(pd.Timestamp("2010-09-01"), pd.Timestamp("2013-01-31")).all()
    assert "portfolio" in s and len(s["portfolio"]["random_k"]["total_return"]) == 5


TEST_SPLITS = ("status: provisional\ndevelopment: [2005-01-01, 2017-12-31]\n"
               "validation: [2018-01-01, 2020-12-31]\ntest: [2021-01-01, 2025-12-31]\n")


def splits_file(tmp_path):
    """Test-only splits, so these tests never depend on the frozen configs/splits.yaml."""
    f = tmp_path / "splits.yaml"
    f.write_text(TEST_SPLITS)
    return str(f)


def test_cli_writes_report_and_registry(tmp_path):
    from research.phase1_v1 import main
    bars = sticky_universe(n_tickers=2, n_days=600, bounce_prob=0.8, seed=4)
    bars.to_parquet(tmp_path / "bars.parquet")
    reg = tmp_path / "reg.parquet"
    rep = main(["--bars", str(tmp_path / "bars.parquet"), "--start", "2010-06-01", "--end", "2012-04-30",
                "--out", str(tmp_path / "p1"), "--n-boot", "50", "--n-seeds", "2", "--registry", str(reg), "--splits", splits_file(tmp_path)])
    for f in ("trades_real.parquet", "random_real.parquet", "report.json", "report.txt"):
        assert (tmp_path / "p1" / f).exists()
    r = pd.read_parquet(reg)
    assert list(r["kind"]) == ["phase1"] and r["run_id"].iloc[0] == rep["run_id"]


def test_run_phase1_never_uses_data_after_end(small_run):
    bars, (rep, _) = small_run
    cut = bars[pd.to_datetime(bars["date"]) <= pd.Timestamp("2013-01-31")]
    rep2, _ = run_phase1(cut, "2010-09-01", "2013-01-31", {"n_boot": 100, "n_seeds": 5})
    for k in STRATEGIES:
        assert rep["strategies"][k]["edge"] == rep2["strategies"][k]["edge"]
