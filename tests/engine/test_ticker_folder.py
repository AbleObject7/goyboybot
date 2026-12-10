"""Loading a ticker folder as-is (one Parquet file per ticker under daily/, as the downloaded
ticker_data download): conversion to the engine bar format and the cleaning rules."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from engine.feed_temp import DataFeed
from engine.ticker_folder import is_ticker_folder, load_bars, load_ticker_folder

DATES = pd.bdate_range("2020-01-06", periods=40)


def write(folder, ticker, rows, dates=None, adj=None):
    """rows: list of (o, h, l, c, v). Same layout as the real files: date index, ticker column."""
    dates = DATES[: len(rows)] if dates is None else dates
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=pd.DatetimeIndex(dates, name="date"))
    df.insert(0, "ticker", ticker)
    df["adj_close"] = df["close"] if adj is None else adj
    (folder / "daily").mkdir(parents=True, exist_ok=True)
    df.to_parquet(folder / "daily" / f"{ticker}.parquet")


def flat_rows(n, px=10.0):
    return [(px, px + 0.5, px - 0.5, px, 1000.0)] * n


@pytest.fixture
def folder(tmp_path):
    write(tmp_path, "SPY", flat_rows(40, 300.0))
    write(tmp_path, "AAA", flat_rows(40))
    return tmp_path


def test_detects_folder_root_and_daily_dir(folder, tmp_path):
    assert is_ticker_folder(folder) and is_ticker_folder(folder / "daily")
    (tmp_path / "x.parquet").write_bytes(b"")
    assert not is_ticker_folder(tmp_path / "x.parquet") and not is_ticker_folder(tmp_path / "nothing")


def test_converts_to_engine_bar_format(folder):
    res = load_ticker_folder(folder)
    b = res.bars
    assert list(b.columns) == ["ticker", "date", "open", "high", "low", "close", "volume", "close_tr"]
    assert set(b.ticker) == {"SPY", "AAA"} and len(b) == 80
    assert all(isinstance(d, dt.date) and not isinstance(d, dt.datetime) for d in b.date)
    assert b.equals(b.sort_values(["ticker", "date"]).reset_index(drop=True))
    assert res.calendar == [d.date() for d in DATES]           # from SPY
    assert load_bars(folder).equals(b) and load_bars(folder / "daily").equals(b)


def test_cleaning_rules_and_report(folder):
    rows = flat_rows(40)
    rows[3] = (np.nan, 10.5, 9.5, 10.0, 1000.0)                 # C1 missing price: dropped
    rows[4] = (10.0, 10.5, 0.0, 10.0, 1000.0)                   # C2 non-positive: dropped
    rows[5] = (10.0, 10.2, 9.9, 10.4, 1000.0)                   # C3 close above high: high widened to 10.4
    rows[6] = (9.7, 10.5, 9.8, 10.0, np.nan)                    # C3 open below low: low widened; C7 volume -> 0
    write(folder, "BBB", rows)
    res = load_ticker_folder(folder)
    g = res.bars[res.bars.ticker == "BBB"].set_index("date")
    assert len(g) == 38 and DATES[3].date() not in g.index and DATES[4].date() not in g.index
    assert g.loc[DATES[5].date(), "high"] == 10.4 and g.loc[DATES[6].date(), "low"] == 9.7
    assert g.loc[DATES[6].date(), "volume"] == 0.0
    r = res.report
    assert r["rows_dropped"]["missing_price"] == 1 and r["rows_dropped"]["non_positive_price"] == 1
    assert r["rows_repaired"]["high_low_widened"] == 2 and r["rows_repaired"]["missing_volume"] == 1
    assert r["tickers_loaded"] == 3


def test_rows_off_the_calendar_are_dropped(folder):
    extra = pd.DatetimeIndex([pd.Timestamp("2020-01-03")]).append(DATES[:10])   # a day before SPY starts
    write(folder, "CCC", flat_rows(11), dates=extra)
    res = load_ticker_folder(folder)
    assert (res.bars.ticker == "CCC").sum() == 10 and res.report["rows_dropped"]["off_calendar"] == 1


def test_long_gap_keeps_only_the_latest_segment(folder):
    """A long hole usually means a reused symbol (a different company later): keep the part after it."""
    d = DATES[:5].append(DATES[30:40])                          # 25 sessions missing
    write(folder, "OLD", flat_rows(15), dates=d)
    d2 = DATES[:5].append(DATES[12:40])                         # 7 missing: a halt, kept
    write(folder, "HALT", flat_rows(33), dates=d2)
    res = load_ticker_folder(folder, max_gap=20)
    old = res.bars[res.bars.ticker == "OLD"]
    assert len(old) == 10 and old.date.min() == DATES[30].date()
    assert (res.bars.ticker == "HALT").sum() == 33
    assert res.report["rows_dropped"]["before_long_gap"] == 5 and res.report["tickers_cut_at_gap"] == ["OLD"]


def test_close_tr_from_dividend_steps(folder):
    rows = flat_rows(10, 20.0)
    adj = [18.0] * 4 + [19.0] * 3 + [20.2] + [np.nan] * 2      # one dividend; a step on the final value; then none
    write(folder, "DIV", rows, adj=adj)
    res = load_ticker_folder(folder)
    g = res.bars[res.bars.ticker == "DIV"].close_tr.to_numpy()
    assert np.isclose(g[4] / g[3], 0.95 / 0.9)                 # the dividend step is kept
    assert np.allclose(g[4:], 20.0) and np.allclose(g[:4], 20.0 * 0.9 / 0.95)   # final step ignored; = close at the end
    assert res.report["adj_last_value_ignored"] == 1


def test_close_tr_ignores_scale_and_split_steps(folder):
    """A constant scale difference (seen: CRWD x4) and a > 15% step are not dividends."""
    write(folder, "SCALE", flat_rows(10, 20.0), adj=[80.0] * 10)
    write(folder, "STEP", flat_rows(10, 20.0), adj=[10.0] * 5 + [20.0] * 5)
    res = load_ticker_folder(folder)
    for t in ("SCALE", "STEP"):
        g = res.bars[res.bars.ticker == t]
        assert np.allclose(g.close_tr, g.close), t
    assert res.report["adj_steps_ignored"] == 1


def test_unadjusted_split_is_repaired(folder):
    """GSAT 2025: the OHLC missed a 1-for-15 reverse split; adj_close is continuous across it."""
    rows = [(1.5, 1.6, 1.4, 1.5, 15000.0)] * 10 + [(22.5, 24.0, 21.0, 22.5, 1000.0)] * 10
    adj = [22.5] * 20
    write(folder, "RS", rows, adj=adj)
    res = load_ticker_folder(folder)
    g = res.bars[res.bars.ticker == "RS"]
    assert np.allclose(g.close, 22.5) and np.allclose(g.high.iloc[:10], 24.0) and np.allclose(g.volume, 1000.0)
    assert res.report["splits_repaired"] == 1 and res.report["tickers_split_repaired"] == ["RS"]


def test_real_crash_is_not_a_split(folder):
    """A 60% fall that adj_close shows too is a real move, not a split."""
    rows = [(10.0, 10.5, 9.5, 10.0, 1000.0)] * 5 + [(4.0, 4.2, 3.8, 4.0, 1000.0)] * 5
    write(folder, "CRASH", rows)                                 # adj_close = close
    res = load_ticker_folder(folder)
    g = res.bars[res.bars.ticker == "CRASH"]
    assert np.allclose(g.close.iloc[:5], 10.0) and res.report["splits_repaired"] == 0


def test_no_adjusted_close_falls_back_to_close(folder):
    write(folder, "NOADJ", flat_rows(10), adj=[np.nan] * 10)
    res = load_ticker_folder(folder)
    g = res.bars[res.bars.ticker == "NOADJ"]
    assert (g.close_tr == g.close).all() and res.report["tickers_without_adj_close"] == ["NOADJ"]


def test_empty_ticker_is_skipped_and_reported(folder):
    write(folder, "EMPTY", [(np.nan,) * 4 + (0.0,)] * 5)
    res = load_ticker_folder(folder)
    assert "EMPTY" not in set(res.bars.ticker) and res.report["tickers_empty"] == ["EMPTY"]


def test_ticker_and_end_filters(folder):
    write(folder, "BBB", flat_rows(40))
    res = load_ticker_folder(folder, tickers=["aaa"], end="2020-01-31")
    assert set(res.bars.ticker) == {"AAA", "SPY"}                # SPY always kept: calendar and benchmark
    assert res.bars.date.max() <= dt.date(2020, 1, 31) and res.calendar[-1] <= dt.date(2020, 1, 31)


def test_suggested_end_ignores_a_few_late_tickers(folder):
    for k in range(20):
        write(folder, f"T{k:02d}", flat_rows(30))                # most tickers end on DATES[29]
    res = load_ticker_folder(folder)                             # SPY and AAA run to DATES[39]
    assert res.report["suggested_end"] == str(DATES[29].date())


def test_feed_reads_a_ticker_folder(folder):
    feed = DataFeed(folder, start=DATES[5].date(), warmup=2)
    ref = DataFeed.from_frame(load_ticker_folder(folder).bars, start=DATES[5].date(), warmup=2,
                              calendar=[d.date() for d in DATES])
    assert feed.calendar() == ref.calendar()
    for d in feed.calendar()[feed.calendar().index(DATES[5].date()):feed.calendar().index(DATES[10].date()) + 1]:
        feed.set_today(d)                                        # the feed only steps one day at a time
        ref.set_today(d)
    assert feed.bar("AAA") == ref.bar("AAA") and "close_tr" in feed.bar("AAA")


def test_load_bars_passes_plain_parquet_through(tmp_path):
    df = pd.DataFrame({"ticker": ["A"], "date": [dt.date(2020, 1, 6)], "open": [1.0], "high": [1.0],
                       "low": [1.0], "close": [1.0], "volume": [1.0]})
    df.to_parquet(tmp_path / "b.parquet")
    assert load_bars(tmp_path / "b.parquet").equals(pd.read_parquet(tmp_path / "b.parquet"))
