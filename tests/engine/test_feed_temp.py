"""Temporary data feed: look-ahead guard, missing bars, copies, synthetic data."""
import datetime as dt

import pandas as pd
import pytest

from engine.feed_temp import DataFeed, LookAheadError, generate_synthetic

from tests.engine.helpers import make_bars

ROWS = [(100 + i, 101 + i, 99 + i, 100 + i) for i in range(10)]


@pytest.fixture
def feed():
    df, dates = make_bars(ROWS, skip={4})
    return DataFeed.from_frame(df), dates


def test_reading_before_set_today_raises(feed):
    f, _ = feed
    with pytest.raises(LookAheadError):
        f.bar("AAA")


def test_history_never_includes_tomorrow(feed):
    f, dates = feed
    for d in dates:
        f.set_today(d)
        h = f.history("AAA", 100)
        assert h["date"].max() <= d
        assert (f.history_all(100)["date"] <= d).all()


def test_future_reads_raise(feed):
    f, dates = feed
    for d in dates[:3]:
        f.set_today(d)
    with pytest.raises(LookAheadError):
        f.bar("AAA", date=dates[3])
    with pytest.raises(LookAheadError):
        f.history("AAA", 5, end=dates[3])
    assert f.bar("AAA", date=dates[1])["close"] == 101


def test_set_today_only_forward_one_day(feed):
    f, dates = feed
    f.set_today(dates[0])
    with pytest.raises(LookAheadError):
        f.set_today(dates[2])  # skipping a day
    f.set_today(dates[1])
    with pytest.raises(ValueError):
        f.set_today(dates[0])  # backwards


def test_missing_bar_returns_none(feed):
    f, dates = feed
    for d in dates[:5]:
        f.set_today(d)
    assert f.bar("AAA") is None
    assert "AAA" not in f.universe()
    assert len(f.history("AAA", 100)) == 4


def test_returned_frames_are_copies(feed):
    f, dates = feed
    for d in dates[:3]:
        f.set_today(d)
    h = f.history("AAA", 3)
    h.loc[:, "close"] = -1
    b = f.bar("AAA")
    b["close"] = -1
    assert f.history("AAA", 3)["close"].tolist() == [100, 101, 102]
    assert f.bar("AAA")["close"] == 102


def test_start_end_and_warmup(tmp_path):
    out = tmp_path / "syn"
    generate_synthetic(out, tickers=3, start="2020-01-01", end="2020-12-31", seed=3)
    f = DataFeed(out / "bars", start="2020-06-01", end="2020-06-30", warmup=20)
    cal = f.calendar()
    assert cal[0] >= dt.date(2020, 6, 1) and cal[-1] <= dt.date(2020, 6, 30)
    f.set_today(cal[0])
    assert len(f.history("SPY", 15)) == 15  # warm-up history before the start


def test_synthetic_is_deterministic_and_valid(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate_synthetic(a, tickers=5, start="2019-01-01", end="2020-12-31", seed=7)
    generate_synthetic(b, tickers=5, start="2019-01-01", end="2020-12-31", seed=7)
    for year in (2019, 2020):
        pa = a / "bars" / f"year={year}" / "part-0.parquet"
        pb = b / "bars" / f"year={year}" / "part-0.parquet"
        assert pa.read_bytes() == pb.read_bytes()
    df = pd.read_parquet(a / "bars")
    assert "SPY" in set(df["ticker"]) and df["ticker"].nunique() == 5
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df[["open", "high", "low", "close"]] > 0).all().all()
    assert not df.duplicated(["ticker", "date"]).any()
    cal = pd.read_parquet(a / "reference" / "calendar.parquet")["date"]
    assert set(df["date"]) <= set(cal)
