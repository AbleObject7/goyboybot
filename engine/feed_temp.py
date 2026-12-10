"""Temporary data feed and synthetic data generator.

Stand-in for the data layer's ``engine/data/feed.py`` (ENGINE_SPEC contract 3.1). Same
interface, simple in-memory implementation. Swap the import in
``engine/runner.py::make_feed`` when the real feed exists.

Extras not in the contract (the engine never relies on them): optional
``date``/``end`` arguments that raise ``LookAheadError`` past today,
``DataFeed.from_frame`` for tests, ``today``.

Command line:
    python -m engine.feed_temp synthetic --out data/synthetic --tickers 50 \
        --start 2015-01-01 --end 2024-12-31 --seed 1
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PRICE_COLS = ["open", "high", "low", "close", "volume"]
OPTIONAL_COLS = ["close_tr", "dividend"]

BARS_SCHEMA = pa.schema([
    ("ticker", pa.string()), ("date", pa.date32()),
    ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
    ("close", pa.float64()), ("volume", pa.float64()), ("close_tr", pa.float64()),
])


class LookAheadError(Exception):
    """Raised on any attempt to read data dated after the current day."""


def _to_date(d) -> dt.date:
    if isinstance(d, dt.datetime):
        return d.date()
    if isinstance(d, dt.date):
        return d
    return pd.Timestamp(d).date()


class DataFeed:
    """Serves bars one day at a time and refuses any read past today."""

    def __init__(self, bars_path, start=None, end=None, warmup: int = 300, calendar_path=None):
        bars_path = Path(bars_path)
        self.load_report = None
        from engine.ticker_folder import is_ticker_folder, load_ticker_folder
        if is_ticker_folder(bars_path):            # the ticker folder as-is: one file per ticker
            res = load_ticker_folder(bars_path, end=end)
            self.load_report = res.report
            self._build(res.bars, start, end, warmup, res.calendar)
            return
        df = pd.read_parquet(bars_path)
        if "year" in df.columns:
            df = df.drop(columns="year")
        cal = None
        cal_file = Path(calendar_path) if calendar_path else bars_path.parent / "reference" / "calendar.parquet"
        if cal_file.exists():
            cal = [_to_date(d) for d in pd.read_parquet(cal_file)["date"]]
        self._build(df, start, end, warmup, cal)

    @classmethod
    def from_frame(cls, df: pd.DataFrame, start=None, end=None, warmup: int = 300, calendar=None):
        self = cls.__new__(cls)
        self._build(df.copy(), start, end, warmup, calendar)
        return self

    # ------------------------------------------------------------------ setup
    def _build(self, df, start, end, warmup, calendar):
        first = df["date"].iloc[0] if len(df) else None
        if not (isinstance(first, dt.date) and not isinstance(first, dt.datetime)):
            df["date"] = [_to_date(d) for d in df["date"]]
        full_cal = sorted(set(calendar) if calendar is not None else set(df["date"]))
        start = _to_date(start) if start is not None else full_cal[0]
        end = _to_date(end) if end is not None else full_cal[-1]
        first = int(np.searchsorted(np.array(full_cal, dtype="datetime64[D]"), np.datetime64(start)))
        lo = max(0, first - warmup)
        cal = [d for d in full_cal[lo:] if d <= end]  # warm-up + run range; nothing after `end`
        self._cal = cal
        self._run_first = first - lo  # index of the first run day within self._cal
        self._cal_pos = {d: i for i, d in enumerate(cal)}

        df = df[(df["date"] >= cal[0]) & (df["date"] <= end)]
        df = df.sort_values(["ticker", "date"], kind="mergesort")
        self._cols = PRICE_COLS + [c for c in OPTIONAL_COLS if c in df.columns]
        self._t = {}
        n = len(cal)
        for ticker, g in df.groupby("ticker", sort=True):
            idx = np.array([self._cal_pos[d] for d in g["date"]], dtype=np.int64)
            row_at = np.full(n, -1, dtype=np.int64)
            row_at[idx] = np.arange(len(idx))
            upto = np.searchsorted(idx, np.arange(n), side="right")  # rows with date <= day i
            self._t[ticker] = {
                "dates": g["date"].to_numpy(),
                "vals": {c: g[c].to_numpy(dtype=float) for c in self._cols},
                "row_at": row_at, "upto": upto,
            }
        self._tickers = sorted(self._t)
        self._today_i = None

    # --------------------------------------------------------------- contract
    def calendar(self) -> list[dt.date]:
        """Trading dates in the run range (warm-up days excluded)."""
        return list(self._cal[self._run_first:])

    @property
    def today(self):
        return None if self._today_i is None else self._cal[self._today_i]

    def set_today(self, date) -> None:
        date = _to_date(date)
        if date not in self._cal_pos:
            raise ValueError(f"{date} is not a trading day in this feed")
        i = self._cal_pos[date]
        if self._today_i is None:
            if i > self._run_first:
                raise LookAheadError("the first day can't be after the run's first day")
        elif i <= self._today_i:
            raise ValueError("set_today only moves forward")
        elif i != self._today_i + 1:
            raise LookAheadError("set_today must advance one trading day at a time")
        self._today_i = i

    def _day_index(self, date) -> int:
        if self._today_i is None:
            raise LookAheadError("no current day yet: call set_today first")
        if date is None:
            return self._today_i
        date = _to_date(date)
        if date > self._cal[self._today_i]:
            raise LookAheadError(f"{date} is after today ({self._cal[self._today_i]})")
        if date not in self._cal_pos:
            raise ValueError(f"{date} is not a trading day in this feed")
        return self._cal_pos[date]

    def bar(self, ticker: str, date=None):
        """Today's bar (or the bar on an earlier ``date``) as a dict, or None."""
        i = self._day_index(date)
        t = self._t.get(ticker)
        if t is None or t["row_at"][i] < 0:
            return None
        r = t["row_at"][i]
        out = {"ticker": ticker, "date": t["dates"][r]}
        for c in self._cols:
            out[c] = float(t["vals"][c][r])
        return out

    def history(self, ticker: str, n: int, end=None) -> pd.DataFrame:
        """Last n bars up to and including today (or ``end``), oldest first."""
        i = self._day_index(end)
        t = self._t.get(ticker)
        if t is None:
            return pd.DataFrame(columns=["date"] + self._cols)
        stop = int(t["upto"][i])
        start = max(0, stop - int(n))
        data = {"date": t["dates"][start:stop].copy()}
        for c in self._cols:
            data[c] = t["vals"][c][start:stop].copy()
        return pd.DataFrame(data)

    def history_all(self, n: int) -> pd.DataFrame:
        """Last n bars per ticker up to and including today, long format."""
        frames = []
        for ticker in self._tickers:
            h = self.history(ticker, n)
            if len(h):
                h.insert(0, "ticker", ticker)
                frames.append(h)
        if not frames:
            return pd.DataFrame(columns=["ticker", "date"] + self._cols)
        return pd.concat(frames, ignore_index=True)

    def universe(self) -> list[str]:
        """Tickers with a bar today."""
        i = self._day_index(None)
        return [tk for tk in self._tickers if self._t[tk]["row_at"][i] >= 0]


# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #
def generate_synthetic(out, tickers: int = 50, start="2015-01-01", end="2024-12-31", seed: int = 1):
    """Write fake daily bars in the engine format (README 5.2) plus a calendar.

    Random walk with a market factor, per-ticker volatility, overnight gaps,
    occasional jumps, a few late listings and rare missing days. ``SPY`` is
    one of the tickers. Deterministic for a given seed.
    """
    out = Path(out)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end).date
    n = len(dates)
    names = ["SPY"] + [f"T{i:03d}" for i in range(tickers - 1)]
    mkt = rng.normal(0.0003, 0.011, n)
    recs = []
    for k, name in enumerate(names):
        spy = name == "SPY"
        vol = 0.011 if spy else rng.uniform(0.012, 0.03)
        beta = 1.0 if spy else rng.uniform(0.5, 1.5)
        idio = np.zeros(n) if spy else rng.normal(0, vol * 0.8, n)
        ret = beta * mkt + idio
        gap = rng.normal(0, vol * 0.35, n) + (rng.random(n) < 0.01) * rng.normal(0, vol * 4, n)
        intraday = ret - gap
        close = 20 + 180 * rng.random() if not spy else 200.0
        first = 0 if (spy or rng.random() > 0.1) else int(rng.integers(1, n // 2))
        missing = (rng.random(n) < 0.002) & (not spy)
        wick_h = np.abs(rng.normal(0, vol * 0.5, n))
        wick_l = np.abs(rng.normal(0, vol * 0.5, n))
        volume = np.exp(rng.normal(13 if not spy else 17, 0.4, n))
        for i in range(n):
            o = close * np.exp(gap[i])
            c = o * np.exp(intraday[i])
            close = c
            if i < first or missing[i]:
                continue
            o, c = round(o, 2), round(c, 2)
            h = round(max(o, c) * np.exp(wick_h[i]), 2)
            l = round(min(o, c) * np.exp(-wick_l[i]), 2)
            h, l = max(h, o, c), min(l, o, c)
            recs.append((name, dates[i], o, h, l, c, round(float(volume[i])), c))
    df = pd.DataFrame(recs, columns=["ticker", "date", "open", "high", "low", "close", "volume", "close_tr"])
    df = df.sort_values(["ticker", "date"], kind="mergesort")
    years = pd.Series([d.year for d in df["date"]], index=df.index)
    for year, g in df.groupby(years, sort=True):
        p = out / "bars" / f"year={year}"
        p.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(g.reset_index(drop=True), schema=BARS_SCHEMA, preserve_index=False)
        pq.write_table(table, p / "part-0.parquet")
    ref = out / "reference"
    ref.mkdir(parents=True, exist_ok=True)
    cal = pa.table({"date": pa.array(sorted(set(df["date"])), type=pa.date32())})
    pq.write_table(cal, ref / "calendar.parquet")
    return out


def _cli(argv=None):
    ap = argparse.ArgumentParser(prog="python -m engine.feed_temp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic", help="write synthetic bars")
    s.add_argument("--out", required=True)
    s.add_argument("--tickers", type=int, default=50)
    s.add_argument("--start", default="2015-01-01")
    s.add_argument("--end", default="2024-12-31")
    s.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    generate_synthetic(a.out, a.tickers, a.start, a.end, a.seed)
    print(f"wrote synthetic data to {a.out}")


if __name__ == "__main__":
    _cli()
