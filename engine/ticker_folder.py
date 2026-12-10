"""Load a ticker folder as-is: one Parquet file per ticker under `daily/` (the layout of the downloaded
`ticker_data` download), converted in memory to the engine's bar format (README section 5.2).
The folder itself is only read, never changed.

Input files: date index (or a `date` column), columns ticker, open, high, low, close, volume
(split-adjusted) and adj_close (split- and dividend-adjusted).

Cleaning rules (beta defaults, engine/DEVLOG.md "Ticker folder loader"); every rule is counted in
the report:
  calendar   SPY's dates when SPY is present, else every date seen. Rows off it are dropped.
  C1         rows with a missing open, high, low or close are dropped;
  C2         rows with a price <= 0 are dropped;
  C3         a high below max(open, close) or a low above min(open, close) is widened to include them;
  splits     an overnight close move of 1.8x or more (either way) while adj_close moves less than ~20%
             is a split the OHLC missed (seen: GSAT's 1-for-15 in 2025): earlier prices are multiplied
             by the jump (and volume divided), so the series is split-adjusted;
  C4         a missing volume becomes 0;
  C5         a hole of more than `max_gap` sessions inside a ticker's history (usually a reused symbol:
             a different company later) keeps only the part after the last such hole;
  close_tr   close x the dividend steps of adj_close / close (steps of 0-15%), normalised to equal
             close on the last day. Other steps (a split one source missed, a constant scale
             difference, a reused symbol) are ignored, and so is a step on the final adj_close value
             (a source glitch seen on 2026-06-29 in 663 tickers). No adj_close: close_tr = close.
  empty      tickers with no rows left are skipped.

Command line (prints the report):
    python -m engine.ticker_folder C:/path/to/ticker_data [--json report.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PRICE = ["open", "high", "low", "close"]
OUT_COLS = ["ticker", "date", "open", "high", "low", "close", "volume", "close_tr"]
BENCHMARK = "SPY"
SPLIT_JUMP = 1.8      # an overnight close move this large (either way) ...
ADJ_CALM = 0.2        # ... while adj_close moves less than this (log) is an unadjusted split
MAX_DIV_STEP = 1.15   # adj_close / close steps up to 15% count as dividends


@dataclass
class LoadResult:
    bars: pd.DataFrame
    calendar: list
    report: dict = field(default_factory=dict)


def daily_dir(path) -> Path | None:
    """The folder holding the per-ticker files: `path/daily`, or `path` itself if it holds them."""
    p = Path(path)
    if not p.is_dir():
        return None
    d = p / "daily" if (p / "daily").is_dir() else p
    return d if next(d.glob("*.parquet"), None) is not None else None


def is_ticker_folder(path) -> bool:
    p = Path(path)
    d = daily_dir(p)
    if d is None:
        return False
    # a Hive-partitioned engine bars folder (year=YYYY/) is not a ticker folder
    return not any(x.name.startswith("year=") for x in p.iterdir())


def _read(f: Path) -> pd.DataFrame:
    df = pq.read_table(f).to_pandas()
    if "date" not in df.columns:
        df = df.reset_index()
        df = df.rename(columns={df.columns[0]: "date"}) if "date" not in df.columns else df
    return df


def _dates(df) -> pd.Series:
    d = pd.to_datetime(df["date"])
    return (d.dt.tz_localize(None) if d.dt.tz is not None else d).dt.normalize()


def _close_tr(close, adj, ticker, rep) -> np.ndarray:
    """Total-return close: close x the dividend steps of adj_close / close, normalised to equal close
    on the last day. Only steps of 0-15% count as dividends; anything else (a split one source missed,
    a scale difference, a reused symbol) is ignored. The final adj_close value is ignored if it steps."""
    with np.errstate(all="ignore"):
        r = adj / close
    ok = np.flatnonzero(np.isfinite(r))
    if len(ok) == 0:
        rep["_noadj"].append(ticker)
        return close.copy()
    if len(ok) > 1 and abs(r[ok[-1]] / r[ok[-2]] - 1) > 0.001:
        r[ok[-1]] = np.nan
        rep["adj_last_value_ignored"] += 1
    rf = pd.Series(r).ffill().to_numpy()
    with np.errstate(all="ignore"):
        f = np.r_[1.0, rf[1:] / rf[:-1]]
    f[~np.isfinite(f)] = 1.0
    rep["adj_steps_ignored"] += int(((f > MAX_DIV_STEP) | (f < 0.999)).sum())
    f[(f <= 1.0) | (f > MAX_DIV_STEP)] = 1.0
    g = np.cumprod(f)
    return close * g / g[-1]


def _clean(df: pd.DataFrame, ticker: str, cal: pd.DatetimeIndex | None, max_gap: int, end, rep: dict) -> pd.DataFrame:
    df = df.assign(date=_dates(df)).sort_values("date", kind="mergesort")
    df = df.drop_duplicates("date", keep="last")
    if end is not None:
        df = df[df["date"] <= end]
    if cal is not None:
        on = df["date"].isin(cal)
        rep["off_calendar"] += int((~on).sum())
        df = df[on]
    px = df[PRICE].to_numpy(dtype=float)
    missing = np.isnan(px).any(axis=1)
    nonpos = ~missing & (px <= 0).any(axis=1)
    rep["missing_price"] += int(missing.sum())
    rep["non_positive_price"] += int(nonpos.sum())
    df = df[~(missing | nonpos)].copy()
    if df.empty:
        return df
    adj = df["adj_close"].to_numpy(dtype=float) if "adj_close" in df.columns else np.full(len(df), np.nan)
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in PRICE)
    vol = df["volume"].to_numpy(dtype=float) if "volume" in df.columns else np.full(len(df), np.nan)
    # unadjusted split: the close jumps >= SPLIT_JUMP overnight while adj_close moves normally
    with np.errstate(all="ignore"):
        cj, aj = c[1:] / c[:-1], adj[1:] / adj[:-1]
        split = (np.abs(np.log(cj)) >= np.log(SPLIT_JUMP)) & np.isfinite(aj) & (np.abs(np.log(aj)) < ADJ_CALM)
    if split.any():
        f = np.ones(len(c))
        f[1:][split] = (cj / aj)[split]
        mult = np.cumprod(f[::-1])[::-1] / f            # product of the factors of later splits
        o, h, l, c = o * mult, h * mult, l * mult, c * mult
        vol = vol / mult
        rep["splits_repaired"] += int(split.sum())
        rep["_split"].append(ticker)
    df["open"], df["close"] = o, c
    hi, lo = np.maximum.reduce([o, h, c]), np.minimum.reduce([o, l, c])
    rep["high_low_widened"] += int(((hi != h) | (lo != l)).sum())
    df["high"], df["low"] = hi, lo
    rep["missing_volume"] += int(np.isnan(vol).sum())
    df["volume"] = np.nan_to_num(vol, nan=0.0)
    df["_adj"] = adj
    if cal is not None and len(df) > 1:
        pos = cal.get_indexer(df["date"])
        gaps = np.flatnonzero(np.diff(pos) - 1 > max_gap)
        if len(gaps):
            cut = gaps[-1] + 1
            rep["before_long_gap"] += int(cut)
            rep["_cut"].append(ticker)
            df = df.iloc[cut:]
    df["close_tr"] = _close_tr(df["close"].to_numpy(dtype=float), df["_adj"].to_numpy(dtype=float), ticker, rep)
    df["ticker"] = ticker
    df["date"] = df["date"].dt.date
    return df[OUT_COLS]


_CACHE: dict = {}


def load_ticker_folder(path, tickers=None, end=None, max_gap: int = 20, workers: int = 8, cache: bool = True) -> LoadResult:
    """All tickers (or `tickers`, plus SPY) up to `end`, cleaned, in the engine's long bar format.
    The last result is kept in memory (cache=True) until the folder's files change; treat it as read-only."""
    d = daily_dir(path)
    if d is not None and cache:
        files = sorted(d.glob("*.parquet"))
        sig = (str(d.resolve()), tuple(sorted(t.upper() for t in tickers)) if tickers else None, str(end), max_gap,
               len(files), max((f.stat().st_mtime_ns for f in files), default=0))
        if sig in _CACHE:
            return _CACHE[sig]
        res = load_ticker_folder(path, tickers, end, max_gap, workers, cache=False)
        _CACHE.clear()
        _CACHE[sig] = res
        return res
    if d is None:
        raise FileNotFoundError(f"no per-ticker Parquet files in {path} or {path}/daily")
    files = {f.stem.upper(): f for f in sorted(d.glob("*.parquet"))}
    if tickers is not None:
        want = {t.upper() for t in tickers} | {BENCHMARK}
        files = {t: f for t, f in files.items() if t in want}
    end = pd.Timestamp(end) if end is not None else None
    rep = {k: 0 for k in ("off_calendar", "missing_price", "non_positive_price", "high_low_widened",
                          "missing_volume", "before_long_gap", "splits_repaired", "adj_steps_ignored",
                          "adj_last_value_ignored")}
    rep["_cut"], rep["_noadj"], rep["_split"] = [], [], []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        raw = dict(zip(files, ex.map(_read, files.values())))
    if BENCHMARK in raw:
        spy = _clean(raw[BENCHMARK].copy(), BENCHMARK, None, max_gap, end, rep)
        cal = pd.DatetimeIndex(pd.to_datetime(spy["date"]))
    else:
        dates = pd.DatetimeIndex(np.unique(np.concatenate([_dates(df).to_numpy() for df in raw.values()])))
        cal = dates[dates <= end] if end is not None else dates
    calendar = [x.date() for x in cal]
    for k in rep:                       # count each row once: SPY is cleaned again below with the calendar
        if not k.startswith("_"):
            rep[k] = 0
    rep["_cut"], rep["_noadj"], rep["_split"] = [], [], []
    frames, empty = [], []
    for t in sorted(raw):
        g = _clean(raw.pop(t), t, cal, max_gap, end, rep)
        (frames.append(g) if len(g) else empty.append(t))
    bars = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=OUT_COLS)
    report = _report(bars, calendar, rep, empty, len(files), d)
    return LoadResult(bars, calendar, report)


def _report(bars, calendar, rep, empty, n_files, d) -> dict:
    out = {"folder": str(d), "files": n_files, "tickers_loaded": int(bars["ticker"].nunique()) if len(bars) else 0,
           "rows": int(len(bars)), "calendar": [str(calendar[0]), str(calendar[-1])] if calendar else None,
           "sessions": len(calendar),
           "rows_dropped": {k: rep[k] for k in ("off_calendar", "missing_price", "non_positive_price",
                                                "before_long_gap")},
           "rows_repaired": {k: rep[k] for k in ("high_low_widened", "missing_volume")},
           "splits_repaired": rep["splits_repaired"], "tickers_split_repaired": sorted(rep["_split"]),
           "adj_steps_ignored": rep["adj_steps_ignored"], "adj_last_value_ignored": rep["adj_last_value_ignored"],
           "tickers_cut_at_gap": sorted(rep["_cut"]), "tickers_without_adj_close": sorted(rep["_noadj"]),
           "tickers_empty": sorted(empty), "suggested_end": None, "last_dates": {}}
    if len(bars):
        span = bars.groupby("ticker")["date"].agg(["min", "max"])
        recent = calendar[max(0, len(calendar) - 60)]
        active = span[span["max"] >= recent]["max"].sort_values()
        # 95% of the tickers trading in the last 60 sessions still have bars up to this date
        out["suggested_end"] = str(active.iloc[int(np.floor(0.05 * (len(active) - 1)))])
        out["last_dates"] = {str(k): int(v) for k, v in span["max"].value_counts().head(5).items()}
        out["first_dates_by_year"] = {int(k): int(v) for k, v in
                                      pd.to_datetime(span["min"]).dt.year.value_counts().sort_index().items()}
    return out


def load_bars(path, **kw) -> pd.DataFrame:
    """Bars from either a ticker folder or engine-format Parquet (file or Hive folder)."""
    if is_ticker_folder(path):
        return load_ticker_folder(path, **kw).bars
    return pd.read_parquet(path)


def format_report(r: dict) -> str:
    lines = [f"Ticker folder: {r['folder']}",
             f"  files {r['files']}, tickers loaded {r['tickers_loaded']}, rows {r['rows']:,}",
             f"  calendar {r['calendar'][0]} -> {r['calendar'][1]} ({r['sessions']} sessions, from SPY)"
             if r["calendar"] else "  calendar: none",
             f"  rows dropped: " + ", ".join(f"{k} {v:,}" for k, v in r["rows_dropped"].items()),
             f"  rows repaired: " + ", ".join(f"{k} {v:,}" for k, v in r["rows_repaired"].items()),
             f"  unadjusted splits repaired: {r['splits_repaired']} in {len(r['tickers_split_repaired'])} tickers"
             f" {r['tickers_split_repaired'][:12]}{' ...' if len(r['tickers_split_repaired']) > 12 else ''}",
             f"  adj_close steps ignored for close_tr: {r['adj_steps_ignored']:,};"
             f" final adj_close value ignored in {r['adj_last_value_ignored']:,} tickers",
             f"  tickers cut at a long gap: {len(r['tickers_cut_at_gap'])}"
             f" {r['tickers_cut_at_gap'][:12]}{' ...' if len(r['tickers_cut_at_gap']) > 12 else ''}",
             f"  tickers without adj_close (close_tr = close): {r['tickers_without_adj_close'][:12]}",
             f"  tickers with nothing usable: {r['tickers_empty'][:12]}",
             f"  most common last dates: {r['last_dates']}",
             f"  suggested end date for research runs: {r['suggested_end']}"]
    if r.get("first_dates_by_year"):
        lines.append(f"  first date by year: {r['first_dates_by_year']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path")
    ap.add_argument("--json", help="write the report here")
    ap.add_argument("--max-gap", type=int, default=20)
    a = ap.parse_args(argv)
    res = load_ticker_folder(a.path, max_gap=a.max_gap)
    print(format_report(res.report))
    if a.json:
        Path(a.json).write_text(json.dumps(res.report, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
