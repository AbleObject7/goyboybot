"""Time-based walk-forward windows with purging and an embargo (section 6 of the brief).

For test year Y:
  * test rows     signal_date in year Y
  * train rows    exit_date <= train_end, where train_end is the trading day ``embargo_days``
                  before the last trading day preceding the first test day.
This one rule is both the purge (no training trade is still open on the first test day) and the
embargo (no training trade ends in the ``embargo_days`` days just before the test period).
Rows are never shuffled.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import locked_start


@dataclass(frozen=True)
class Window:
    window: str
    test_year: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def to_report(self) -> dict:
        return {k: (v.date().isoformat() if isinstance(v, pd.Timestamp) else v)
                for k, v in asdict(self).items() if k != "test_year"}


def plan_windows(df: pd.DataFrame, calendar: np.ndarray, cfg: dict) -> tuple[list[Window], list[str]]:
    """Return the windows that fit the data and a list of plain-language problems."""
    problems: list[str] = []
    if df.empty:
        return [], ["The table has no usable rows in the chosen date range."]
    years = df["signal_date"].dt.year
    min_year, max_year = int(years.min()), int(years.max())
    wf = cfg["walk_forward"]
    first = wf.get("first_test_year", "auto")
    first_year = min_year + 4 if first in (None, "auto") else int(first)
    if cfg["data"].get("final_evaluation"):
        last_cap = max_year
    else:
        last_cap = min(max_year, locked_start(cfg).year - 1)
    last = wf.get("last_test_year", "auto")
    last_year = last_cap if last in (None, "auto") else min(int(last), last_cap)
    if first_year > last_year:
        return [], [f"No test years between {first_year} and {last_year}: choose an earlier first test year "
                    f"or provide more history (the data covers {min_year}-{max_year})."]
    embargo = int(wf["embargo_days"])
    windows: list[Window] = []
    for year in range(first_year, last_year + 1):
        in_year = df.loc[years == year, "signal_date"]
        if in_year.empty:
            continue
        test_start = in_year.min()
        idx = int(np.searchsorted(calendar, test_start.to_datetime64())) - 1 - embargo
        if idx < 0:
            continue
        train_end = pd.Timestamp(calendar[idx])
        train = df[df["exit_date"] <= train_end]
        if train.empty:
            continue
        windows.append(Window(
            window=str(year), test_year=year,
            train_start=train["signal_date"].min(), train_end=train_end,
            test_start=test_start, test_end=in_year.max(),
        ))
    if not windows:
        problems.append("No window has any training data before its test year.")
    return windows, problems


def window_rows(df: pd.DataFrame, w: Window) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) rows of a window. Train is purged by exit_date; test is the signal year."""
    train = df[df["exit_date"] <= w.train_end]
    test = df[df["signal_date"].dt.year == w.test_year]
    return train, test


def inner_split(train: pd.DataFrame, calibration_fraction: float, val_fraction: float = 0.2):
    """Split a training window by time into (fit_pool, sub_fit, val, calibration).

    * calibration = the latest ``calibration_fraction`` of the window (by signal date); never fitted on.
    * fit_pool    = earlier rows whose trades had ended before the calibration period began.
    * val         = the latest ``val_fraction`` of the fit pool, used only to tune (inner validation).
    * sub_fit     = fit-pool rows before val whose trades ended before val began.
    The final model is refit on the whole fit pool with the tuned settings.
    """
    dates = train["signal_date"].to_numpy().astype("datetime64[ns]")
    cal_cut = np.quantile(dates.astype("int64"), 1.0 - calibration_fraction)
    cal_start = pd.Timestamp(int(cal_cut))
    cal = train[train["signal_date"] >= cal_start]
    pool = train[(train["signal_date"] < cal_start) & (train["exit_date"] < cal_start)]
    if pool.empty:
        return pool, pool, pool, cal
    val_cut = pd.Timestamp(int(np.quantile(pool["signal_date"].to_numpy().astype("datetime64[ns]").astype("int64"), 1.0 - val_fraction)))
    val = pool[pool["signal_date"] >= val_cut]
    sub = pool[(pool["signal_date"] < val_cut) & (pool["exit_date"] < val_cut)]
    return pool, sub, val, cal
