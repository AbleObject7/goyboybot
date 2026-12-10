"""Loading and preparing the training table (section 4 of the brief)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "signal_id", "ticker", "signal_date", "entry_date", "exit_date",
    "setup", "label", "r_realized", "cost_r",
]
DATE_COLUMNS = ("signal_date", "entry_date", "exit_date")
LABELS = ("target", "stop", "timeout")
FEATURE_PREFIX = "f_"


def dataset_hash(path) -> str:
    """Short content hash of the training table (identifies the dataset across runs)."""
    digest = hashlib.sha256()
    with open(Path(str(path)), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def read_table(path, cfg: dict) -> pd.DataFrame:
    """Read the Parquet file and apply ``data.column_map``. No cleaning."""
    df = pd.read_parquet(path)
    colmap = cfg["data"].get("column_map") or {}
    return df.rename(columns=colmap)


def feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    excluded = set(cfg["data"].get("exclude_features") or [])
    return [c for c in df.columns if str(c).startswith(FEATURE_PREFIX) and c not in excluded]


def prepare(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Typed, filtered, time-sorted copy ready for walk-forward training.

    Dates become midnight timestamps; rows before ``data.start`` / after ``data.end`` are dropped;
    rows in the locked test period are dropped unless ``final_evaluation`` is true.
    """
    out = df.copy()
    for col in DATE_COLUMNS:
        out[col] = pd.to_datetime(out[col]).dt.normalize().astype("datetime64[ns]")
    start, end = cfg["data"].get("start"), cfg["data"].get("end")
    keep = pd.Series(True, index=out.index)
    if start:
        keep &= out["signal_date"] >= pd.Timestamp(start)
    if end:
        keep &= out["signal_date"] <= pd.Timestamp(end)
    if not cfg["data"].get("final_evaluation"):
        keep &= out["signal_date"] < pd.Timestamp(cfg["data"]["locked_test_start"])
    out = out[keep]
    out = out.sort_values(["signal_date", "signal_id"], kind="mergesort").reset_index(drop=True)
    feats = feature_columns(out, cfg)
    out[feats] = out[feats].astype("float64")
    out["setup"] = out["setup"].astype(str)
    return out


def calendar_days(df: pd.DataFrame) -> np.ndarray:
    """Trading days known from the table itself (every signal, entry and exit date)."""
    days = pd.concat([df[c] for c in DATE_COLUMNS]).dropna().unique()
    return np.sort(days.astype("datetime64[ns]"))
