"""Mock backend: the same functions as ``ml.api`` (Part 1, section 9.3) with fake outputs.

Nothing here trains a model. Numbers are generated so the Studio has realistic
shapes to draw: noisy trials that converge, calibration that is nearly diagonal,
a random-K distribution against which the "model" lands high or low.

Environment variables
---------------------
STUDIO_RUNS_DIR    where run folders are written (default ./ml_runs)
STUDIO_MOCK_SPEED  time compression for start_training; 1 = about 30 s, 1000 = instant
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import html
import json
import math
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import yaml

LOCKED_TEST_START = "2021-01-01"
REQUIRED_COLUMNS = [
    "signal_id", "ticker", "signal_date", "entry_date", "exit_date",
    "setup", "label", "r_realized", "cost_r",
]
LABELS = ("target", "stop", "timeout")
SKILL = {"logistic": 0.22, "gbt": 0.5, "tabpfn": 0.4}  # how much signal each fake model "finds"
DEMO_FEATURES = [
    "f_zone_width", "f_zone_age", "f_touch_count", "f_pivot_count", "f_approach_speed",
    "f_dist_next_zone", "f_atr_pct", "f_vol_ratio", "f_rel_volume", "f_ret_1d", "f_ret_5d",
    "f_ret_20d", "f_rel_strength", "f_market_trend", "f_gap_pct", "f_is_gap_through",
    "f_dist_high_120", "f_dist_low_120", "f_day_of_week", "f_sector_rs",
]
PLANTED = ["f_zone_width", "f_approach_speed", "f_dist_next_zone", "f_rel_volume", "f_atr_pct"]

_lock = threading.Lock()
_cancel_flags: dict[str, threading.Event] = {}


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def _setting(key, section, type_, default, description, min=None, max=None, choices=None):
    return {
        "key": key, "section": section, "type": type_, "default": default,
        "min": min, "max": max, "choices": choices, "description": description,
    }


def config_schema() -> list[dict]:
    return [
        _setting("data.path", "Data", "path", "data/ml/training_table.parquet",
                 "Parquet file with one row per historical proposed trade."),
        _setting("data.column_map", "Data", "mapping", {},
                 "Rename columns of a differently named file, as {name_in_file: expected_name}."),
        _setting("data.exclude_features", "Data", "list", [],
                 "Feature columns (f_ prefix) that training should ignore. Click bubbles on the Dataset screen to set this."),
        _setting("data.start", "Data", "date", None,
                 "First signal date to use. Empty = use all data.", max="2020-12-31"),
        _setting("data.locked_test_start", "Data", "date", LOCKED_TEST_START,
                 "From this date on, data belongs to the locked test period."),
        _setting("data.final_evaluation", "Data", "bool", False,
                 "Allows evaluating the locked test period. Command line only; the Studio never enables it."),
        _setting("walk_forward.first_test_year", "Walk-forward", "int_or_auto", "auto",
                 "First year that is used as a test year. 'auto' = after at least 4 years of training data.",
                 min=2000, max=2020),
        _setting("walk_forward.embargo_days", "Walk-forward", "int", 5,
                 "Trading days dropped from the end of the training data before each test year, so overlapping trades cannot leak.",
                 min=0, max=30),
        _setting("walk_forward.calibration_fraction", "Walk-forward", "float", 0.2,
                 "Share of each training window (its latest part) kept aside for calibrating probabilities.",
                 min=0.05, max=0.5),
        _setting("models", "Models", "multichoice", ["logistic", "gbt"],
                 "Which models to train. TabPFN is optional and only for comparison.",
                 choices=["logistic", "gbt", "tabpfn"]),
        _setting("gbt.library", "Gradient-boosted trees", "choice", "xgboost",
                 "Library used for the boosted trees.", choices=["xgboost", "lightgbm"]),
        _setting("gbt.trials", "Gradient-boosted trees", "int", 50,
                 "Tuning trials per window (never tuned on test years).", min=5, max=50),
        _setting("gbt.max_depth", "Gradient-boosted trees", "int_range", [2, 6],
                 "Search range for tree depth. Shallow trees overfit less.", min=1, max=12),
        _setting("gbt.learning_rate", "Gradient-boosted trees", "float_range", [0.01, 0.2],
                 "Search range for the learning rate (log scale).", min=0.005, max=0.5),
        _setting("gbt.n_estimators", "Gradient-boosted trees", "int_range", [100, 1000],
                 "Search range for the number of trees (early stopping applies).", min=50, max=2000),
        _setting("evaluation.max_positions", "Evaluation", "int", 6,
                 "Most positions open at once in the economic test.", min=1, max=20),
        _setting("evaluation.random_seeds", "Evaluation", "int", 200,
                 "Number of random-K runs the model is compared against.", min=20, max=1000),
        _setting("evaluation.bootstrap_block_days", "Evaluation", "int", 20,
                 "Block length (days) of the bootstrap confidence interval.", min=5, max=60),
        _setting("seed", "General", "int", 42, "Random seed. Same data, config and seed give the same results.",
                 min=0, max=99999),
    ]


def _set_dotted(cfg: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def default_config() -> dict:
    cfg: dict = {}
    for item in config_schema():
        _set_dotted(cfg, item["key"], copy.deepcopy(item["default"]))
    return cfg


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) and value:
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _stringify_dates(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _stringify_dates(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stringify_dates(v) for v in obj]
    if isinstance(obj, (dt.date, dt.datetime)):
        return obj.date().isoformat() if isinstance(obj, dt.datetime) else obj.isoformat()
    return obj


def load_config(path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _merge(default_config(), _stringify_dates(raw))


def save_config(cfg: dict, path) -> dict:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(_stringify_dates(cfg), fh, sort_keys=False)
    return cfg


# --------------------------------------------------------------------------- #
# Locked test period
# --------------------------------------------------------------------------- #
def _locked_date(cfg: dict) -> dt.date:
    return dt.date.fromisoformat(str(cfg["data"]["locked_test_start"])[:10])


def _guard_locked(cfg: dict) -> None:
    """The real API refuses the locked period unless final_evaluation is true; so does the mock."""
    if cfg["data"].get("final_evaluation"):
        return
    locked = _locked_date(cfg)
    first = cfg["walk_forward"].get("first_test_year")
    if isinstance(first, (int, float)) and not isinstance(first, bool) and int(first) >= locked.year:
        raise ValueError(
            f"Test year {int(first)} is in the locked test period (from {locked}). "
            "Final evaluation is command line only."
        )
    start = cfg["data"].get("start")
    if start and dt.date.fromisoformat(str(start)[:10]) >= locked:
        raise ValueError(f"data.start {start} is in the locked test period (from {locked}).")


# --------------------------------------------------------------------------- #
# check()
# --------------------------------------------------------------------------- #
def _issue(code: str, message: str, fix: str) -> dict:
    return {"code": code, "message": message, "fix": fix}


def check(data_path, config) -> dict:
    cfg = _merge(default_config(), config or {})
    errors: list[dict] = []
    warnings: list[dict] = []
    summary: dict = {"rows": 0, "features": [], "date_range": None, "label_mix_by_year": {}, "windows": []}

    path = Path(str(data_path))
    if not path.is_file():
        errors.append(_issue("file_not_found", f"File {data_path} not found", "Pick a Parquet file or fix the path"))
        return {"ok": False, "errors": errors, "warnings": warnings, "summary": summary}
    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        errors.append(_issue("file_unreadable", f"Could not read the file: {exc}", "Provide a valid Parquet file"))
        return {"ok": False, "errors": errors, "warnings": warnings, "summary": summary}

    df = df.rename(columns=cfg["data"].get("column_map") or {})
    summary["rows"] = int(len(df))
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            errors.append(_issue("missing_column", f"Column {col} not found",
                                 "Add it or map it in data.column_map"))

    excluded = set(cfg["data"].get("exclude_features") or [])
    feature_cols = [c for c in df.columns if str(c).startswith("f_")]
    features = [c for c in feature_cols if c not in excluded]
    summary["features"] = features
    if not feature_cols:
        errors.append(_issue("no_features", "No feature columns found (names starting with f_)",
                             "Rename feature columns with an f_ prefix or map them in data.column_map"))
    for col in features:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            errors.append(_issue("wrong_type", f"{col} has non-numeric values", "Convert it to numbers or exclude it"))
        elif series.isna().all():
            warnings.append(_issue("empty_feature", f"{col} is empty", "Exclude it"))
        elif series.nunique(dropna=True) <= 1:
            warnings.append(_issue("constant_feature", f"{col} is constant", "Exclude it"))

    if "label" in df.columns:
        bad = df.loc[~df["label"].isin(LABELS), "label"]
        if len(bad):
            sample = ", ".join(sorted({repr(v) for v in bad.astype(str).unique()[:3]}))
            errors.append(_issue("bad_label", f"{len(bad)} rows have a label other than target, stop or timeout ({sample})",
                                 "Fix or remove those rows"))
    dates: dict[str, pd.Series] = {}
    for col in ("signal_date", "entry_date", "exit_date"):
        if col in df.columns:
            dates[col] = pd.to_datetime(df[col], errors="coerce")
            if dates[col].isna().any():
                errors.append(_issue("bad_date", f"{int(dates[col].isna().sum())} rows have an unreadable {col}",
                                     "Use real dates in that column"))
    if "entry_date" in dates and "exit_date" in dates:
        n_bad = int((dates["exit_date"] < dates["entry_date"]).sum())
        if n_bad:
            errors.append(_issue("exit_before_entry", f"{n_bad} rows end before they start (exit_date earlier than entry_date)",
                                 "Fix the dates or remove those rows"))
    if len(df) < 500:
        errors.append(_issue("too_few_rows", f"Only {len(df)} rows; at least 500 are needed", "Provide more history"))

    if "signal_date" in dates and not dates["signal_date"].isna().all():
        sd = dates["signal_date"]
        start = cfg["data"].get("start")
        mask = sd >= pd.Timestamp(start) if start else pd.Series(True, index=df.index)
        sd = sd[mask]
        summary["date_range"] = [sd.min().date().isoformat(), sd.max().date().isoformat()]
        if "label" in df.columns:
            tmp = pd.DataFrame({"year": sd.dt.year, "label": df.loc[mask, "label"]})
            tmp = tmp[tmp["label"].isin(LABELS)]
            mix = tmp.groupby("year")["label"].value_counts(normalize=True).unstack(fill_value=0.0)
            summary["label_mix_by_year"] = {
                str(int(y)): {k: round(float(mix.loc[y].get(k, 0.0)), 4) for k in LABELS} for y in mix.index
            }
        summary["windows"] = _windows(sd, cfg, errors, warnings)
    ok = not errors
    return {"ok": ok, "errors": errors, "warnings": warnings, "summary": summary}


def _windows(sd: pd.Series, cfg: dict, errors: list, warnings: list) -> list[dict]:
    locked = _locked_date(cfg)
    min_year, max_year = int(sd.min().year), int(sd.max().year)
    first = cfg["walk_forward"].get("first_test_year", "auto")
    first_year = min_year + 4 if first in (None, "auto") else int(first)
    last_year = max_year if cfg["data"].get("final_evaluation") else min(max_year, locked.year - 1)
    if first_year > last_year:
        errors.append(_issue("no_windows", f"No test years between {first_year} and {last_year}",
                             "Choose an earlier first test year or provide more history"))
        return []
    trading_days = np.sort(sd.dt.normalize().unique())
    embargo = int(cfg["walk_forward"].get("embargo_days", 5))
    out = []
    for year in range(first_year, last_year + 1):
        in_year = sd[sd.dt.year == year]
        if in_year.empty:
            continue
        test_start = in_year.min().normalize()
        idx = int(np.searchsorted(trading_days, test_start.to_datetime64())) - 1 - embargo
        if idx < 0:
            continue
        train_end = pd.Timestamp(trading_days[idx])
        n_train = int((sd <= train_end).sum())
        if n_train < 300:
            warnings.append(_issue("few_rows", f"Window {year} trains on only {n_train} trades",
                                   "Start the walk-forward later or provide more history"))
        out.append({
            "window": str(year),
            "train_start": sd.min().date().isoformat(),
            "train_end": train_end.date().isoformat(),
            "test_start": test_start.date().isoformat(),
            "test_end": in_year.max().date().isoformat(),
        })
    return out


# --------------------------------------------------------------------------- #
# Demo datasets (mock-only helper, not part of the contract)
# --------------------------------------------------------------------------- #
def make_demo_dataset(kind: str, directory) -> str:
    """Write a small demo training table: ``good`` passes the check, ``broken`` shows every kind of problem."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7 if kind == "good" else 8)
    n = 4500
    days = pd.bdate_range("2010-01-04", "2024-12-31")
    signal = pd.to_datetime(rng.choice(days.values, size=n)).sort_values()
    hold = rng.integers(1, 6, size=n)
    entry = signal + pd.Timedelta(days=1)
    exit_ = entry + pd.to_timedelta(hold, unit="D")
    label = rng.choice(LABELS, size=n, p=[0.30, 0.45, 0.25])
    cost = np.full(n, 0.04)
    r = np.where(label == "target", 2 - cost, np.where(label == "stop", -1 - cost, rng.uniform(-0.6, 1.2, n) - cost))
    data: dict[str, Any] = {
        "signal_id": [f"S{i:05d}" for i in range(n)],
        "ticker": rng.choice(["AAPL", "MSFT", "XOM", "JPM", "PG", "KO", "CAT", "HD"], size=n),
        "signal_date": signal.values, "entry_date": entry.values, "exit_date": exit_.values,
        "setup": rng.choice(["S1", "S2"], size=n), "label": label, "r_realized": r, "cost_r": cost,
    }
    for name in DEMO_FEATURES:
        if name in ("f_touch_count", "f_pivot_count", "f_day_of_week"):
            col = rng.integers(0, 6, n).astype(float if name != "f_day_of_week" else int)
            if name != "f_day_of_week":
                col = col.astype(int)
        elif name == "f_is_gap_through":
            col = rng.integers(0, 2, n).astype(int)
        else:
            col = rng.normal(size=n)
        data[name] = col
    frame = pd.DataFrame(data)
    for name in DEMO_FEATURES:  # about 5% missing on some float features
        if frame[name].dtype.kind == "f" and rng.random() < 0.7:
            frame.loc[rng.random(n) < rng.uniform(0.01, 0.12), name] = np.nan
    if kind == "broken":
        frame = frame.rename(columns={"setup": "setup_type"})
        frame["f_gap"] = 0.0
        frame["f_dead"] = np.nan
        frame.loc[rng.choice(n, 25, replace=False), "label"] = "timeouts"
        bad = rng.choice(n, 40, replace=False)
        frame.loc[bad, "exit_date"] = frame.loc[bad, "entry_date"] - pd.Timedelta(days=3)
    path = directory / f"demo_{kind}.parquet"
    frame.to_parquet(path, index=False)
    return str(path)


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
def _runs_dir() -> Path:
    return Path(os.environ.get("STUDIO_RUNS_DIR", "ml_runs"))


def _speed() -> float:
    try:
        return max(float(os.environ.get("STUDIO_MOCK_SPEED", "1")), 0.001)
    except ValueError:
        return 1.0


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _dataset_hash(path) -> str:
    p = Path(str(path))
    digest = hashlib.sha256()
    if p.is_file():
        digest.update(str(p.stat().st_size).encode())
        with open(p, "rb") as fh:
            digest.update(fh.read(4 * 1024 * 1024))
    else:
        digest.update(str(path).encode())
    return digest.hexdigest()[:12]


class _RunWriter:
    def __init__(self, run_id: str, rdir: Path, on_event: Optional[Callable[[dict], None]]):
        self.run_id, self.dir, self.on_event = run_id, rdir, on_event
        self.path = rdir / "events.jsonl"

    def emit(self, type_: str, **fields) -> dict:
        event = {"type": type_, "run_id": self.run_id, "ts": _now(), **fields}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event) + "\n")
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:  # a broken listener must not stop training  # noqa: BLE001
                pass
        return event


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def start_training(data_path, config, on_event=None) -> str:
    cfg = _merge(default_config(), config or {})
    _guard_locked(cfg)
    report = check(data_path, cfg)
    if not report["ok"]:
        raise ValueError("Data check failed: " + "; ".join(e["message"] for e in report["errors"]))
    windows = report["summary"]["windows"]
    if not windows:
        raise ValueError("No walk-forward windows are available before the locked test period")
    models = [m for m in cfg["models"] if m in SKILL] or ["logistic"]

    run_id = f"{dt.datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    rdir = _runs_dir() / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    writer = _RunWriter(run_id, rdir, on_event)
    cancel = threading.Event()
    with _lock:
        _cancel_flags[run_id] = cancel

    speed = _speed()
    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    n_win = len(windows)
    per_window = min(int(cfg["gbt"]["trials"]), max(5, round(50 / n_win)))
    units = n_win * ((per_window if "gbt" in models else 0) + (2 if "logistic" in models else 0)
                     + (3 if "tabpfn" in models else 0)) + 3
    unit_s = 30.0 / max(units, 1) / speed
    done_units = 0

    def wait(n: float = 1.0) -> bool:
        """Sleep n units; True if cancelled."""
        nonlocal done_units
        done_units += n
        return cancel.wait(unit_s * n)

    metrics_rows, trial_rows, importance_rows, pred_frames = [], [], [], []
    status = "completed"
    try:
        writer.emit("run_started", dataset_path=str(data_path), dataset_hash=_dataset_hash(data_path),
                    config=cfg, models=models, windows=windows)
        writer.emit("progress", fraction=0.0, stage="starting")
        for wi, win in enumerate(windows):
            drift = rng.normal(0, 0.004)
            for model in models:
                writer.emit("window_started", window=win["window"], model=model)
                skill = SKILL[model]
                best = math.inf
                best_params: dict = {}
                if model == "gbt":
                    dmin, dmax = cfg["gbt"]["max_depth"]
                    lmin, lmax = cfg["gbt"]["learning_rate"]
                    nmin, nmax = cfg["gbt"]["n_estimators"]
                    t0 = 0.0
                    for i in range(1, per_window + 1):
                        depth = int(rng.integers(int(dmin), int(dmax) + 1))
                        lr = float(math.exp(rng.uniform(math.log(lmin), math.log(lmax))))
                        n_est = int(rng.integers(int(nmin), int(nmax) + 1))
                        params = {"max_depth": depth, "learning_rate": round(lr, 4), "n_estimators": n_est,
                                  "subsample": round(float(rng.uniform(0.6, 1.0)), 2),
                                  "min_child_weight": int(rng.integers(1, 30))}
                        val = (1.0585 - 0.02 * skill + drift
                               - 0.006 * (1 - ((depth - 4) / 4) ** 2)
                               - 0.005 * math.exp(-(math.log(lr / 0.06)) ** 2)
                               + 0.02 * math.exp(-i / 5)
                               + rng.normal(0, 0.004) * (1 + 1.5 * math.exp(-i / 6)))
                        is_best = val < best
                        if is_best:
                            best, best_params = val, params
                        t0 += float(rng.uniform(0.4, 1.6))
                        trial_rows.append({"window": win["window"], "model": model, "trial": i,
                                           "params": json.dumps(params), "val_logloss": float(val)})
                        writer.emit("trial", window=win["window"], model=model, trial=i, params=params,
                                    val_logloss=float(val), is_best=bool(is_best), elapsed_s=round(t0, 2))
                        writer.emit("progress", fraction=min(done_units / units, 0.99), stage=f"tuning {model} {win['window']}")
                        if wait(1):
                            raise _Cancelled()
                else:
                    best = 1.0585 - 0.02 * skill + drift + rng.normal(0, 0.002)
                    best_params = {"C": round(float(10 ** rng.uniform(-2, 0)), 4)} if model == "logistic" else {}
                    if wait(2 if model == "logistic" else 3):
                        raise _Cancelled()
                logloss = float(best + 0.003 + rng.normal(0, 0.0015))
                metrics = {"logloss": logloss, "brier": float(0.62 + (logloss - 1.04) * 0.5),
                           "auc_target": float(0.5 + 0.1 * skill + rng.normal(0, 0.008))}
                metrics_rows.append({"window": win["window"], "model": model, **metrics})
                preds, imp = _fake_window(rng, win["window"], model, skill, wi, n_win)
                pred_frames.append(preds)
                importance_rows.extend(imp)
                writer.emit("window_finished", window=win["window"], model=model, metrics=metrics, best_params=best_params)
                writer.emit("progress", fraction=min(done_units / units, 0.99), stage=f"finished {model} {win['window']}")
        writer.emit("progress", fraction=min(done_units / units, 0.99), stage="evaluation")
        economic = _economic(pred_frames, models, cfg, rng)
        for model, res in economic.items():
            writer.emit("evaluation_finished", model=model, avg_r=res["avg_r"], total_r=res["total_r"],
                        n_trades=res["n_trades"], percentile=res["percentile"], ci_low=res["ci_low"], ci_high=res["ci_high"])
            if wait(1):
                raise _Cancelled()
        wait(1)
    except _Cancelled:
        status = "cancelled"
        economic = {}
    except Exception as exc:  # noqa: BLE001
        status = "failed"
        economic = {}
        writer.emit("error", message=str(exc), detail=repr(exc))
        _write_files(rdir, cfg, metrics_rows, trial_rows, pred_frames, importance_rows, economic, status)
        writer.emit("run_finished", status=status, summary={"error": str(exc)})
        with _lock:
            _cancel_flags.pop(run_id, None)
        raise

    _write_files(rdir, cfg, metrics_rows, trial_rows, pred_frames, importance_rows, economic, status)
    if status == "completed":
        writer.emit("progress", fraction=1.0, stage="done")
    summary = _summary(status, economic, metrics_rows, len(windows))
    writer.emit("run_finished", status=status, summary=summary)
    with _lock:
        _cancel_flags.pop(run_id, None)
    return run_id


class _Cancelled(Exception):
    pass


def _fake_window(rng, window: str, model: str, skill: float, wi: int, n_win: int):
    n = 250
    z = rng.normal(size=n)
    base = np.log(np.array([0.27, 0.48, 0.25]))
    logits = base + skill * 0.12 * np.stack([z, -z, np.zeros(n)], axis=1) + rng.normal(0, 0.03, (n, 3))
    p = _softmax(logits)
    truth_p = _softmax(0.85 * logits + 0.15 * base)
    cum = truth_p.cumsum(axis=1)
    u = rng.random((n, 1))
    idx = (u > cum).sum(axis=1).clip(0, 2)
    label = np.array(LABELS)[idx]
    cost = 0.04
    r = np.where(label == "target", 2 - cost, np.where(label == "stop", -1 - cost, rng.uniform(-0.6, 1.2, n) - cost))
    avg_to = 0.3
    ev = 2 * p[:, 0] - p[:, 1] + p[:, 2] * avg_to - cost
    preds = pd.DataFrame({
        "signal_id": [f"S{window}-{k:04d}" for k in range(n)], "window": window, "model": model,
        "p_target": p[:, 0], "p_stop": p[:, 1], "p_timeout": p[:, 2], "ev_r": ev,
        "label": label, "r_realized": r,
    })
    weights = np.array([0.2, 0.16, 0.12, 0.09, 0.07]) * (skill + 0.2)
    importance = []
    for k, feat in enumerate(DEMO_FEATURES):
        if feat in PLANTED:
            w = weights[PLANTED.index(feat)]
        else:
            w = 0.012 + 0.01 * rng.random()
        if feat == "f_market_trend":
            w += 0.02 + 0.07 * wi / max(n_win - 1, 1)  # one feature that gains importance over the years
        importance.append({"window": window, "model": model, "feature": feat, "importance": float(w * (0.9 + 0.2 * rng.random()))})
    total = sum(i["importance"] for i in importance)
    for item in importance:
        item["importance"] /= total
    return preds, importance


def _economic(pred_frames, models, cfg, rng) -> dict:
    allp = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    seeds = int(cfg["evaluation"]["random_seeds"])
    out = {}
    for model in models:
        pool = allp[allp["model"] == model]
        if pool.empty:
            continue
        chosen = pool[pool["ev_r"] > 0].sort_values("ev_r", ascending=False).head(int(len(pool) * 0.4))
        n_trades = int(len(chosen))
        avg_r = float(chosen["r_realized"].mean()) if n_trades else 0.0
        random_k = []
        for seed in range(seeds):
            pick = pool.sample(n=min(n_trades, len(pool)), random_state=seed)
            random_k.append({"seed": seed, "avg_r": float(pick["r_realized"].mean()), "total_r": float(pick["r_realized"].sum())})
        pct = float(100.0 * np.mean([rk["avg_r"] < avg_r for rk in random_k]))
        boot = [rng.choice(chosen["r_realized"].to_numpy(), size=n_trades).mean() for _ in range(300)] if n_trades else [0.0]
        out[model] = {"avg_r": avg_r, "total_r": float(chosen["r_realized"].sum()), "n_trades": n_trades,
                      "percentile": pct, "ci_low": float(np.percentile(boot, 2.5)),
                      "ci_high": float(np.percentile(boot, 97.5)), "random_k": random_k}
    return out


def _summary(status: str, economic: dict, metrics_rows: list, n_windows: int) -> dict:
    summary: dict[str, Any] = {"windows": n_windows}
    if economic:
        best = max(economic.items(), key=lambda kv: kv[1]["percentile"])
        name, res = best
        summary["best_model"] = name
        summary["headline"] = f"{name}: avg {res['avg_r']:+.3f} R, {res['percentile']:.0f}th percentile vs random-K"
    elif status == "cancelled":
        summary["headline"] = f"cancelled after {len({m['window'] for m in metrics_rows})} windows"
    return summary


def _calibration(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (window, model), grp in preds.groupby(["window", "model"], sort=False):
        for cls, col in zip(LABELS, ("p_target", "p_stop", "p_timeout")):
            try:
                bins = pd.qcut(grp[col], 10, labels=False, duplicates="drop")
            except ValueError:
                continue
            for b, sub in grp.groupby(bins):
                rows.append({"window": window, "model": model, "class": cls, "bin": int(b),
                             "predicted_mean": float(sub[col].mean()),
                             "actual_rate": float((sub["label"] == cls).mean()), "count": int(len(sub))})
    return pd.DataFrame(rows, columns=["window", "model", "class", "bin", "predicted_mean", "actual_rate", "count"])


def _write_files(rdir, cfg, metrics_rows, trial_rows, pred_frames, importance_rows, economic, status) -> None:
    save_config(cfg, rdir / "config.yaml")
    pd.DataFrame(metrics_rows, columns=["window", "model", "logloss", "brier", "auc_target"]).to_parquet(rdir / "metrics.parquet", index=False)
    pd.DataFrame(trial_rows, columns=["window", "model", "trial", "params", "val_logloss"]).to_parquet(rdir / "trials.parquet", index=False)
    pred_cols = ["signal_id", "window", "model", "p_target", "p_stop", "p_timeout", "ev_r", "label", "r_realized"]
    preds = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame(columns=pred_cols)
    preds[pred_cols].to_parquet(rdir / "predictions.parquet", index=False)
    (_calibration(preds) if len(preds) else pd.DataFrame(columns=["window", "model", "class", "bin", "predicted_mean", "actual_rate", "count"])
     ).to_parquet(rdir / "calibration.parquet", index=False)
    pd.DataFrame(importance_rows, columns=["window", "model", "feature", "importance"]).to_parquet(rdir / "importance.parquet", index=False)
    with open(rdir / "economic.json", "w", encoding="utf-8") as fh:
        json.dump(economic, fh)
    (rdir / "report.html").write_text(_report_html(rdir.name, cfg, metrics_rows, economic, status), encoding="utf-8")


def _report_html(run_id, cfg, metrics_rows, economic, status) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(str(m['window']))}</td><td>{html.escape(m['model'])}</td>"
        f"<td>{m['logloss']:.4f}</td><td>{m['brier']:.4f}</td><td>{m['auc_target']:.3f}</td></tr>" for m in metrics_rows)
    eco = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v['avg_r']:+.3f}</td><td>{v['total_r']:+.1f}</td><td>{v['n_trades']}</td>"
        f"<td>{v['percentile']:.0f}</td><td>[{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]</td></tr>" for k, v in economic.items())
    return (
        "<!doctype html><meta charset='utf-8'><title>Mock run report</title>"
        "<style>body{font:15px system-ui;margin:2rem;max-width:60rem}td,th{padding:.25rem .6rem;border-bottom:1px solid #ccc;text-align:left}</style>"
        f"<h1>Run {html.escape(run_id)} ({html.escape(status)})</h1><p><b>Mock report.</b> Fake numbers for Studio development.</p>"
        f"<h2>Metrics per window</h2><table><tr><th>window</th><th>model</th><th>log loss</th><th>Brier</th><th>AUC</th></tr>{rows}</table>"
        f"<h2>Economic test</h2><table><tr><th>model</th><th>avg R</th><th>total R</th><th>trades</th><th>percentile</th><th>CI</th></tr>{eco}</table>"
    )


def cancel(run_id: str) -> bool:
    with _lock:
        flag = _cancel_flags.get(run_id)
    if flag is None:
        if not (_runs_dir() / run_id).is_dir():
            raise KeyError(run_id)
        return False  # exists but is not running
    flag.set()
    return True


def _read_events(rdir: Path) -> list[dict]:
    path = rdir / "events.jsonl"
    if not path.is_file():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a half-written last line while a run is live
    return out


def list_runs() -> list[dict]:
    root = _runs_dir()
    runs = []
    if not root.is_dir():
        return runs
    for rdir in root.iterdir():
        events = _read_events(rdir) if rdir.is_dir() else []
        started = next((e for e in events if e["type"] == "run_started"), None)
        if not started:
            continue
        finished = next((e for e in reversed(events) if e["type"] == "run_finished"), None)
        with _lock:
            active = rdir.name in _cancel_flags
        status = finished["status"] if finished else ("running" if active else "failed")
        runs.append({
            "run_id": rdir.name, "created_at": started["ts"], "dataset_path": started["dataset_path"],
            "dataset_hash": started["dataset_hash"], "status": status, "models": started["models"],
            "headline": (finished or {}).get("summary", {}).get("headline", ""),
        })
    return sorted(runs, key=lambda r: r["created_at"], reverse=True)


def load_run(run_id: str) -> dict:
    rdir = _runs_dir() / run_id
    if not (rdir / "events.jsonl").is_file():
        raise KeyError(run_id)
    out: dict[str, Any] = {"run_id": run_id, "events": _read_events(rdir)}
    out["config"] = yaml.safe_load((rdir / "config.yaml").read_text(encoding="utf-8")) if (rdir / "config.yaml").is_file() else {}
    for name in ("metrics", "trials", "predictions", "calibration", "importance"):
        path = rdir / f"{name}.parquet"
        out[name] = pd.read_parquet(path) if path.is_file() else None
    eco = rdir / "economic.json"
    out["economic"] = json.loads(eco.read_text(encoding="utf-8")) if eco.is_file() else None
    rep = rdir / "report.html"
    out["report"] = rep.read_text(encoding="utf-8") if rep.is_file() else None
    return out


def run_count(dataset_hash: str) -> int:
    return sum(1 for r in list_runs() if r["dataset_hash"] == dataset_hash)
