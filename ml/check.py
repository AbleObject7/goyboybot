"""Readiness check: is this table, with this config, safe to train on?

``python -m ml.check --data <file> --config <config>`` prints the report in plain language and
exits 1 when there is any hard error. Training refuses to start on a hard error.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfgmod
from .data import DATE_COLUMNS, LABELS, REQUIRED_COLUMNS, calendar_days, feature_columns, prepare, read_table
from .splits import plan_windows, window_rows


def _issue(code: str, message: str, fix: str) -> dict:
    return {"code": code, "message": message, "fix": fix}


def _empty_summary() -> dict:
    return {"rows": 0, "features": [], "date_range": None, "label_mix_by_year": {}, "windows": []}


def check(data_path, config) -> dict:
    """Return the check report of section 9.4: ``{ok, errors, warnings, summary}``."""
    errors: list[dict] = []
    warnings: list[dict] = []
    summary = _empty_summary()

    def done() -> dict:
        return {"ok": not errors, "errors": errors, "warnings": warnings, "summary": summary}

    try:
        cfg = cfgmod.normalize(cfgmod.merge(cfgmod.default_config(), config or {}))
    except cfgmod.ConfigError as exc:
        errors.append(_issue("bad_config", str(exc), "Fix the setting in the config file"))
        return done()

    path = Path(str(data_path))
    if not path.is_file():
        errors.append(_issue("file_not_found", f"File {data_path} not found", "Pick a Parquet file or fix data.path"))
        return done()
    try:
        raw = read_table(path, cfg)
    except Exception as exc:  # noqa: BLE001 - any reader failure is a user-facing problem
        errors.append(_issue("file_unreadable", f"Could not read the file: {exc}", "Provide a valid Parquet file"))
        return done()
    df = raw
    summary["rows"] = int(len(df))

    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            errors.append(_issue("missing_column", f"Column {col} not found",
                                 "Add it or map it in data.column_map"))
    for name in cfg["data"].get("exclude_features") or []:
        if name not in df.columns:
            warnings.append(_issue("unknown_exclude", f"Excluded feature {name} is not in the file", "Remove it from data.exclude_features"))

    feature_cols_all = [c for c in df.columns if str(c).startswith("f_")]
    features = feature_columns(df, cfg)
    summary["features"] = features
    if not feature_cols_all:
        errors.append(_issue("no_features", "No feature columns found (names starting with f_)",
                             "Rename feature columns with an f_ prefix or map them in data.column_map"))
    elif not features:
        errors.append(_issue("no_features", "Every feature is excluded", "Include at least one feature"))
    for col in features:
        s = df[col]
        if not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)):
            errors.append(_issue("wrong_type", f"{col} has non-numeric values", "Convert it to numbers or exclude it"))
            continue
        if np.isinf(s.astype("float64")).any():
            errors.append(_issue("infinite_value", f"{col} contains infinite values", "Replace them with missing values or exclude the feature"))
        if s.isna().all():
            warnings.append(_issue("empty_feature", f"{col} is empty", "Exclude it"))
        elif s.nunique(dropna=True) <= 1:
            warnings.append(_issue("constant_feature", f"{col} is constant", "Exclude it"))
        elif s.isna().mean() > 0.5:
            warnings.append(_issue("mostly_missing", f"{col} is {s.isna().mean():.0%} missing", "Consider excluding it"))

    if "label" in df.columns:
        bad = df.loc[~df["label"].isin(LABELS), "label"]
        if len(bad):
            sample = ", ".join(sorted({repr(v) for v in bad.astype(str).unique()[:3]}))
            errors.append(_issue("bad_label", f"{len(bad)} rows have a label other than target, stop or timeout ({sample})",
                                 "Fix or remove those rows"))
    for col in ("r_realized", "cost_r"):
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                errors.append(_issue("wrong_type", f"{col} has non-numeric values", "Convert it to numbers"))
            elif df[col].isna().any():
                errors.append(_issue("missing_value", f"{int(df[col].isna().sum())} rows have no {col}", "Fill or remove those rows"))
    if "signal_id" in df.columns and df["signal_id"].duplicated().any():
        errors.append(_issue("duplicate_id", f"{int(df['signal_id'].duplicated().sum())} duplicate signal_id values",
                             "signal_id must be unique per trade"))

    dates: dict[str, pd.Series] = {}
    for col in DATE_COLUMNS:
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
    if "signal_date" in dates and "entry_date" in dates:
        n_bad = int((dates["entry_date"] < dates["signal_date"]).sum())
        if n_bad:
            errors.append(_issue("entry_before_signal", f"{n_bad} rows are entered before they were proposed (entry_date earlier than signal_date)",
                                 "Fix the dates or remove those rows"))
    if len(df) < cfg["check"]["min_rows"]:
        errors.append(_issue("too_few_rows", f"Only {len(df)} rows; at least {cfg['check']['min_rows']} are needed",
                             "Provide more history"))

    for model in cfg["models"]:
        if model == "tabpfn" and importlib.util.find_spec("tabpfn") is None:
            errors.append(_issue("missing_library", "tabpfn is listed in models but the tabpfn package is not installed",
                                 "pip install tabpfn, or remove tabpfn from models"))
    lib = cfg["gbt"]["library"]
    if "gbt" in cfg["models"] and importlib.util.find_spec(lib) is None:
        errors.append(_issue("missing_library", f"gbt.library is {lib} but it is not installed",
                             f"pip install {lib}, or set gbt.library to the other one"))

    if errors or "signal_date" not in dates or dates["signal_date"].isna().all():
        if "signal_date" in dates and not dates["signal_date"].isna().all():
            _fill_dates_summary(df, dates["signal_date"], cfg, summary)
        return done()

    prepared = prepare(df, cfg)
    n_locked = int((dates["signal_date"] >= pd.Timestamp(cfg["data"]["locked_test_start"])).sum())
    if n_locked and not cfg["data"].get("final_evaluation"):
        warnings.append(_issue("locked_rows", f"{n_locked} rows are in the locked test period and will not be used",
                               "Nothing to do: final evaluation is command line only"))
    if prepared.empty:
        errors.append(_issue("no_rows", "No rows are left in the chosen date range", "Widen data.start / data.end"))
        return done()
    _fill_dates_summary(prepared, prepared["signal_date"], cfg, summary, features=features)
    windows, problems = plan_windows(prepared, calendar_days(prepared), cfg)
    for msg in problems:
        errors.append(_issue("no_windows", msg, "Choose an earlier first test year or provide more history"))
    summary["windows"] = [w.to_report() for w in windows]
    for w in windows:
        train, test = window_rows(prepared, w)
        classes = set(train["label"].unique())
        if classes != set(LABELS):
            errors.append(_issue("class_missing", f"Window {w.window} has no training trades labelled {sorted(set(LABELS) - classes)}",
                                 "Start the walk-forward later or provide more history"))
        if len(train) < cfg["check"]["min_window_train_rows"]:
            warnings.append(_issue("few_rows", f"Window {w.window} trains on only {len(train)} trades",
                                   "Start the walk-forward later or provide more history"))
        if len(test) < cfg["check"]["min_window_test_rows"]:
            warnings.append(_issue("few_test_rows", f"Window {w.window} tests on only {len(test)} trades",
                                   "Results for that year will be noisy"))
    return done()


def _fill_dates_summary(df, sd: pd.Series, cfg, summary, features=None) -> None:
    sd = sd.dropna()
    if sd.empty:
        return
    summary["date_range"] = [sd.min().date().isoformat(), sd.max().date().isoformat()]
    if "label" in df.columns:
        tmp = pd.DataFrame({"year": sd.dt.year, "label": df.loc[sd.index, "label"]})
        tmp = tmp[tmp["label"].isin(LABELS)]
        if len(tmp):
            mix = tmp.groupby("year")["label"].value_counts(normalize=True).unstack(fill_value=0.0)
            summary["label_mix_by_year"] = {
                str(int(y)): {k: round(float(mix.loc[y].get(k, 0.0)), 4) for k in LABELS} for y in mix.index
            }


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def format_report(report: dict) -> str:
    s = report["summary"]
    lines = []
    if s["date_range"]:
        lines.append(f"Table: {s['rows']} rows, {len(s['features'])} features, signals {s['date_range'][0]} to {s['date_range'][1]}")
    else:
        lines.append(f"Table: {s['rows']} rows")
    for kind, items in (("ERROR", report["errors"]), ("warning", report["warnings"])):
        for it in items:
            lines.append(f"  [{kind}] {it['message']}\n          fix: {it['fix']}")
    if s["label_mix_by_year"]:
        lines.append("Label mix by year (target / stop / timeout):")
        for y, m in s["label_mix_by_year"].items():
            lines.append(f"  {y}: {m['target']:.0%} / {m['stop']:.0%} / {m['timeout']:.0%}")
    if s["windows"]:
        lines.append("Walk-forward windows that would be used:")
        for w in s["windows"]:
            lines.append(f"  test {w['window']}: train {w['train_start']} to {w['train_end']}, test {w['test_start']} to {w['test_end']}")
    lines.append("RESULT: " + ("ready to train" if report["ok"] else "NOT ready, fix the errors above"))
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m ml.check", description="Check a training table before training.")
    p.add_argument("--data", help="training table (overrides data.path in the config)")
    p.add_argument("--config", help="YAML config (defaults are used for anything missing)")
    args = p.parse_args(argv)
    cfg = cfgmod.load_config(args.config) if args.config else cfgmod.default_config()
    path = args.data or cfg["data"]["path"]
    report = check(path, cfg)
    print(format_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
