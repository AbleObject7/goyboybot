"""The training run: walk-forward windows x models -> tune, fit, calibrate, score, evaluate, write the run folder."""
from __future__ import annotations

import json
import platform
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
import pandas as pd

from . import config as cfgmod
from . import runstore as rs
from .calibration import choose_and_fit
from .check import check, format_report
from .data import calendar_days, dataset_hash, feature_columns, prepare, read_table
from .ev import expected_value
from .evaluate import calibration_rows, economic_test, importance, prediction_metrics
from .models import (CLASSES, encode_labels, fit_gbt, fit_logistic, fit_tabpfn, make_preprocessor, predict_proba,
                     transformed_names)
from .splits import Window, inner_split, plan_windows, window_rows
from .tuning import tune


class DataCheckError(ValueError):
    """Training refused to start because the readiness check found a hard error."""


def _versions() -> dict:
    import sklearn
    v = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "scikit-learn": sklearn.__version__}
    for lib in ("xgboost", "lightgbm", "tabpfn"):
        try:
            v[lib] = __import__(lib).__version__
        except Exception:  # noqa: BLE001
            pass
    return v


def _fit_window_model(kind, cfg, features, cats, w: Window, train, test, pool, sub, val, cal, seed, emit_trial, should_stop):
    """Tune on (sub -> val), refit on the fit pool, calibrate on ``cal``, score ``test``. No test data is used before the last step."""
    library = cfg["gbt"]["library"]
    y_sub, y_val, y_pool = (encode_labels(d["label"]) for d in (sub, val, pool))
    cols = features + ["setup"]
    trials: list[dict] = []
    if kind == "tabpfn":
        pre = make_preprocessor("logistic", features, cats).fit(pool[cols])
        fit = fit_tabpfn(pre.transform(pool[cols]), y_pool, seed, cfg["tabpfn"]["max_train_rows"])
        best_params = {"subsampled_to": fit.extra["subsampled_to"]}
        model_kind_pre = "logistic"
    else:
        pre_t = make_preprocessor(kind, features, cats).fit(sub[cols])
        res = tune(kind, cfg, pre_t.transform(sub[cols]), y_sub, pre_t.transform(val[cols]), y_val, seed, emit_trial, should_stop)
        trials = res.trials
        best_params = res.best_params
        if should_stop():
            return None
        pre = make_preprocessor(kind, features, cats).fit(pool[cols])
        Xp = pre.transform(pool[cols])
        if kind == "logistic":
            fit = fit_logistic(best_params, Xp, y_pool, seed)
        else:
            fit = fit_gbt(library, best_params, Xp, y_pool, seed)
        model_kind_pre = kind
    y_cal = encode_labels(cal["label"])
    P_cal = predict_proba(fit.model, pre.transform(cal[cols]), kind)
    calibrator, cal_info = choose_and_fit(P_cal, y_cal)
    X_test = pre.transform(test[cols])
    P_test = calibrator.transform(predict_proba(fit.model, X_test, kind))
    avg_timeout = float(train.loc[train["label"] == "timeout", "r_realized"].mean())
    if not np.isfinite(avg_timeout):
        avg_timeout = 0.0
    ev = expected_value(P_test, avg_timeout, test["cost_r"].to_numpy())
    y_test = encode_labels(test["label"])
    metrics = prediction_metrics(y_test, P_test)
    names = transformed_names(features, cats)
    imp = importance(kind if kind != "tabpfn" else "tabpfn", fit.model, X_test, y_test, names, features, library, seed=seed)
    return {"model": fit.model, "pre": pre, "calibrator": calibrator, "cal_info": cal_info, "P_test": P_test, "ev": ev,
            "metrics": metrics, "best_params": best_params, "trials": trials, "importance": imp,
            "avg_timeout_R": avg_timeout, "names": names}


def _save_window(out_dir: Path, run_id: str, kind: str, w: Window, features, cats, res, cfg, table_hash: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(res["pre"], out_dir / "preprocess.joblib")
    joblib.dump(res["model"], out_dir / "model.joblib")
    joblib.dump(res["calibrator"], out_dir / "calibrator.joblib")
    meta = {
        "run_id": run_id, "window": w.window, "model_type": kind,
        "train_start": w.train_start.date().isoformat(), "train_end": w.train_end.date().isoformat(), "test_year": w.test_year,
        "features": list(features), "setup_categories": list(cats),
        "avg_timeout_R": res["avg_timeout_R"], "hyperparameters": res["best_params"],
        "calibration_method": res["cal_info"]["method"],
        "metrics": {**res["metrics"], "calibration_raw_logloss": res["cal_info"]["raw_logloss"],
                    "calibration_calibrated_logloss": res["cal_info"]["calibrated_logloss"]},
        "training_table_hash": table_hash, "config_hash": cfgmod.config_hash(cfg),
        "library_versions": _versions(), "created_at": rs.now_iso(),
        "embargo_days": int(cfg["walk_forward"]["embargo_days"]), "gbt_library": cfg["gbt"]["library"],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def _write_modelset(root: Path, entries: list[dict]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "modelset.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")


def run_training(data_path, config, on_event: Optional[Callable[[dict], None]] = None, *,
                 runs_dir=None, models_dir=None, run_id: str | None = None) -> str:
    """Run one full walk-forward training. Blocking. Returns the run_id.

    Raises ``ConfigError`` / ``LockedTestError`` / ``DataCheckError`` *before* anything is recorded.
    Once a run is recorded, problems end it with status ``failed`` (an ``error`` event explains) instead of raising.
    """
    cfg = cfgmod.normalize(cfgmod.merge(cfgmod.default_config(), config or {}))
    cfgmod.guard_locked(cfg)
    report = check(data_path, cfg)
    if not report["ok"]:
        raise DataCheckError("The data check found problems, so training did not start:\n" + format_report(report))
    root = rs.runs_root(runs_dir)
    run_id = run_id or rs.new_run_id()
    rdir = root / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    dhash = dataset_hash(data_path)
    rs.register_run(root, run_id, dhash)
    writer = rs.EventWriter(run_id, rdir, on_event)
    rs.register_active(run_id)
    t0 = time.time()

    metrics_rows: list[dict] = []
    trial_rows: list[dict] = []
    importance_rows: list[dict] = []
    cal_rows: list[dict] = []
    pred_frames: dict[str, list[pd.DataFrame]] = {m: [] for m in cfg["models"]}
    saved: dict[str, list[dict]] = {m: [] for m in cfg["models"]}
    economic: dict[str, dict] = {}
    status, summary = "completed", {}
    models = list(cfg["models"])
    deploy = cfg["evaluation"]["deploy_model"] if cfg["evaluation"]["deploy_model"] in models else models[0]
    mroot = rs.models_root(models_dir) / run_id

    def cancelled() -> bool:
        return rs.is_cancelled(run_id, rdir)

    try:
        writer.emit("run_started", dataset_path=str(data_path), dataset_hash=dhash, config=cfg, models=models,
                    windows=report["summary"]["windows"])
        writer.emit("progress", fraction=0.0, stage="loading data")
        df = prepare(read_table(data_path, cfg), cfg)
        features = feature_columns(df, cfg)
        cats = sorted(df["setup"].unique())
        windows, _ = plan_windows(df, calendar_days(df), cfg)
        units = len(windows) * len(models) + 1
        done = 0
        stop = False
        for w in windows:
            train, test = window_rows(df, w)
            pool, sub, val, cal = inner_split(train, cfg["walk_forward"]["calibration_fraction"])
            for kind in models:
                if cancelled():
                    stop = True
                    break
                writer.emit("window_started", window=w.window, model=kind)
                writer.emit("progress", fraction=done / units, stage=f"{w.window} · {kind}")

                def emit_trial(rec, w=w, kind=kind):
                    writer.emit("trial", window=w.window, model=kind, trial=rec["trial"], params=rec["params"],
                                val_logloss=rec["val_logloss"], is_best=rec["is_best"], elapsed_s=round(time.time() - t0, 2))

                seed = int(cfg["seed"]) + w.test_year
                res = _fit_window_model(kind, cfg, features, cats, w, train, test, pool, sub, val, cal, seed, emit_trial, cancelled)
                if res is None:
                    stop = True
                    break
                for rec in res["trials"]:
                    trial_rows.append({"window": w.window, "model": kind, "trial": rec["trial"],
                                       "params": json.dumps(rec["params"]), "val_logloss": rec["val_logloss"]})
                metrics_rows.append({"window": w.window, "model": kind, **res["metrics"]})
                importance_rows += [{"window": w.window, "model": kind, "feature": f, "importance": v} for f, v in res["importance"].items()]
                frame = pd.DataFrame({"signal_id": test["signal_id"].to_numpy(), "window": w.window, "model": kind,
                                      "p_target": res["P_test"][:, 0], "p_stop": res["P_test"][:, 1], "p_timeout": res["P_test"][:, 2],
                                      "ev_r": res["ev"], "label": test["label"].to_numpy(), "r_realized": test["r_realized"].to_numpy(),
                                      "signal_date": test["signal_date"].to_numpy(), "exit_date": test["exit_date"].to_numpy()})
                pred_frames[kind].append(frame)
                cal_rows += calibration_rows(w.window, kind, frame["label"].to_numpy(), res["P_test"])
                subdir = Path(w.window) if kind == deploy else Path("alt_models") / kind / w.window
                _save_window(mroot / subdir, run_id, kind, w, features, cats, res, cfg, dhash)
                saved[kind].append({"window": w.window, "train_start": w.train_start.date().isoformat(),
                                    "train_end": w.train_end.date().isoformat(), "test_year": w.test_year,
                                    "path": w.window, "embargo_days": int(cfg["walk_forward"]["embargo_days"])})
                done += 1
                writer.emit("window_finished", window=w.window, model=kind, metrics=res["metrics"], best_params=res["best_params"])
                writer.emit("progress", fraction=done / units, stage=f"{w.window} · {kind} done")
            if stop:
                break
        if stop:
            status = "cancelled"
        else:
            writer.emit("progress", fraction=done / units, stage="economic evaluation")
            ev_cfg = cfg["evaluation"]
            for kind in models:
                if not pred_frames[kind]:
                    continue
                allp = pd.concat(pred_frames[kind], ignore_index=True)
                economic[kind] = economic_test(allp, ev_cfg["max_positions"], ev_cfg["random_seeds"],
                                               ev_cfg["bootstrap_block_days"], ev_cfg["bootstrap_resamples"], int(cfg["seed"]))
                e = economic[kind]
                writer.emit("evaluation_finished", model=kind, avg_r=e["avg_r"], total_r=e["total_r"], n_trades=e["n_trades"],
                            percentile=e["percentile"], ci_low=e["ci_low"], ci_high=e["ci_high"])
        # overall (all test years) prediction quality and calibration
        for kind in models:
            if pred_frames[kind]:
                allp = pd.concat(pred_frames[kind], ignore_index=True)
                P = allp[["p_target", "p_stop", "p_timeout"]].to_numpy()
                metrics_rows.append({"window": "overall", "model": kind, **prediction_metrics(encode_labels(allp["label"]), P)})
                cal_rows += calibration_rows("overall", kind, allp["label"].to_numpy(), P)
        summary = _summary(status, economic, windows_done=len({m["window"] for m in metrics_rows if m["window"] != "overall"}))
        _write_run_files(rdir, cfg, metrics_rows, trial_rows, pred_frames, cal_rows, importance_rows, economic, status, report["summary"]["windows"])
        for kind in models:
            if saved[kind]:
                _write_modelset(mroot if kind == deploy else mroot / "alt_models" / kind, saved[kind])
        writer.emit("progress", fraction=1.0 if status == "completed" else done / units, stage="done" if status == "completed" else "cancelled")
    except Exception as exc:  # noqa: BLE001 - recorded, not raised: the run exists and ends as "failed"
        status = "failed"
        writer.emit("error", message=str(exc) or exc.__class__.__name__, detail=traceback.format_exc())
        try:
            _write_run_files(rdir, cfg, metrics_rows, trial_rows, pred_frames, cal_rows, importance_rows, economic, status, [])
        except Exception:  # noqa: BLE001
            pass
        summary = {"headline": f"failed: {exc}"[:200]}
    finally:
        writer.emit("run_finished", status=status, summary=summary)
        rs.unregister_active(run_id)
        (rdir / "CANCEL").unlink(missing_ok=True)
    return run_id


def _summary(status: str, economic: dict, windows_done: int) -> dict:
    s: dict = {"windows": windows_done}
    if economic:
        name, res = max(economic.items(), key=lambda kv: (kv[1]["percentile"], kv[1]["avg_r"]))  # ties: higher average R
        s["best_model"] = name
        s["headline"] = f"{name}: avg {res['avg_r']:+.3f} R, {res['percentile']:.0f}th percentile vs random-K"
        s["models"] = {k: {"avg_r": v["avg_r"], "percentile": v["percentile"], "n_trades": v["n_trades"]} for k, v in economic.items()}
    elif status == "cancelled":
        s["headline"] = f"cancelled after {windows_done} windows"
    return s


def _write_run_files(rdir, cfg, metrics_rows, trial_rows, pred_frames, cal_rows, importance_rows, economic, status, windows) -> None:
    from .report import build_report
    cfgmod.save_config(cfg, rdir / "config.yaml")
    mcols = ["window", "model", "logloss", "brier", "auc_target"]
    metrics = pd.DataFrame(metrics_rows, columns=mcols)
    metrics.to_parquet(rdir / "metrics.parquet", index=False)
    trials = pd.DataFrame(trial_rows, columns=["window", "model", "trial", "params", "val_logloss"])
    trials.to_parquet(rdir / "trials.parquet", index=False)
    pcols = ["signal_id", "window", "model", "p_target", "p_stop", "p_timeout", "ev_r", "label", "r_realized"]
    frames = [f for fs in pred_frames.values() for f in fs]
    preds = pd.concat(frames, ignore_index=True)[pcols] if frames else pd.DataFrame(columns=pcols)
    preds.to_parquet(rdir / "predictions.parquet", index=False)
    ccols = ["window", "model", "class", "bin", "predicted_mean", "actual_rate", "count"]
    calib = pd.DataFrame(cal_rows, columns=ccols)
    calib.to_parquet(rdir / "calibration.parquet", index=False)
    imp = pd.DataFrame(importance_rows, columns=["window", "model", "feature", "importance"])
    imp.to_parquet(rdir / "importance.parquet", index=False)
    (rdir / "economic.json").write_text(json.dumps(economic), encoding="utf-8")
    (rdir / "report.html").write_text(build_report(rdir.name, cfg, metrics, trials, calib, imp, economic, status), encoding="utf-8")
