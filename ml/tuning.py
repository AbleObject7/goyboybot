"""Hyper-parameter tuning with Optuna (TPE), scored on validation log loss only.

The validation set is the latest part of the fit pool inside the training window. Test years are
never touched. Every trial is reported through ``on_trial`` so it can be logged and animated.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import optuna

from .calibration import logloss3
from .models import fit_gbt, fit_logistic, predict_proba

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class TuneResult:
    best_params: dict
    best_logloss: float
    trials: list[dict] = field(default_factory=list)


def tune(kind: str, cfg: dict, Xs, ys, Xv, yv, seed: int, on_trial: Callable[[dict], None],
         should_stop: Callable[[], bool]) -> TuneResult:
    """Run the study for ``kind`` ('logistic' or 'gbt'). Returns the best parameters found.

    Trial dicts: ``{trial (1-based), params, val_logloss, is_best, elapsed_s}``. For trees the reported
    ``n_estimators`` is the number of trees early stopping actually kept.
    """
    t0 = time.time()
    state = {"best": float("inf"), "best_params": None}
    trials: list[dict] = []
    g = cfg["gbt"]
    lg = cfg["logistic"]
    n_trials = int(g["trials"] if kind == "gbt" else lg["trials"])

    def objective(trial: optuna.Trial) -> float:
        if kind == "logistic":
            params = {"C": trial.suggest_float("C", lg["C"][0], lg["C"][1], log=True)}
            res = fit_logistic(params, Xs, ys, seed)
            reported = dict(params)
        else:
            params = {
                "max_depth": trial.suggest_int("max_depth", *g["max_depth"]),
                "learning_rate": trial.suggest_float("learning_rate", *g["learning_rate"], log=True),
                "n_estimators": trial.suggest_int("n_estimators", *g["n_estimators"]),
                "min_child_weight": trial.suggest_int("min_child_weight", *g["min_child_weight"], log=g["min_child_weight"][0] > 0),
                "subsample": trial.suggest_float("subsample", *g["subsample"]),
                "colsample_bytree": trial.suggest_float("colsample_bytree", *g["colsample"]),
            }
            res = fit_gbt(g["library"], params, Xs, ys, seed, X_val=Xv, y_val=yv,
                          early_stopping_rounds=g["early_stopping_rounds"])
            reported = {**params, "n_estimators": int(res.n_trees), "n_estimators_cap": params["n_estimators"]}
        val = logloss3(yv, predict_proba(res.model, Xv, kind))
        is_best = val < state["best"]
        if is_best:
            state["best"], state["best_params"] = val, reported
        rec = {"trial": trial.number + 1, "params": reported, "val_logloss": float(val),
               "is_best": bool(is_best), "elapsed_s": round(time.time() - t0, 2)}
        trials.append(rec)
        on_trial(rec)
        return val

    def stop_cb(study: optuna.Study, _trial) -> None:
        if should_stop():
            study.stop()

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, callbacks=[stop_cb], gc_after_trial=False)
    if state["best_params"] is None:
        raise RuntimeError("tuning produced no trials")
    return TuneResult(state["best_params"], state["best"], trials)
