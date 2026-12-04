"""Model wrappers: logistic regression, gradient-boosted trees (XGBoost / LightGBM), optional TabPFN.

Every model maps a preprocessed matrix to class probabilities in the fixed order
``CLASSES = [target, stop, timeout]``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CLASSES = ["target", "stop", "timeout"]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
N_JOBS = max(1, min(4, os.cpu_count() or 1))


def encode_labels(labels) -> np.ndarray:
    return np.array([CLASS_INDEX[v] for v in labels], dtype=int)


def make_preprocessor(kind: str, features: list[str], setup_categories: list[str]) -> ColumnTransformer:
    """Logistic: median impute + standardise + one-hot ``setup``. Trees: NaN kept, one-hot ``setup``."""
    onehot = OneHotEncoder(categories=[setup_categories], handle_unknown="ignore", sparse_output=False)
    if kind == "logistic":
        numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                            ("scale", StandardScaler())])
    else:
        numeric = FunctionTransformer(validate=False)
    return ColumnTransformer([("num", numeric, features), ("setup", onehot, ["setup"])], sparse_threshold=0.0)


def transformed_names(features: list[str], setup_categories: list[str]) -> list[str]:
    return list(features) + [f"setup={c}" for c in setup_categories]


@dataclass
class FitResult:
    model: object
    n_trees: int | None = None
    extra: dict = field(default_factory=dict)


def fit_logistic(params: dict, X, y, seed: int) -> FitResult:
    model = LogisticRegression(C=float(params["C"]), max_iter=2000, random_state=seed)
    model.fit(X, y)
    return FitResult(model)


def fit_gbt(library: str, params: dict, X, y, seed: int, *, X_val=None, y_val=None,
            early_stopping_rounds: int | None = None) -> FitResult:
    """Fit boosted trees. With a validation set, early stopping picks the number of trees used."""
    cap = int(params["n_estimators"])
    if library == "xgboost":
        import xgboost as xgb
        kw = dict(n_estimators=cap, learning_rate=float(params["learning_rate"]), max_depth=int(params["max_depth"]),
                  min_child_weight=float(params["min_child_weight"]), subsample=float(params["subsample"]),
                  colsample_bytree=float(params["colsample_bytree"]), tree_method="hist", n_jobs=N_JOBS,
                  random_state=seed, objective="multi:softprob", eval_metric="mlogloss", verbosity=0)
        if X_val is not None:
            kw["early_stopping_rounds"] = int(early_stopping_rounds or 30)
        model = xgb.XGBClassifier(**kw)
        if X_val is not None:
            model.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
            return FitResult(model, int(model.best_iteration) + 1)
        model.fit(X, y, verbose=False)
        return FitResult(model, cap)
    if library == "lightgbm":
        import lightgbm as lgb
        depth = int(params["max_depth"])
        kw = dict(n_estimators=cap, learning_rate=float(params["learning_rate"]), max_depth=depth,
                  num_leaves=min(2 ** depth, 63), min_child_samples=max(1, int(round(float(params["min_child_weight"]) * 4))),
                  subsample=float(params["subsample"]), subsample_freq=1, colsample_bytree=float(params["colsample_bytree"]),
                  n_jobs=N_JOBS, random_state=seed, objective="multiclass", verbose=-1)
        model = lgb.LGBMClassifier(**kw)
        if X_val is not None:
            model.fit(X, y, eval_set=[(X_val, y_val)], eval_metric="multi_logloss",
                      callbacks=[lgb.early_stopping(int(early_stopping_rounds or 30), verbose=False)])
            return FitResult(model, int(model.best_iteration_ or cap))
        model.fit(X, y)
        return FitResult(model, cap)
    raise ValueError(f"unknown gbt library {library!r}")


def fit_tabpfn(X, y, seed: int, max_rows: int) -> FitResult:
    """Pretrained TabPFN: no tuning, training rows subsampled (the most recent ones are kept)."""
    from tabpfn import TabPFNClassifier  # optional dependency, checked by ml.check
    if len(X) > max_rows:
        X, y = X[-max_rows:], y[-max_rows:]
    model = TabPFNClassifier(random_state=seed)
    model.fit(np.nan_to_num(X), y)
    return FitResult(model, extra={"subsampled_to": int(len(X))})


def predict_proba(model, X, kind: str) -> np.ndarray:
    if kind == "tabpfn":
        X = np.nan_to_num(X)
    P = model.predict_proba(X)
    full = np.zeros((len(X), 3))
    for j, cls in enumerate(model.classes_):
        full[:, int(cls)] = P[:, j]
    return full
