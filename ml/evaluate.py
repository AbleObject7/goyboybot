"""Evaluation: prediction quality, calibration tables, the economic top-K vs random-K test, importance."""
from __future__ import annotations

import heapq

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .calibration import clip_normalise, logloss3
from .models import CLASSES, CLASS_INDEX


# --------------------------------------------------------------------------- #
# Prediction quality
# --------------------------------------------------------------------------- #
def prediction_metrics(y: np.ndarray, P: np.ndarray) -> dict:
    """Log loss, multiclass Brier score (sum over classes, mean over rows) and ROC AUC target vs rest."""
    P = clip_normalise(P)
    onehot = np.eye(3)[y]
    is_target = (y == 0).astype(int)
    auc = float(roc_auc_score(is_target, P[:, 0])) if 0 < is_target.sum() < len(is_target) else float("nan")
    return {"logloss": logloss3(y, P), "brier": float(((P - onehot) ** 2).sum(axis=1).mean()), "auc_target": auc}


def calibration_rows(window: str, model: str, labels: np.ndarray, P: np.ndarray, bins: int = 10) -> list[dict]:
    """Calibration table: per class, 10 equal-count bins of predicted probability vs the actual rate."""
    rows = []
    for cls in CLASSES:
        k = CLASS_INDEX[cls]
        p = P[:, k]
        actual = (labels == cls).astype(float)
        try:
            b = pd.qcut(pd.Series(p), bins, labels=False, duplicates="drop").to_numpy()
        except ValueError:
            continue
        for bi in np.unique(b):
            m = b == bi
            rows.append({"window": window, "model": model, "class": cls, "bin": int(bi),
                         "predicted_mean": float(p[m].mean()), "actual_rate": float(actual[m].mean()), "count": int(m.sum())})
    return rows


# --------------------------------------------------------------------------- #
# Economic test
# --------------------------------------------------------------------------- #
def _simulate(day_start: np.ndarray, day_end: np.ndarray, days: np.ndarray, exit_ns: np.ndarray,
              K: int, pick) -> np.ndarray:
    """Walk the signal days in order. A selected trade holds a slot on every later decision day before
    its exit date (exits are processed before the strategy runs on the exit day). Returns selected row indices."""
    open_exits: list[int] = []
    chosen: list[int] = []
    for s, e, d in zip(day_start, day_end, days):
        while open_exits and open_exits[0] <= d:
            heapq.heappop(open_exits)
        free = K - len(open_exits)
        if free <= 0:
            continue
        for i in pick(int(s), int(e), free):
            heapq.heappush(open_exits, int(exit_ns[i]))
            chosen.append(int(i))
    return np.array(chosen, dtype=int)


def economic_test(preds: pd.DataFrame, K: int, n_seeds: int, block_days: int, n_resamples: int, seed: int) -> dict:
    """Model top-K vs 200 random-K runs on the same signals, days and slot rules.

    ``preds`` needs ``signal_date, exit_date, ev_r, r_realized``. Model top-K: each day fill the free slots with the
    highest-EV signals, only if EV > 0. Random-K: each day fill the free slots with random signals of that day (no
    EV filter: it has no model). Percentile (0-100) = share of random runs whose average R is below the model's.
    """
    p = preds.sort_values(["signal_date"], kind="mergesort").reset_index(drop=True)
    sig = p["signal_date"].to_numpy().astype("datetime64[ns]").astype("int64")
    ext = p["exit_date"].to_numpy().astype("datetime64[ns]").astype("int64")
    ev = p["ev_r"].to_numpy(float)
    r = p["r_realized"].to_numpy(float)
    days, start = np.unique(sig, return_index=True)
    end = np.append(start[1:], len(sig))

    def pick_model(s, e, free):
        idx = np.arange(s, e)
        idx = idx[ev[idx] > 0]
        if idx.size == 0:
            return idx
        return idx[np.argsort(-ev[idx], kind="stable")][:free]

    chosen = _simulate(start, end, days, ext, K, pick_model)
    n = int(len(chosen))
    avg_r = float(r[chosen].mean()) if n else 0.0
    total_r = float(r[chosen].sum()) if n else 0.0

    random_k = []
    for i in range(n_seeds):
        rng = np.random.default_rng(seed * 100003 + i)

        def pick_rand(s, e, free, rng=rng):
            idx = np.arange(s, e)
            return rng.permutation(idx)[:free] if idx.size > free else idx

        c = _simulate(start, end, days, ext, K, pick_rand)
        random_k.append({"seed": i, "avg_r": float(r[c].mean()) if len(c) else 0.0,
                         "total_r": float(r[c].sum()) if len(c) else 0.0})
    rand_avg = np.array([x["avg_r"] for x in random_k])
    percentile = float(100.0 * ((rand_avg < avg_r).mean() + 0.5 * (rand_avg == avg_r).mean()))

    ci_low = ci_high = avg_r
    if n:
        day_of_trade = np.searchsorted(days, sig[chosen])
        block = np.arange(len(days)) // max(1, block_days)
        n_blocks = int(block.max()) + 1
        sums = np.bincount(block[day_of_trade], weights=r[chosen], minlength=n_blocks)
        counts = np.bincount(block[day_of_trade], minlength=n_blocks).astype(float)
        brng = np.random.default_rng(seed * 7919 + 1)
        draws = brng.integers(0, n_blocks, size=(n_resamples, n_blocks))
        cnt = counts[draws].sum(axis=1)
        avg = np.divide(sums[draws].sum(axis=1), cnt, out=np.full(n_resamples, np.nan), where=cnt > 0)
        ci_low, ci_high = (float(v) for v in np.nanpercentile(avg, [2.5, 97.5]))
    return {"avg_r": avg_r, "total_r": total_r, "n_trades": n, "percentile": percentile,
            "ci_low": ci_low, "ci_high": ci_high, "random_k": random_k}


# --------------------------------------------------------------------------- #
# Feature importance
# --------------------------------------------------------------------------- #
def _aggregate(names: list[str], values: np.ndarray, features: list[str]) -> dict[str, float]:
    out = {f: 0.0 for f in features}
    out["setup"] = 0.0
    for n, v in zip(names, values):
        out["setup" if n.startswith("setup=") else n] += float(v)
    total = sum(out.values()) or 1.0
    return {k: v / total for k, v in out.items()}


def importance(kind: str, model, X: np.ndarray, y: np.ndarray, names: list[str], features: list[str],
               library: str = "xgboost", max_rows: int = 1000, seed: int = 0) -> dict[str, float]:
    """Mean |SHAP| per feature (trees; exact TreeSHAP), mean |coef x value| (logistic), permutation (TabPFN)."""
    rng = np.random.default_rng(seed)
    if len(X) > max_rows:
        sel = np.sort(rng.choice(len(X), max_rows, replace=False))
        X, y = X[sel], y[sel]
    nf = X.shape[1]
    if kind == "gbt":
        if library == "xgboost":
            import xgboost as xgb
            contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        else:
            contrib = model.predict(X, pred_contrib=True).reshape(len(X), 3, nf + 1)
        vals = np.abs(contrib[:, :, :nf]).mean(axis=(0, 1))
    elif kind == "logistic":
        vals = np.abs(model.coef_[:, None, :] * X[None, :, :]).mean(axis=(0, 1))
    else:
        base = logloss3(y, model.predict_proba(np.nan_to_num(X)))
        vals = np.zeros(nf)
        for j in range(nf):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            vals[j] = max(0.0, logloss3(y, model.predict_proba(np.nan_to_num(Xp))) - base)
    return _aggregate(names, vals, features)
