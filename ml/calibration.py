"""Probability calibration on the latest part of each training window (never used for fitting).

One calibrator per class (one-vs-rest), then the three probabilities are renormalised to sum to 1.
Methods tried: isotonic and sigmoid. The one with the lower held-out log loss wins; ``none`` (the
raw probabilities) stays a candidate so calibration can never make the validation log loss worse.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

EPS = 1e-6


def clip_normalise(P: np.ndarray) -> np.ndarray:
    P = np.clip(P, EPS, 1.0)
    return P / P.sum(axis=1, keepdims=True)


def logloss3(y: np.ndarray, P: np.ndarray) -> float:
    return float(log_loss(y, clip_normalise(P), labels=[0, 1, 2]))


class Calibrator:
    """Fitted calibrator. ``method`` is ``isotonic``, ``sigmoid`` or ``none``."""

    def __init__(self, method: str):
        self.method = method
        self.maps: list = []

    def fit(self, P: np.ndarray, y: np.ndarray) -> "Calibrator":
        self.maps = []
        if self.method == "none":
            return self
        for k in range(3):
            target = (y == k).astype(int)
            if self.method == "isotonic":
                m = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(P[:, k], target)
            elif self.method == "sigmoid":
                m = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(P[:, k])[:, None], target)
            else:
                raise ValueError(self.method)
            self.maps.append(m)
        return self

    def transform(self, P: np.ndarray) -> np.ndarray:
        if self.method == "none":
            return clip_normalise(P)
        cols = []
        for k, m in enumerate(self.maps):
            if self.method == "isotonic":
                cols.append(m.predict(P[:, k]))
            else:
                cols.append(m.predict_proba(_logit(P[:, k])[:, None])[:, 1])
        return clip_normalise(np.stack(cols, axis=1))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def choose_and_fit(P_cal: np.ndarray, y_cal: np.ndarray) -> tuple[Calibrator, dict]:
    """Pick the method on a time split of the calibration data, then refit it on all of it.

    The calibration rows must be in time order. The first half fits each candidate, the second half
    scores it. Returns the calibrator and ``{method, raw_logloss, calibrated_logloss, per_method}``
    where both log losses are measured on the held-out half.
    """
    n = len(y_cal)
    if n < 60:  # too little data to compare methods honestly
        cal = Calibrator("sigmoid").fit(P_cal, y_cal) if n >= 20 else Calibrator("none")
        return cal, {"method": cal.method, "raw_logloss": logloss3(y_cal, P_cal),
                     "calibrated_logloss": logloss3(y_cal, cal.transform(P_cal)), "per_method": {}}
    half = n // 2
    fit_P, fit_y, ev_P, ev_y = P_cal[:half], y_cal[:half], P_cal[half:], y_cal[half:]
    scores = {"none": logloss3(ev_y, ev_P)}
    for method in ("isotonic", "sigmoid"):
        scores[method] = logloss3(ev_y, Calibrator(method).fit(fit_P, fit_y).transform(ev_P))
    best = min(scores, key=scores.get)
    final = Calibrator(best).fit(P_cal, y_cal)
    return final, {"method": best, "raw_logloss": scores["none"], "calibrated_logloss": scores[best], "per_method": scores}
