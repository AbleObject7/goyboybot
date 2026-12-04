"""Engine-facing API (section 9.2): ``ModelSet`` and ``MLRanker``.

    ranker = ModelSet.load("models/<run_id>").for_date(ctx.today)
    scores = ranker.score(signals_df)        # p_target, p_stop, p_timeout, ev_r
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .ev import expected_value
from .models import predict_proba


class MLRanker:
    """One trained, calibrated model of one walk-forward window."""

    def __init__(self, path: Path, meta: dict, pre, model, calibrator):
        self.path, self.meta, self._pre, self._model, self._cal = path, meta, pre, model, calibrator
        self._kind = meta["model_type"]

    @classmethod
    def load(cls, path) -> "MLRanker":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        model = joblib.load(path / "model.joblib")
        if meta.get("gbt_library") == "xgboost" and hasattr(model, "set_params"):
            model.set_params(n_jobs=1)  # small batches: threads only add overhead
        ranker = cls(path, meta, joblib.load(path / "preprocess.joblib"), model, joblib.load(path / "calibrator.joblib"))
        ranker._warm_up()
        return ranker

    def _warm_up(self) -> None:
        """Score one dummy row so the first real call is not slowed by lazy library initialisation."""
        row = {f: np.nan for f in self.feature_names}
        row.update(setup=(self.meta["setup_categories"] or ["?"])[0], cost_r=0.0)
        self.score(pd.DataFrame([row]))

    @property
    def feature_names(self) -> list[str]:
        return list(self.meta["features"])

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score candidate trades. ``df`` has the ``f_*`` features, ``setup`` and ``cost_r``, one row per trade.

        Returns a frame with ``df``'s index and columns ``p_target, p_stop, p_timeout, ev_r``.
        Raises ``ValueError`` on a missing or extra feature column, or a missing ``setup`` / ``cost_r``.
        """
        feats = self.feature_names
        present = [c for c in df.columns if str(c).startswith("f_")]
        missing = [c for c in feats if c not in df.columns]
        extra = [c for c in present if c not in feats]
        if missing or extra:
            raise ValueError(f"feature columns do not match the model: missing {missing}, extra {extra}")
        for col in ("setup", "cost_r"):
            if col not in df.columns:
                raise ValueError(f"column {col!r} is required")
        if df.empty:
            return pd.DataFrame(columns=["p_target", "p_stop", "p_timeout", "ev_r"], index=df.index, dtype=float)
        X = df[feats + ["setup"]].copy()
        try:
            X[feats] = X[feats].astype("float64")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"feature columns must be numeric: {exc}") from None
        P = self._cal.transform(predict_proba(self._model, self._pre.transform(X), self._kind))
        ev = expected_value(P, self.meta["avg_timeout_R"], df["cost_r"].to_numpy(dtype=float))
        return pd.DataFrame({"p_target": P[:, 0], "p_stop": P[:, 1], "p_timeout": P[:, 2], "ev_r": ev}, index=df.index)


class ModelSet:
    """A walk-forward set of models saved by one training run."""

    def __init__(self, root: Path, entries: list[dict]):
        self.root, self.entries = root, sorted(entries, key=lambda e: e["test_year"])
        self._loaded: dict[str, MLRanker] = {}

    @classmethod
    def load(cls, path) -> "ModelSet":
        root = Path(path)
        entries = json.loads((root / "modelset.json").read_text(encoding="utf-8"))
        return cls(root, entries)

    @property
    def windows(self) -> list[dict]:
        return list(self.entries)

    def for_date(self, date) -> MLRanker:
        """The newest model whose ``train_end`` plus the embargo is before ``date``.

        Raises ``LookupError`` if none exists. A model therefore never scores a day it (or its
        still-open training trades) saw.
        """
        d = np.datetime64(pd.Timestamp(date).normalize().date(), "D")
        ok = []
        for e in self.entries:
            end = np.datetime64(pd.Timestamp(e["train_end"]).date(), "D")
            if np.busday_offset(end, int(e.get("embargo_days", 0)), roll="forward") < d:
                ok.append(e)
        if not ok:
            raise LookupError(f"no model in {self.root} was trained early enough to score {pd.Timestamp(date).date()}")
        e = max(ok, key=lambda x: x["train_end"])
        if e["window"] not in self._loaded:
            self._loaded[e["window"]] = MLRanker.load(self.root / e["path"])
        return self._loaded[e["window"]]
