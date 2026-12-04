"""Configuration: schema, defaults, validation and the locked-test guard.

The schema is the single source of truth. ``config_schema()`` feeds the Studio's
settings form, ``default_config()`` is what a run uses when the config file only
sets ``data.path``, and ``validate()`` rejects anything the schema does not allow.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

LOCKED_TEST_START = "2021-01-01"
MODEL_CHOICES = ["logistic", "gbt", "tabpfn"]


class ConfigError(ValueError):
    """The config is malformed or contains an unknown or out-of-range setting."""


class LockedTestError(ConfigError):
    """The config reaches the locked test period without ``data.final_evaluation: true``."""


def _s(key, section, type_, default, description, min=None, max=None, choices=None):
    return {
        "key": key, "section": section, "type": type_, "default": default,
        "min": min, "max": max, "choices": choices, "description": description,
    }


_SCHEMA = [
    _s("data.path", "Data", "path", "data/ml/training_table.parquet",
       "Parquet file with one row per historical proposed trade."),
    _s("data.column_map", "Data", "mapping", {},
       "Rename columns of a differently named file, as {name_in_file: expected_name}."),
    _s("data.exclude_features", "Data", "list", [],
       "Feature columns (f_ prefix) that training should ignore. Click bubbles on the Dataset screen to set this."),
    _s("data.start", "Data", "date", None,
       "First signal date to use. Empty = use all data.", max="2020-12-31"),
    _s("data.end", "Data", "date", None,
       "Last signal date to use. Empty = everything before the locked test period.", max="2020-12-31"),
    _s("data.locked_test_start", "Data", "date", LOCKED_TEST_START,
       "From this date on, data belongs to the locked test period."),
    _s("data.final_evaluation", "Data", "bool", False,
       "Allows evaluating the locked test period. Command line only; the Studio never enables it."),
    _s("walk_forward.first_test_year", "Walk-forward", "int_or_auto", "auto",
       "First year that is used as a test year. 'auto' = after at least 4 years of training data.",
       min=2000, max=2020),
    _s("walk_forward.last_test_year", "Walk-forward", "int_or_auto", "auto",
       "Last year that is used as a test year. 'auto' = the last year before the locked test period.",
       min=2000, max=2020),
    _s("walk_forward.embargo_days", "Walk-forward", "int", 5,
       "Trading days dropped from the end of the training data before each test year, so overlapping trades cannot leak.",
       min=0, max=30),
    _s("walk_forward.calibration_fraction", "Walk-forward", "float", 0.2,
       "Share of each training window (its latest part) kept aside for calibrating probabilities.",
       min=0.05, max=0.5),
    _s("models", "Models", "multichoice", ["logistic", "gbt"],
       "Which models to train. TabPFN is optional and only for comparison.", choices=MODEL_CHOICES),
    _s("logistic.trials", "Logistic regression", "int", 12,
       "Tuning trials per window for the regularisation strength.", min=1, max=50),
    _s("logistic.C", "Logistic regression", "float_range", [0.001, 10.0],
       "Search range for the inverse regularisation strength (log scale).", min=0.0001, max=100),
    _s("gbt.library", "Gradient-boosted trees", "choice", "xgboost",
       "Library used for the boosted trees.", choices=["xgboost", "lightgbm"]),
    _s("gbt.trials", "Gradient-boosted trees", "int", 50,
       "Tuning trials per window (never tuned on test years).", min=1, max=50),
    _s("gbt.max_depth", "Gradient-boosted trees", "int_range", [2, 6],
       "Search range for tree depth. Shallow trees overfit less.", min=1, max=12),
    _s("gbt.learning_rate", "Gradient-boosted trees", "float_range", [0.01, 0.2],
       "Search range for the learning rate (log scale).", min=0.005, max=0.5),
    _s("gbt.n_estimators", "Gradient-boosted trees", "int_range", [100, 1000],
       "Search range for the most trees allowed (early stopping decides how many are used).", min=20, max=2000),
    _s("gbt.min_child_weight", "Gradient-boosted trees", "int_range", [1, 50],
       "Search range for the minimum leaf size (larger = smoother model).", min=1, max=500),
    _s("gbt.subsample", "Gradient-boosted trees", "float_range", [0.6, 1.0],
       "Search range for the share of rows each tree sees.", min=0.1, max=1.0),
    _s("gbt.colsample", "Gradient-boosted trees", "float_range", [0.6, 1.0],
       "Search range for the share of features each tree sees.", min=0.1, max=1.0),
    _s("gbt.early_stopping_rounds", "Gradient-boosted trees", "int", 30,
       "Stop adding trees when validation log loss has not improved for this many rounds.", min=5, max=200),
    _s("tabpfn.max_train_rows", "TabPFN", "int", 3000,
       "TabPFN is subsampled to this many training rows (it is slow on large tables).", min=200, max=10000),
    _s("evaluation.max_positions", "Evaluation", "int", 6,
       "Most positions open at once in the economic test.", min=1, max=20),
    _s("evaluation.random_seeds", "Evaluation", "int", 200,
       "Number of random-K runs the model is compared against.", min=20, max=1000),
    _s("evaluation.bootstrap_block_days", "Evaluation", "int", 20,
       "Block length (days) of the bootstrap confidence interval.", min=5, max=60),
    _s("evaluation.bootstrap_resamples", "Evaluation", "int", 1000,
       "Number of bootstrap resamples for the confidence interval.", min=100, max=10000),
    _s("evaluation.deploy_model", "Evaluation", "choice", "gbt",
       "Which model type is saved at the top level of models/<run_id>/ for the engine "
       "(the others go under alt_models/). Falls back to the first trained model.",
       choices=MODEL_CHOICES),
    _s("check.min_rows", "Readiness check", "int", 500,
       "Fewest rows the table must have.", min=50, max=100000),
    _s("check.min_window_train_rows", "Readiness check", "int", 300,
       "Fewest training rows a window needs (a warning below this).", min=50, max=100000),
    _s("check.min_window_test_rows", "Readiness check", "int", 30,
       "Fewest test rows a window needs (a warning below this).", min=1, max=100000),
    _s("seed", "General", "int", 42,
       "Random seed. Same data, config and seed give the same results.", min=0, max=99999),
]

# settings whose value is itself a dict / list, so flattening must stop there
_LEAF_DICTS = {"data.column_map"}


def config_schema() -> list[dict]:
    """The list of settings: ``{key, section, type, default, min, max, choices, description}``."""
    return copy.deepcopy(_SCHEMA)


def _set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def default_config() -> dict:
    cfg: dict = {}
    for item in _SCHEMA:
        _set_dotted(cfg, item["key"], copy.deepcopy(item["default"]))
    return cfg


def merge(base: dict, over: dict | None) -> dict:
    """Deep-merge ``over`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) and key != "column_map":
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _stringify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _stringify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_stringify(v) for v in obj]
    if isinstance(obj, (dt.date, dt.datetime)):
        return obj.isoformat()[:10]
    return obj


def load_config(path) -> dict:
    """Read a YAML config and merge it over the defaults (so ``data: {path: x}`` is enough)."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping of settings")
    return normalize(merge(default_config(), _stringify(raw)))


def save_config(cfg: dict, path) -> dict:
    cfg = _stringify(cfg)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, default_flow_style=False)
    return cfg


def config_hash(cfg: dict) -> str:
    blob = json.dumps(_stringify(cfg), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def _flatten(node: Any, prefix: str = "") -> dict:
    out = {}
    for key, value in node.items():
        full = f"{prefix}{key}"
        if isinstance(value, dict) and full not in _LEAF_DICTS:
            out.update(_flatten(value, full + "."))
        else:
            out[full] = value
    return out


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def _parse_date(key: str, v) -> str | None:
    if v is None or v == "":
        return None
    try:
        return dt.date.fromisoformat(str(v)[:10]).isoformat()
    except ValueError:
        raise ConfigError(f"{key}: '{v}' is not a date (use YYYY-MM-DD)") from None


def normalize(cfg: dict) -> dict:
    """Validate ``cfg`` against the schema and return a cleaned copy. Raises ``ConfigError``."""
    cfg = _stringify(cfg)
    flat = _flatten(cfg)
    known = {item["key"]: item for item in _SCHEMA}
    for key in flat:
        if key not in known:
            raise ConfigError(f"Unknown setting '{key}'. See configs/ml.template.yaml for the valid settings.")
    out = copy.deepcopy(cfg)
    for key, item in known.items():
        if key not in flat:
            _set_dotted(out, key, copy.deepcopy(item["default"]))
            continue
        v, t, lo, hi = flat[key], item["type"], item["min"], item["max"]
        bad = lambda msg: ConfigError(f"{key}: {msg}")  # noqa: E731
        if t == "int":
            if not _is_int(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
                raise bad(f"must be a whole number between {lo} and {hi}, got {v!r}")
        elif t == "float":
            if not _is_num(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
                raise bad(f"must be a number between {lo} and {hi}, got {v!r}")
        elif t == "bool":
            if not isinstance(v, bool):
                raise bad(f"must be true or false, got {v!r}")
        elif t == "choice":
            if v not in item["choices"]:
                raise bad(f"must be one of {item['choices']}, got {v!r}")
        elif t == "multichoice":
            if not isinstance(v, list) or not v or any(m not in item["choices"] for m in v) or len(set(v)) != len(v):
                raise bad(f"must be a non-empty list without repeats from {item['choices']}, got {v!r}")
        elif t in ("int_range", "float_range"):
            ok = isinstance(v, list) and len(v) == 2 and all(_is_int(x) if t == "int_range" else _is_num(x) for x in v)
            if not ok or v[0] > v[1] or (lo is not None and v[0] < lo) or (hi is not None and v[1] > hi):
                raise bad(f"must be [low, high] with low <= high and both between {lo} and {hi}, got {v!r}")
        elif t == "int_or_auto":
            if v in (None, "auto"):
                _set_dotted(out, key, "auto")
            elif not _is_int(v) or not 1990 <= v <= 2100:  # the upper schema limit is a UI hint; guard_locked decides
                raise bad(f"must be 'auto' or a year, got {v!r}")
        elif t == "date":
            _set_dotted(out, key, _parse_date(key, v))
        elif t == "path":
            if not isinstance(v, str) or not v:
                raise bad("must be a file path")
        elif t == "list":
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise bad("must be a list of names")
        elif t == "mapping":
            if not isinstance(v, dict):
                raise bad("must be a mapping")
    if out["data"]["locked_test_start"] is None:
        raise ConfigError("data.locked_test_start must be set")
    return out


def locked_start(cfg: dict) -> dt.date:
    return dt.date.fromisoformat(str(cfg["data"]["locked_test_start"])[:10])


def guard_locked(cfg: dict) -> None:
    """Refuse any setting that reaches the locked test period unless ``final_evaluation`` is true.

    The Studio cannot bypass this: it is enforced here, in the API, not in the UI.
    """
    if cfg["data"].get("final_evaluation"):
        return
    locked = locked_start(cfg)
    wf = cfg["walk_forward"]
    for key in ("first_test_year", "last_test_year"):
        year = wf.get(key)
        if _is_int(year) and year >= locked.year:
            raise LockedTestError(
                f"walk_forward.{key} {year} is in the locked test period (from {locked}). "
                "Final evaluation is command line only: set data.final_evaluation: true."
            )
    for key in ("start", "end"):
        value = cfg["data"].get(key)
        if value and dt.date.fromisoformat(str(value)[:10]) >= locked:
            raise LockedTestError(
                f"data.{key} {value} is in the locked test period (from {locked}). "
                "Final evaluation is command line only: set data.final_evaluation: true."
            )
