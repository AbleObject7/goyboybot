"""Studio-facing API (section 9.3): the only module the UI may import. Pure Python, no UI code.

Run folders live in ``$ML_RUNS_DIR`` (default ``./ml_runs``), saved models in ``$ML_MODELS_DIR`` (default ``./models``).
"""
from __future__ import annotations

from typing import Callable, Optional

from . import config as _cfg
from . import runstore as _rs
from .check import check as _check
from .config import ConfigError, LockedTestError  # re-exported so callers can catch them
from .data import dataset_hash as _dataset_hash
from .pipeline import DataCheckError, run_training

__all__ = ["config_schema", "default_config", "load_config", "save_config", "check", "start_training", "cancel",
           "list_runs", "load_run", "run_count", "ConfigError", "LockedTestError", "DataCheckError"]


def config_schema() -> list[dict]:
    """Settings as ``{key, section, type, default, min, max, choices, description}``."""
    return _cfg.config_schema()


def default_config() -> dict:
    return _cfg.default_config()


def load_config(path) -> dict:
    return _cfg.load_config(path)


def save_config(cfg: dict, path) -> dict:
    return _cfg.save_config(cfg, path)


def check(data_path, config) -> dict:
    """Readiness report ``{ok, errors, warnings, summary}`` (section 9.4)."""
    return _check(data_path, config)


def start_training(data_path, config, on_event: Optional[Callable[[dict], None]] = None) -> str:
    """Train (blocking) and return the run_id. Refuses the locked test period and failed data checks.

    Every event (section 9.5) goes to ``on_event`` and to the run's ``events.jsonl``.
    """
    return run_training(data_path, config, on_event)


def cancel(run_id: str) -> bool:
    """Stop a running training cleanly; the run is kept with status ``cancelled``. KeyError for an unknown run."""
    return _rs.request_cancel(run_id, _rs.runs_root())


def list_runs() -> list[dict]:
    return _rs.list_runs(_rs.runs_root())


def load_run(run_id: str) -> dict:
    return _rs.load_run(_rs.runs_root(), run_id)


def run_count(dataset_hash: str) -> int:
    """Number of runs ever made on that dataset (for the overfitting counter)."""
    return _rs.count_runs(_rs.runs_root(), dataset_hash)


def dataset_hash(data_path) -> str:
    """Helper: the hash ``run_count`` and the run events use for a data file."""
    return _dataset_hash(data_path)
