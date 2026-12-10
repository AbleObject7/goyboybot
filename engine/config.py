"""Platform configuration (README section 8): defaults merged with a YAML file."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "run": {"start_date": None, "end_date": None, "split": "development",
            "final_evaluation": False, "seed": 42},
    "account": {"starting_cash": 10000.0, "fractional_shares": True, "allow_short": False,
                "credit_dividends": True},
    "costs": {"commission_bps": 1.0, "slippage_bps": 4.0},
    "data": {"bars_path": "data/bars", "reference_path": "data/reference", "universe": "all",
             "warmup": 300},
    "strategy": None,
    "baselines": [],
    "strategy_overrides": {},
    "paths": {"runs": "runs", "splits": "configs/splits.yaml", "registry": None},  # registry: <runs>/registry.parquet
}


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path) -> dict:
    with open(Path(path), encoding="utf-8") as f:
        return merge(DEFAULTS, yaml.safe_load(f) or {})
