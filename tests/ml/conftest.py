"""Shared fixtures. Training runs are expensive, so each distinct run is trained once per session."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml import runstore as rs  # noqa: E402
from ml.pipeline import run_training  # noqa: E402
from ml.synthetic import generate, write  # noqa: E402

# small, fast settings used by most training tests (the real defaults are exercised in one dedicated test)
FAST = {
    "gbt": {"trials": 8, "n_estimators": [50, 300]},
    "logistic": {"trials": 4},
    "evaluation": {"random_seeds": 200, "bootstrap_resamples": 200},
}


def fast_config(**over):
    cfg = json.loads(json.dumps(FAST))
    for k, v in over.items():
        cfg.setdefault(k, {}).update(v) if isinstance(v, dict) else cfg.__setitem__(k, v)
    return cfg


@pytest.fixture(scope="session")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("ml")


def make_table(work: Path, name: str, rows=6000, start="2010-01-01", end="2017-12-31", signal="planted", seed=1, schema="default") -> Path:
    path = work / f"{name}.parquet"
    table, meta = generate(rows, start, end, signal, seed, schema)
    write(table, meta, str(path))
    return path


def train(work: Path, data: Path, config: dict, tag: str):
    runs, models = work / f"runs_{tag}", work / f"models_{tag}"
    events: list[dict] = []
    run_id = run_training(str(data), config, events.append, runs_dir=runs, models_dir=models)
    return {"run_id": run_id, "runs": runs, "models": models, "dir": runs / run_id, "events": events, "data": data, "config": config}


@pytest.fixture(scope="session")
def planted_table(work):
    return make_table(work, "planted", signal="planted", seed=1)


@pytest.fixture(scope="session")
def planted_run(work, planted_table):
    return train(work, planted_table, fast_config(), "planted")


@pytest.fixture
def use_runs(monkeypatch):
    """Point ``ml.api`` at a run's folders."""
    def _use(run):
        monkeypatch.setenv("ML_RUNS_DIR", str(run["runs"]))
        monkeypatch.setenv("ML_MODELS_DIR", str(run["models"]))
    return _use


def read_events(run) -> list[dict]:
    return rs.read_events(run["dir"])
