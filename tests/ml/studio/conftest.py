"""Shared fixtures for the Studio tests. No root pytest.ini: the repo root is put on sys.path here."""
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The contract's event types and their extra fields (Part 1, section 9.5).
EVENT_FIELDS = {
    "run_started": {"dataset_path", "dataset_hash", "config", "models", "windows"},
    "progress": {"fraction", "stage"},
    "window_started": {"window", "model"},
    "trial": {"window", "model", "trial", "params", "val_logloss", "is_best", "elapsed_s"},
    "window_finished": {"window", "model", "metrics", "best_params"},
    "evaluation_finished": {"model", "avg_r", "total_r", "n_trades", "percentile", "ci_low", "ci_high"},
    "run_finished": {"status", "summary"},
    "error": {"message", "detail"},
}
RUN_FILES = {"config.yaml", "events.jsonl", "metrics.parquet", "trials.parquet", "predictions.parquet",
             "calibration.parquet", "importance.parquet", "economic.json", "report.html"}


def assert_valid_event(event: dict) -> None:
    assert event["type"] in EVENT_FIELDS, event["type"]
    assert {"type", "run_id", "ts"} <= set(event)
    missing = EVENT_FIELDS[event["type"]] - set(event)
    assert not missing, f"{event['type']} lacks {missing}"


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Every test gets its own runs and data folders and a fast mock."""
    monkeypatch.setenv("STUDIO_BACKEND", "mock")
    monkeypatch.setenv("STUDIO_RUNS_DIR", str(tmp_path / "ml_runs"))
    monkeypatch.setenv("STUDIO_DATA_DIR", str(tmp_path / "studio_data"))
    monkeypatch.setenv("STUDIO_MOCK_SPEED", "5000")
    from ml.studio import server
    server.hub.events.clear()
    server.hub.subs.clear()
    server._run_cache.clear()
    server.jobs.active = None
    yield
    job = server.jobs.active
    if job and job.thread:
        job.thread.join(timeout=20)


@pytest.fixture(scope="session")
def demo_files(tmp_path_factory):
    from ml.studio import mock_api
    folder = tmp_path_factory.mktemp("demo")
    return {"good": mock_api.make_demo_dataset("good", folder), "broken": mock_api.make_demo_dataset("broken", folder)}


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from ml.studio.server import app
    with TestClient(app) as c:
        yield c


def wait_finished(client, run_id: str, timeout: float = 30.0) -> dict:
    """Poll /api/runs until the run has left the 'running' state."""
    end = time.time() + timeout
    while time.time() < end:
        for run in client.get("/api/runs").json():
            if run["run_id"] == run_id and run["status"] != "running":
                return run
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} did not finish within {timeout}s")
