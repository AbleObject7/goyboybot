"""The HTTP API and WebSocket of the Studio, against the mock backend."""
import io
import json
from pathlib import Path

import pytest

from conftest import EVENT_FIELDS, RUN_FILES, assert_valid_event, wait_finished
from ml.studio import mock_api, server


def start(client, path, cfg=None):
    r = client.post("/api/train", json={"data_path": path, "config": cfg or client.get("/api/config/default").json()})
    return r


def cfg_with(client, **patch):
    return mock_api._merge(client.get("/api/config/default").json(), patch)


# --- basics ------------------------------------------------------------------------------------
def test_frontend_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "ML Training Studio" in page.text
    assert client.get("/vendor/d3.min.js").status_code == 200
    assert client.get("/js/main.js").status_code == 200


def test_info_schema_and_default_config(client):
    assert client.get("/api/info").json() == {"backend": "mock", "locked_test_start": "2021-01-01", "demo_datasets": True}
    assert {s["key"] for s in client.get("/api/schema").json()} >= {"gbt.trials", "models", "seed"}
    assert client.get("/api/config/default").json()["gbt"]["trials"] == 50


def test_config_load_and_save_endpoints(client):
    loaded = client.post("/api/config/load", files={"file": ("c.yaml", io.BytesIO(b"gbt:\n  trials: 9\n"), "text/yaml")}).json()
    assert loaded["gbt"]["trials"] == 9 and loaded["gbt"]["library"] == "xgboost"
    saved = client.post("/api/config/save", json={"config": loaded, "name": "my config!"}).json()
    assert Path(saved["path"]).name == "my_config_.yaml" and "trials: 9" in saved["yaml"]
    bad = client.post("/api/config/load", files={"file": ("c.yaml", io.BytesIO(b"a: [unclosed"), "text/yaml")})
    assert bad.status_code == 422


def test_upload_check_and_profile(client, demo_files):
    up = client.post("/api/dataset/upload", files={"file": ("my data.parquet", Path(demo_files["good"]).read_bytes(), "application/octet-stream")}).json()
    assert up["name"] == "my_data.parquet" and Path(up["path"]).is_file() and up["size"] > 1000
    rep = client.post("/api/check", json={"data_path": up["path"], "config": client.get("/api/config/default").json()}).json()
    assert rep["ok"] is True
    prof = client.post("/api/dataset/profile", json={"path": up["path"]}).json()["features"]
    assert set(prof) == set(rep["summary"]["features"])
    assert prof["f_is_gap_through"]["kind"] == "flag" and prof["f_touch_count"]["kind"] == "count" and prof["f_zone_width"]["kind"] == "continuous"
    assert 0.5 < prof["f_zone_width"]["coverage"] <= 1


def test_demo_endpoints(client):
    assert Path(client.post("/api/dataset/demo/good").json()["path"]).is_file()
    assert client.post("/api/dataset/demo/other").status_code == 404


def test_profile_of_a_missing_file_degrades_gracefully(client):
    out = client.post("/api/dataset/profile", json={"path": "/nope.parquet"}).json()
    assert out["features"] == {} and out["error"]


# --- the locked test period cannot be submitted -----------------------------------------------
@pytest.mark.parametrize("patch", [
    {"walk_forward": {"first_test_year": 2021}},
    {"data": {"final_evaluation": True}},
    {"data": {"locked_test_start": "2030-01-01"}},
    {"data": {"start": "2021-06-30"}},
    {"data": {"start": "2025-01-01"}},
])
def test_locked_period_is_refused_by_train_check_and_save(client, demo_files, patch):
    cfg = cfg_with(client, **patch)
    for url, body in [("/api/train", {"data_path": demo_files["good"], "config": cfg}),
                      ("/api/check", {"data_path": demo_files["good"], "config": cfg}),
                      ("/api/config/save", {"config": cfg, "name": "x"})]:
        r = client.post(url, json=body)
        assert r.status_code == 422, (url, r.text)
        assert any(w in r.json()["detail"].lower() for w in ("locked", "command line"))
    assert client.get("/api/runs").json() == []


def test_dates_before_the_locked_period_are_accepted(client, demo_files):
    cfg = cfg_with(client, data={"start": "2012-03-01"}, walk_forward={"first_test_year": 2016})
    assert client.post("/api/check", json={"data_path": demo_files["good"], "config": cfg}).status_code == 200


def test_unreadable_data_is_a_clean_error_not_a_crash(client, demo_files):
    r = start(client, demo_files["broken"])
    assert r.status_code == 422 and "check failed" in r.json()["detail"]
    assert client.get("/api/runs").json() == []


# --- training through the API produces a run folder -------------------------------------------
def test_training_from_the_api_produces_a_complete_run_folder(client, demo_files):
    r = start(client, demo_files["good"])
    assert r.status_code == 200
    run_id = r.json()["run_id"]
    assert run_id                                                    # known before training ends
    row = wait_finished(client, run_id)
    assert row["status"] == "completed" and row["dataset_path"] == demo_files["good"]
    folder = Path(mock_api._runs_dir()) / run_id
    assert {p.name for p in folder.iterdir()} == RUN_FILES
    events = client.get(f"/api/runs/{run_id}/events").json()
    assert events[0]["type"] == "run_started" and events[-1]["type"] == "run_finished"
    for e in events:
        assert_valid_event(e)
    assert len(client.get(f"/api/runs/{run_id}/data/importance").json()) == 7 * 2 * 20
    trials = client.get(f"/api/runs/{run_id}/data/trials").json()
    assert isinstance(trials[0]["params"], dict) and "n_estimators" in trials[0]["params"]       # JSON string parsed for the UI
    assert {r["class"] for r in client.get(f"/api/runs/{run_id}/data/calibration").json()} == {"target", "stop", "timeout"}
    eco = client.get(f"/api/runs/{run_id}/data/economic").json()
    assert len(eco["gbt"]["random_k"]) == 200
    assert client.get(f"/api/runs/{run_id}/data/config").json()["gbt"]["trials"] == 50
    assert "<html" in client.get(f"/api/runs/{run_id}/report").text.lower() or "<!doctype" in client.get(f"/api/runs/{run_id}/report").text.lower()
    assert client.get(f"/api/runs/{run_id}/data/predictions").status_code == 404
    assert client.get("/api/runs/nope/events").status_code == 404


def test_run_count_goes_up_with_every_run_including_cancelled(client, demo_files, monkeypatch):
    path = demo_files["good"]
    assert client.get("/api/run_count", params={"data_path": path}).json()["count"] == 0
    wait_finished(client, start(client, path).json()["run_id"])
    out = client.get("/api/run_count", params={"data_path": path}).json()
    assert out["count"] == 1 and out["dataset_hash"]
    monkeypatch.setenv("STUDIO_MOCK_SPEED", "20")
    run_id = start(client, path).json()["run_id"]
    client.post(f"/api/runs/{run_id}/cancel")
    wait_finished(client, run_id)
    assert client.get("/api/run_count", params={"dataset_hash": out["dataset_hash"]}).json()["count"] == 2


def test_cancel_works_and_keeps_the_run(client, demo_files, monkeypatch):
    monkeypatch.setenv("STUDIO_MOCK_SPEED", "20")
    run_id = start(client, demo_files["good"]).json()["run_id"]
    assert client.get("/api/training/active").json() == {"running": True, "run_id": run_id}
    assert client.post(f"/api/runs/{run_id}/cancel").json()["signalled"] is True
    row = wait_finished(client, run_id)
    assert row["status"] == "cancelled"
    assert {p.name for p in (Path(mock_api._runs_dir()) / run_id).iterdir()} == RUN_FILES
    assert client.get(f"/api/runs/{run_id}/events").json()[-1]["status"] == "cancelled"
    assert client.post("/api/runs/nope/cancel").status_code == 404


def test_only_one_training_at_a_time(client, demo_files, monkeypatch):
    monkeypatch.setenv("STUDIO_MOCK_SPEED", "20")
    run_id = start(client, demo_files["good"]).json()["run_id"]
    assert start(client, demo_files["good"]).status_code == 409
    client.post(f"/api/runs/{run_id}/cancel")
    wait_finished(client, run_id)


# --- live events over WebSocket ---------------------------------------------------------------
def collect(ws):
    out = []
    while True:
        try:
            event = ws.receive_json()
        except Exception:                                            # server closed after run_finished
            return out
        out.append(event)
        if event["type"] == "run_finished":
            return out


def test_websocket_streams_events_and_replays_for_late_subscribers(client, demo_files, monkeypatch):
    monkeypatch.setenv("STUDIO_MOCK_SPEED", "60")
    run_id = start(client, demo_files["good"]).json()["run_id"]
    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        live = collect(ws)
    assert live[0]["type"] == "run_started" and live[-1]["type"] == "run_finished"
    for e in live:
        assert_valid_event(e)
    wait_finished(client, run_id)
    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:       # late subscriber: everything is replayed from the hub
        again = collect(ws)
    assert again == live == client.get(f"/api/runs/{run_id}/events").json()


def test_websocket_replays_past_runs_from_disk(client, demo_files):
    run_id = start(client, demo_files["good"]).json()["run_id"]
    wait_finished(client, run_id)
    server.hub.events.clear()                                        # as after a server restart
    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        replayed = collect(ws)
    assert replayed[0]["type"] == "run_started" and replayed[-1]["type"] == "run_finished"


def test_websocket_for_an_unknown_run_closes(client):
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/runs/nope") as ws:
            ws.receive_json()
