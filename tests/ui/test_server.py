"""M3/M4 server tests over a real WebSocket (FastAPI TestClient): the protocol, step / seek /
subscribe, Max speed, and that no message ever carries a bar after the viewed day."""
import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from engine.feed_temp import generate_synthetic
from tests.engine.test_runner import test_splits as splits_file
from ui.server import app

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("srv")
    generate_synthetic(d, tickers=6, start="2018-01-01", end="2018-12-31", seed=41)
    c = {"run": {"start_date": "2018-04-02", "end_date": "2018-08-31", "split": "development", "seed": 1},
         "data": {"bars_path": str(d / "bars"), "warmup": 60},
         "baselines": ["strategies/buy_and_hold_spy.py", "strategies/buy_and_hold_universe.py"],
         "paths": {"runs": str(d / "runs"), "splits": str(splits_file(d))}}
    (d / "cfg.yaml").write_text(yaml.safe_dump(c))
    return d


def recv_until(ws, kind, limit=5000):
    out = []
    for _ in range(limit):
        m = json.loads(ws.receive_text())
        out.append(m)
        if m["type"] == kind:
            return out
    raise AssertionError(f"no {kind} message")


def test_index_and_choices():
    with TestClient(app) as c:
        assert "lightweight-charts@4.2.0" in c.get("/").text
        ch = c.get("/api/choices").json()
        assert "strategies/demo_v1.py" in ch["strategies"] and not any("splits" in x for x in ch["configs"])
        assert c.get("/static/app.js").status_code == 200


def test_protocol_step_seek_subscribe_and_max(setup):
    sent = []
    with TestClient(app) as c, c.websocket_connect("/ws") as ws:
        sent += recv_until(ws, "status")
        ws.send_text(json.dumps({"cmd": "start", "strategy": "strategies/demo_v1.py",
                                 "config": str(setup / "cfg.yaml"), "tickers": ["SPY", "T001"]}))
        assert recv_until(ws, "status")[-1]["state"] == "loading"        # sent before the data loads
        msgs = recv_until(ws, "status")
        assert msgs[-1]["state"] == "paused" and msgs[-1]["names"][0] == "demo"
        for _ in range(5):
            ws.send_text(json.dumps({"cmd": "step"}))
            sent += recv_until(ws, "status")
        days = [m for m in sent if m["type"] == "day"]
        assert len(days) == 5 and days[-1]["cursor"] == 4
        ws.send_text(json.dumps({"cmd": "speed", "days_per_sec": "max"}))
        sent += recv_until(ws, "status")
        ws.send_text(json.dumps({"cmd": "play"}))
        msgs = []
        while True:                                  # Max speed runs to the end of the range
            m = json.loads(ws.receive_text())
            msgs.append(m)
            if m["type"] == "status" and m["state"] == "finished":
                break
        sent += msgs
        days = [m for m in sent if m["type"] == "day"]
        assert days[-1]["date"] == "2018-08-31"
        ws.send_text(json.dumps({"cmd": "seek", "date": days[20]["date"]}))
        sent += recv_until(ws, "status")
        assert sent[-1]["date"] == days[20]["date"] and sent[-1]["state"] == "paused"
        ws.send_text(json.dumps({"cmd": "subscribe", "tickers": ["T003"]}))
        h = json.loads(ws.receive_text())
        assert h["type"] == "history" and h["bars"][-1]["date"] == days[20]["date"]
        sent.append(h)
        ws.send_text(json.dumps({"cmd": "step"}))
        sent += recv_until(ws, "status")
        assert [m for m in sent if m["type"] == "day"][-1]["date"] == days[21]["date"]
        ws.send_text(json.dumps({"cmd": "nonsense"}))
        assert json.loads(ws.receive_text())["type"] == "error"
    viewed = None
    for m in sent:                                   # never a bar after the viewed day
        if m["type"] == "day":
            viewed = m["date"]
        elif m["type"] == "history" and m["bars"]:
            assert max(b["date"] for b in m["bars"]) <= viewed


def test_error_before_start():
    with TestClient(app) as c, c.websocket_connect("/ws") as ws:
        recv_until(ws, "status")
        ws.send_text(json.dumps({"cmd": "play"}))
        assert json.loads(ws.receive_text())["type"] == "error"
