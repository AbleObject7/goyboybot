"""FastAPI server of the ML Training Studio.

It contains no training logic. It forwards to the backend chosen in ``backend.py``
(``ml.api`` or the mock), runs training in a background thread, streams the events
to browsers over a WebSocket, and refuses anything that touches the locked test period.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import re
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import backend

WEB_DIR = Path(__file__).parent / "web"
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
RUN_PARTS = ("config", "metrics", "trials", "calibration", "importance", "economic")

app = FastAPI(title="ML Training Studio", version="1.0")


def data_dir() -> Path:
    path = Path(os.environ.get("STUDIO_DATA_DIR", "data/studio"))
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _api():
    return backend.api()


def _records(obj: Any) -> Any:
    """Turn a DataFrame (or anything with to_json) into JSON-safe records; pass plain data through."""
    if obj is None:
        return None
    if hasattr(obj, "to_json") and hasattr(obj, "columns"):
        return json.loads(obj.to_json(orient="records", date_format="iso"))
    return obj


def _part(run: Any, name: str) -> Any:
    return run.get(name) if isinstance(run, dict) else getattr(run, name, None)


def _locked_start() -> str:
    return str(_api().default_config()["data"]["locked_test_start"])[:10]


def _guard_config(cfg: dict) -> dict:
    """Refuse every config that selects or unlocks the locked test period (HTTP 422)."""
    if not isinstance(cfg, dict):
        raise HTTPException(422, "config must be an object")
    data = cfg.get("data") or {}
    locked = _locked_start()
    if data.get("final_evaluation"):
        raise HTTPException(422, "Final evaluation of the locked test period is command line only.")
    if data.get("locked_test_start") and str(data["locked_test_start"])[:10] != locked:
        raise HTTPException(422, "The locked test start date cannot be changed from the Studio.")
    locked_date = dt.date.fromisoformat(locked)
    first = (cfg.get("walk_forward") or {}).get("first_test_year")
    if isinstance(first, (int, float)) and not isinstance(first, bool) and int(first) >= locked_date.year:
        raise HTTPException(422, f"Test year {int(first)} is inside the locked test period (from {locked}).")

    def scan(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                scan(value, f"{path}.{key}" if path else key)
        elif isinstance(node, list):
            for value in node:
                scan(value, path)
        elif isinstance(node, str) and ISO_DATE.match(node) and path != "data.locked_test_start":
            try:
                if dt.date.fromisoformat(node[:10]) >= locked_date:
                    raise HTTPException(422, f"{path} = {node} is inside the locked test period (from {locked}).")
            except ValueError:
                pass

    scan(cfg, "")
    return cfg


class CheckRequest(BaseModel):
    data_path: str
    config: dict


class TrainRequest(BaseModel):
    data_path: str
    config: dict


class SaveConfigRequest(BaseModel):
    config: dict
    name: str = "studio_config"


class PathRequest(BaseModel):
    path: str


# --------------------------------------------------------------------------- #
# Live events: hub that replays and streams
# --------------------------------------------------------------------------- #
class Hub:
    """Keeps the events of every run started from this server and fans them out to WebSockets."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.events: dict[str, list[dict]] = {}
        self.subs: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}

    def push(self, event: dict) -> None:
        run_id = event.get("run_id")
        if not run_id:
            return
        with self.lock:
            self.events.setdefault(run_id, []).append(event)
            targets = list(self.subs.get(run_id, []))
        for loop, queue in targets:
            loop.call_soon_threadsafe(queue.put_nowait, event)

    def subscribe(self, run_id: str, loop: asyncio.AbstractEventLoop):
        with self.lock:
            if run_id not in self.events:
                return None
            queue: asyncio.Queue = asyncio.Queue()
            self.subs.setdefault(run_id, []).append((loop, queue))
            return list(self.events[run_id]), queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue) -> None:
        with self.lock:
            self.subs[run_id] = [s for s in self.subs.get(run_id, []) if s[1] is not queue]


hub = Hub()


class Job:
    def __init__(self) -> None:
        self.run_id: Optional[str] = None
        self.error: Optional[BaseException] = None
        self.started = threading.Event()
        self.thread: Optional[threading.Thread] = None


class Jobs:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active: Optional[Job] = None


jobs = Jobs()
_run_cache: dict[str, Any] = {}


def _load_run(run_id: str) -> Any:
    if run_id in _run_cache:
        return _run_cache[run_id]
    try:
        run = _api().load_run(run_id)
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, f"Run {run_id} not found")
    events = _part(run, "events") or []
    if any(e.get("type") == "run_finished" for e in events):  # only finished runs are immutable
        if len(_run_cache) > 8:
            _run_cache.pop(next(iter(_run_cache)))
        _run_cache[run_id] = run
    return run


# --------------------------------------------------------------------------- #
# Info, schema, config
# --------------------------------------------------------------------------- #
@app.get("/api/info")
def info():
    api = _api()
    return {
        "backend": backend.name(),
        "locked_test_start": _locked_start(),
        "demo_datasets": hasattr(api, "make_demo_dataset"),
    }


@app.get("/api/schema")
def schema():
    return _api().config_schema()


@app.get("/api/config/default")
def config_default():
    return _api().default_config()


@app.post("/api/config/load")
async def config_load(file: UploadFile = File(...)):
    content = await file.read()
    with tempfile.NamedTemporaryFile("wb", suffix=".yaml", delete=False, dir=data_dir()) as tmp:
        tmp.write(content)
        path = tmp.name
    try:
        cfg = _api().load_config(path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Could not read the config: {exc}")
    finally:
        Path(path).unlink(missing_ok=True)
    return cfg


@app.post("/api/config/save")
def config_save(req: SaveConfigRequest):
    _guard_config(req.config)
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", req.name)[:60] or "studio_config"
    path = data_dir() / "configs" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    _api().save_config(req.config, str(path))
    return {"path": str(path), "yaml": path.read_text(encoding="utf-8")}


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
@app.post("/api/dataset/upload")
async def dataset_upload(file: UploadFile = File(...)):
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", file.filename or "upload.parquet")
    folder = data_dir() / "uploads" / uuid.uuid4().hex[:8]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / safe
    size = 0
    with open(target, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            out.write(chunk)
    return {"path": str(target.resolve()), "name": safe, "size": size}


@app.post("/api/dataset/demo/{kind}")
def dataset_demo(kind: str):
    api = _api()
    if not hasattr(api, "make_demo_dataset"):
        raise HTTPException(404, "Demo datasets exist only with the mock backend")
    if kind not in ("good", "broken"):
        raise HTTPException(404, "kind must be 'good' or 'broken'")
    path = api.make_demo_dataset(kind, data_dir() / "demo")
    return {"path": str(Path(path).resolve()), "name": Path(path).name}


@app.post("/api/check")
def check(req: CheckRequest):
    _guard_config(req.config)
    try:
        return _api().check(req.data_path, req.config)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.post("/api/dataset/profile")
def dataset_profile(req: PathRequest):
    """Read-only display metadata for the feature bubbles (coverage and type per f_ column).

    The contract's check report lists feature names only, so the server reads the file itself.
    """
    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(req.path)
        names = [n for n in pf.schema_arrow.names if n.startswith("f_")]
        table = pf.read(columns=names) if names else None
    except Exception as exc:  # noqa: BLE001
        return {"features": {}, "error": str(exc)}
    features: dict[str, dict] = {}
    if table is None:
        return {"features": features, "rows": 0}
    rows = table.num_rows
    for name in names:
        col = table[name]
        coverage = 1.0 - (col.null_count / rows if rows else 0.0)
        kind = "other"
        t = col.type
        import pyarrow as pa

        if pa.types.is_boolean(t):
            kind = "flag"
        elif pa.types.is_integer(t) or pa.types.is_floating(t):
            uniq = pc.unique(pc.drop_null(col)).to_pylist()
            if len(uniq) <= 2 and set(uniq) <= {0, 1, 0.0, 1.0}:
                kind = "flag"
            elif pa.types.is_integer(t):
                kind = "count"
            else:
                kind = "continuous"
        features[name] = {"coverage": round(float(coverage), 4), "kind": kind}
    return {"features": features, "rows": rows}


@app.get("/api/run_count")
def run_count(dataset_hash: Optional[str] = None, data_path: Optional[str] = None):
    """Runs ever made on a dataset. The contract has run_count(dataset_hash) and the check report carries no
    hash, so a path is resolved through list_runs(), which does."""
    api = _api()
    if not dataset_hash and data_path:
        want = os.path.abspath(data_path)
        for run in api.list_runs():
            if os.path.abspath(run.get("dataset_path", "")) == want:
                dataset_hash = run["dataset_hash"]
                break
    if not dataset_hash:
        return {"dataset_hash": None, "count": 0}
    return {"dataset_hash": dataset_hash, "count": int(api.run_count(dataset_hash))}


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@app.post("/api/train")
def train(req: TrainRequest):
    cfg = _guard_config(req.config)
    with jobs.lock:
        if jobs.active and jobs.active.thread and jobs.active.thread.is_alive():
            raise HTTPException(409, "A training is already running. Wait for it or cancel it.")
        job = Job()
        jobs.active = job

    def on_event(event: dict) -> None:
        hub.push(event)
        if not job.started.is_set() and event.get("run_id"):
            job.run_id = event["run_id"]  # start_training returns the id only at the end; events carry it from the start
            job.started.set()

    def runner() -> None:
        try:
            run_id = _api().start_training(req.data_path, cfg, on_event=on_event)
            job.run_id = job.run_id or run_id
        except BaseException as exc:  # noqa: BLE001
            job.error = exc
            if job.run_id:
                hub.push({"type": "error", "run_id": job.run_id, "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                          "message": str(exc), "detail": repr(exc)})
        finally:
            job.started.set()

    job.thread = threading.Thread(target=runner, name="studio-training", daemon=True)
    job.thread.start()
    job.started.wait(timeout=15)
    if job.error and not job.run_id:
        status = 422 if isinstance(job.error, ValueError) else 500
        raise HTTPException(status, str(job.error))
    if not job.run_id:
        raise HTTPException(504, "Training did not report a run id in time")
    return {"run_id": job.run_id}


@app.get("/api/training/active")
def training_active():
    with jobs.lock:
        job = jobs.active
        running = bool(job and job.thread and job.thread.is_alive())
    return {"running": running, "run_id": job.run_id if running else None}


@app.post("/api/runs/{run_id}/cancel")
def cancel(run_id: str):
    try:
        signalled = _api().cancel(run_id)
    except KeyError:
        raise HTTPException(404, f"Run {run_id} not found")
    return {"run_id": run_id, "signalled": bool(signalled)}


@app.websocket("/ws/runs/{run_id}")
async def ws_run(ws: WebSocket, run_id: str):
    """Replays the events already emitted, then streams new ones until run_finished."""
    await ws.accept()
    loop = asyncio.get_running_loop()
    sub = hub.subscribe(run_id, loop)
    try:
        if sub is None:  # a past run (or one from another process): replay from disk
            try:
                events = _part(await asyncio.to_thread(_api().load_run, run_id), "events") or []
            except (KeyError, FileNotFoundError):
                await ws.close(code=4404)
                return
            for event in events:
                await ws.send_json(event)
            await ws.close()
            return
        snapshot, queue = sub
        try:
            for event in snapshot:
                await ws.send_json(event)
                if event.get("type") == "run_finished":
                    await ws.close()
                    return
            while True:
                event = await queue.get()
                await ws.send_json(event)
                if event.get("type") == "run_finished":
                    await ws.close()
                    return
        finally:
            hub.unsubscribe(run_id, queue)
    except WebSocketDisconnect:
        pass


# --------------------------------------------------------------------------- #
# Runs and their files
# --------------------------------------------------------------------------- #
@app.get("/api/runs")
def runs():
    return _api().list_runs()


@app.get("/api/runs/{run_id}/events")
def run_events(run_id: str):
    return _part(_load_run(run_id), "events") or []


@app.get("/api/runs/{run_id}/data/{part}")
def run_data(run_id: str, part: str):
    if part not in RUN_PARTS:
        raise HTTPException(404, f"Unknown part {part}; use one of {', '.join(RUN_PARTS)}")
    value = _part(_load_run(run_id), part)
    if part == "trials" and value is not None:
        records = _records(value)
        for row in records:
            if isinstance(row.get("params"), str):
                try:
                    row["params"] = json.loads(row["params"])
                except json.JSONDecodeError:
                    pass
        return records
    return JSONResponse(_records(value))


@app.get("/api/runs/{run_id}/report", response_class=HTMLResponse)
def run_report(run_id: str):
    report = _part(_load_run(run_id), "report")
    if not report:
        raise HTTPException(404, "This run has no report")
    return HTMLResponse(report)


# The frontend (no build step). Mounted last so the API routes win.
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
