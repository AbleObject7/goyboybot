"""Run folders, the event log, the run registry and cancellation (sections 9.5 and 9.6)."""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd
import yaml

RUN_FILES = ["config.yaml", "events.jsonl", "metrics.parquet", "trials.parquet", "predictions.parquet",
             "calibration.parquet", "importance.parquet", "economic.json", "report.html"]

_lock = threading.Lock()
_active: dict[str, threading.Event] = {}


def runs_root(runs_dir=None) -> Path:
    return Path(runs_dir or os.environ.get("ML_RUNS_DIR") or "ml_runs")


def models_root(models_dir=None) -> Path:
    return Path(models_dir or os.environ.get("ML_MODELS_DIR") or "models")


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def new_run_id() -> str:
    return f"{dt.datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


class EventWriter:
    """Appends every event to events.jsonl and passes it to ``on_event``."""

    def __init__(self, run_id: str, rdir: Path, on_event: Optional[Callable[[dict], None]] = None):
        self.run_id, self.path, self.on_event = run_id, rdir / "events.jsonl", on_event
        self._lock = threading.Lock()

    def emit(self, type_: str, **fields) -> dict:
        event = {"type": type_, "run_id": self.run_id, "ts": now_iso(), **fields}
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, default=_json_default) + "\n")
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:  # noqa: BLE001 - a broken listener must not stop training
                pass
        return event


def _json_default(o: Any):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (dt.date, dt.datetime, pd.Timestamp)):
        return o.isoformat()
    raise TypeError(f"not JSON serialisable: {type(o)}")


# ------------------------------- registry ------------------------------- #
def register_run(root: Path, run_id: str, dataset_hash: str) -> None:
    """Record that a run was started on a dataset. Survives deleted run folders; counts cancelled and failed runs."""
    root.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"run_id": run_id, "dataset_hash": dataset_hash, "created_at": now_iso()})
    with _lock, open(root / "registry.jsonl", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def count_runs(root: Path, dataset_hash: str) -> int:
    ids = set()
    reg = root / "registry.jsonl"
    if reg.is_file():
        for line in reg.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("dataset_hash") == dataset_hash:
                ids.add(rec["run_id"])
    # run folders that were copied in without a registry line (e.g. a committed sample run)
    if root.is_dir():
        for rdir in root.iterdir():
            ev = read_events(rdir)
            if ev and ev[0].get("type") == "run_started" and ev[0].get("dataset_hash") == dataset_hash:
                ids.add(rdir.name)
    return len(ids)


# ------------------------------- cancel ------------------------------- #
def register_active(run_id: str) -> threading.Event:
    flag = threading.Event()
    with _lock:
        _active[run_id] = flag
    return flag


def unregister_active(run_id: str) -> None:
    with _lock:
        _active.pop(run_id, None)


def is_cancelled(run_id: str, rdir: Path) -> bool:
    with _lock:
        flag = _active.get(run_id)
    return bool((flag and flag.is_set()) or (rdir / "CANCEL").exists())


def request_cancel(run_id: str, root: Path) -> bool:
    """True if a cancel was requested for a running run; False if it had already finished. KeyError if unknown."""
    rdir = root / run_id
    with _lock:
        flag = _active.get(run_id)
    if flag is not None:
        flag.set()
        return True
    if not rdir.is_dir():
        raise KeyError(run_id)
    ev = read_events(rdir)
    if any(e["type"] == "run_finished" for e in ev):
        return False
    (rdir / "CANCEL").write_text("cancel requested\n", encoding="utf-8")  # a run in another process picks this up
    return True


# ------------------------------- reading ------------------------------- #
def read_events(rdir: Path) -> list[dict]:
    path = rdir / "events.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # half-written last line while a run is live
    return out


def list_runs(root: Path) -> list[dict]:
    runs = []
    if not root.is_dir():
        return runs
    for rdir in root.iterdir():
        if not rdir.is_dir():
            continue
        ev = read_events(rdir)
        started = next((e for e in ev if e["type"] == "run_started"), None)
        if not started:
            continue
        finished = next((e for e in reversed(ev) if e["type"] == "run_finished"), None)
        with _lock:
            active = rdir.name in _active
        status = finished["status"] if finished else ("running" if active else "failed")
        runs.append({"run_id": rdir.name, "created_at": started["ts"], "dataset_path": started["dataset_path"],
                     "dataset_hash": started["dataset_hash"], "status": status, "models": started["models"],
                     "headline": (finished or {}).get("summary", {}).get("headline", "")})
    return sorted(runs, key=lambda r: r["created_at"], reverse=True)


def load_run(root: Path, run_id: str) -> dict:
    rdir = root / run_id
    if not (rdir / "events.jsonl").is_file():
        raise KeyError(run_id)
    out: dict[str, Any] = {"run_id": run_id, "events": read_events(rdir)}
    cfg = rdir / "config.yaml"
    out["config"] = yaml.safe_load(cfg.read_text(encoding="utf-8")) if cfg.is_file() else {}
    for name in ("metrics", "trials", "predictions", "calibration", "importance"):
        f = rdir / f"{name}.parquet"
        out[name] = pd.read_parquet(f) if f.is_file() else None
    eco = rdir / "economic.json"
    out["economic"] = json.loads(eco.read_text(encoding="utf-8")) if eco.is_file() else None
    rep = rdir / "report.html"
    out["report"] = rep.read_text(encoding="utf-8") if rep.is_file() else None
    return out
