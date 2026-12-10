"""Research safeguards (brief section 9, components 15 and 16; ENGINE_SPEC M5). Used by the engine's
batch and live entry points and by the research command lines (research/phase0_v1.py, phase1_v1.py).

Split guard: every analysis period must sit inside one labelled split (development, validation,
test). Any period touching the test split is refused unless final_evaluation is set, and each
analysis kind (phase0, phase1, ...) may use the test split once: a second final run is refused
when the trial registry already holds one.

Trial registry: every run appends a row to a Parquet file (default runs/registry.parquet), failed
runs included: run_id, kind, split, period, code fingerprint, config hash, data version, status,
error, headline results, notes.

Split dates live in configs/splits.yaml. They are PROVISIONAL until the real data's coverage is
known; once set (status: frozen) they never change.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "configs" / "splits.yaml"
REGISTRY_PATH = ROOT / "runs" / "registry.parquet"
CODE_DIRS = [ROOT / "layers", ROOT / "research", ROOT / "trade-simulator", ROOT / "engine"]


class SplitError(RuntimeError):
    pass


def load_splits(path=SPLITS_PATH) -> dict:
    import yaml
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out = {"status": str(raw.get("status", "provisional"))}
    for k in ("development", "validation", "test"):
        out[k] = [str(pd.Timestamp(str(x)).date()) for x in raw[k]]
    return out


def check_period(start, end, splits: dict, final_evaluation=False, registry=None, kind=None) -> str:
    """Returns the split label of [start, end] or raises SplitError."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    if e < s:
        raise SplitError(f"end {e.date()} is before start {s.date()}")
    rng = {k: (pd.Timestamp(v[0]), pd.Timestamp(v[1])) for k, v in splits.items() if k != "status"}
    t0, t1 = rng["test"]
    if s <= t1 and e >= t0 and not final_evaluation:
        raise SplitError("the period touches the locked test split; it is only used once, with final_evaluation")
    inside = [k for k, (a, b) in rng.items() if a <= s and e <= b]
    if not inside:
        touched = [k for k, (a, b) in rng.items() if s <= b and e >= a]
        if len(touched) > 1:
            raise SplitError(f"the period spans several splits: {touched}")
        raise SplitError(f"the period {s.date()}..{e.date()} is outside every split")
    label = inside[0]
    if label == "test" and registry is not None and Path(registry).exists():
        r = read_registry(registry)
        used = r[(r["split"] == "test") & (r["kind"] == kind)] if "kind" in r else r.iloc[:0]
        if len(used):
            raise SplitError(f"the test split was already used for {kind} (run {used['run_id'].iloc[0]})")
    return label


def read_registry(path=REGISTRY_PATH) -> pd.DataFrame:
    return pd.read_parquet(path) if Path(path).exists() else pd.DataFrame()


def _jsonable(v):
    return v if v is None or isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str, sort_keys=True)


def log_run(path, record: dict) -> dict:
    """Append one run to the registry. Values that aren't scalars are stored as JSON text."""
    path = Path(path)
    rec = {"run_id": record.get("run_id") or uuid.uuid4().hex[:12],
           "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    rec = {k: _jsonable(v) for k, v in rec.items()}
    old = read_registry(path)
    new = pd.concat([old, pd.DataFrame([rec])], ignore_index=True) if len(old) else pd.DataFrame([rec])
    new = new.astype({c: "string" for c in new.columns})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    new.to_parquet(tmp, index=False)
    tmp.replace(path)
    return rec


@contextlib.contextmanager
def tracked_run(registry, record: dict):
    """Logs the run when the block ends: status ok, or failed with the error (and re-raises)."""
    rec = dict(record)
    try:
        yield rec
    except BaseException as exc:
        rec.update(status="failed", error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}")
        log_run(registry, rec)
        raise
    rec.setdefault("status", "ok")
    log_run(registry, rec)


def code_fingerprint(dirs=None) -> str:
    h = hashlib.sha256()
    for d in dirs or CODE_DIRS:
        d = Path(d)
        for f in sorted(d.rglob("*.py")):
            if "tests" in f.parts or "__pycache__" in f.parts:
                continue
            h.update(str(f.relative_to(d)).replace("\\", "/").encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def config_hash(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:16]


def data_version(bars_path) -> str:
    """manifest:<hash> when a data manifest exists (README 5.8), else files:<hash of names, sizes, mtimes>."""
    p = Path(bars_path)
    for m in (p / "manifest.json", p.parent / "manifest.json"):
        if m.exists():
            return "manifest:" + hashlib.sha256(m.read_bytes()).hexdigest()[:16]
    from engine.ticker_folder import daily_dir, is_ticker_folder
    if is_ticker_folder(p):                         # the per-ticker files are the data
        p = daily_dir(p)
    files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
    h = hashlib.sha256()
    for f in files:
        st = f.stat()
        h.update(f"{f.name}|{st.st_size}|{int(st.st_mtime)}".encode())
    return "files:" + h.hexdigest()[:16]


def guarded(kind, bars_path, start, end, params, final_evaluation=False, splits_path=SPLITS_PATH,
            registry=REGISTRY_PATH, notes=""):
    """Check the split and return (split label, base registry record) for a research command line."""
    splits = load_splits(splits_path)
    split = check_period(start, end, splits, final_evaluation, registry, kind)
    if splits["status"] != "frozen":
        print(f"WARNING: split dates are {splits['status']} (configs/splits.yaml); freeze them before "
              "trusting any validation result.")
    rec = {"kind": kind, "split": split, "split_status": splits["status"], "start": str(start), "end": str(end),
           "code_fingerprint": code_fingerprint(), "config_hash": config_hash(params), "config": params,
           "data_version": data_version(bars_path), "bars_path": str(bars_path), "notes": notes}
    return split, rec
