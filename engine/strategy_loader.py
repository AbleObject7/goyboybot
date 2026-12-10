"""Strategy loader and fingerprints (ENGINE_SPEC M2, README 6.3 and 6.8).

load_strategy(path, overrides) imports a strategy file, checks that it defines STRATEGY (dict with
name, version, description, parent), PARAMS (dict) and a Strategy class with on_bar, applies config
overrides (unknown keys are an error: they are almost always typos), and fingerprints the code.

Fingerprint = hash of the strategy file plus every project file it imports from layers/ or
strategies/, followed transitively (found by reading import statements, not by running code).
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKED_PACKAGES = ("layers", "strategies")
META_KEYS = ("name", "version", "description", "parent")


class StrategyLoadError(ValueError):
    pass


@dataclass
class LoadedStrategy:
    path: Path
    module: object
    meta: dict
    params: dict
    cls: type
    fingerprint: str
    layer_fingerprints: dict = field(default_factory=dict)

    def instance(self):
        return self.cls()


def _resolve(module: str, root: Path):
    parts = module.split(".")
    if parts[0] not in TRACKED_PACKAGES:
        return None
    base = root.joinpath(*parts)
    for cand in (base.with_suffix(".py"), base / "__init__.py"):
        if cand.exists():
            return cand
    return None


def _imports(path: Path, root: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        else:
            continue
        for n in names:
            f = _resolve(n, root)
            if f is not None:
                out.append(f)
    return out


def dependencies(path, root=ROOT) -> list[Path]:
    """Project files (layers/, strategies/) the file imports, transitively; the file itself excluded."""
    path, root = Path(path).resolve(), Path(root).resolve()
    seen, todo = set(), [path]
    while todo:
        f = todo.pop()
        for d in _imports(f, root):
            d = d.resolve()
            if d not in seen and d != path:
                seen.add(d)
                todo.append(d)
    return sorted(seen)


def fingerprints(path, root=ROOT) -> tuple[str, dict]:
    path, root = Path(path).resolve(), Path(root).resolve()
    deps = dependencies(path, root)
    per_file = {}
    for f in deps:
        rel = f.relative_to(root).as_posix() if f.is_relative_to(root) else f.name
        per_file[rel] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    h = hashlib.sha256(path.read_bytes())
    for rel in sorted(per_file):
        h.update(f"{rel}:{per_file[rel]}".encode())
    return h.hexdigest()[:16], per_file


def load_strategy(path, overrides=None) -> LoadedStrategy:
    path = Path(path).resolve()
    if not path.exists():
        raise StrategyLoadError(f"strategy file not found: {path}")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    mod_name = "strategy_" + hashlib.sha1(str(path).encode()).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        raise StrategyLoadError(f"{path.name}: failed to import: {type(exc).__name__}: {exc}") from exc

    meta = getattr(mod, "STRATEGY", None)
    if not isinstance(meta, dict):
        raise StrategyLoadError(f"{path.name}: missing STRATEGY dict (name, version, description, parent)")
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        raise StrategyLoadError(f"{path.name}: STRATEGY is missing {missing}")
    params = getattr(mod, "PARAMS", None)
    if not isinstance(params, dict):
        raise StrategyLoadError(f"{path.name}: missing PARAMS dict (every tunable number)")
    cls = getattr(mod, "Strategy", None)
    if not isinstance(cls, type):
        raise StrategyLoadError(f"{path.name}: missing Strategy class")
    if not callable(getattr(cls, "on_bar", None)):
        raise StrategyLoadError(f"{path.name}: Strategy has no on_bar(ctx) method")
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(params))
    if unknown:
        raise StrategyLoadError(f"{path.name}: overrides for unknown PARAMS {unknown}")
    fp, per_file = fingerprints(path)
    meta = {**meta, "file": path.name}
    return LoadedStrategy(path, mod, meta, {**params, **overrides}, cls, fp, per_file)
