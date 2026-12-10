"""Command line: python -m engine.run --strategy <file> --config <yaml> --mode batch

Loads the strategy and the config's baselines (strategy_loader: validation, overrides, fingerprints),
checks the run period against the split guard (configs/splits.yaml; the test split needs
run.final_evaluation and is used once per strategy version), runs, and appends the run to the
trial registry (<paths.runs>/registry.parquet), failed runs included.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from engine.config import load_config
from engine.runner import Runner, config_hash
from engine.safeguards import SplitError, check_period, data_version, load_splits, tracked_run
from engine.strategy_loader import ROOT, load_strategy


def load_strategy_file(path):
    """Kept for M1 callers: returns the loaded module."""
    return load_strategy(path).module


def _resolve(p):
    p = Path(p)
    return p if p.is_absolute() or p.exists() else ROOT / p


def build_runner(config: dict, strategy_path, run_id=None, feed=None) -> Runner:
    """Strategy + baselines on one clock, with fingerprints and the data version in the metadata."""
    main = load_strategy(_resolve(strategy_path), config.get("strategy_overrides"))
    baselines, base_fp = [], {}
    for b in config.get("baselines") or []:
        lb = load_strategy(_resolve(b))
        baselines.append((lb.meta["name"], lb.instance(), lb.params))
        base_fp[lb.meta["name"]] = lb.fingerprint
    fps = {"strategy": main.fingerprint, "layers": main.layer_fingerprints, "baselines": base_fp,
           "data_version": data_version(config["data"]["bars_path"]) if feed is None else "in-memory"}
    runner = Runner(config, main.instance(), main.params, feed=feed, run_id=run_id, strategy_meta=main.meta,
                    baselines=baselines, fingerprints=fps)
    runner.loaded = main
    return runner


def check_split(runner: Runner) -> str:
    """Split guard for engine runs (batch and live). Raises SplitError."""
    c = runner.config
    cal = runner.feed.calendar()
    if not len(cal):
        raise SplitError("no trading days in the run range")
    start, end = cal[0], cal[-1]
    splits = load_splits(_resolve(c["paths"].get("splits") or "configs/splits.yaml"))
    label = check_period(start, end, splits, bool(c["run"].get("final_evaluation")),
                         registry=registry_path(c), kind=registry_kind(runner))
    declared = c["run"].get("split")
    if declared and declared != label:
        raise SplitError(f"config says split '{declared}' but {start}..{end} is in '{label}'")
    return label


def registry_kind(runner) -> str:
    """The test split is used once per strategy version."""
    m = runner.strategy_meta
    return f"engine:{m.get('name')}_v{m.get('version')}"


def registry_path(config) -> Path:
    return Path(config["paths"].get("registry") or Path(config["paths"]["runs"]) / "registry.parquet")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m engine.run")
    ap.add_argument("--strategy", required=True, help="strategy file (.py)")
    ap.add_argument("--config", required=True, help="config YAML")
    ap.add_argument("--mode", default="batch", choices=["batch"], help="live mode: python -m ui.server")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--notes", default="")
    a = ap.parse_args(argv)

    config = load_config(a.config)
    runner = build_runner(config, a.strategy, run_id=a.run_id)
    split = check_split(runner)
    rec = {"run_id": runner.run_id, "kind": registry_kind(runner), "split": split, "strategy": a.strategy,
           "strategy_name": runner.strategy_meta.get("name"), "strategy_version": runner.strategy_meta.get("version"),
           "strategy_fingerprint": runner.fingerprints["strategy"], "config_hash": config_hash(runner.config),
           "data_version": runner.fingerprints["data_version"], "start": str(runner.config["run"].get("start_date")),
           "end": str(runner.config["run"].get("end_date")), "notes": a.notes}
    with tracked_run(registry_path(runner.config), rec) as rec:
        run_dir = runner.run()
        rec["out"] = str(run_dir)
        rec["headline"] = {n: {k: s.get(k) for k in ("total_return", "max_drawdown", "sharpe", "trades")}
                           for n, s in runner.final_stats.items()}
    print(f"run written to {run_dir}")
    return str(run_dir)


if __name__ == "__main__":
    main()
