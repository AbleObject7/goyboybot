"""``python -m ml.train --data <file> --config <config>``: check, then train and evaluate."""
from __future__ import annotations

import argparse
import sys
import time

from . import config as cfgmod
from . import runstore as rs
from .pipeline import DataCheckError, run_training


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m ml.train", description="Walk-forward training, calibration and evaluation.")
    p.add_argument("--data", help="training table (overrides data.path in the config)")
    p.add_argument("--config", help="YAML config; anything missing falls back to the defaults")
    p.add_argument("--runs-dir", help="where run folders go (default ml_runs, or $ML_RUNS_DIR)")
    p.add_argument("--models-dir", help="where saved models go (default models, or $ML_MODELS_DIR)")
    p.add_argument("--final-evaluation", action="store_true",
                   help="LOCKED TEST: evaluate the locked test period. Use once, after every other decision is made.")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    cfg = cfgmod.load_config(args.config) if args.config else cfgmod.default_config()
    if args.final_evaluation:
        cfg["data"]["final_evaluation"] = True
    data = args.data or cfg["data"]["path"]
    t0 = time.time()

    def show(ev: dict) -> None:
        if args.quiet:
            return
        t = ev["type"]
        if t == "window_started":
            print(f"[{time.time() - t0:6.1f}s] window {ev['window']} · {ev['model']}", flush=True)
        elif t == "window_finished":
            m = ev["metrics"]
            print(f"           log loss {m['logloss']:.4f}  brier {m['brier']:.4f}  auc {m['auc_target']:.3f}", flush=True)
        elif t == "evaluation_finished":
            print(f"[economic] {ev['model']}: avg {ev['avg_r']:+.3f} R over {ev['n_trades']} trades, {ev['percentile']:.0f}th percentile "
                  f"of random-K, 95% CI [{ev['ci_low']:+.3f}, {ev['ci_high']:+.3f}]", flush=True)
        elif t == "error":
            print("ERROR: " + ev["message"], file=sys.stderr)

    try:
        run_id = run_training(data, cfg, show, runs_dir=args.runs_dir, models_dir=args.models_dir)
    except DataCheckError as exc:
        print(exc, file=sys.stderr)
        return 2
    except cfgmod.ConfigError as exc:
        print(f"Config problem: {exc}", file=sys.stderr)
        return 2
    root = rs.runs_root(args.runs_dir)
    status = next(e["status"] for e in reversed(rs.read_events(root / run_id)) if e["type"] == "run_finished")
    print(f"run {run_id}: {status}\nreport: {root / run_id / 'report.html'}")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
