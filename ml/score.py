"""``python -m ml.score``: score a table of candidate trades with a saved model.

    python -m ml.score --models models/<run_id> --date 2016-03-01 --data candidates.parquet --out scored.parquet
    python -m ml.score --model models/<run_id>/2016 --data candidates.parquet
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .ranker import MLRanker, ModelSet


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m ml.score")
    p.add_argument("--data", required=True, help="Parquet with the f_* features, setup and cost_r")
    p.add_argument("--model", help="one window folder, models/<run_id>/<window>")
    p.add_argument("--models", help="a model set folder, models/<run_id> (with --date)")
    p.add_argument("--date", help="decision date: picks the newest model trained before it")
    p.add_argument("--out", help="write the scored table here (Parquet); default: print the top rows")
    a = p.parse_args(argv)
    if bool(a.model) == bool(a.models):
        p.error("give exactly one of --model or --models")
    if a.models and not a.date:
        p.error("--models needs --date")
    ranker = MLRanker.load(a.model) if a.model else ModelSet.load(a.models).for_date(a.date)
    df = pd.read_parquet(a.data)
    scored = df.join(ranker.score(df)).sort_values("ev_r", ascending=False)
    if a.out:
        scored.to_parquet(a.out, index=False)
        print(f"scored {len(scored)} rows with window {ranker.meta['window']} ({ranker.meta['model_type']}) -> {a.out}")
    else:
        print(scored[[c for c in ("signal_id", "p_target", "p_stop", "p_timeout", "ev_r") if c in scored.columns]].head(20).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
