"""Static report.html: tables and charts for one run, in a single self-contained file."""
from __future__ import annotations

import base64
import html
import io

import numpy as np
import pandas as pd


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return f'<img alt="chart" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{html.escape(fmt.get(c, str)(v))}</td>" for c, v in r.items()) + "</tr>"
                   for r in df.to_dict("records"))
    return f"<table><tr>{head}</tr>{rows}</table>"


def build_report(run_id, cfg, metrics, trials, calib, imp, economic, status) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parts = [f"<h1>Run {html.escape(run_id)} <small>({html.escape(status)})</small></h1>",
             f"<p>Models: {html.escape(', '.join(cfg['models']))} · seed {cfg['seed']} · "
             f"locked test starts {html.escape(str(cfg['data']['locked_test_start']))}</p>"]
    if economic:
        parts.append("<h2>Does it make money? Model top-K vs random-K</h2>")
        fig, axes = plt.subplots(1, len(economic), figsize=(5.2 * len(economic), 3.4), squeeze=False)
        for ax, (name, e) in zip(axes[0], economic.items()):
            rk = np.array([x["avg_r"] for x in e["random_k"]])
            ax.hist(rk, bins=30, color="#9aa7b8")
            ax.axvline(e["avg_r"], color="#d6336c", lw=2.5, label=f"model {e['avg_r']:+.3f} R")
            ax.axvspan(e["ci_low"], e["ci_high"], color="#d6336c", alpha=0.15)
            ax.set_title(f"{name}: {e['percentile']:.0f}th percentile of {len(rk)} random-K runs")
            ax.set_xlabel("average R per trade")
            ax.legend()
        parts.append(_png(fig))
        rows = pd.DataFrame([{"model": k, "avg R": v["avg_r"], "total R": v["total_r"], "trades": v["n_trades"],
                              "percentile": v["percentile"], "95% CI": f"[{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]",
                              "random-K mean": float(np.mean([x['avg_r'] for x in v['random_k']]))} for k, v in economic.items()])
        parts.append(_table(rows, {"avg R": lambda v: f"{v:+.3f}", "total R": lambda v: f"{v:+.1f}",
                                   "percentile": lambda v: f"{v:.1f}", "random-K mean": lambda v: f"{v:+.3f}"}))
        parts.append("<p class='note'>The model's result only means something next to the random-K distribution. "
                     "Many runs on the same data raise the chance of a lucky result.</p>")
    if len(metrics):
        parts.append("<h2>Prediction quality per test year</h2>")
        parts.append(_table(metrics, {c: (lambda v: f"{v:.4f}") for c in ("logloss", "brier", "auc_target")}))
    if len(trials):
        parts.append("<h2>Tuning trials (validation log loss)</h2>")
        fig, ax = plt.subplots(figsize=(7, 3.2))
        for (w, m), g in trials.groupby(["window", "model"]):
            ax.plot(g["trial"], g["val_logloss"].cummin(), alpha=0.7, label=f"{m} {w}")
        ax.set_xlabel("trial")
        ax.set_ylabel("best validation log loss so far")
        ax.legend(fontsize=6, ncol=3)
        parts.append(_png(fig))
    if len(imp):
        parts.append("<h2>Feature importance (share of total)</h2>")
        top = imp.groupby(["model", "feature"])["importance"].mean().reset_index()
        for model, g in top.groupby("model"):
            g = g.sort_values("importance").tail(15)
            fig, ax = plt.subplots(figsize=(6, 0.28 * len(g) + 0.8))
            ax.barh(g["feature"], g["importance"], color="#3b82f6")
            ax.set_title(f"{model}: mean over windows")
            parts.append(_png(fig))
    if len(calib):
        parts.append("<h2>Calibration (overall, predicted vs actual)</h2>")
        sub = calib[calib["window"] == "overall"]
        for model, g in sub.groupby("model"):
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
            for ax, (cls, gc) in zip(axes, g.groupby("class")):
                ax.plot([0, 1], [0, 1], color="#999", lw=1)
                ax.scatter(gc["predicted_mean"], gc["actual_rate"], s=gc["count"] / gc["count"].max() * 120 + 10, color="#3b82f6")
                ax.set_title(f"{model}: {cls}")
                ax.set_xlabel("predicted")
            axes[0].set_ylabel("actual")
            parts.append(_png(fig))
    style = ("body{font:15px system-ui,sans-serif;margin:2rem auto;max-width:62rem;padding:0 1rem;color:#1c2330}"
             "table{border-collapse:collapse;margin:.6rem 0}td,th{padding:.25rem .7rem;border-bottom:1px solid #d9dee6;text-align:left}"
             "img{max-width:100%}small{color:#667}.note{color:#667}")
    return f"<!doctype html><meta charset='utf-8'><title>Run {html.escape(run_id)}</title><style>{style}</style>" + "\n".join(parts)
