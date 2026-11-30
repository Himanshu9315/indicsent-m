"""Collect results/*/metrics.json into results/summary.csv (mean ± std over seeds)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = ["macro_f1", "accuracy", "macro_precision", "macro_recall", "weighted_f1"]


def summarize(results_dir: Path = Path("results")) -> pd.DataFrame:
    rows = []
    for p in sorted(results_dir.glob("*/metrics.json")):
        m = json.loads(p.read_text())
        rows.append({"config": m.get("config_name", p.parent.name), "seed": m.get("seed"), **{k: m[k] for k in METRICS}})
    if not rows:
        return pd.DataFrame()
    runs = pd.DataFrame(rows)
    runs.to_csv(results_dir / "runs.csv", index=False)
    g = runs.groupby("config")[METRICS]
    summary = g.mean().add_suffix("_mean").join(g.std(ddof=0).add_suffix("_std")).join(g.size().rename("n_seeds"))
    summary = summary.sort_values("macro_f1_mean", ascending=False).round(4).reset_index()
    summary.to_csv(results_dir / "summary.csv", index=False)
    print(summary[["config", "n_seeds", "macro_f1_mean", "macro_f1_std", "accuracy_mean"]].to_string(index=False))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    summarize(ap.parse_args().results_dir)
