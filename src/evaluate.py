"""Metrics, confusion matrix, and re-evaluation of a saved run.

  python -m src.evaluate --run results/<run_name> [--split test]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

LABELS = ["negative", "neutral", "positive"]


def compute_metrics(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pc, rc, fc, sc = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "per_class": {
            LABELS[i]: {"precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i]), "support": int(sc[i])}
            for i in range(3)
        },
    }


def plot_confusion(cm, path: str | Path, title: str = "") -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, cbar=False, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def predict(model, loader, device) -> tuple[list[int], list[int], list[list[float]]]:
    model.eval()
    ys, preds, probs = [], [], []
    for batch in loader:
        labels = batch.pop("label")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).float()
        pr = torch.softmax(logits, dim=-1).cpu()
        ys += labels.tolist()
        preds += pr.argmax(-1).tolist()
        probs += pr.tolist()
    return ys, preds, probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()
    from src.train import load_run, make_loader

    model, cfg, tok, device = load_run(args.run)
    loader = make_loader(cfg, args.split, tok, train=False)
    ys, preds, _ = predict(model, loader, device)
    m = compute_metrics(ys, preds)
    print(json.dumps({k: v for k, v in m.items() if k != "per_class"}, indent=2))


if __name__ == "__main__":
    main()
