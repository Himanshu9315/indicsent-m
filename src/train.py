"""Single training entry point.

  python -m src.train --config configs/fusion_concat.yaml
  python -m src.train --config configs/text_xlmr.yaml --seeds 42 43 44
  python -m src.train --config configs/image_vit.yaml --set train.epochs=1 data.max_samples=64

Writes results/<run_name>_s<seed>/{config.yaml, metrics.json, confusion_matrix.png, predictions.csv, model.pt}
and logs params, per-epoch metrics and artifacts to MLflow.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.data.dataset import MemeDataset, build_transform
from src.evaluate import compute_metrics, plot_confusion, predict
from src.models import build_model, encoders
from src.utils import flatten, get_device, load_config, set_seed


# ---------------------------------------------------------------- data
def needs_text(cfg: dict) -> bool:
    return cfg["model"]["type"] in ("text", "fusion")


def needs_image(cfg: dict) -> bool:
    return cfg["model"]["type"] in ("image", "fusion")


def get_tokenizer(cfg: dict):
    return AutoTokenizer.from_pretrained(cfg["model"]["text_encoder"]) if needs_text(cfg) else None


def make_dataset(cfg: dict, split: str, tokenizer, train: bool) -> MemeDataset:
    d = cfg["data"]
    tf = build_transform(cfg["model"]["image_encoder"], d["image_size"], train) if needs_image(cfg) else None
    return MemeDataset(
        Path(d["processed_dir"]) / f"{split}.csv",
        tokenizer=tokenizer,
        transform=tf,
        max_length=d["max_length"],
        text_field=d["text_field"],
        max_samples=d["max_samples"],
    )


def make_loader(cfg: dict, split: str, tokenizer, train: bool) -> DataLoader:
    ds = make_dataset(cfg, split, tokenizer, train)
    return DataLoader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=train,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )


def class_weights(labels: list[int], n: int = 3) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(labels), minlength=n).float().clamp(min=1)
    w = 1.0 / counts
    return w / w.sum() * n


# ---------------------------------------------------------------- freezing
def is_head_param(name: str) -> bool:
    return not name.startswith(("text_encoder.", "image_encoder.")) or ".proj." in name


def set_encoder_trainable(model: nn.Module, top_k: int) -> None:
    """Freeze all encoder weights, then unfreeze the top_k blocks (-1 = everything, 0 = nothing)."""
    for enc in encoders(model):
        for name, p in enc.named_parameters():
            p.requires_grad = top_k == -1 or name.startswith("proj.")
        if top_k > 0:
            for block in list(enc.blocks)[-top_k:]:
                for p in block.parameters():
                    p.requires_grad = True


# ---------------------------------------------------------------- mlflow
class Tracker:
    def __init__(self, cfg: dict, run_name: str):
        self.on = bool(cfg["mlflow"]["enabled"])
        if not self.on:
            return
        import mlflow

        self.mlflow = mlflow
        uri = cfg["mlflow"]["tracking_uri"] or os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///mlruns/mlflow.db"
        if uri.startswith("sqlite:///"):
            Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(uri)
        exp = cfg["mlflow"]["experiment"]
        if mlflow.get_experiment_by_name(exp) is None:
            mlflow.create_experiment(exp, artifact_location=Path("mlruns/artifacts").resolve().as_uri())
        mlflow.set_experiment(exp)
        loc = mlflow.get_experiment_by_name(exp).artifact_location
        root = Path(loc.removeprefix("file://"))
        # An experiment created inside Docker points at /workspace/...; skip artifacts if that path is not here.
        self.log_files = not loc.startswith("file://") or root.parent.exists()
        if not self.log_files:
            print(f"MLflow: artifact store {loc} is not reachable here; logging params/metrics only")
        mlflow.start_run(run_name=run_name)
        mlflow.set_tags({"model_type": cfg["model"]["type"], "fusion": cfg["model"].get("fusion", "")})
        mlflow.log_params({k: str(v)[:250] for k, v in flatten(cfg).items()})

    def metrics(self, d: dict, step: int | None = None) -> None:
        if self.on:
            self.mlflow.log_metrics({k: float(v) for k, v in d.items()}, step=step)

    def artifacts(self, paths: list[Path]) -> None:
        if self.on and self.log_files:
            for p in paths:
                self.mlflow.log_artifact(str(p))

    def end(self, status: str = "FINISHED") -> None:
        if self.on:
            self.mlflow.end_run(status=status)


# ---------------------------------------------------------------- training
def train_one(cfg: dict) -> dict:
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device()
    run_name = f"{cfg['run_name']}_s{seed}"
    out = Path(cfg["results_dir"]) / run_name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"== {run_name} on {device}")

    tok = get_tokenizer(cfg)
    train_dl = make_loader(cfg, "train", tok, train=True)
    val_dl = make_loader(cfg, "val", tok, train=False)
    model = build_model(cfg).to(device)
    t = cfg["train"]

    weight = class_weights(train_dl.dataset.labels).to(device) if t["class_weights"] else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    groups = [
        {"params": [p for n, p in model.named_parameters() if not is_head_param(n)], "lr": t["lr_encoder"]},
        {"params": [p for n, p in model.named_parameters() if is_head_param(n)], "lr": t["lr_head"]},
    ]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=t["weight_decay"])
    total_steps = max(1, len(train_dl) * t["epochs"])
    sched = get_linear_schedule_with_warmup(opt, math.ceil(t["warmup_ratio"] * total_steps), total_steps)
    use_amp = bool(t["fp16"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tracker = Tracker(cfg, run_name)
    best_f1, best_epoch, bad = -1.0, -1, 0
    history = []
    try:
        for epoch in range(t["epochs"]):
            frozen = epoch < t["freeze_encoders_epochs"]
            set_encoder_trainable(model, 0 if frozen else t["unfreeze_top_layers"])
            model.train()
            t0, running, n = time.time(), 0.0, 0
            for batch in train_dl:
                labels = batch.pop("label").to(device)
                batch = {k: v.to(device) for k, v in batch.items()}
                opt.zero_grad(set_to_none=True)
                ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
                with ctx:
                    loss = loss_fn(model(**batch).float(), labels)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                scaler.step(opt)
                scaler.update()
                sched.step()
                running += loss.item() * labels.size(0)
                n += labels.size(0)
            ys, preds, _ = predict(model, val_dl, device)
            vm = compute_metrics(ys, preds)
            row = {
                "train_loss": running / max(1, n),
                "val_macro_f1": vm["macro_f1"],
                "val_accuracy": vm["accuracy"],
                "epoch_seconds": time.time() - t0,
            }
            history.append({"epoch": epoch + 1, **row})
            tracker.metrics(row, step=epoch + 1)
            print(f"epoch {epoch + 1}/{t['epochs']} loss {row['train_loss']:.4f} val_f1 {vm['macro_f1']:.4f} "
                  f"acc {vm['accuracy']:.4f} ({row['epoch_seconds']:.0f}s){' [encoders frozen]' if frozen else ''}")
            if vm["macro_f1"] > best_f1:
                best_f1, best_epoch, bad = vm["macro_f1"], epoch + 1, 0
                torch.save(model.state_dict(), out / "model.pt")
            else:
                bad += 1
                if bad >= t["patience"]:
                    print(f"early stopping at epoch {epoch + 1}")
                    break

        # Test is evaluated once, with the best-on-validation checkpoint.
        model.load_state_dict(torch.load(out / "model.pt", map_location=device))
        test_ds = make_dataset(cfg, "test", tok, train=False)
        test_dl = DataLoader(test_ds, batch_size=t["batch_size"], num_workers=cfg["data"]["num_workers"])
        ys, preds, probs = predict(model, test_dl, device)
        m = compute_metrics(ys, preds)
        m.update({"run_name": run_name, "config_name": cfg["run_name"], "seed": seed,
                  "best_epoch": best_epoch, "best_val_macro_f1": best_f1, "history": history,
                  "n_train": len(train_dl.dataset), "n_val": len(val_dl.dataset), "n_test": len(test_ds)})
        (out / "metrics.json").write_text(json.dumps(m, indent=2))
        plot_confusion(m["confusion_matrix"], out / "confusion_matrix.png", f"{run_name}  macro-F1 {m['macro_f1']:.3f}")
        pred_df = test_ds.df[["id", "label"]].copy()
        pred_df["pred"] = preds
        pred_df[["p_negative", "p_neutral", "p_positive"]] = probs
        pred_df.to_csv(out / "predictions.csv", index=False)
        tracker.metrics({f"test_{k}": m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")})
        tracker.metrics({"best_val_macro_f1": best_f1, "best_epoch": best_epoch})
        tracker.artifacts([out / "metrics.json", out / "confusion_matrix.png", out / "config.yaml", out / "predictions.csv"])
        tracker.end()
    except BaseException:
        tracker.end("FAILED")
        raise
    print(f"test macro_f1 {m['macro_f1']:.4f} acc {m['accuracy']:.4f} -> {out}")
    return m


def load_run(run_dir: str | Path):
    """Rebuild a trained model from results/<run>/ (used by evaluate, explain and the demo)."""
    run_dir = Path(run_dir)
    with open(run_dir / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    device = get_device()
    model = build_model(cfg)
    state = torch.load(run_dir / "model.pt", map_location="cpu")
    frozen = cfg["train"].get("frozen_encoders", False)  # src.fast saves head weights only
    missing, unexpected = model.load_state_dict(state, strict=not frozen)
    if unexpected or any(not k.startswith(("text_encoder.", "image_encoder.")) for k in missing):
        raise RuntimeError(f"Checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.to(device).eval()
    return model, cfg, get_tokenizer(cfg), device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", help="run once per seed (overrides config seed)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    for seed in args.seeds or [cfg["seed"]]:
        train_one({**cfg, "seed": seed})
    from src.summarize import summarize

    summarize(Path(cfg["results_dir"]))


if __name__ == "__main__":
    main()
