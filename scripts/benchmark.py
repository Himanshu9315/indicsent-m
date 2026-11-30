"""Time training/eval steps per config on this machine and estimate full-experiment wall time.

  python scripts/benchmark.py [--n-train 4893 --n-eval 1049 --batch 16 --epochs 10 --seeds 3]
Defaults assume Memotion 7k (~6,990 memes, 70/15/15 split). Uses random inputs, so data loading is excluded.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.models import build_model  # noqa: E402
from src.train import set_encoder_trainable  # noqa: E402
from src.utils import get_device, load_config  # noqa: E402

CONFIGS = ["text_xlmr", "text_indicbert", "image_vit", "image_resnet", "fusion_late", "fusion_concat", "fusion_attention"]


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def batch(cfg, b, device):
    out = {}
    if cfg["model"]["type"] in ("text", "fusion"):
        out["input_ids"] = torch.randint(5, 1000, (b, cfg["data"]["max_length"]), device=device)
        out["attention_mask"] = torch.ones_like(out["input_ids"])
    if cfg["model"]["type"] in ("image", "fusion"):
        out["pixel_values"] = torch.randn(b, 3, 224, 224, device=device)
    return out


def time_steps(model, cfg, b, device, train: bool, n: int = 6, warmup: int = 2) -> float:
    x = batch(cfg, b, device)
    y = torch.randint(0, 3, (b,), device=device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    model.train(train)
    times = []
    for i in range(warmup + n):
        sync(device)
        t0 = time.perf_counter()
        if train:
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(**x), y)
            loss.backward()
            opt.step()
        else:
            with torch.no_grad():
                model(**x)
        sync(device)
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=CONFIGS)
    ap.add_argument("--n-train", type=int, default=4893)
    ap.add_argument("--n-eval", type=int, default=1049)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    device = get_device()
    steps = -(-a.n_train // a.batch)
    eval_steps = -(-a.n_eval // a.batch)
    print(f"device={device} batch={a.batch} train_steps/epoch={steps} val_steps/epoch={eval_steps}")
    rows, total = [], 0.0
    for name in a.configs:
        cfg = load_config(f"configs/{name}.yaml")
        model = build_model(cfg).to(device)
        t = cfg["train"]
        ev = time_steps(model, cfg, a.batch, device, train=False)
        frozen_epochs = min(t["freeze_encoders_epochs"], a.epochs)
        set_encoder_trainable(model, t["unfreeze_top_layers"])
        tr = time_steps(model, cfg, a.batch, device, train=True)
        tr_frozen = tr
        if frozen_epochs:
            set_encoder_trainable(model, 0)
            tr_frozen = time_steps(model, cfg, a.batch, device, train=True)
        epoch_s = steps * tr + eval_steps * ev
        epoch_frozen_s = steps * tr_frozen + eval_steps * ev
        run_s = frozen_epochs * epoch_frozen_s + (a.epochs - frozen_epochs) * epoch_s + eval_steps * ev
        total += run_s * a.seeds
        print(f"{name:18s} train {tr:5.2f}s/step  eval {ev:5.2f}s/step  epoch {epoch_s / 60:5.1f} min  "
              f"run({a.epochs} ep) {run_s / 60:6.1f} min", flush=True)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    print(f"TOTAL for {len(a.configs)} configs x {a.seeds} seeds x {a.epochs} epochs (no early stopping): {total / 3600:.1f} h")


if __name__ == "__main__":
    main()
