"""Fast mode: frozen pretrained encoders, cached features, train only heads/fusion.

Each encoder runs once over every split (forward only), its outputs are cached to
cache/features/, and the classifier heads are trained on the cache in seconds.
This is the "frozen encoders" setting from AGENTS.md §8; full fine-tuning uses src.train.

  python -m src.fast                                    # all 7 configs x seeds 42 43 44
  python -m src.fast --configs fusion_concat --seeds 42

Runs are named <config>_frozen_s<seed> and write the same files as src.train
(metrics.json, confusion_matrix.png, predictions.csv, config.yaml, model.pt with head weights only),
and log to MLflow.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import time
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.dataset import MemeDataset, build_transform
from src.evaluate import compute_metrics, plot_confusion
from src.models import build_model
from src.summarize import summarize
from src.train import Tracker, class_weights
from src.utils import get_device, load_config, set_seed

CONFIGS = ["text_xlmr", "text_indicbert", "image_vit", "image_resnet", "fusion_late", "fusion_concat", "fusion_attention"]
SPLITS = ("train", "val", "test")
FAST = {"epochs": 40, "batch_size": 64, "lr_head": 1.0e-3, "patience": 6}


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


# ------------------------------------------------------------------ feature cache
@torch.no_grad()
def extract(encoder: nn.Module, kind: str, cfg: dict, split: str, tokens: bool, device) -> dict:
    d = cfg["data"]
    tok = AutoTokenizer.from_pretrained(encoder.name) if kind == "text" else None
    tf = build_transform(encoder.name, d["image_size"], train=False) if kind == "image" else None
    ds = MemeDataset(Path(d["processed_dir"]) / f"{split}.csv", tok, tf, d["max_length"], d["text_field"])
    dl = DataLoader(ds, batch_size=32, num_workers=0)
    pooled, toks, masks = [], [], []
    for b in dl:
        if kind == "text":
            out = encoder(b["input_ids"].to(device), b["attention_mask"].to(device))
            masks.append(out["mask"].cpu())
        else:
            out = encoder(b["pixel_values"].to(device))
        if getattr(encoder, "kind", "") == "cnn":  # keep raw CNN features; the projection is trained
            sp = out["spatial"]
            pooled.append(sp.mean(1).half().cpu())
            if tokens:
                toks.append(sp.half().cpu())
        else:
            pooled.append(out["pooled"].half().cpu())
            if tokens:
                toks.append(out["tokens"].half().cpu())
    res = {"pooled": torch.cat(pooled), "labels": torch.tensor(ds.labels), "ids": ds.df["id"].tolist()}
    if tokens:
        res["tokens"] = torch.cat(toks)
    if masks:
        res["mask"] = torch.cat(masks)
    return res


def get_features(encoder: nn.Module, kind: str, cfg: dict, tokens: bool, device, cache_root: Path) -> dict:
    out = {}
    for split in SPLITS:
        f = cache_root / safe(cfg["data"]["processed_dir"]) / safe(encoder.name) / f"{split}{'_tok' if tokens else ''}.pt"
        if f.exists():
            out[split] = torch.load(f)
            continue
        t0 = time.time()
        encoder.eval()
        out[split] = extract(encoder, kind, cfg, split, tokens, device)
        f.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out[split], f)
        print(f"  cached {encoder.name} {split} ({len(out[split]['labels'])}) in {time.time() - t0:.0f}s")
    return out


# ------------------------------------------------------------------ heads on cached features
def head_logits(model: nn.Module, t: dict | None, v: dict | None) -> torch.Tensor:
    if v is not None and getattr(model.image_encoder, "kind", "") == "cnn":
        proj = model.image_encoder.proj
        v = {"pooled": proj(v["pooled"]), **({"tokens": proj(v["tokens"])} if "tokens" in v else {})}
    mt = model.__class__.__name__
    if mt == "TextClassifier":
        return model.head(t["pooled"])
    if mt == "ImageClassifier":
        return model.head(v["pooled"])
    return model.fusion(t, v)


def slice_feats(feats: dict | None, idx, device) -> dict | None:
    if feats is None:
        return None
    out = {"pooled": feats["pooled"][idx].float().to(device)}
    if "tokens" in feats:
        out["tokens"] = feats["tokens"][idx].float().to(device)
    if "mask" in feats:
        out["mask"] = feats["mask"][idx].to(device)
    return out


@torch.no_grad()
def predict_cached(model, tf, vf, n, device, bs=256):
    model.eval()
    probs = []
    for i in range(0, n, bs):
        idx = torch.arange(i, min(n, i + bs))
        probs.append(torch.softmax(head_logits(model, slice_feats(tf, idx, device), slice_feats(vf, idx, device)), -1).cpu())
    p = torch.cat(probs)
    return p.argmax(-1).tolist(), p.tolist()


def head_state(model: nn.Module) -> dict:
    """Everything except frozen pretrained encoder weights (keeps the trainable ResNet projection)."""
    return {k: v for k, v in model.state_dict().items()
            if not k.startswith(("text_encoder.", "image_encoder.")) or ".proj." in k}


def run_config(name: str, seeds: list[int], cache_root: Path, overrides: dict, device, cfg_overrides: list[str]) -> None:
    cfg = load_config(f"configs/{name}.yaml", cfg_overrides)
    cfg["train"].update(FAST)
    for k, v in overrides.items():
        cfg["train"][k] = v
    cfg["train"]["frozen_encoders"] = True
    cfg["train"]["freeze_encoders_epochs"] = 0
    base_name = f"{cfg['run_name']}_frozen"
    model = build_model(cfg).to(device)
    mtype, fusion = cfg["model"]["type"], cfg["model"].get("fusion")
    need_tokens = mtype == "fusion" and fusion == "attention"
    tfeats = get_features(model.text_encoder, "text", cfg, need_tokens, device, cache_root) if mtype in ("text", "fusion") else None
    vfeats = get_features(model.image_encoder, "image", cfg, need_tokens, device, cache_root) if mtype in ("image", "fusion") else None
    any_feats = tfeats or vfeats
    init_state = copy.deepcopy(head_state(model))

    for seed in seeds:
        set_seed(seed)
        model.load_state_dict(init_state, strict=False)
        for m in (getattr(model, "text_encoder", None), getattr(model, "image_encoder", None)):
            if m is not None:
                for n_, p in m.named_parameters():
                    p.requires_grad = n_.startswith("proj.")
        for mod in model.modules():
            if isinstance(mod, (nn.Linear, nn.LayerNorm, nn.MultiheadAttention)) and any(
                p.requires_grad for p in mod.parameters(recurse=False)
            ):
                mod.reset_parameters() if hasattr(mod, "reset_parameters") else mod._reset_parameters()
        if hasattr(model, "fusion") and hasattr(model.fusion, "weight_logits"):
            nn.init.zeros_(model.fusion.weight_logits)

        cfg_run = {**cfg, "seed": seed, "run_name": base_name}
        run_name = f"{base_name}_s{seed}"
        out = Path(cfg["results_dir"]) / run_name
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "config.yaml", "w") as f:
            yaml.safe_dump(cfg_run, f, sort_keys=False)

        t = cfg["train"]
        tr_labels = any_feats["train"]["labels"]
        loss_fn = nn.CrossEntropyLoss(weight=class_weights(tr_labels.tolist()).to(device) if t["class_weights"] else None)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=t["lr_head"], weight_decay=t["weight_decay"])
        tracker = Tracker(cfg_run, run_name)
        n_train, n_val = len(tr_labels), len(any_feats["val"]["labels"])
        g = torch.Generator().manual_seed(seed)
        best, best_ep, bad, history, best_state = -1.0, 0, 0, [], None
        t0 = time.time()
        for ep in range(t["epochs"]):
            model.train()
            perm = torch.randperm(n_train, generator=g)
            tot = 0.0
            for i in range(0, n_train, t["batch_size"]):
                idx = perm[i:i + t["batch_size"]]
                y = tr_labels[idx].to(device)
                logits = head_logits(model, slice_feats(tfeats and tfeats["train"], idx, device),
                                     slice_feats(vfeats and vfeats["train"], idx, device))
                loss = loss_fn(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, t["grad_clip"])
                opt.step()
                tot += loss.item() * len(idx)
            preds, _ = predict_cached(model, tfeats and tfeats["val"], vfeats and vfeats["val"], n_val, device)
            vm = compute_metrics(any_feats["val"]["labels"].tolist(), preds)
            row = {"train_loss": tot / n_train, "val_macro_f1": vm["macro_f1"], "val_accuracy": vm["accuracy"]}
            history.append({"epoch": ep + 1, **row})
            tracker.metrics(row, step=ep + 1)
            if vm["macro_f1"] > best:
                best, best_ep, bad = vm["macro_f1"], ep + 1, 0
                best_state = copy.deepcopy(head_state(model))
            else:
                bad += 1
                if bad >= t["patience"]:
                    break

        model.load_state_dict(best_state, strict=False)
        torch.save(best_state, out / "model.pt")
        test = any_feats["test"]
        preds, probs = predict_cached(model, tfeats and tfeats["test"], vfeats and vfeats["test"], len(test["labels"]), device)
        m = compute_metrics(test["labels"].tolist(), preds)
        m.update({"run_name": run_name, "config_name": base_name, "seed": seed, "best_epoch": best_ep,
                  "best_val_macro_f1": best, "history": history, "frozen_encoders": True,
                  "n_train": n_train, "n_val": n_val, "n_test": len(test["labels"])})
        (out / "metrics.json").write_text(json.dumps(m, indent=2))
        plot_confusion(m["confusion_matrix"], out / "confusion_matrix.png", f"{run_name}  macro-F1 {m['macro_f1']:.3f}")
        import pandas as pd

        pdf = pd.DataFrame({"id": test["ids"], "label": test["labels"].tolist(), "pred": preds})
        pdf[["p_negative", "p_neutral", "p_positive"]] = probs
        pdf.to_csv(out / "predictions.csv", index=False)
        tracker.metrics({f"test_{k}": m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")})
        tracker.metrics({"best_val_macro_f1": best, "best_epoch": best_ep})
        tracker.artifacts([out / "metrics.json", out / "confusion_matrix.png", out / "config.yaml", out / "predictions.csv"])
        tracker.end()
        print(f"{run_name:32s} test macro-F1 {m['macro_f1']:.4f}  acc {m['accuracy']:.4f}  "
              f"(best epoch {best_ep}, {time.time() - t0:.0f}s)", flush=True)
    del model, tfeats, vfeats
    if device.type == "mps":
        torch.mps.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=CONFIGS)
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 43, 44])
    ap.add_argument("--cache", type=Path, default=Path("cache/features"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="train.* overrides, e.g. epochs=20")
    ap.add_argument("--data", default=None, help="processed data dir (default from config)")
    ap.add_argument("--results", default=None, help="results dir (default from config)")
    ap.add_argument("--experiment", default=None, help="MLflow experiment name")
    args = ap.parse_args()
    cfg_over = [f"data.processed_dir={args.data}"] * bool(args.data) + [f"results_dir={args.results}"] * bool(args.results) \
        + [f"mlflow.experiment={args.experiment}"] * bool(args.experiment)
    overrides = {k: yaml.safe_load(v) for k, _, v in (s.partition("=") for s in args.set)}
    device = get_device()
    print(f"device={device}")
    results = None
    for name in args.configs:
        print(f"== {name}", flush=True)
        run_config(name, args.seeds, args.cache, overrides, device, cfg_over)
        results = load_config(f"configs/{name}.yaml", cfg_over)["results_dir"]
    summarize(Path(results or "results"))


if __name__ == "__main__":
    main()
