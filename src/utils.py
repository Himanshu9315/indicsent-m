"""Config loading, seeding and device helpers."""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

DEFAULTS: dict[str, Any] = {
    "run_name": "run",
    "seed": 42,
    "results_dir": "results",
    "data": {
        "processed_dir": "data/processed",
        "text_field": "text_clean",
        "max_length": 128,
        "image_size": 224,
        "max_samples": None,  # cap per split, for smoke tests
        "num_workers": 2,
    },
    "model": {
        "type": "fusion",  # text | image | fusion
        "text_encoder": "xlm-roberta-base",
        "image_encoder": "google/vit-base-patch16-224-in21k",
        "fusion": "concat",  # concat | attention | late
        "late_mode": "learned",  # average | learned
        "dropout": 0.2,
        "hidden_dim": 512,
        "num_heads": 8,
        "num_classes": 3,
    },
    "train": {
        "epochs": 10,
        "batch_size": 16,
        "lr_encoder": 2.0e-5,
        "lr_head": 1.0e-4,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "fp16": True,  # only used on CUDA
        "patience": 3,
        "class_weights": True,
        "freeze_encoders_epochs": 0,
        "unfreeze_top_layers": -1,  # -1 = all layers after the frozen phase
        "grad_clip": 1.0,
    },
    "mlflow": {
        "enabled": True,
        "tracking_uri": None,  # falls back to MLFLOW_TRACKING_URI, then sqlite:///mlruns/mlflow.db
        "experiment": "indicsent-m",
    },
}


def deep_update(base: dict, other: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (other or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_value(raw: str) -> Any:
    return yaml.safe_load(raw)


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply `a.b.c=value` overrides (values parsed as YAML)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = parse_value(raw)
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    with open(path, encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    return apply_overrides(deep_update(DEFAULTS, user), overrides)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        from transformers import set_seed as hf_set_seed

        hf_set_seed(seed)
    except ImportError:
        pass


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def attn_implementation() -> str:
    """PyTorch SDPA on Apple MPS does not support attention dropout in training; use eager there."""
    return "eager" if get_device().type == "mps" else "sdpa"
