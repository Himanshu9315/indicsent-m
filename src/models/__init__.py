"""Model factory: build_model(cfg) -> nn.Module with forward(input_ids, attention_mask, pixel_values)."""
from __future__ import annotations

from torch import nn


def build_model(cfg: dict) -> nn.Module:
    from src.models.fusion import MultimodalModel, build_fusion
    from src.models.image_model import ImageClassifier, ImageEncoder
    from src.models.text_model import TextClassifier, TextEncoder

    m = cfg["model"]
    kind = m["type"]
    if kind == "text":
        return TextClassifier(TextEncoder(m["text_encoder"]), m["num_classes"], m["dropout"])
    if kind == "image":
        return ImageClassifier(ImageEncoder(m["image_encoder"]), m["num_classes"], m["dropout"])
    if kind == "fusion":
        t = TextEncoder(m["text_encoder"])
        v = ImageEncoder(m["image_encoder"], proj_dim=t.out_dim)
        if v.out_dim != t.out_dim:
            raise ValueError("Text and image encoders must share a hidden size for fusion")
        return MultimodalModel(t, v, build_fusion(m["fusion"], t.out_dim, m))
    raise ValueError(f"Unknown model.type: {kind}")


def encoders(model: nn.Module) -> list[nn.Module]:
    return [e for e in (getattr(model, "text_encoder", None), getattr(model, "image_encoder", None)) if e is not None]
