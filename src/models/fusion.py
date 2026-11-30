"""Fusion heads (concat, cross-attention, late) and the multimodal wrapper."""
from __future__ import annotations

import torch
from torch import nn


def mlp(in_dim: int, hidden: int, out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out))


class ConcatFusion(nn.Module):
    """Early/feature fusion: [t; v; t*v; |t-v|] -> MLP."""

    def __init__(self, dim: int = 768, hidden: int = 512, num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.classifier = mlp(4 * dim, hidden, num_classes, dropout)

    def forward(self, t: dict, v: dict) -> torch.Tensor:
        a, b = t["pooled"], v["pooled"]
        return self.classifier(torch.cat([a, b, a * b, (a - b).abs()], dim=-1))


class CrossAttentionFusion(nn.Module):
    """Text tokens attend to image tokens and vice versa; pool both; concat -> MLP."""

    def __init__(self, dim: int = 768, heads: int = 8, hidden: int = 512, num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.t2v = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.v2t = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_t = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
        self.classifier = mlp(2 * dim, hidden, num_classes, dropout)

    def forward(self, t: dict, v: dict) -> torch.Tensor:
        tt, vt = t["tokens"], v["tokens"]
        mask = t.get("mask")
        if mask is None:
            mask = torch.ones(tt.shape[:2], dtype=torch.bool, device=tt.device)
        t_att, _ = self.t2v(tt, vt, vt)
        v_att, _ = self.v2t(vt, tt, tt, key_padding_mask=~mask)
        tt = self.norm_t(tt + t_att)
        vt = self.norm_v(vt + v_att)
        m = mask.unsqueeze(-1).float()
        t_pool = (tt * m).sum(1) / m.sum(1).clamp(min=1.0)
        v_pool = vt.mean(1)
        return self.classifier(torch.cat([t_pool, v_pool], dim=-1))


class LateFusion(nn.Module):
    """Decision-level baseline: average or learned weighting of unimodal logits."""

    def __init__(self, text_dim: int = 768, image_dim: int = 768, num_classes: int = 3, dropout: float = 0.2, mode: str = "learned"):
        super().__init__()
        self.text_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(text_dim, num_classes))
        self.image_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(image_dim, num_classes))
        self.mode = mode
        self.weight_logits = nn.Parameter(torch.zeros(2), requires_grad=(mode == "learned"))

    def forward(self, t: dict, v: dict) -> torch.Tensor:
        w = torch.softmax(self.weight_logits, dim=0)
        return w[0] * self.text_head(t["pooled"]) + w[1] * self.image_head(v["pooled"])


class MultimodalModel(nn.Module):
    modalities = ("text", "image")

    def __init__(self, text_encoder: nn.Module, image_encoder: nn.Module, fusion: nn.Module):
        super().__init__()
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        self.fusion = fusion

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None) -> torch.Tensor:
        t = self.text_encoder(input_ids, attention_mask)
        v = self.image_encoder(pixel_values)
        return self.fusion(t, v)


def build_fusion(kind: str, dim: int, cfg: dict) -> nn.Module:
    n, p, hid = cfg["num_classes"], cfg["dropout"], cfg["hidden_dim"]
    if kind == "concat":
        return ConcatFusion(dim, hid, n, p)
    if kind == "attention":
        return CrossAttentionFusion(dim, cfg["num_heads"], hid, n, p)
    if kind == "late":
        return LateFusion(dim, dim, n, p, cfg.get("late_mode", "learned"))
    raise ValueError(f"Unknown fusion type: {kind}")
