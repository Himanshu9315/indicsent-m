"""Text encoder (XLM-R / IndicBERT v2 / any HF encoder) and text-only classifier."""
from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel

from src.utils import attn_implementation


class TextEncoder(nn.Module):
    def __init__(self, name: str = "xlm-roberta-base"):
        super().__init__()
        self.name = name
        self.model = AutoModel.from_pretrained(name, attn_implementation=attn_implementation())
        self.out_dim = self.model.config.hidden_size

    @property
    def embeddings(self) -> nn.Module:
        return self.model.embeddings

    @property
    def blocks(self) -> nn.ModuleList:
        return self.model.encoder.layer

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return {"pooled": h[:, 0], "tokens": h, "mask": attention_mask.bool()}


class TextClassifier(nn.Module):
    modalities = ("text",)

    def __init__(self, encoder: TextEncoder, num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.text_encoder = encoder
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.out_dim, num_classes))

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None) -> torch.Tensor:
        return self.head(self.text_encoder(input_ids, attention_mask)["pooled"])
