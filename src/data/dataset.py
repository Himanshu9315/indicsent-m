"""PyTorch Dataset returning input_ids, attention_mask, pixel_values and label."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
HALF = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])


def image_norm(encoder_name: str) -> tuple[list[float], list[float]]:
    """ViT-in21k uses 0.5/0.5; CLIP and CNNs use ImageNet-style statistics."""
    name = encoder_name.lower()
    if "clip" in name:
        return [0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]
    return HALF if "vit" in name else IMAGENET


def build_transform(encoder_name: str, size: int = 224, train: bool = False) -> Callable:
    mean, std = image_norm(encoder_name)
    if train:  # light augmentation only: memes contain text
        aug = [transforms.RandomResizedCrop(size, scale=(0.8, 1.0)), transforms.RandomHorizontalFlip()]
    else:
        aug = [transforms.Resize((size, size))]
    return transforms.Compose([*aug, transforms.ToTensor(), transforms.Normalize(mean, std)])


class MemeDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        tokenizer=None,
        transform: Callable | None = None,
        max_length: int = 128,
        text_field: str = "text_clean",
        max_samples: int | None = None,
    ):
        self.root = Path(csv_path).parent
        df = pd.read_csv(csv_path, keep_default_na=False)
        if max_samples:
            per_class = max(1, max_samples // max(1, df["label"].nunique()))
            df = df.groupby("label").head(per_class)
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length
        self.text_field = text_field if text_field in self.df.columns else "text"

    def __len__(self) -> int:
        return len(self.df)

    @property
    def labels(self) -> list[int]:
        return self.df["label"].astype(int).tolist()

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        item: dict[str, torch.Tensor] = {"label": torch.tensor(int(row["label"]))}
        if self.tokenizer is not None:
            enc = self.tokenizer(
                str(row[self.text_field]),
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt",
            )
            item["input_ids"] = enc["input_ids"].squeeze(0)
            item["attention_mask"] = enc["attention_mask"].squeeze(0)
        if self.transform is not None:
            with Image.open(self.root / row["image_path"]) as im:
                item["pixel_values"] = self.transform(im.convert("RGB"))
        return item
