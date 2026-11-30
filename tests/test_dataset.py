"""Data prep (dummy source), text cleaning and the Dataset, without downloads."""
import subprocess
import sys

import pandas as pd
import pytest
import torch

from src.data.dataset import MemeDataset, build_transform
from src.data.text_clean import clean, detect_lang, normalize


def test_normalize():
    assert normalize("sooooo good!!! http://x.com @user") == "soo good!!"
    assert normalize(None) == ""
    assert "face_with_tears_of_joy" in normalize("lol 😂", demojize=True)


def test_detect_lang():
    assert detect_lang("यह बहुत अच्छा है") == "hi"
    assert detect_lang("bhai ye kya hai yaar") == "hi-en"
    assert clean("bhai kya hai") == "bhai kya hai"


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    out = root / "processed"
    subprocess.run([sys.executable, "-m", "src.data.prepare", "--source", "dummy", "--n", "60",
                    "--raw-dir", str(root / "raw"), "--out", str(out)], check=True, capture_output=True)
    return out


def test_splits_schema_and_disjoint(processed):
    parts = {s: pd.read_csv(processed / f"{s}.csv") for s in ("train", "val", "test")}
    for df in parts.values():
        assert list(df.columns) == ["id", "image_path", "text", "text_clean", "lang", "label"]
        assert set(df["label"]) <= {0, 1, 2}
    ids = [set(df["id"]) for df in parts.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(len(df) for df in parts.values()) == 60


class FakeTok:
    def __call__(self, text, truncation, max_length, padding, return_tensors):
        ids = torch.zeros(1, max_length, dtype=torch.long)
        ids[0, : min(len(text), max_length)] = 1
        return {"input_ids": ids, "attention_mask": (ids > 0).long()}


def test_dataset_items(processed):
    ds = MemeDataset(processed / "train.csv", FakeTok(), build_transform("vit", 224, train=True), max_length=32)
    item = ds[0]
    assert item["input_ids"].shape == (32,)
    assert item["attention_mask"].shape == (32,)
    assert item["pixel_values"].shape == (3, 224, 224)
    assert item["label"].item() in (0, 1, 2)
    img_only = MemeDataset(processed / "train.csv", None, build_transform("resnet50"))
    assert set(img_only[0]) == {"label", "pixel_values"}
    assert len(MemeDataset(processed / "train.csv", max_samples=9)) <= 9
