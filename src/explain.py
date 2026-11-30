"""Explanations: Integrated Gradients on text, Grad-CAM on image, modality contribution.

  python -m src.explain --run results/<run_name> --n 8
Writes results/<run>/explanations.png and explanations.json.
"""
from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.dataset import build_transform
from src.evaluate import LABELS


class Explainer:
    def __init__(self, model, cfg: dict, tokenizer, device):
        self.model, self.cfg, self.tok, self.device = model, cfg, tokenizer, device
        self.mods = getattr(model, "modalities", ())
        self.tf = build_transform(cfg["model"]["image_encoder"], cfg["data"]["image_size"]) if "image" in self.mods else None
        if "image" in self.mods:
            model.image_encoder.keep_spatial_grad = True

    # ---- inputs
    def encode(self, text: str, image: Image.Image | None) -> dict[str, torch.Tensor]:
        batch = {}
        if "text" in self.mods:
            enc = self.tok(text or "", truncation=True, max_length=self.cfg["data"]["max_length"], return_tensors="pt")
            batch["input_ids"], batch["attention_mask"] = enc["input_ids"], enc["attention_mask"]
        if "image" in self.mods:
            img = image if image is not None else Image.new("RGB", (224, 224), (128, 128, 128))
            batch["pixel_values"] = self.tf(img.convert("RGB")).unsqueeze(0)
        return {k: v.to(self.device) for k, v in batch.items()}

    def text_baseline(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Same length, every non-special token replaced by <pad>."""
        special = set(self.tok.all_special_ids) - {self.tok.pad_token_id}
        base = torch.full_like(input_ids, self.tok.pad_token_id)
        keep = torch.tensor([[i in special for i in row] for row in input_ids.tolist()], device=input_ids.device)
        return torch.where(keep, input_ids, base)

    @torch.no_grad()
    def probs(self, batch: dict) -> torch.Tensor:
        return torch.softmax(self.model(**batch).float(), -1)[0]

    # ---- explanations
    def modality_contribution(self, batch: dict, target: int) -> dict[str, float]:
        """Drop in confidence for `target` when a modality is masked (text -> pads, image -> mean colour)."""
        if len(self.mods) < 2:
            return {}
        full = self.probs(batch)[target].item()
        no_text = dict(batch, input_ids=self.text_baseline(batch["input_ids"]))
        no_img = dict(batch, pixel_values=torch.zeros_like(batch["pixel_values"]))
        return {"text": full - self.probs(no_text)[target].item(), "image": full - self.probs(no_img)[target].item()}

    def text_attributions(self, batch: dict, target: int, steps: int = 32) -> list[tuple[str, float]]:
        if "text" not in self.mods:
            return []
        from captum.attr import LayerIntegratedGradients

        def fwd(input_ids, attention_mask, pixel_values=None):
            return self.model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values)

        lig = LayerIntegratedGradients(fwd, self.model.text_encoder.embeddings)
        extra = (batch["attention_mask"], batch.get("pixel_values"))
        attr = lig.attribute(batch["input_ids"], baselines=self.text_baseline(batch["input_ids"]),
                             additional_forward_args=extra, target=target, n_steps=steps, internal_batch_size=8)
        scores = attr.sum(-1)[0].detach().cpu()
        scores = scores / (scores.abs().max() + 1e-9)
        return merge_subwords(self.tok.convert_ids_to_tokens(batch["input_ids"][0]), scores.tolist(), self.tok)

    def gradcam(self, batch: dict, target: int) -> np.ndarray | None:
        if "image" not in self.mods:
            return None
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(**batch)
            logits[0, target].backward()
        A = self.model.image_encoder._spatial  # [1, N, C]
        G = A.grad
        w = G.mean(dim=1, keepdim=True)  # channel weights
        cam = F.relu((w * A).sum(-1))[0]  # [N]
        side = int(round(cam.numel() ** 0.5))
        cam = cam[-side * side:].reshape(1, 1, side, side)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-9)).detach().cpu().numpy()

    def explain(self, text: str, image: Image.Image | None, top_k: int = 5) -> dict:
        batch = self.encode(text, image)
        p = self.probs(batch)
        target = int(p.argmax())
        words = self.text_attributions(batch, target)
        return {
            "pred": LABELS[target],
            "probs": {LABELS[i]: float(p[i]) for i in range(3)},
            "words": words,
            "top_words": sorted(words, key=lambda x: -x[1])[:top_k],
            "heatmap": self.gradcam(batch, target),
            "contribution": self.modality_contribution(batch, target),
        }


def merge_subwords(tokens: list[str], scores: list[float], tok) -> list[tuple[str, float]]:
    """Join SentencePiece (▁) / WordPiece (##) pieces into words, summing scores."""
    special = set(tok.all_special_tokens)
    sentencepiece = any(t.startswith("▁") for t in tokens)
    words: list[list] = []
    for t, s in zip(tokens, scores):
        if t in special:
            continue
        if sentencepiece:
            starts_word = t.startswith("▁") or not words
        else:
            starts_word = not (t.startswith("##") and words)
        if starts_word:
            words.append([t.lstrip("▁"), s])
        else:
            words[-1][0] += t.removeprefix("##")
            words[-1][1] += s
    return [(w, round(s, 4)) for w, s in words if w]


def overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    img = np.asarray(image.convert("RGB").resize((224, 224))).astype(float) / 255
    cmap = plt.get_cmap("jet")(heatmap)[..., :3]
    return (1 - alpha) * img + alpha * cmap


def choose_examples(model_preds: pd.DataFrame, n: int, seed: int) -> list[int]:
    """Half 'disagreement' cases (text-masked vs image-masked predictions differ), half random."""
    rng = random.Random(seed)
    idx = list(range(len(model_preds)))
    dis = [i for i in idx if model_preds.at[i, "disagree"]]
    rng.shuffle(dis)
    picked = dis[: n // 2]
    rest = [i for i in idx if i not in picked]
    rng.shuffle(rest)
    return picked + rest[: n - len(picked)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    from src.train import load_run

    model, cfg, tok, device = load_run(args.run)
    ex = Explainer(model, cfg, tok, device)
    root = Path(cfg["data"]["processed_dir"])
    df = pd.read_csv(root / f"{args.split}.csv", keep_default_na=False).head(400).reset_index(drop=True)
    tf = cfg["data"]["text_field"]

    # Screen for text/image disagreement cases cheaply (no gradients).
    flags = []
    for row in df.itertuples():
        if len(ex.mods) < 2:
            flags.append(False)
            continue
        b = ex.encode(getattr(row, tf), Image.open(root / row.image_path))
        only_img = ex.probs(dict(b, input_ids=ex.text_baseline(b["input_ids"]))).argmax().item()
        only_txt = ex.probs(dict(b, pixel_values=torch.zeros_like(b["pixel_values"]))).argmax().item()
        flags.append(only_img != only_txt)
    df["disagree"] = flags
    chosen = choose_examples(df, args.n, args.seed)

    cols = 4
    rows = (len(chosen) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 5.4 * rows), squeeze=False)
    records = []
    for ax, i in zip(axes.flat, chosen):
        row = df.iloc[i]
        img = Image.open(root / row["image_path"]).convert("RGB")
        r = ex.explain(row[tf], img)
        shown = overlay(img, r["heatmap"]) if r["heatmap"] is not None else np.asarray(img.resize((224, 224)))
        ax.imshow(shown)
        ax.axis("off")
        true = LABELS[int(row["label"])]
        ok = "✓" if true == r["pred"] else "✗"
        title = f"{ok} true {true} | pred {r['pred']} ({r['probs'][r['pred']]:.2f})"
        if row["disagree"]:
            title += "\n[text vs image disagree]"
        ax.set_title(title, fontsize=8.5)
        lines = textwrap.fill(str(row[tf])[:160], 48)
        if r["top_words"]:
            lines += "\nkey words: " + ", ".join(f"{w} ({s:+.2f})" for w, s in r["top_words"][:4])
        if r["contribution"]:
            c = r["contribution"]
            lines += f"\nconfidence drop: no text {c['text']:+.2f}, no image {c['image']:+.2f}"
        ax.annotate(lines, (0, -0.02), xycoords="axes fraction", va="top", fontsize=7)
        records.append({"id": row["id"], "text": row[tf], "true": true, "disagree": bool(row["disagree"]),
                        **{k: v for k, v in r.items() if k != "heatmap"}})
    for ax in list(axes.flat)[len(chosen):]:
        ax.axis("off")
    fig.tight_layout()
    out = args.run / "explanations.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    (args.run / "explanations.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
