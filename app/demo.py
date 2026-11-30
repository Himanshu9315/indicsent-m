"""Gradio demo: upload a meme + its text -> label, confidence, key words, Grad-CAM heatmap.

  python app/demo.py                       # uses the best run in results/summary.csv
  python app/demo.py --run results/<run>   # a specific run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from src.explain import Explainer, overlay  # noqa: E402
from src.train import load_run  # noqa: E402


def best_run(results: Path) -> Path | None:
    summary = results / "summary.csv"
    if summary.exists():
        cfg = pd.read_csv(summary).iloc[0]["config"]
        runs = sorted(p.parent for p in results.glob(f"{cfg}_s*/model.pt"))
        if runs:
            return runs[0]
    runs = sorted(results.glob("*/model.pt"), key=lambda p: p.stat().st_mtime)
    return runs[-1].parent if runs else None


def build(run: Path) -> gr.Blocks:
    model, cfg, tok, device = load_run(run)
    ex = Explainer(model, cfg, tok, device)
    mods = ex.mods

    def predict(image, text):
        if "image" in mods and image is None:
            raise gr.Error("Please upload a meme image.")
        r = ex.explain(text or "", image)
        words = [(w, s) for w, s in r["words"]] if r["words"] else None
        heat = overlay(image, r["heatmap"]) if r["heatmap"] is not None else None
        contrib = {f"drop without {k}": round(v, 3) for k, v in r["contribution"].items()}
        return r["probs"], words, heat, contrib

    with gr.Blocks(title="IndicSent-M") as demo:
        gr.Markdown(f"# IndicSent-M\nMeme sentiment (negative / neutral / positive). Model: `{run.name}` ({', '.join(mods)})")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="pil", label="Meme image", visible="image" in mods)
                txt = gr.Textbox(label="Meme text (OCR / caption)", lines=3, visible="text" in mods)
                btn = gr.Button("Classify", variant="primary")
            with gr.Column():
                label = gr.Label(num_top_classes=3, label="Sentiment")
                hl = gr.HighlightedText(label="Word importance (Integrated Gradients)", visible="text" in mods)
                cam = gr.Image(label="Image regions (Grad-CAM)", visible="image" in mods)
                contrib = gr.JSON(label="Modality contribution", visible=len(mods) > 1)
        btn.click(predict, [img, txt], [label, hl, cam, contrib])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    run = args.run or best_run(ROOT / "results")
    if run is None:
        sys.exit("No trained run found in results/. Train one first: python -m src.train --config configs/fusion_concat.yaml")
    build(run).launch(server_port=args.port)


if __name__ == "__main__":
    main()
