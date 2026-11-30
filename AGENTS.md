# AGENTS.md: IndicSent-M

Instructions for AI coding agents (Claude Code, Codex, Cursor and similar) working on this repository. Read this whole file before writing code.

## 1. What we are building

**IndicSent-M**: multimodal (text + image) sentiment classification of Indian-language memes and social media posts.

- Input: one meme = image + its overlaid/caption text (Hindi, Hinglish/code-mixed, or another Indian language).
- Output: one label from `{negative, neutral, positive}` plus an explanation (important words + important image regions).
- The core research question: **does combining text and image beat text-only and image-only models?** Every experiment must report all three.

Required deliverables (from the course brief): source code, dataset preparation and documentation, trained multimodal model, research paper, presentation slides.

## 2. Non-negotiable rules

1. **Three models, same splits.** Text-only, image-only and multimodal models must be trained and evaluated on the *identical* train/val/test split, with the same seed. Never compare numbers across different splits.
2. **Metrics:** accuracy, macro precision, macro recall, macro F1, weighted F1, and a confusion matrix for every model. Macro F1 is the headline metric (classes are imbalanced).
3. **Never train on the test set.** Tune only on validation. Test is evaluated once per final model.
4. **Reproducibility:** fix seeds (`random`, `numpy`, `torch`, `transformers.set_seed`), log every config to `configs/*.yaml`, save `results/<run_name>/metrics.json` and the confusion matrix PNG.
5. **Config over code edits:** model names, learning rates, batch size, fusion type, dataset path all come from YAML configs, not hard-coded.
6. **Small, testable modules.** No 1,000-line notebooks. Notebooks only for exploration and figures; training code lives in `src/`.
7. **Do not commit** datasets, model weights, `.env` or API keys. Add them to `.gitignore`.
8. **Licenses:** reference repos listed in Section 9 may have no license. Read them for ideas; do not copy code verbatim unless the repo has a permissive license (MIT/Apache/BSD) and you credit it in `CREDITS.md`.

## 3. Tech stack

- Python 3.10+, PyTorch 2.x, Hugging Face `transformers`, `datasets`, `timm` (or HF vision models), `scikit-learn`, `pandas`, `matplotlib`/`seaborn`.
- Explainability: `captum` (Integrated Gradients, Grad-CAM), optionally `shap`.
- OCR (only if a dataset lacks text): `easyocr` with Hindi + English, or Google Vision.
- Experiment tracking: plain JSON + CSV logs, optionally Weights & Biases.
- Demo: `gradio` app (upload meme, show label, confidence, highlighted words, Grad-CAM heatmap).
- Hardware: one GPU with 12-16 GB (Colab T4/Kaggle P100 is enough with batch size 16, fp16).

## 4. Repository layout (create exactly this)

```
indicsent-m/
├── AGENTS.md
├── README.md
├── CREDITS.md
├── requirements.txt
├── configs/
│   ├── text_xlmr.yaml
│   ├── text_indicbert.yaml
│   ├── image_vit.yaml
│   ├── image_resnet.yaml
│   ├── fusion_concat.yaml
│   ├── fusion_attention.yaml
├── data/                  # gitignored
│   ├── raw/
│   ├── processed/         # train.csv, val.csv, test.csv + images/
├── src/
│   ├── data/
│   │   ├── prepare.py     # download/merge datasets, map labels, make splits
│   │   ├── text_clean.py  # normalization, emoji handling, lang-id
│   │   ├── dataset.py     # PyTorch Dataset returning (input_ids, attn, pixel_values, label)
│   ├── models/
│   │   ├── text_model.py
│   │   ├── image_model.py
│   │   ├── fusion.py      # ConcatFusion, CrossAttentionFusion, LateFusion
│   ├── train.py           # one entry point: python -m src.train --config configs/x.yaml
│   ├── evaluate.py        # metrics.json + confusion matrix
│   ├── explain.py         # Integrated Gradients on text, Grad-CAM on image
├── app/
│   ├── demo.py            # Gradio demo
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_results_figures.ipynb
├── results/               # one folder per run
├── tests/
    ├── test_dataset.py
    ├── test_fusion_shapes.py
```

Processed CSV schema: `id, image_path, text, text_clean, lang, label` where `label` is one of `negative, neutral, positive` (stored as 0, 1, 2).

## 5. Data

Primary candidates (verify current access and licenses before use; some need a request form):

| Dataset | Language | Labels | Notes |
|---|---|---|---|
| Memotion 3.0 (CONSTRAINT@AAAI 2023 / DE-FACTIFY) | Hindi + English, code-mixed | sentiment + emotions | ~10k memes, OCR text included. Best fit for Hindi/Hinglish. |
| MemoSen (LREC 2022) | Bengali | positive / negative / neutral | ~4.4k memes, already 3-class. Use for a second Indian language. |
| Memotion 1.0 / 2.0 (SemEval 2020) | English (Indian memes) | 5-class sentiment | Optional pretraining / extra data. |

Label mapping: collapse fine-grained sentiment (e.g. very negative / negative) into the 3 target classes. Document the mapping in `README.md`.

Preprocessing (`src/data/text_clean.py`):
1. Unicode NFC normalization, strip URLs, usernames, repeated characters (`sooooo` → `soo`).
2. Keep emojis; optionally convert to text with `emoji.demojize` as an ablation.
3. Language ID per sample (`fasttext lid.176` or `langid`); store in `lang` column.
4. Optional transliteration of romanized Hindi to Devanagari (`indic-transliteration` / IndicXlit) as an ablation, not default.

Images: resize to 224×224, ImageNet normalization; train-time augmentation = random resized crop + horizontal flip only (memes contain text, so no heavy augmentation).

Splits: stratified 70/15/15 by label, seed 42, unless the dataset ships official splits (then use them).

Class imbalance: use class-weighted cross-entropy (weights = inverse frequency, normalized). Report macro F1.

## 6. Models

**Text encoder** (`src/models/text_model.py`):
- `xlm-roberta-base` (default) and `ai4bharat/IndicBERTv2-MLM-only` (Indian-language comparison).
- Use the `[CLS]`/first-token hidden state (768-d). Max length 128.

**Image encoder** (`src/models/image_model.py`):
- `google/vit-base-patch16-224-in21k` (default) and `resnet50` (torchvision/timm) as the CNN baseline.
- ViT: CLS token (768-d). ResNet: global-pooled feature (2048-d) → linear to 768.
- Optional stronger variant: CLIP ViT-B/32 image encoder.

**Unimodal heads:** encoder → dropout 0.2 → linear(768, 3).

**Fusion** (`src/models/fusion.py`), all producing logits over 3 classes:
1. `ConcatFusion` (early/feature fusion): `[t; v; t*v; |t-v|]` → MLP(3072 → 512 → 3).
2. `CrossAttentionFusion` (attention-based): text tokens attend to image patch tokens (and vice versa) with `nn.MultiheadAttention(768, 8)`, pool both, concat → MLP → 3.
3. `LateFusion` (baseline): average or learned weighting of the unimodal logits.

**Training defaults:** AdamW, lr 2e-5 for encoders, 1e-4 for heads/fusion, weight decay 0.01, batch 16, 8-10 epochs, linear warmup 10%, fp16, early stopping on val macro F1 (patience 3). For a weak GPU: freeze encoders for the first 2 epochs, then unfreeze the top 4 layers.

## 7. Explainability (`src/explain.py`)

- Text: Integrated Gradients (captum `LayerIntegratedGradients` on the embedding layer) → top-k tokens with attribution scores, rendered as highlighted text.
- Image: Grad-CAM on the last ViT block (use attention rollout or `pytorch-grad-cam` with a ViT reshape transform) or on ResNet `layer4` → heatmap overlay.
- Multimodal: report modality contribution by zeroing/masking each modality and measuring the drop in confidence.
- Produce a qualitative figure of ~8 examples (including sarcasm cases where text and image disagree) for the paper.

## 8. Experiments to run (in this order)

| # | Run | Config |
|---|---|---|
| 1 | Text-only XLM-R | `text_xlmr.yaml` |
| 2 | Text-only IndicBERT v2 | `text_indicbert.yaml` |
| 3 | Image-only ViT | `image_vit.yaml` |
| 4 | Image-only ResNet-50 | `image_resnet.yaml` |
| 5 | Late fusion (best text + best image) | `fusion_late.yaml` |
| 6 | Concat fusion | `fusion_concat.yaml` |
| 7 | Cross-attention fusion | `fusion_attention.yaml` |
| 8 | Ablations: emoji on/off, transliteration on/off, frozen vs fine-tuned encoders | |

Run each final config with 3 seeds and report mean ± std. Put the comparison table in `results/summary.csv` and the paper.

## 9. Reference repositories (read for ideas, check licenses)

- SentimentFormer, closest match (Bengali memes, 3-class, ViT/Swin + XLM-R/mBERT, early/late/intermediate fusion, unimodal baselines): https://github.com/fatemafaria142/SentimentFormer-A-Transformer-Based-Multi-Modal-Fusion-Framework-for-Sentiment-Analysis-of-Memes
- Hinglish memes, Memotion 3.0, DistilBERT + VGG16 baseline (MIT): https://github.com/abhay-43/Internet-Hinglish-Memes-Classification-using-Multimodal-Learning
- Explainable multimodal sentiment on Bengali memes: https://github.com/ktoufiquee/Explainable-Multimodal-Sentiment-Analysis-on-Bengali-Memes
- MemoSen dataset: https://github.com/eftekhar-hossain/MemoSen
- ResNet18 + BERT on MemoSen: https://github.com/pramanik-souvik/MemoSen-Multimodal-Sentiment-Analysis
- ViT + XLM-R feature fusion (Tamil/Malayalam memes): https://github.com/Cshraddha153/AI-based-Multimodal-Misogynistic-Meme-Classification
- BERT + ResNet fusion variants (general template): https://github.com/YeexiaoZheng/Multimodal-Sentiment-Analysis

## 10. Definition of done

- `python -m src.train --config configs/<x>.yaml` works for all configs end to end.
- `results/summary.csv` contains all 7 runs with macro F1, accuracy, precision, recall.
- `python -m src.explain --run <best_run> --n 8` writes the qualitative figure.
- `python app/demo.py` launches the Gradio demo.
- `tests/` pass (`pytest -q`).
- `README.md` explains setup, data download, label mapping, how to reproduce every number.

## 11. How the agent should work

- Work milestone by milestone (see the plan PDF): data → unimodal baselines → fusion → explainability → demo → paper figures.
- After each milestone: run the tests, write a short entry in `CHANGELOG.md` with what changed and the metrics.
- If a dataset needs manual access (form or Kaggle login), stop and tell the human instead of searching for mirrors.
- Ask before adding a new dependency that is not listed in Section 3.
