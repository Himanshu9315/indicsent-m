# Changelog

## 0.0.1 – 2026-12-01
- Repo scaffold per AGENTS.md §4, Dockerfile (CPU default, CUDA via build arg), docker-compose, GHCR publish workflow (in docs/, not yet enabled), env check + smoke test.
- No data or models yet.

## 0.1.0 – 2026-12-01
- Full pipeline: Memotion 7k (Kaggle) + synthetic data prep, text cleaning/lang-ID, Dataset; XLM-R / IndicBERT v2 text, ViT / ResNet-50 / CLIP image encoders; concat, cross-attention and late fusion.
- `src.train` (fine-tuning, MLflow logging, early stopping, test once) and `src.fast` (frozen encoders, cached features, heads only).
- Explainability (Integrated Gradients, Grad-CAM, modality contribution), Gradio demo, notebooks, summary table.
- Apple GPU (MPS) support: eager attention on MPS, since PyTorch SDPA on MPS lacks dropout.
- Measured on Apple M5 16 GB (batch 16, fine-tuning): XLM-R 3.8 s/step, IndicBERT v2 0.7, ViT 0.9, ResNet-50 0.4.
- Smoke test (synthetic data, CPU + MPS): all model types train, log to MLflow, and explain. No real-data results yet.
