# IndicSent-M

Multimodal (text + image) sentiment classification of Indian memes into `negative / neutral / positive`. The project compares text-only, image-only and fused models on identical splits, and explains predictions with key words (Integrated Gradients), image regions (Grad-CAM) and modality contribution.

- Spec for contributors and AI coding agents: [AGENTS.md](AGENTS.md)
- Project plan (scope, milestones, paper outline): [docs/IndicSent-M_Project_Plan.pdf](docs/IndicSent-M_Project_Plan.pdf)
- Experiment tracking: MLflow (local SQLite store in `mlruns/`)

## 1. Setup

### Docker (recommended)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone https://github.com/Himanshu9315/indicsent-m.git
cd indicsent-m
docker compose build                 # first build takes a few minutes
docker compose run --rm dev          # prints versions + CPU/GPU
docker compose run --rm dev pytest -q
```

The repo is mounted at `/workspace`, so edits on your machine show up in the container immediately. Model downloads are cached in the `hf-cache` volume. All commands below can be run inside `docker compose run --rm dev <command>` (or `docker compose run --rm dev bash` for a shell).

| Service | Command | URL |
|---|---|---|
| MLflow UI | `docker compose up mlflow` | http://localhost:5050 |
| Gradio demo | `docker compose up demo` | http://localhost:7860 |
| JupyterLab | `docker compose up jupyter` | http://localhost:8888 (open the link with the token from the logs) |

Ports are bound to `127.0.0.1`, so they are only reachable from your own computer.

**NVIDIA GPU (Linux / Windows WSL2, x86_64):**

```bash
docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121 -t indicsent-m:gpu .
docker run --rm -it --gpus all -v "$PWD":/workspace -v ~/.kaggle:/root/.kaggle:ro indicsent-m:gpu bash
```

Docker on a Mac has no GPU access, so full training there is CPU-only and slow. Use a GPU machine, Colab or Kaggle for the real experiments.

### Without Docker (Colab, Kaggle, local venv)

```bash
pip install torch torchvision -r requirements.txt
python -m src.env_check
```

## 2. Data

Default dataset: **Memotion 7k** on Kaggle ([`williamscott701/memotion-dataset-7k`](https://www.kaggle.com/datasets/williamscott701/memotion-dataset-7k)). It has about 7k memes with OCR text and a 5-level `overall_sentiment` label (from SemEval-2020 Task 8). Check the dataset page for its licence and terms of use before publishing results.

Caveat: Memotion 7k text is mostly English (Indian internet memes), with some Hinglish. For Hindi/Hinglish (Memotion 3.0) or Bengali (MemoSen), request access as described in AGENTS.md §5 and add a loader in `src/data/prepare.py`.

**Kaggle API token:** at https://www.kaggle.com/settings, go to *API* and click *Create New Token*. Save the downloaded `kaggle.json` as `~/.kaggle/kaggle.json` (`chmod 600` it). The Docker services mount that folder read-only. Never commit the token.

```bash
python -m src.data.prepare --source memotion7k --download     # download + process
python -m src.data.prepare --source memotion7k                # re-process an existing download in data/raw/memotion7k
```

This writes `data/processed/{train,val,test}.csv`, resized images in `data/processed/images/`, `label_map.json` and `stats.json`.

**Label mapping** (stored as integers 0/1/2):

| Memotion `overall_sentiment` | IndicSent-M label |
|---|---|
| very_negative, negative | negative (0) |
| neutral | neutral (1) |
| positive, very_positive | positive (2) |

**Preprocessing:** Unicode NFC; URLs and @usernames removed; 3+ repeated characters collapsed to 2; emojis kept. Language is tagged as `hi` (Devanagari), `bn` (Bengali), `hi-en` (romanised Hindi, by keyword heuristic) or a `langid` code. Ablations: `--demojize` (emojis to text) and `--transliterate` (Hinglish to Devanagari).

**Splits:** stratified 70/15/15 by label, seed 42. Images are converted to RGB (first frame for GIFs) and stored at a maximum side of 320 px. Unreadable images are skipped and logged.

## 3. Experiments

All settings come from `configs/*.yaml`, on top of the defaults in [src/utils.py](src/utils.py). Any value can be overridden with `--set key=value`.

| # | Run | Config |
|---|---|---|
| 1 | Text-only XLM-R | `configs/text_xlmr.yaml` |
| 2 | Text-only IndicBERT v2 | `configs/text_indicbert.yaml` |
| 3 | Image-only ViT | `configs/image_vit.yaml` |
| 4 | Image-only ResNet-50 | `configs/image_resnet.yaml` |
| 5 | Late fusion | `configs/fusion_late.yaml` |
| 6 | Concat fusion `[t; v; t*v; abs(t-v)]` | `configs/fusion_concat.yaml` |
| 7 | Cross-attention fusion | `configs/fusion_attention.yaml` |

```bash
python -m src.train --config configs/fusion_concat.yaml                # one run, seed 42
python -m src.train --config configs/text_xlmr.yaml --seeds 42 43 44   # three seeds
python -m src.train --config configs/image_vit.yaml --set train.epochs=3 train.batch_size=8
scripts/run_all.sh                                                    # all 7 configs x 3 seeds, then summary
```

**Fast mode (frozen encoders):** `python -m src.fast` runs all 7 configs × 3 seeds with the pretrained encoders frozen. Encoder features are computed once and cached in `cache/features/`, then only the heads and fusion layers are trained. On an Apple M5 this takes minutes instead of hours. Runs are named `<config>_frozen_s<seed>`, so they sit next to fine-tuned runs as the "frozen vs fine-tuned" ablation.

**Apple Silicon:** run natively (`python3.12 -m venv .venv && .venv/bin/pip install torch torchvision -r requirements.txt`) to use the Mac GPU (MPS); Docker on macOS is CPU-only. `scripts/benchmark.py` measures seconds per step for every config on your machine and estimates total fine-tuning time.

Training defaults: AdamW with lr 2e-5 for encoders and 1e-4 for heads/fusion, weight decay 0.01, batch 16, 10 epochs, 10% linear warm-up, fp16 on CUDA, class-weighted cross-entropy, and early stopping on validation macro F1 (patience 3). The fusion configs freeze the encoders for 2 epochs and then unfreeze the top 4 layers. The test set is evaluated once, with the best-on-validation checkpoint.

Each run writes `results/<config>_s<seed>/`: `config.yaml`, `metrics.json` (accuracy, macro P/R/F1, weighted F1, per-class scores, confusion matrix, learning curve), `confusion_matrix.png`, `predictions.csv` and `model.pt` (gitignored). `results/summary.csv` has mean ± std over seeds per config; `results/runs.csv` has every run.

**MLflow:** every run logs its full config as params, per-epoch `train_loss` / `val_macro_f1` / `val_accuracy`, final `test_*` metrics, and the metrics, confusion matrix, config and prediction files as artifacts. Browse them with `docker compose up mlflow`, or `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

## 4. Explainability and demo

```bash
python -m src.explain --run results/fusion_attention_s42 --n 8   # -> explanations.png + explanations.json
python -m src.evaluate --run results/fusion_attention_s42          # re-score a saved run
python app/demo.py                                                 # best run from results/summary.csv
```

- **Text:** Integrated Gradients (captum `LayerIntegratedGradients` on the embedding layer), merged from subwords into words.
- **Image:** Grad-CAM on the last ViT layer's patch tokens or ResNet `layer4`.
- **Modality contribution:** the drop in confidence when the text (replaced by padding) or the image (replaced by the mean colour) is masked.
- **Figure selection:** half the examples are cases where the text-only and image-only views disagree, a proxy for sarcasm.

## 5. Smoke test (no Kaggle needed)

```bash
docker compose run --rm dev bash scripts/smoke.sh
```

This generates 600 synthetic, fictional memes in which each modality carries the label 70% of the time. It trains 6 configs for 2 epochs on small subsets, then writes explanations and re-evaluates. Outputs go to `results_smoke/` and the MLflow experiment `indicsent-m-smoke`. The numbers only show that the pipeline works; they say nothing about real memes.

## 6. Layout

```
configs/            experiment configs (YAML)
src/data/           prepare.py (download, label map, splits), text_clean.py, dataset.py
src/models/         text_model.py, image_model.py, fusion.py, build_model()
src/train.py        training + MLflow logging      src/evaluate.py   metrics, confusion matrix
src/explain.py      IG, Grad-CAM, modality drop    src/summarize.py  results/summary.csv
app/demo.py         Gradio demo                    notebooks/        EDA, paper figures
scripts/            run_all.sh, smoke.sh           tests/            pytest -q
```

## 7. Status

- Done: data pipeline, all 7 model configs, MLflow tracking, explainability, demo, tests, Docker.
- To do: full runs on Memotion 7k on a GPU, then fill in the paper and slides from `results/summary.csv`.
