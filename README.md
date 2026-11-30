# IndicSent-M

Multimodal (text + image) sentiment classification of Indian-language memes: `negative / neutral / positive`, comparing text-only, image-only and fused models, with explanations.

- Full spec for contributors and AI coding agents: [AGENTS.md](AGENTS.md)
- Project plan (scope, datasets, milestones, paper outline): [docs/IndicSent-M_Project_Plan.pdf](docs/IndicSent-M_Project_Plan.pdf)

**Status:** environment and repo scaffold only. Next milestone: data preparation (`src/data/prepare.py`).

## Quick start with Docker (recommended)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone https://github.com/Himanshu9315/indicsent-m.git
cd indicsent-m
docker compose build                               # first build takes a few minutes
docker compose run --rm dev                        # prints versions + CPU/GPU
docker compose run --rm dev pytest -q              # run tests
docker compose run --rm dev bash                   # shell inside the container
```

The repo is mounted at `/workspace`, so edits on your machine show up in the container immediately. Hugging Face and torch downloads are cached in a Docker volume (`hf-cache`).

### NVIDIA GPU (Linux / Windows WSL2, x86_64)

```bash
docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu121 -t indicsent-m:gpu .
docker run --rm -it --gpus all -v "$PWD":/workspace indicsent-m:gpu bash
```

On Colab/Kaggle, skip Docker: `pip install torch torchvision -r requirements.txt`.

## Without Docker

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch torchvision -r requirements.txt
python -m src.env_check
```

## Data

Datasets are **not** in the repo (see `.gitignore`). Put raw downloads in `data/raw/`; `src/data/prepare.py` will write `data/processed/{train,val,test}.csv`. Some datasets (Memotion 3.0, MemoSen) need an access request: see AGENTS.md §5. Label mapping will be documented here once data prep is done.

## Layout

See AGENTS.md §4. Training: `python -m src.train --config configs/<x>.yaml` (to be built).

## Publishing a prebuilt image (optional)

`docs/github-workflow-docker.yml` builds the image and publishes it to `ghcr.io/himanshu9315/indicsent-m` on every push. To turn it on, copy it to `.github/workflows/docker.yml` (needs a GitHub login with the `workflow` permission). After that, collaborators can run `docker compose pull dev` instead of building.
