#!/usr/bin/env bash
# Runs experiments 1-7 from AGENTS.md §8 with 3 seeds each, then writes results/summary.csv.
# Extra args go to every run, e.g.: scripts/run_all.sh --set train.epochs=1 data.max_samples=64
set -euo pipefail
for cfg in text_xlmr text_indicbert image_vit image_resnet fusion_late fusion_concat fusion_attention; do
  python -m src.train --config "configs/${cfg}.yaml" --seeds 42 43 44 "$@"
done
python -m src.summarize
