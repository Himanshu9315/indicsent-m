#!/usr/bin/env bash
# Quick end-to-end check on synthetic memes (no Kaggle needed). Takes ~10-20 min on CPU.
# Writes to results_smoke/ and the MLflow experiment "indicsent-m-smoke", so real results stay clean.
set -euo pipefail
python -m src.data.prepare --source dummy --n 600 --out data/smoke
COMMON="data.processed_dir=data/smoke results_dir=results_smoke mlflow.experiment=indicsent-m-smoke train.epochs=2 train.batch_size=8 data.max_length=32 data.max_samples=160 data.num_workers=0"
# Fast mode (frozen encoders) on the same data:
# python -m src.fast --data data/smoke --results results_smoke --experiment indicsent-m-smoke --set epochs=15
for cfg in text_xlmr image_resnet image_vit fusion_late fusion_concat fusion_attention; do
  python -m src.train --config "configs/${cfg}.yaml" --set $COMMON train.freeze_encoders_epochs=0
done
python -m src.explain --run results_smoke/fusion_attention_s42 --n 8
python -m src.evaluate --run results_smoke/fusion_attention_s42
