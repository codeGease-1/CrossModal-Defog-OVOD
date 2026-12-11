#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.
ROOT=/root/gpufree-share/datasets
MODELS=(AOD-Net GridDehazeNet FFA-Net DehazeFormer-S)
for DATASET in satehaze1k rice1; do
  if [[ "$DATASET" == "satehaze1k" ]]; then
    DATA_ROOT="$ROOT/SateHaze1k"
    MANIFEST="$ROOT/SateHaze1k/split_manifest_seed42.json"
  else
    DATA_ROOT="$ROOT/RICE"
    MANIFEST="$ROOT/RICE/rice1_split_manifest_seed42.json"
  fi
  for MODEL in "${MODELS[@]}"; do
    OUT="runs/sota_and_figs/$DATASET/$MODEL"
    mkdir -p "$OUT"
    if [[ -e "$OUT/training_summary.json" ]]; then
      echo "Skipping completed run in $OUT"
      continue
    fi
    if [[ -e "$OUT/best.pt" || -e "$OUT/last.pt" ]]; then
      echo "Refusing to overwrite incomplete checkpoint in $OUT" >&2
      exit 2
    fi
    MICRO=0
    if [[ "$MODEL" == "FFA-Net" ]]; then
      BATCH=8; MICRO=2; AMP=bf16
    else
      BATCH=8; AMP=none
    fi
    echo "Starting $DATASET $MODEL $(date -Is) batch=$BATCH micro=$MICRO amp=$AMP"
    python scripts/train_sota_baselines.py --dataset "$DATASET" --model "$MODEL" \
      --root "$DATA_ROOT" --manifest "$MANIFEST" --output "$OUT" \
      --epochs 100 --batch-size "$BATCH" --micro-batch-size "$MICRO" --workers 8 --seed 42 \
      --lr 0.0002 --weight-decay 0.0001 --amp "$AMP" \
      2>&1 | tee "$OUT/train.log"
  done
done
