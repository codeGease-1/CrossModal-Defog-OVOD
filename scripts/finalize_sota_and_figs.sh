#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.
for dataset in satehaze1k rice1; do
  for model in AOD-Net GridDehazeNet FFA-Net DehazeFormer-S; do
    test -f "runs/sota_and_figs/$dataset/$model/training_summary.json"
  done
done
PYTHONPATH=. bash scripts/hash_frozen_pphd_assets.sh > runs/sota_and_figs/frozen_pphd_assets_after.sha256
if diff -q runs/sota_and_figs/frozen_pphd_assets_before.sha256 runs/sota_and_figs/frozen_pphd_assets_after.sha256; then
  echo "Frozen PPHD checkpoints and manifests: SHA256 unchanged"
else
  diff -u runs/sota_and_figs/frozen_pphd_assets_before.sha256 runs/sota_and_figs/frozen_pphd_assets_after.sha256
  exit 1
fi
python scripts/evaluate_sota_baselines.py --dataset satehaze1k \
  --root /root/gpufree-share/datasets/SateHaze1k \
  --output runs/sota_and_figs/satehaze1k_test_metrics.json
python scripts/evaluate_sota_baselines.py --dataset rice1 \
  --root /root/gpufree-share/datasets/RICE \
  --manifest /root/gpufree-share/datasets/RICE/rice1_split_manifest_seed42.json \
  --output runs/sota_and_figs/rice1_test_metrics.json
python scripts/evaluate_t_rgb_v1.py
python scripts/benchmark_efficiency.py \
  --e2-script runs/gate2_students_v3/export/E2_priv_freq_H.ts runs/rice1_zero_tuning/export/E2_priv_freq_H.ts \
  --output runs/sota_and_figs/efficiency.json \
  > runs/sota_and_figs/efficiency.log 2>&1
python scripts/write_icme_master_tables.py
python scripts/generate_paper_figures.py
python scripts/append_figure_manifest.py
