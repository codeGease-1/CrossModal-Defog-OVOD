#!/usr/bin/env bash
set -euo pipefail

: "${SATEHAZE1K_ROOT:?Set SATEHAZE1K_ROOT to the persistent SateHaze1k dataset root}"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

run_root="runs/gate2_freq_v3"
mkdir -p "$run_root/runtime_configs"
for name in S2_H_dehaze S3_freq_uniform S4_freq_pphd; do
  runtime_config="$run_root/runtime_configs/${name}.yaml"
  python scripts/resolve_gate2_config.py \
    --config "configs/gate2_freq_v3/${name}.yaml" \
    --output "$runtime_config"
  python -m pphd.engine.trainer --config "$runtime_config"
done

python scripts/evaluate_gate2_students_v2.py \
  --configs configs/gate2_v2/S0_baseline.yaml \
    configs/gate2_v2/S1_clean_only.yaml \
    configs/gate2_v2/S2_dehaze_only.yaml \
    configs/gate2_freq_v3/S2_H_dehaze.yaml \
    configs/gate2_freq_v3/S3_freq_uniform.yaml \
    configs/gate2_freq_v3/S4_freq_pphd.yaml \
  --output "$run_root/test_metrics_best_last.json"

python -m pphd.engine.export \
  --checkpoint "$run_root/S4_freq_pphd/checkpoints/best.pt" \
  --output "$run_root/export/S4_freq_pphd.ts" \
  --report "$run_root/export/export_report.json"

python scripts/write_gate2_freq_v3_report.py \
  --run-root "$run_root" \
  --data-root "$SATEHAZE1K_ROOT" \
  --output-json reports/gate2_freq_v3_2026-12-04.json \
  --output-md reports/gate2_freq_v3_2026-12-04.md
