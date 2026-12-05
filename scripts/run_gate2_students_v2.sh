#!/usr/bin/env bash
set -euo pipefail

: "${SATEHAZE1K_ROOT:?Set SATEHAZE1K_ROOT to the persistent SateHaze1k dataset root}"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
run_root="runs/gate2_students_v2"
mkdir -p "$run_root/protocol" "$run_root/calibration"

if [[ ! -s "$run_root/protocol/leavethick_proxy_manifest.json" ]]; then
  python scripts/prepare_gate2_proxy_split.py \
    --root "$SATEHAZE1K_ROOT" \
    --manifest split_manifest_seed42.json \
    --output "$run_root/protocol/leavethick_proxy_manifest.json"
fi
if [[ ! -s "$run_root/calibration/fusion_calibrated.pt" ]]; then
  python scripts/calibrate_gate2_fusion.py \
    --config configs/gate2_v2/calibration.yaml \
    --output "$run_root/calibration"
fi
if [[ ! -s "$run_root/calibration/fusion_test_diagnostics.json" ]]; then
  python scripts/evaluate_gate2_fusion.py \
    --config configs/gate2_v2/calibration.yaml \
    --initial-checkpoint "$run_root/calibration/fusion_initial.pt" \
    --final-checkpoint "$run_root/calibration/fusion_calibrated.pt" \
    --output "$run_root/calibration/fusion_test_diagnostics.json"
fi

mkdir -p "$run_root/runtime_configs"
for name in S0_baseline S1_clean_only S2_dehaze_only S3_dual_uniform S4_dual_pphd G1_dual_uniform_no_thick G2_dual_pphd_no_thick; do
  runtime_config="$run_root/runtime_configs/${name}.yaml"
  python scripts/resolve_gate2_config.py \
    --config "configs/gate2_v2/${name}.yaml" \
    --output "$runtime_config"
  python -m pphd.engine.trainer --config "$runtime_config"
done

python scripts/evaluate_gate2_students_v2.py \
  --include-pressure-tests \
  --configs configs/gate2_v2/S0_baseline.yaml \
    configs/gate2_v2/S1_clean_only.yaml \
    configs/gate2_v2/S2_dehaze_only.yaml \
    configs/gate2_v2/S3_dual_uniform.yaml \
    configs/gate2_v2/S4_dual_pphd.yaml \
    configs/gate2_v2/G1_dual_uniform_no_thick.yaml \
    configs/gate2_v2/G2_dual_pphd_no_thick.yaml \
  --output "$run_root/test_metrics_best_last.json"

python -m pphd.engine.export \
  --checkpoint "$run_root/S4_dual_pphd/checkpoints/best.pt" \
  --output "$run_root/export/S4_dual_pphd.ts" \
  --report "$run_root/export/export_report.json"
python scripts/write_gate2_report.py \
  --run-root "$run_root" \
  --data-root "$SATEHAZE1K_ROOT" \
  --output-json reports/gate2_students_v2_2026-12-02.json \
  --output-md reports/gate2_students_v2_2026-12-02.md
