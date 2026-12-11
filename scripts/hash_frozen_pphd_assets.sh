#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.
sha256sum \
  /root/gpufree-share/datasets/SateHaze1k/split_manifest_seed42.json \
  /root/gpufree-share/datasets/RICE/rice1_split_manifest_seed42.json \
  runs/gate1_tpriv_v3/checkpoints/best.pt runs/gate1_tpriv_v3/checkpoints/last.pt \
  runs/gate1_teachers/checkpoints/T_rgb/best.pt runs/gate1_teachers/checkpoints/T_rgb/last.pt \
  runs/gate1_teachers/checkpoints/T_gray/best.pt runs/gate1_teachers/checkpoints/T_gray/last.pt \
  runs/gate1_teachers/checkpoints/T_clean/best.pt runs/gate1_teachers/checkpoints/T_clean/last.pt \
  runs/gate2_students_v2/calibration/fusion_calibrated.pt \
  runs/gate2_students_v2/S0_baseline/checkpoints/best.pt runs/gate2_students_v2/S0_baseline/checkpoints/last.pt \
  runs/gate2_students_v3/E0_rgb_distill_ctrl/checkpoints/best.pt runs/gate2_students_v3/E0_rgb_distill_ctrl/checkpoints/last.pt \
  runs/gate2_students_v3/E1_priv_uniform/checkpoints/best.pt runs/gate2_students_v3/E1_priv_uniform/checkpoints/last.pt \
  runs/gate2_students_v3/E2_priv_freq_H/checkpoints/best.pt runs/gate2_students_v3/E2_priv_freq_H/checkpoints/last.pt \
  runs/gate2_students_v3/export/E2_priv_freq_H.ts \
  runs/rice1_zero_tuning/calibration/fusion_calibrated.pt \
  runs/rice1_zero_tuning/teachers/T_priv_v3/checkpoints/best.pt runs/rice1_zero_tuning/teachers/T_priv_v3/checkpoints/last.pt \
  runs/rice1_zero_tuning/teachers/T_rgb/checkpoints/best.pt runs/rice1_zero_tuning/teachers/T_rgb/checkpoints/last.pt \
  runs/rice1_zero_tuning/students/S0_baseline/checkpoints/best.pt runs/rice1_zero_tuning/students/S0_baseline/checkpoints/last.pt \
  runs/rice1_zero_tuning/students/E0_rgb_distill_ctrl/checkpoints/best.pt runs/rice1_zero_tuning/students/E0_rgb_distill_ctrl/checkpoints/last.pt \
  runs/rice1_zero_tuning/students/E1_priv_uniform/checkpoints/best.pt runs/rice1_zero_tuning/students/E1_priv_uniform/checkpoints/last.pt \
  runs/rice1_zero_tuning/students/E2_priv_freq_H/checkpoints/best.pt runs/rice1_zero_tuning/students/E2_priv_freq_H/checkpoints/last.pt \
  runs/rice1_zero_tuning/export/E2_priv_freq_H.ts
