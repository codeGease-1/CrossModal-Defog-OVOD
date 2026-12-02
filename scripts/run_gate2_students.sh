#!/usr/bin/env bash
set -euo pipefail

if [[ ! -v SATEHAZE1K_ROOT ]]; then
  echo "Set SATEHAZE1K_ROOT to the dataset root before running Gate 2." >&2
  exit 2
fi
if [[ ! -v PPHD_TEACHER_CHECKPOINT ]]; then
  echo "Set PPHD_TEACHER_CHECKPOINT to the Gate 1 checkpoint." >&2
  exit 2
fi

for config in configs/students/S{0,1,2,3,4,5}_*.yaml; do
  python -m pphd.engine.trainer --config "$config"
done
