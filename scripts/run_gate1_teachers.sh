#!/usr/bin/env bash
set -euo pipefail

if [[ ! -v SATEHAZE1K_ROOT ]]; then
  echo "Set SATEHAZE1K_ROOT to the dataset root before running Gate 1." >&2
  exit 2
fi

python -m pphd.engine.trainer --config configs/gate1_teachers.yaml
