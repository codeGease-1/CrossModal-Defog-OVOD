#!/usr/bin/env bash
set -euo pipefail

if [[ ! -v SATEHAZE1K_ROOT || ! -d "$SATEHAZE1K_ROOT" ]]; then
  echo "Set SATEHAZE1K_ROOT to the persistent SateHaze1k dataset root." >&2
  exit 2
fi

output_dir="runs/gate1_teachers_v2"
if [[ -e "$output_dir/metrics.jsonl" || -e "$output_dir/checkpoints" || -e "$output_dir/initial_fusion.pt" ]]; then
  echo "Refusing to overwrite existing Gate 1 v2 outputs in $output_dir." >&2
  exit 3
fi

mkdir -p "$output_dir"
date --iso-8601=seconds > "$output_dir/started_at.txt"
set +e
python -u -m pphd.engine.trainer --config configs/gate1_teachers_v2.yaml
status=$?
set -e
date --iso-8601=seconds > "$output_dir/finished_at.txt"
printf '%s\n' "$status" > "$output_dir/exit_code.txt"
exit "$status"
