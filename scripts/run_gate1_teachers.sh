#!/usr/bin/env bash
set -uo pipefail

if [[ ! -v SATEHAZE1K_ROOT || ! -d "$SATEHAZE1K_ROOT" ]]; then
  echo "Set SATEHAZE1K_ROOT to the dataset root before running Gate 1." >&2
  exit 2
fi

output_dir="runs/gate1_teachers"
mkdir -p "$output_dir"
date --iso-8601=seconds > "$output_dir/started_at.txt"
rm -f "$output_dir/finished_at.txt" "$output_dir/exit_code.txt"

set +e
python -u -m pphd.engine.trainer --config configs/gate1_teachers.yaml
status=$?
set -e

date --iso-8601=seconds > "$output_dir/finished_at.txt"
printf '%s\n' "$status" > "$output_dir/exit_code.txt"
exit "$status"
