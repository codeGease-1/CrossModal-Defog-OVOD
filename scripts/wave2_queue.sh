#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
out=runs/wave2_final
exec 9>"$out/queue.lock"
flock -n 9
sha256sum -c "$out/plan.sha256"
test "$(find "$out" -mindepth 2 -name evaluation.json -path '*_42/*'|wc -l)" = 10
arm() {
    name="$1"_"$2"_"$3"
    echo "$(date -Is) $name"
    python -u -m scripts.wave2 "$@" >>"$out/$name.log" 2>&1
}
for seed in 123 2026; do
    for model in S0_hold80 E0_u80 E1_u80 E_lupi E_lupi_zero S0_hold80_ov118; do
        arm sate "$model" "$seed"
    done
done
if [ ! -f "$out/checkpoint.commit" ]; then
    python -m scripts.wave2_report tier1
    bash scripts/wave2_commit.sh tier1
fi
for seed in 123 2026; do
    for model in GridDehazeNet GridDehazeNet_ov118; do arm sate "$model" "$seed"; done
done
for seed in 123 2026; do
    for model in E0_u80 E1_u80; do arm rrshid "$model" "$seed"; done
done
echo "$(date -Is) detection"
source runs/wave1/env.sh
python -u -m scripts.wave2_detection >>"$out/detection.log" 2>&1
python -m scripts.wave2_report final
echo "$(date -Is) ready"
