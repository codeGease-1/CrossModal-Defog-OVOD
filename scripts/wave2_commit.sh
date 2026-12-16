#!/usr/bin/env bash
set -euo pipefail
test "$(git branch --show-current)" = v2-pphd-clean
git diff --cached --quiet
sha256sum -c runs/wave2_final/plan.sha256
if [[ $1 == tier1 ]]; then
    test "$(git rev-parse HEAD)" = bbc5a8b9201dad4c1b7487d3b659b6202b05c74c
    files=(scripts/wave2{,_train,_report}.py scripts/wave2_{queue,commit,finish}.sh reports/wave2_preregistration.md
           reports/wave2_tier1_checkpoint.{md,json} reports/wave2_tier1_images.csv
           configs/wave2_final/sate_{S0_hold80,E0_u80,E1_u80,E_lupi,E_lupi_zero,S0_hold80_ov118}_{123,2026}.yaml)
    msg='Wave 2 checkpoint: preregistration and 12 paired SateHaze1k student runs'
    dest=checkpoint
elif [[ $1 == final ]]; then
    test "$(git rev-parse HEAD)" = "$(cat runs/wave2_final/checkpoint.commit)"
    files=(scripts/wave2_{detection,tables}.py reports/wave2_final_3seed_and_closure.{md,json}
           reports/wave2_tier2_images.csv configs/wave2_final/sate_{GridDehazeNet,GridDehazeNet_ov118}_{123,2026}.yaml
           configs/wave2_final/rrshid_{E0_u80,E1_u80}_{123,2026}.yaml)
    msg='Wave 2 closure: paired scene exposure, RRSHID transfer and gated detection results'
    dest=final
else
    exit 2
fi
git add -- "${files[@]}"
git diff --cached --check
test "$(git diff --cached --name-only|wc -l)" -eq "${#files[@]}"
git commit -m "$msg"
git rev-parse HEAD >"runs/wave2_final/$dest.commit"
