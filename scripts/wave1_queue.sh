#!/usr/bin/env bash
# Run from the cloud repository root with the detector dependencies on PYTHONPATH.
set -eu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true YOLO_CONFIG_DIR=/tmp/wave1/settings
mkdir -p runs/wave1 configs/wave1 /tmp/wave1
satellite() {
    python -u -m scripts.wave1_overlap
    for arm in E_lupi_zero E0_w48 E_lupi_w48; do
        python -u -m scripts.wave1 "$arm"
    done
    extra=$(python -c 'from scripts.wave1 import *; print(int(read(RUN/ZERO/"evaluation.json")["metrics"]["sate"]["last"]["Overall"]["psnr"] >= REFERENCE["E0_u80"]["test"]["last"]["metrics"]["Overall"]["psnr"] + 0.30))')
    if [ "$extra" = 1 ]; then python -u -m scripts.wave1 E_lupi_zero_w48; fi
    for arm in S0_hold80_ov118 GridDehazeNet_ov118 DehazeFormer-S_ov118; do
        python -u -m scripts.wave1 "$arm"
    done
}
if [ "${1:-all}" = all ]; then
    CUDA_VISIBLE_DEVICES="" python -m pytest tests -q -p no:cacheprovider > runs/wave1/unit.log
    python -u -m scripts.wave1_clear stage
    satellite
fi
test -f runs/wave1/DehazeFormer-S_ov118/evaluation.json
python -u -m scripts.wave1_clear train
python -u -m scripts.wave1_dev
python -u -m scripts.wave1_report
