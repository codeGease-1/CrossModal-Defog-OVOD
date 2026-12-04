# Gate 2 v3 student ablation report

Date 2026-12-04

## Protocol

- Three pure RGB students were trained for 100 epochs with seed 42 and the shared 810/90 manifest split.
- Frozen teachers were `T_priv_v3 best` and `T_rgb v1 best`. No teacher was retrained and the prior fusion was not recalibrated.
- All training commands used `PYTHONPATH=.`. Gate 2 v3 outputs are isolated under `runs/gate2_students_v3`.

## Test metrics

| Experiment | Checkpoint | Thin PSNR / SSIM | Moderate PSNR / SSIM | Thick PSNR / SSIM | Overall PSNR / SSIM |
|---|---|---:|---:|---:|---:|
| S0_baseline | best | 21.6845 / 0.83055 | 25.0926 / 0.91401 | 19.7182 / 0.71654 | 22.1651 / 0.82036 |
| S0_baseline | last | 21.6845 / 0.83055 | 25.0926 / 0.91401 | 19.7182 / 0.71654 | 22.1651 / 0.82036 |
| E0_rgb_distill_ctrl | best | 23.7073 / 0.84530 | 25.7392 / 0.91684 | 21.5716 / 0.74070 | 23.6727 / 0.83428 |
| E0_rgb_distill_ctrl | last | 22.6987 / 0.83844 | 25.6891 / 0.91350 | 20.7788 / 0.73143 | 23.0555 / 0.82779 |
| E1_priv_uniform | best | 24.2216 / 0.84626 | 25.6297 / 0.91648 | 21.7770 / 0.73922 | 23.8761 / 0.83399 |
| E1_priv_uniform | last | 22.6156 / 0.83769 | 25.6512 / 0.91292 | 20.4309 / 0.72972 | 22.8992 / 0.82677 |
| E2_priv_freq_H | best | 24.2049 / 0.84566 | 26.0158 / 0.91819 | 21.5867 / 0.73559 | 23.9358 / 0.83315 |
| E2_priv_freq_H | last | 22.6929 / 0.83675 | 26.4616 / 0.91455 | 20.5866 / 0.72749 | 23.2470 / 0.82626 |

## Best-checkpoint PSNR gains

| Gain | Thin | Moderate | Thick | Overall |
|---|---:|---:|---:|---:|
| E1 - E0 | +0.5143 | -0.1094 | +0.2054 | +0.2034 |
| E2 - E1 | -0.0168 | +0.3861 | -0.1902 | +0.0597 |
| E2 - S0 | +2.5204 | +0.9232 | +1.8685 | +1.7707 |

## Training stability

| Experiment | Epochs | Time (s) | Peak allocated (MiB) | Peak reserved (MiB) | Best val PSNR | Last val PSNR | Best - Last |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0_rgb_distill_ctrl | 100 | 1241.56 | 5861.52 | 6284.00 | 24.7772 | 24.1806 | +0.5966 |
| E1_priv_uniform | 100 | 1569.34 | 5864.76 | 6340.00 | 24.7374 | 24.0119 | +0.7256 |
| E2_priv_freq_H | 100 | 1308.92 | 5864.76 | 6340.00 | 24.6714 | 23.8732 | +0.7982 |

## Frozen teacher verification

- `T_priv_v3` SHA256 matches `226ec281…`.
- `T_rgb v1` SHA256 matches `f6c92cb7…`.
- Embedded and calibrated fusion hashes match `1f99f1c45e11ec8ce719be06258ca4e7d0b1d222cc87d99cbaf3bed8c70b3130`.
- No training process remained after E2 completed.

## E2 deployment export

- TorchScript `runs/gate2_students_v3/export/E2_priv_freq_H.ts`
- Parameters `1,511,814`
- Eager/TorchScript max error 256x256 `0.0`
- Eager/TorchScript max error 128x192 `0.0`
- RTX 4090 latency `2.8520 ms` with 50 warmup and 200 synchronized measurements.
- 256x256 convolution MACs `4,740,786,176` (4.740786 GMACs)
- 256x256 convolution FLOPs `9.481572 GFLOPs`

## Checkpoint SHA256

| Experiment | Best | Last |
|---|---|---|
| E0_rgb_distill_ctrl | `e145661d7a5dc621ca4ee3768e97dc638a8a9c9683150e94b5bada45934068f7` | `65c570fd3d18253ee304ea28a8a22891f7468843175da9f11ca90c77c2bfa8c8` |
| E1_priv_uniform | `50966ac8692b2ff06b97d8392dffb50f37505a92905baecb83607592c1f28f6a` | `0f5c296467c02986895d7d3506b13dbbadcbc8a5a9954353f8aef03ab4159075` |
| E2_priv_freq_H | `dad3c1e8d2f69db280aa83e957b6a94cbcdbff568488cadff3d6ec903617d841` | `003e80cd2ec8349c4bf935e0917c41c1e3497f99abf2045cff2e58d2ac101a52` |
