# PPHD Gate 2 v2 report

The official test set had already been exposed during Gate 1. These scores are development-reference results, not a fresh confirmation set.

## Student test metrics

| Experiment | Checkpoint | Thin P/S | Moderate P/S | Thick P/S | Overall P/S |
| --- | --- | --- | --- | --- | --- |
| S0_baseline | best | 21.6845 / 0.83055 | 25.0926 / 0.91401 | 19.7182 / 0.71654 | 22.1651 / 0.82036 |
| S0_baseline | last | 21.6845 / 0.83055 | 25.0926 / 0.91401 | 19.7182 / 0.71654 | 22.1651 / 0.82036 |
| S1_clean_only | best | 22.3141 / 0.83383 | 25.4096 / 0.91345 | 19.9213 / 0.71836 | 22.5483 / 0.82188 |
| S1_clean_only | last | 21.5787 / 0.82908 | 25.0270 / 0.91104 | 18.9871 / 0.70937 | 21.8643 / 0.81650 |
| S2_dehaze_only | best | 23.8132 / 0.84263 | 25.9230 / 0.91749 | 21.3654 / 0.73314 | 23.7005 / 0.83109 |
| S2_dehaze_only | last | 22.5577 / 0.83619 | 26.4602 / 0.91741 | 20.3407 / 0.72756 | 23.1195 / 0.82706 |
| S3_dual_uniform | best | 23.0826 / 0.83859 | 26.4564 / 0.91793 | 20.6040 / 0.72695 | 23.3810 / 0.82782 |
| S3_dual_uniform | last | 22.8695 / 0.83687 | 26.2918 / 0.91765 | 20.4870 / 0.72314 | 23.2161 / 0.82589 |
| S4_dual_pphd | best | 23.1383 / 0.83873 | 26.2372 / 0.91833 | 20.8160 / 0.72843 | 23.3972 / 0.82850 |
| S4_dual_pphd | last | 22.9801 / 0.83724 | 26.1913 / 0.91751 | 20.5728 / 0.72363 | 23.2481 / 0.82612 |

## Net gains

| Difference | Checkpoint | Subset | PSNR dB | SSIM |
| --- | --- | --- | --- | --- |
| S4 - S0 | best | Thin | +1.4538 | +0.00818 |
| S4 - S0 | best | Moderate | +1.1446 | +0.00433 |
| S4 - S0 | best | Thick | +1.0978 | +0.01189 |
| S4 - S0 | best | Overall | +1.2321 | +0.00813 |
| S4 - S3 | best | Thin | +0.0557 | +0.00014 |
| S4 - S3 | best | Moderate | -0.2193 | +0.00040 |
| S4 - S3 | best | Thick | +0.2120 | +0.00148 |
| S4 - S3 | best | Overall | +0.0161 | +0.00067 |
| S4 - S0 | last | Thin | +1.2957 | +0.00669 |
| S4 - S0 | last | Moderate | +1.0986 | +0.00350 |
| S4 - S0 | last | Thick | +0.8546 | +0.00709 |
| S4 - S0 | last | Overall | +1.0830 | +0.00576 |
| S4 - S3 | last | Thin | +0.1106 | +0.00037 |
| S4 - S3 | last | Moderate | -0.1006 | -0.00014 |
| S4 - S3 | last | Thick | +0.0858 | +0.00049 |
| S4 - S3 | last | Overall | +0.0320 | +0.00024 |

## Leave-Thick-Out proxy comparison

Training images have no official severity labels. The two pressure runs train on the lower two-thirds of the 810-image train split ranked by the mean paired low-frequency residual. This is a deterministic training-only proxy, not a labeled Thin+Moderate split.

| Run | Checkpoint | Thick PSNR dB | Thick SSIM |
| --- | --- | --- | --- |
| G1_dual_uniform_no_thick | best | 20.1322 | 0.71050 |
| G2_dual_pphd_no_thick | best | 20.1291 | 0.71115 |
| G2 - G1 | best | -0.0031 | +0.00066 |
| G1_dual_uniform_no_thick | last | 19.7346 | 0.71228 |
| G2_dual_pphd_no_thick | last | 19.3205 | 0.70837 |
| G2 - G1 | last | -0.4141 | -0.00391 |

## Calibrated H and prior weights

| Fusion | Test subset | H mean | P10 | P50 | P90 | Mean weights DCP / contrast / color |
| --- | --- | --- | --- | --- | --- | --- |
| random_initialization | Thin | 0.4483 | 0.3301 | 0.4395 | 0.5731 | 0.3333, 0.3333, 0.3333 |
| random_initialization | Moderate | 0.4635 | 0.3408 | 0.4626 | 0.5851 | 0.3333, 0.3333, 0.3333 |
| random_initialization | Thick | 0.6332 | 0.5106 | 0.6380 | 0.7493 | 0.3333, 0.3333, 0.3333 |
| calibrated | Thin | 0.4000 | 0.2617 | 0.3910 | 0.5383 | 0.1505, 0.6032, 0.2464 |
| calibrated | Moderate | 0.4305 | 0.3145 | 0.4339 | 0.5368 | 0.1511, 0.5092, 0.3397 |
| calibrated | Thick | 0.5749 | 0.4485 | 0.5842 | 0.6779 | 0.1502, 0.4017, 0.4481 |

Calibration used 810 train pairs for 15 epochs and 1530 steps. Smooth-L1 fell from 0.04386 to 0.03315. The parameter-state L2 change was 6.93861.

The learned H means satisfy Thin < Moderate < Thick. Per-pixel prior weights remain in [0.15, 0.70] and sum to one by construction. The test-set summaries are reported only as development diagnostics because this set was previously exposed.

## Parameter counts

| Model | Parameters |
| --- | --- |
| PureRGBStudent | 1,511,814 |
| JointThreePriorFusion | 2,459 |
| T_priv | 3,375,795 |
| T_clean | 3,369,219 |
| T_rgb | 3,375,795 |
| T_gray | 3,375,795 |

## Runtime and checkpoints

| Run | Epochs | Best validation epoch | Elapsed minutes | Peak allocated MiB | Best validation PSNR |
| --- | --- | --- | --- | --- | --- |
| S0_baseline | 100 | 99 | 25.3 | 5477.8 | 23.6116 |
| S1_clean_only | 100 | 97 | 20.4 | 5843.7 | 23.7122 |
| S2_dehaze_only | 100 | 90 | 25.9 | 5855.5 | 24.6765 |
| S3_dual_uniform | 100 | 97 | 26.7 | 6221.9 | 24.6484 |
| S4_dual_pphd | 100 | 98 | 32.6 | 6221.9 | 24.6856 |
| G1_dual_uniform_no_thick | 100 | 98 | 20.8 | 6221.9 | 23.7599 |
| G2_dual_pphd_no_thick | 100 | 98 | 21.5 | 6221.9 | 23.7351 |

Best and last checkpoint paths and SHA256 values are recorded in the JSON report. T_gray, T_clean, and T_rgb Gate 1 best checkpoint hashes are included there. No Gate 1 checkpoint was modified.

## S4 deployment export

TorchScript path: `runs/gate2_students_v2/export/S4_dual_pphd.ts`. Parameters: 1,511,814. Maximum eager/export errors: {"128x192": 0.0, "256x256": 0.0}. RTX 4090 mean latency at 256×256: 2.4508 ms.
