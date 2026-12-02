# Gate 1 v2 teacher evaluation

Date: 2026-12-02
Branch: v2-pphd-clean
Source HEAD: 3d20c240210e1d0776c755a9e62e717dd1d92046

## Evaluation protocol

- Gate 1 exited successfully with code 0. The log contains 100 records for epochs 0 through 99. No Gate 1 process remained at audit.
- Best checkpoints were selected on the internal 90-image validation split. The test loader found 45 Thin, 45 Moderate, and 45 Thick pairs.
- The official test set was exposed in prior work. These results are a development reference.
- T_clean takes the clear target as input and reports self-reconstruction.
- No Gate 2 process or output directory was found. Gate 2 remains unstarted.

## Training summary

| Item | Value |
|---|---:|
| Training time from metrics | 3319.46 s (55.32 min) |
| Start/finish wall time | 3364.00 s |
| Peak allocated GPU memory | 8144.50 MiB |
| Peak reserved GPU memory | 8364.00 MiB |
| T_priv best / last epoch | 98 / 99 |
| T_rgb best / last epoch | 98 / 99 |
| T_gray best / last epoch | 96 / 99 |
| T_clean best / last epoch | 98 / 99 |

## PSNR and SSIM

Overall is the macro average of the three equally sized tiers. PSNR is in dB.

| Teacher | Checkpoint | Thin PSNR | Thin SSIM | Moderate PSNR | Moderate SSIM | Thick PSNR | Thick SSIM | Overall PSNR | Overall SSIM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T_priv | best | 23.6185 | 0.84596 | 25.9874 | 0.91151 | 21.4257 | 0.74519 | 23.6772 | 0.83422 |
| T_priv | last | 23.5967 | 0.84597 | 25.9546 | 0.91135 | 21.4153 | 0.74545 | 23.6556 | 0.83426 |
| T_rgb | best | 23.7987 | 0.84668 | 26.2024 | 0.91570 | 21.5146 | 0.74566 | 23.8386 | 0.83601 |
| T_rgb | last | 23.7197 | 0.84636 | 26.1556 | 0.91544 | 21.4744 | 0.74557 | 23.7832 | 0.83579 |
| T_gray | best | 24.0572 | 0.84873 | 26.4756 | 0.91420 | 21.4908 | 0.74737 | 24.0079 | 0.83677 |
| T_gray | last | 22.6331 | 0.84334 | 25.5951 | 0.90644 | 20.9587 | 0.74614 | 23.0623 | 0.83198 |
| T_clean | best | 36.4562 | 0.98446 | 37.7206 | 0.98632 | 36.3989 | 0.98429 | 36.8586 | 0.98503 |
| T_clean | last | 35.8765 | 0.98464 | 36.9685 | 0.98640 | 35.7961 | 0.98450 | 36.2137 | 0.98518 |

## T_priv minus control

Each value is T_priv minus the control at the same checkpoint selection.

| Checkpoint | Control | Tier | Delta PSNR | Delta SSIM |
|---|---|---|---:|---:|
| best | T_rgb | Thin | -0.1801 | -0.00072 |
| best | T_rgb | Moderate | -0.2150 | -0.00419 |
| best | T_rgb | Thick | -0.0889 | -0.00047 |
| best | T_rgb | Overall | -0.1614 | -0.00179 |
| best | T_gray | Thin | -0.4387 | -0.00277 |
| best | T_gray | Moderate | -0.4881 | -0.00269 |
| best | T_gray | Thick | -0.0651 | -0.00217 |
| best | T_gray | Overall | -0.3307 | -0.00254 |
| last | T_rgb | Thin | -0.1230 | -0.00038 |
| last | T_rgb | Moderate | -0.2009 | -0.00408 |
| last | T_rgb | Thick | -0.0590 | -0.00012 |
| last | T_rgb | Overall | -0.1276 | -0.00153 |
| last | T_gray | Thin | +0.9636 | +0.00263 |
| last | T_gray | Moderate | +0.3595 | +0.00491 |
| last | T_gray | Thick | +0.4566 | -0.00070 |
| last | T_gray | Overall | +0.5933 | +0.00228 |

## T_priv H distribution and fusion weights

H quantiles use a 4096-bin histogram over test pixels. Best and last distributions are effectively identical.

| Checkpoint | Tier | Mean | P05 | P25 | P50 | P75 | P95 | DCP weight | Contrast weight | Color weight |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| best | Thin | 0.443766 | 0.205688 | 0.353149 | 0.450562 | 0.536987 | 0.664185 | 0.99996735 | 0.00003152 | 0.00000114 |
| best | Moderate | 0.425784 | 0.169556 | 0.305298 | 0.423462 | 0.537720 | 0.702759 | 0.99993470 | 0.00006210 | 0.00000321 |
| best | Thick | 0.704058 | 0.495483 | 0.629028 | 0.714722 | 0.792847 | 0.872437 | 0.99999097 | 0.00000882 | 0.00000024 |
| last | Thin | 0.443766 | 0.205688 | 0.353149 | 0.450562 | 0.536987 | 0.664185 | 0.99996734 | 0.00003152 | 0.00000114 |
| last | Moderate | 0.425784 | 0.169556 | 0.305298 | 0.423462 | 0.537720 | 0.702759 | 0.99993469 | 0.00006211 | 0.00000321 |
| last | Thick | 0.704058 | 0.495483 | 0.629028 | 0.714722 | 0.792847 | 0.872437 | 0.99999096 | 0.00000882 | 0.00000024 |

Strict Thin < Moderate < Thick ordering fails. Thin H mean (0.443766) exceeds Moderate (0.425784) by 0.017982. H no longer clusters near 0.8. The learned fusion is degenerate, assigning over 99.99% of mean weight to DCP in every tier. All 8/8 fusion parameter tensors changed from initialization. Relative parameter L2 change is 0.955921 and maximum absolute change is 0.133699.

## Split manifest SHA256

Manifest: /root/gpufree-share/datasets/SateHaze1k/split_manifest_seed42.json

- Raw file SHA256: 04c1c5105c6ff926d9494c0fe256ef3f74e3a3ad8766cfa7c862faf003799879. This hashes the formatted JSON bytes including the final newline.
- Internal manifest_sha256: 4ed0fd03f6478206e5f2a3d253b74707deca46d2fa51bb2872c3f5dc951a1dc5. This hashes the payload with that field removed after JSON serialization using sorted keys and compact separators.

Counts: 810 train, 90 validation, 45 test pairs per severity tier.

## Checkpoint hashes

Full checkpoint paths, SHA256 values, validation PSNRs, H extrema, and histogram details are in the machine-readable JSON report alongside this file.

JSON report: reports/gate1_teachers_v2_2026-12-02.json
