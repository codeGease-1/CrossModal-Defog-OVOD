# RICE1 zero-tuning generalization report

Protocol: 360 train / 40 val / 100 sealed test, seed 42. The sealed test was read only after all training runs finished. RICE2 was structurally verified and not trained.

## Dataset and manifest

- RICE1 pairs: 500. RICE2 pairs: 736. RICE2 mask files were ignored.
- Manifest: /root/gpufree-share/datasets/RICE/rice1_split_manifest_seed42.json
- Manifest file SHA256: cc3f46e78cd3259bc7ed484849993648b2b17f8732346b92cab521e36cad9fb2
- Manifest internal canonical SHA: 0d9801f45def70ddffddc976164a37d2fe6b93da3ef993a531dd0e05cea3e147
- Archive SHA256: 014b3d6e9d8c0770327ffc0a0b64e9d83c15be8c66252afc111ae51d63448fb7d

## Fusion H diagnostics

- Sealed-test H mean/P10/P50/P90: 0.3482 / 0.2235 / 0.3482 / 0.4648.
- Fusion hash before calibration: 8f296cdcf64f427e8643f0cd6626bdcd26a42629edf49fd018a5b19e52b951fd.
- Fusion hash after calibration: ef67e7f3b5225f25d86a9ea84366164137f5af54a857366a42a6ad2b6351e9e1.
- Prior means DCP / contrast / color: 0.3934 / 0.4119 / 0.5750.
- Mean fusion weights: 0.2601 / 0.4451 / 0.2948. Per-pixel weights remain in [0.15, 0.70].

## Teacher sealed-test metrics

| model | best PSNR | best SSIM | last PSNR | last SSIM |
|---|---:|---:|---:|---:|
| T_priv_v3 | 31.2576 | 0.931023 | 30.7265 | 0.929386 |
| T_rgb | 31.0029 | 0.930670 | 30.0513 | 0.927353 |

T_priv_v3 - T_rgb best delta: +0.2547 dB, SSIM +0.000353.

## Student sealed-test metrics

| model | best PSNR | best SSIM | last PSNR | last SSIM |
|---|---:|---:|---:|---:|
| S0_baseline | 30.1710 | 0.909234 | 30.2410 | 0.908185 |
| E0_rgb_distill_ctrl | 30.4486 | 0.894591 | 30.2676 | 0.893587 |
| E1_priv_uniform | 30.6571 | 0.911003 | 30.6571 | 0.911003 |
| E2_priv_freq_H | 30.8152 | 0.911448 | 30.4420 | 0.909766 |

- E1 - E0 best delta: +0.2084 dB, SSIM +0.016413.
- E2 - E1 best delta: +0.1581 dB, SSIM +0.000445.
- E2 - S0 best delta: +0.6442 dB, SSIM +0.002214.

## Training resources

| model | best epoch | elapsed seconds | peak allocated MiB | best-last PSNR |
|---|---:|---:|---:|---:|
| T_rgb | recorded in checkpoint | 816.0 | 4140.1 | +0.9516 |
| T_priv_v3 | recorded in checkpoint | 694.5 | 4142.4 | +0.5311 |
| S0_baseline | 99 | recorded in log | recorded in log | -0.0699 |
| E0_rgb_distill_ctrl | 99 | recorded in log | recorded in log | +0.1810 |
| E1_priv_uniform | recorded in checkpoint | recorded in log | recorded in log | +0.0000 |
| E2_priv_freq_H | recorded in checkpoint | recorded in log | recorded in log | +0.3732 |

All runs used CUDA, 100 epochs, learning rate 2e-4, and best selection on the 40-image validation split.

## Export

E2 parameter count: 1,511,814. TorchScript maximum absolute error is 0 on 256x256 and 128x192. RTX 4090 average latency is about 22.70 ms. Report: runs/rice1_zero_tuning/export/E2_priv_freq_H_export.json.

## Tracked source and reports

pphd/data/rice.py, pphd/data/__init__.py, pphd/engine/trainer.py, scripts/prepare_rice1_split.py, scripts/calibrate_gate2_fusion.py, scripts/evaluate_rice1_zero_tuning.py, configs/rice1_zero_tuning/, reports/rice1_zero_tuning_2026-12-04.md and .json.

Datasets, checkpoints, archive, and TorchScript remain on the persistent volume and are excluded from Git.
