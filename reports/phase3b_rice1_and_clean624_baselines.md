# Phase 3B locked RICE1 and clean624 external baselines

RICE1 uses the frozen 360/40/100 manifest. SateHaze1k uses the clean624 624/158/135 manifest. All Train/Val jobs used byte-verified local reads. RICE1 students and teachers use seed 42, 256 crops and 100 AdamW Cosine epochs from 2e-4 to 1e-6. Train-only H calibration follows the archived 15-epoch AdamW LR 1e-3 recipe.

## Rice1 frozen H

| Split | Count | H | DCP | Contrast | RGB color difference |
|---|---:|---:|---:|---:|---:|
| train | 360 | 0.3612 | 0.2599 | 0.3722 | 0.3678 |
| val | 40 | 0.3731 | 0.2687 | 0.3711 | 0.3603 |
| test | 100 | 0.3482 | 0.2601 | 0.4451 | 0.2948 |

## RICE1 locked Test

| Arm | Last PSNR / SSIM | Best PSNR / SSIM | Best epoch | Val last-five PSNR range | Training wall |
|---|---:|---:|---:|---:|---:|
| T_rgb | 31.4783 / 0.9267 | 31.4678 / 0.9264 | 93 | 0.0820 | 00:14:48 |
| T_priv | 31.5188 / 0.9261 | 31.4999 / 0.9258 | 93 | 0.0576 | 00:14:01 |
| S0 | 29.9194 / 0.8920 | 29.8962 / 0.8914 | 88 | 0.0524 | 00:08:13 |
| E0 | 29.9122 / 0.8792 | 29.9168 / 0.8790 | 93 | 0.0392 | 00:13:05 |
| E1 | 29.9028 / 0.8784 | 29.9270 / 0.8781 | 93 | 0.0332 | 00:16:28 |
| E2 | 30.0427 / 0.8801 | 30.0784 / 0.8798 | 93 | 0.0446 | 00:13:22 |
| E2_LL_J | 29.9864 / 0.8787 | 30.0212 / 0.8785 | 93 | 0.0302 | 00:13:10 |

Last SSIM along S0, E0, E1 and E2_LL_J is 0.8920 -> 0.8792 -> 0.8784 -> 0.8787.

Best SSIM along S0, E0, E1 and E2_LL_J is 0.8914 -> 0.8790 -> 0.8781 -> 0.8785.

## Archived RICE1 external references

The four archived per-image Test lists match membership in the locked manifest. Training configuration and the matrix runner point to the same dataset-root manifest. Individual archived optimizer logs omit a training manifest digest. Archives use constant LR and the recorded optimization recipes.

| Model | Last PSNR / SSIM | Best PSNR / SSIM | Best epoch | Training AMP |
|---|---:|---:|---:|---:|
| AOD-Net | 24.0835 / 0.8473 | 24.0077 / 0.8451 | 99 | none |
| GridDehazeNet | 29.4730 / 0.9280 | 29.8417 / 0.9263 | 96 | none |
| FFA-Net | 30.4996 / 0.9361 | 31.3842 / 0.9384 | 94 | bf16 |
| DehazeFormer-S | 31.0247 / 0.9255 | 32.2185 / 0.9278 | 85 | none |

## clean624 Last

| Arm | Thin | Moderate | Thick | Overall | Best epoch / training wall |
|---|---:|---:|---:|---:|---:|
| AOD-Net | 18.7294 / 0.7865 | 19.3418 / 0.8712 | 15.6610 / 0.6540 | 17.9107 / 0.7706 | 92 / 00:05:29 |
| GridDehazeNet | 23.0414 / 0.8419 | 24.6404 / 0.8994 | 20.1307 / 0.7298 | 22.6042 / 0.8237 | 94 / 00:21:28 |
| FFA-Net | 23.2569 / 0.8460 | 24.4060 / 0.8973 | 20.6410 / 0.7389 | 22.7680 / 0.8274 | 88 / 01:31:20 |
| DehazeFormer-S | 25.3238 / 0.8515 | 26.0801 / 0.9200 | 22.3602 / 0.7476 | 24.5881 / 0.8397 | 89 / 00:43:32 |
| S0 (3 seeds) | 19.3778 +/- 0.0719 / 0.8094 +/- 0.0008 | 23.4839 +/- 0.1699 / 0.9059 +/- 0.0025 | 17.0381 +/- 0.5039 / 0.6803 +/- 0.0077 | 19.9666 +/- 0.1050 / 0.7986 +/- 0.0017 | - |
| E0 (3 seeds) | 21.0668 +/- 0.1198 / 0.8233 +/- 0.0009 | 24.9550 +/- 0.0387 / 0.9143 +/- 0.0003 | 19.3767 +/- 0.1640 / 0.7115 +/- 0.0028 | 21.7995 +/- 0.0862 / 0.8164 +/- 0.0011 | - |
| E1 (3 seeds) | 21.1010 +/- 0.1338 / 0.8240 +/- 0.0012 | 25.1733 +/- 0.4249 / 0.9137 +/- 0.0009 | 19.6696 +/- 0.0262 / 0.7153 +/- 0.0011 | 21.9813 +/- 0.1840 / 0.8177 +/- 0.0007 | - |
| E2_LL_J (3 seeds) | 21.1574 +/- 0.1334 / 0.8248 +/- 0.0014 | 25.1339 +/- 0.1141 / 0.9146 +/- 0.0007 | 19.7548 +/- 0.1455 / 0.7169 +/- 0.0011 | 22.0154 +/- 0.0676 / 0.8188 +/- 0.0008 | - |

## clean624 Best

| Arm | Thin | Moderate | Thick | Overall | Best epoch / training wall |
|---|---:|---:|---:|---:|---:|
| AOD-Net | 19.1337 / 0.7907 | 19.9736 / 0.8776 | 15.7633 / 0.6550 | 18.2902 / 0.7744 | 92 / 00:05:29 |
| GridDehazeNet | 23.8522 / 0.8470 | 24.4101 / 0.8999 | 20.2838 / 0.7385 | 22.8487 / 0.8285 | 94 / 00:21:28 |
| FFA-Net | 22.2266 / 0.8410 | 25.3011 / 0.9065 | 20.0739 / 0.7387 | 22.5339 / 0.8287 | 88 / 01:31:20 |
| DehazeFormer-S | 25.0249 / 0.8499 | 25.9267 / 0.9179 | 22.4448 / 0.7465 | 24.4655 / 0.8381 | 89 / 00:43:32 |
| S0 (3 seeds) | 18.6814 +/- 0.1384 / 0.8021 +/- 0.0028 | 23.0313 +/- 0.3144 / 0.9025 +/- 0.0038 | 16.6717 +/- 0.2135 / 0.6747 +/- 0.0044 | 19.4615 +/- 0.0924 / 0.7931 +/- 0.0023 | - |
| E0 (3 seeds) | 20.3943 +/- 0.5821 / 0.8183 +/- 0.0043 | 24.5880 +/- 0.4869 / 0.9124 +/- 0.0022 | 18.8861 +/- 0.4062 / 0.7063 +/- 0.0046 | 21.2895 +/- 0.4640 / 0.8123 +/- 0.0031 | - |
| E1 (3 seeds) | 20.5937 +/- 0.4604 / 0.8203 +/- 0.0036 | 24.9531 +/- 0.6278 / 0.9130 +/- 0.0018 | 19.3264 +/- 0.3112 / 0.7121 +/- 0.0024 | 21.6244 +/- 0.4292 / 0.8151 +/- 0.0025 | - |
| E2_LL_J (3 seeds) | 20.6184 +/- 0.5081 / 0.8208 +/- 0.0043 | 24.9103 +/- 0.3268 / 0.9135 +/- 0.0008 | 19.3368 +/- 0.3415 / 0.7127 +/- 0.0041 | 21.6218 +/- 0.3342 / 0.8157 +/- 0.0027 | - |

The external reruns use one seed, archived constant AdamW LR 2e-4, weight decay 1e-4 and batch 8. FFA-Net uses BF16 with micro-batch 2 and effective batch 8. The other three train in FP32. Test uses FP32 and per-image means. PPHD rows report three-seed means and sample standard deviations.

## RRSHID archive overlap

| Cross-split pair | Compared | Exact decoded RGB | Translation matches | Unique images involved |
|---|---:|---:|---:|---|
| train--val | 751,828 | 0 | 1,091 | train 902 / val 308 |
| train--test | 742,064 | 0 | 1,068 | train 875 / test 304 |
| val--test | 93,632 | 0 | 125 | val 113 / test 108 |

Exact decoded RGB equality and full-resolution integer phase-correlation peak verification using the same nonwrapping SateHaze1k thresholds. Minimum overlap 0.20, luma cosine 0.94 and both gradient cosines at least 0.65.

## RRSHID serial 4090 projection

The estimate scales this run's measured train clock by the rounded optimizer-batch counts at 2,441 images. It retains measured residual wall time per epoch. Validation uses 308 images. The nominal column scales observed 512px Val cost by 256px pixel area. The other column retains the measured Val cost per image. A future scene-disjoint split will change these counts.

| Arm | Epochs | Steps per epoch | Train seconds per step | Nominal | With source Val clock |
|---|---:|---:|---:|---:|---:|
| H | 15 | 306 | 0.0568 | 00:04:34 | 00:04:34 |
| T_rgb | 100 | 611 | 0.0599 | 01:08:20 | 01:17:52 |
| T_priv | 100 | 611 | 0.0619 | 01:09:29 | 01:20:04 |
| S0 | 100 | 306 | 0.0825 | 00:45:14 | 00:52:19 |
| E0 | 100 | 306 | 0.1214 | 01:07:21 | 01:16:27 |
| E1 | 100 | 306 | 0.1227 | 01:11:13 | 01:19:53 |
| E2_LL_J | 100 | 306 | 0.1204 | 01:06:41 | 01:13:59 |
| DehazeFormer-S | 100 | 306 | 0.2515 | 02:13:38 | 02:29:16 |

Serial total 08:46:31 nominal or 09:54:23 using the source Val clock.

## Phase 3C compact candidates

- **ED-Former (2026)** First compact reproduction candidate. The authors report 0.866 M parameters and publish Train/Test entry points, RS-Haze configs, paired loading and checkpoint digests. The authors say a formal license is pending. Verify CUDA compatibility and the reuse terms before adoption. [paper](https://www.sciencedirect.com/science/article/pii/S0923596526001578), [repository](https://github.com/2697166190a-beep/ED-Former), [author_card](https://huggingface.co/chenjinrong/ED-Former)
- **DSCH-Net (TGRS 2026)** Second candidate after entry-point cleanup. Released Train.py imports option, data_utils, metrics, perceptual and DSCH_Net. Several names differ from the published file listing. The architecture silently switches from Mamba to a depthwise-convolution fallback if mamba_ssm is missing. Pin the operator and test the repaired imports before comparing numbers. [paper](https://ieeexplore.ieee.org/document/11488354/), [repository](https://github.com/CPEKMUTT/DSCH-Net), [train](https://raw.githubusercontent.com/CPEKMUTT/DSCH-Net/main/Train.py), [model](https://raw.githubusercontent.com/CPEKMUTT/DSCH-Net/main/DSCH-Net.py)
- **C2AIR (WACV 2024)** The authors provide the PyTorch architecture and an inference checkpoint. The no-checkpoint branch in test.py still calls torch.load on args.model_file, and its evaluator scores quantized Y-channel images. A same-split RGB comparison needs a validated from-scratch entry and harmonized metrics. [paper](https://openaccess.thecvf.com/content/WACV2024/html/Kulkarni_C2AIR_Consolidated_Compact_Aerial_Image_Haze_Removal_WACV_2024_paper.html), [repository](https://github.com/AshutoshKulkarni4998/C2AIR), [evaluation](https://raw.githubusercontent.com/AshutoshKulkarni4998/C2AIR/main/test.py)
