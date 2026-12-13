# Phase 2A clean624 frozen teachers and diagnostics

The frozen manifest 3c860f51fddfb144fc43ac4755cc3a19d1a12ff8700445cb32961ef506580fce selects 624 train, 158 validation and 135 unchanged archived test images. Independent registration checked 204,162 cross-split pairs and found zero matches.

Both teachers ran for 100 epochs with fixed AdamW LR 2e-4, seed 42, 256 crops and per-image validation PSNR. T_rgb used the archived v1 RGB teacher recipe in isolation. H used the archived 15-epoch fusion calibration recipe and only the 624 training pairs. Archived test was used after freezing checkpoints. No student job ran.

| Stage | Actual wall seconds |
|---|---:|
| manifest | 10.620 |
| rescan | 29.427 |
| verify_split | 2.043 |
| H | 64.733 |
| T_rgb | 1933.273 |
| T_priv | 1188.203 |
| teacher_eval | 13.485 |
| subband_diag | 23.889 |
| student_configs | 2.610 |

T_rgb resumed from the model and optimizer checkpoint at epoch 32. Initial logged epoch-loop time through epoch 32 + resumed command wall. Interruption downtime, original startup, and work after the last completed epoch are excluded. The resumed run was verified to cover every epoch from 1 through 100.

## Frozen H and fusion weights

Quantiles below apply to per-image spatial means. The merged JSON records pixel min/max and floor/ceiling fractions for each route and split.

| Split | Tier | Images | H mean (P10–P90) | DCP mean (P10–P90) | Local contrast mean (P10–P90) | RGB color diff. mean (P10–P90) |
|---|---|---:|---:|---:|---:|---:|
| val | Thin proxy | 69 | 0.4078 (0.3350–0.4683) | 0.1506 (0.1504–0.1508) | 0.6077 (0.5538–0.6631) | 0.2417 (0.1863–0.2957) |
| val | Moderate proxy | 31 | 0.5176 (0.3825–0.6174) | 0.1504 (0.1501–0.1508) | 0.4136 (0.2270–0.6111) | 0.4361 (0.2379–0.6229) |
| val | Thick proxy | 58 | 0.5720 (0.5325–0.6085) | 0.1502 (0.1501–0.1502) | 0.2761 (0.2155–0.3498) | 0.5738 (0.5000–0.6344) |
| val | Overall | 158 | 0.4896 (0.3606–0.6026) | 0.1504 (0.1501–0.1508) | 0.4479 (0.2268–0.6409) | 0.4017 (0.2086–0.6230) |
| test | Thin | 45 | 0.4026 (0.3702–0.4317) | 0.1504 (0.1503–0.1505) | 0.6033 (0.5358–0.6423) | 0.2463 (0.2074–0.3138) |
| test | Moderate | 45 | 0.4330 (0.3742–0.4936) | 0.1507 (0.1504–0.1510) | 0.5238 (0.4080–0.6349) | 0.3256 (0.2146–0.4410) |
| test | Thick | 45 | 0.5768 (0.5504–0.6016) | 0.1502 (0.1501–0.1502) | 0.3868 (0.3065–0.4663) | 0.4631 (0.3835–0.5434) |
| test | Overall | 135 | 0.4708 (0.3779–0.5883) | 0.1504 (0.1501–0.1507) | 0.5046 (0.3374–0.6351) | 0.3450 (0.2145–0.5124) |

Strict Thin < Moderate < Thick mean H on the archived test: **True**. H is a proxy for effective obscuration. No concentration ground truth is used.

## Archived SateHaze1k test

| Teacher | Checkpoint | Thin PSNR / SSIM | Moderate PSNR / SSIM | Thick PSNR / SSIM | Overall PSNR / SSIM |
|---|---|---:|---:|---:|---:|
| T_rgb | best | 22.3034 / 0.84076 | 25.4191 / 0.90938 | 20.4370 / 0.74337 | 22.7198 / 0.83117 |
| T_rgb | last | 23.2217 / 0.84480 | 25.7737 / 0.90950 | 21.2554 / 0.74436 | 23.4169 / 0.83289 |
| T_priv | best | 22.8909 / 0.84417 | 26.3007 / 0.91441 | 21.0631 / 0.74572 | 23.4182 / 0.83477 |
| T_priv | last | 23.1185 / 0.84321 | 25.8803 / 0.91086 | 20.9542 / 0.74306 | 23.3177 / 0.83238 |

| Teacher | Best epoch / val PSNR | Val PSNR in epochs 96 to 100 |
|---|---:|---|
| T_rgb | 96 / 24.6420 | 24.6420, 24.1992, 24.3144, 23.7777, 24.3352 |
| T_priv | 98 / 24.2729 | 24.1345, 23.7612, 24.2729, 24.1715, 23.6425 |

## Haar LL/HF and training-only gamma


NVIDIA GeForce RTX 4090. Frozen eval-mode teachers and fusion, FP32, full frames, no augmentation or clean identity sampling. Rank H within each image on the Haar LL grid, split into equal-count quintiles with stable raster-order ties, and pool per-position errors across validation images. HF MSE averages squared coefficients across all three detail bands and channels. Calibration e_LL is RGB mean absolute error at one LL position. Gamma is calibrated on train only.

SateHaze1k validation carries no official Thin/Moderate/Thick label. Low/Middle/High proxy groups use the aligned-pair low-pass input–GT L1 with train-only tercile cutoffs. No classification or teacher forward used any test image.

| Dataset | Split | Images | LL positions | Median | P75 | P90 | γ from train |
|---|---|---:|---:|---:|---:|---:|---:|
| SateHaze1k | train | 624 | 40894464 | 0.04141180 | 0.07318783 | 0.11598680 | 16.737915 |
| SateHaze1k | val | 158 | 10354688 | 0.05626174 | 0.10211015 | 0.16423401 | — |

## SateHaze1k — Overall (158 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 2071064 | 0.0610614 / 0.0065796 | 0.0598164 / 0.0062084 | 0.0324008 / 0.0020449 | 0.0323309 / 0.0020409 |
| 20–40% | 2070906 | 0.0682493 / 0.0088256 | 0.0660357 / 0.0081073 | 0.0321039 / 0.0021114 | 0.0320116 / 0.0021073 |
| 40–60% | 2070906 | 0.0805208 / 0.0125760 | 0.0750843 / 0.0110599 | 0.0303672 / 0.0020196 | 0.0303066 / 0.0020203 |
| 60–80% | 2070906 | 0.0886626 / 0.0144029 | 0.0814227 / 0.0123195 | 0.0276887 / 0.0018357 | 0.0277196 / 0.0018485 |
| 80–100% | 2070906 | 0.0855009 / 0.0125298 | 0.0818900 / 0.0118200 | 0.0214836 / 0.0011911 | 0.0216337 / 0.0012114 |

## SateHaze1k — High proxy (60 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 786480 | 0.0694835 / 0.0083177 | 0.0698096 / 0.0082071 | 0.0371842 / 0.0026795 | 0.0371926 / 0.0026859 |
| 20–40% | 786420 | 0.0808806 / 0.0115954 | 0.0801041 / 0.0111712 | 0.0394606 / 0.0030821 | 0.0393432 / 0.0030772 |
| 40–60% | 786420 | 0.0974369 / 0.0176087 | 0.0953944 / 0.0166888 | 0.0390936 / 0.0031881 | 0.0390306 / 0.0031940 |
| 60–80% | 786420 | 0.1025253 / 0.0189586 | 0.1020641 / 0.0184340 | 0.0372253 / 0.0031042 | 0.0373314 / 0.0031318 |
| 80–100% | 786420 | 0.0902540 / 0.0145681 | 0.0975397 / 0.0166380 | 0.0302718 / 0.0021144 | 0.0305730 / 0.0021579 |

## SateHaze1k — Middle proxy (25 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 327700 | 0.0647740 / 0.0076431 | 0.0621787 / 0.0066727 | 0.0328953 / 0.0021114 | 0.0327323 / 0.0020963 |
| 20–40% | 327675 | 0.0842930 / 0.0144411 | 0.0796769 / 0.0122889 | 0.0307234 / 0.0019546 | 0.0306495 / 0.0019556 |
| 40–60% | 327675 | 0.0988237 / 0.0188423 | 0.0920417 / 0.0160476 | 0.0287459 / 0.0017620 | 0.0287079 / 0.0017612 |
| 60–80% | 327675 | 0.0977064 / 0.0170095 | 0.0905075 / 0.0146339 | 0.0256828 / 0.0014754 | 0.0257951 / 0.0014939 |
| 80–100% | 327675 | 0.0877365 / 0.0123453 | 0.0853057 / 0.0118666 | 0.0193190 / 0.0008683 | 0.0195311 / 0.0008859 |

## SateHaze1k — Low proxy (73 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 956884 | 0.0528678 / 0.0047868 | 0.0507938 / 0.0044066 | 0.0282998 / 0.0015006 | 0.0281976 / 0.0014918 |
| 20–40% | 956811 | 0.0523731 / 0.0046258 | 0.0498011 / 0.0041570 | 0.0265301 / 0.0013673 | 0.0264520 / 0.0013622 |
| 40–60% | 956811 | 0.0603489 / 0.0062934 | 0.0525836 / 0.0047253 | 0.0237500 / 0.0011475 | 0.0236837 / 0.0011443 |
| 60–80% | 956811 | 0.0741714 / 0.0097659 | 0.0613459 / 0.0065012 | 0.0205374 / 0.0009164 | 0.0204785 / 0.0009152 |
| 80–100% | 956811 | 0.0808287 / 0.0109176 | 0.0678575 / 0.0078440 | 0.0150017 / 0.0005428 | 0.0150064 / 0.0005450 |


## Phase 2B configuration and 4090 timing estimate

This is a projection for nine 100-epoch student runs on one 4090. The archived per-arm wall clock is scaled by the ratio of clean624-to-archived teacher wall clocks. The old standalone T_rgb clock is approximated by subtracting T_priv v3 from the archived paired teacher clock. S0 uses the paired factor, E0 the RGB factor, and E1/E2/all five controls the privileged factor. Each future student run has 78 optimizer batches per epoch and 158 full-frame validation images. Only the teacher and calibration stages have measured clean624 wall times. The projection excludes queueing, extra seeds and final test passes.

| Student group | Projected seconds / epoch | Projected wall time |
|---|---:|---:|
| S0 | 14.131 | 00:23:33 |
| E0 | 13.609 | 00:22:41 |
| E1 | 11.749 | 00:19:35 |
| E2 | 9.799 | 00:16:20 |
| E2_no_LL_H | 9.799 | 00:16:20 |
| E2_HF_Tpriv | 9.799 | 00:16:20 |
| E2_LL_J | 9.799 | 00:16:20 |
| E2_LL_rel | 9.799 | 00:16:20 |
| E2_LL_H_rel | 9.799 | 00:16:20 |

Projected serial total **9828.6 seconds (02:43:49)**.

Cloud config paths

- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624/configs/satehaze1k_clean624/students/E0_rgb_distill_ctrl.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624/configs/satehaze1k_clean624/students/E1_priv_uniform.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624/configs/satehaze1k_clean624/students/E2_HF_Tpriv.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624/configs/satehaze1k_clean624/students/E2_LL_H_rel.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624/configs/satehaze1k_clean624/students/E2_LL_J.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624/configs/satehaze1k_clean624/students/E2_LL_rel.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624/configs/satehaze1k_clean624/students/E2_no_LL_H.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624/configs/satehaze1k_clean624/students/E2_priv_freq_H.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624/configs/satehaze1k_clean624/students/S0_baseline.yaml

## Findings for Phase 2B

Mean H rises in both the archived test tiers and the locked validation proxy tiers. The DCP route's mean weight is 0.150386 on validation and 0.150396 on test, close to the 0.15 floor. Using weight <= 0.15001, the corresponding pixel fractions are 18.05% and 11.05%. Local contrast and RGB color difference account for most of the changing weights.

Privileged minus RGB test PSNR is +0.6984 dB for the validation-selected checkpoints and -0.0993 dB at epoch 100. The registered checkpoint selection remains the per-image mean validation PSNR.

The validation LL residual median exceeds the training median by 0.01484994 (35.86%). The saved best privileged teacher has higher validation LL L1 and MSE than the saved best RGB teacher in every within-image H quintile.
