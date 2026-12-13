# Phase 2A-Fix clean624 Cosine teacher diagnostics

Locked SateHaze1k manifest 3c860f51fddfb144fc43ac4755cc3a19d1a12ff8700445cb32961ef506580fce (624/158/135). The frozen 15-epoch H checkpoint was reused byte-for-byte, SHA-256 8ef308ea9094ead6c6a34aacb960014055273f4368ffbd92fe835819a3efb653. Each teacher trained for 100 epochs with seed 42 and 256 crops, AdamW with initial LR 2e-4, and CosineAnnealingLR with T_max=100 and eta_min=1e-6. Validation used the per-image mean PSNR to select the best checkpoint.

## Archived test set

| Teacher | Checkpoint | Thin PSNR / SSIM | Moderate PSNR / SSIM | Thick PSNR / SSIM | Overall PSNR / SSIM |
|---|---|---:|---:|---:|---:|
| T_rgb | best | 22.2116 / 0.83393 | 24.8957 / 0.90347 | 20.2836 / 0.73515 | 22.4636 / 0.82418 |
| T_rgb | last | 22.9828 / 0.84053 | 25.6266 / 0.91046 | 21.0364 / 0.74256 | 23.2153 / 0.83118 |
| T_priv | best | 21.8519 / 0.83355 | 24.8260 / 0.90659 | 19.9315 / 0.73038 | 22.2032 / 0.82351 |
| T_priv | last | 23.2536 / 0.84119 | 24.5437 / 0.90540 | 21.1403 / 0.74016 | 22.9792 / 0.82891 |

## Convergence and checkpoint stability

| Teacher | Best epoch / Val PSNR | Last five Val range, fixed to Cosine (dB) | Best minus Last Val, fixed to Cosine (dB) | Best minus Last Test, fixed to Cosine (dB) | Measured Cosine wall |
|---|---:|---:|---:|---:|---:|
| T_rgb | 68 / 23.8438 | 0.8643 to 0.0642 | +0.3068 to +0.1777 | -0.6971 to -0.7516 | 00:27:21 |
| T_priv | 52 / 23.9965 | 0.6304 to 0.0613 | +0.6304 to +0.2695 | +0.1006 to -0.7761 | 00:22:07 |

| Epoch | Start LR | End LR | T_rgb Val PSNR | T_priv Val PSNR |
|---:|---:|---:|---:|---:|
| 96 | 2.22501011e-06 | 1.78458722e-06 | 23.6346 | 23.7567 |
| 97 | 1.78458722e-06 | 1.44158452e-06 | 23.6380 | 23.7717 |
| 98 | 1.44158452e-06 | 1.19634052e-06 | 23.6988 | 23.7281 |
| 99 | 1.19634052e-06 | 1.04909724e-06 | 23.6716 | 23.7883 |
| 100 | 1.04909724e-06 | 1e-06 | 23.6661 | 23.7270 |

## LL/HF errors and training-only gamma

NVIDIA GeForce RTX 4090. Frozen eval-mode teachers and fusion, FP32, full frames, no augmentation or clean identity sampling. Rank H within each image on the Haar LL grid, split into equal-count quintiles with stable raster-order ties, and pool per-position errors across validation images. HF MSE averages squared coefficients across all three detail bands and channels. Calibration e_LL is RGB mean absolute error at one LL position. Gamma is calibrated on train only.

SateHaze1k validation carries no official Thin/Moderate/Thick label. Low/Middle/High proxy groups use the aligned-pair low-pass input–GT L1 with train-only tercile cutoffs. The subband diagnostic used only the training and validation images.

| Dataset | Split | Images | LL positions | Median | P75 | P90 | γ from train |
|---|---|---:|---:|---:|---:|---:|---:|
| SateHaze1k | train | 624 | 40894464 | 0.04812428 | 0.08574890 | 0.13625097 | 14.403274 |
| SateHaze1k | val | 158 | 10354688 | 0.05924568 | 0.10612400 | 0.16844607 | — |

## SateHaze1k — Overall (158 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 2071064 | 0.0683852 / 0.0081778 | 0.0702596 / 0.0082531 | 0.0332285 / 0.0021392 | 0.0328877 / 0.0021062 |
| 20–40% | 2070906 | 0.0709997 / 0.0093068 | 0.0742923 / 0.0096871 | 0.0325442 / 0.0021695 | 0.0322822 / 0.0021387 |
| 40–60% | 2070906 | 0.0815057 / 0.0127412 | 0.0851502 / 0.0132319 | 0.0306665 / 0.0020690 | 0.0304892 / 0.0020449 |
| 60–80% | 2070906 | 0.0909664 / 0.0153065 | 0.0928686 / 0.0154730 | 0.0279152 / 0.0018796 | 0.0277807 / 0.0018566 |
| 80–100% | 2070906 | 0.0873872 / 0.0135778 | 0.0898675 / 0.0139053 | 0.0216110 / 0.0012197 | 0.0215691 / 0.0012068 |

## SateHaze1k — High proxy (60 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 786480 | 0.0750684 / 0.0097693 | 0.0757372 / 0.0097145 | 0.0378711 / 0.0027695 | 0.0375443 / 0.0027382 |
| 20–40% | 786420 | 0.0846387 / 0.0126330 | 0.0858852 / 0.0126214 | 0.0398770 / 0.0031542 | 0.0395288 / 0.0031043 |
| 40–60% | 786420 | 0.1012949 / 0.0186110 | 0.1011119 / 0.0181394 | 0.0394244 / 0.0032685 | 0.0391481 / 0.0032214 |
| 60–80% | 786420 | 0.1098863 / 0.0209918 | 0.1056357 / 0.0195979 | 0.0374764 / 0.0031810 | 0.0372822 / 0.0031340 |
| 80–100% | 786420 | 0.0995700 / 0.0182118 | 0.0940681 / 0.0161583 | 0.0304227 / 0.0021701 | 0.0303526 / 0.0021389 |

## SateHaze1k — Middle proxy (25 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 327700 | 0.0742514 / 0.0097028 | 0.0752666 / 0.0096581 | 0.0336829 / 0.0022088 | 0.0332810 / 0.0021669 |
| 20–40% | 327675 | 0.0856251 / 0.0142170 | 0.0891926 / 0.0143365 | 0.0310529 / 0.0020027 | 0.0307686 / 0.0019758 |
| 40–60% | 327675 | 0.0981848 / 0.0180501 | 0.1018652 / 0.0183058 | 0.0288473 / 0.0017837 | 0.0287112 / 0.0017671 |
| 60–80% | 327675 | 0.0966572 / 0.0165649 | 0.0967360 / 0.0162257 | 0.0257761 / 0.0014981 | 0.0256650 / 0.0014802 |
| 80–100% | 327675 | 0.0829918 / 0.0107937 | 0.0845645 / 0.0112631 | 0.0193324 / 0.0008749 | 0.0193480 / 0.0008713 |

## SateHaze1k — Low proxy (73 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 956884 | 0.0608830 / 0.0063475 | 0.0640427 / 0.0065708 | 0.0292571 / 0.0015972 | 0.0289256 / 0.0015661 |
| 20–40% | 956811 | 0.0547808 / 0.0048914 | 0.0596609 / 0.0056831 | 0.0270278 / 0.0014172 | 0.0268444 / 0.0014009 |
| 40–60% | 956811 | 0.0595286 / 0.0060986 | 0.0663067 / 0.0074607 | 0.0240913 / 0.0011809 | 0.0239812 / 0.0011730 |
| 60–80% | 956811 | 0.0734670 / 0.0102028 | 0.0810507 / 0.0118248 | 0.0207892 / 0.0009406 | 0.0206958 / 0.0009355 |
| 80–100% | 956811 | 0.0788791 / 0.0107225 | 0.0882311 / 0.0129585 | 0.0151488 / 0.0005566 | 0.0151105 / 0.0005555 |

## Phase 2B readiness

The generated E2_LL_H_rel config passed 1 real CUDA batch with input shape [8, 3, 256, 256] and 174 finite parameter gradients.
The smoke created no checkpoints. Nine full student runs are staged.

The estimate scales the Phase 2A fixed-LR per-arm projections by this run's measured Cosine-to-fixed teacher loop clocks. S0 uses both teachers, E0 uses T_rgb, and E1/E2 and the five controls use T_priv. The estimate covers a single 4090, 100 epochs per arm, and 158 per-epoch validation images. It excludes extra seeds and final test evaluation.

| Arm | Estimated wall |
|---|---:|
| S0 | 00:22:32 |
| E0 | 00:19:27 |
| E1 | 00:21:53 |
| E2 | 00:18:15 |
| E2_no_LL_H | 00:18:15 |
| E2_HF_Tpriv | 00:18:15 |
| E2_LL_J | 00:18:15 |
| E2_LL_rel | 00:18:15 |
| E2_LL_H_rel | 00:18:15 |

Serial estimate **02:53:21**.

Configurations

- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624_cos/configs/satehaze1k_clean624_cos/students/E0_rgb_distill_ctrl.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624_cos/configs/satehaze1k_clean624_cos/students/E1_priv_uniform.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624_cos/configs/satehaze1k_clean624_cos/students/E2_HF_Tpriv.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624_cos/configs/satehaze1k_clean624_cos/students/E2_LL_H_rel.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624_cos/configs/satehaze1k_clean624_cos/students/E2_LL_J.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624_cos/configs/satehaze1k_clean624_cos/students/E2_LL_rel.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624_cos/configs/satehaze1k_clean624_cos/students/E2_no_LL_H.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624_cos/configs/satehaze1k_clean624_cos/students/E2_priv_freq_H.yaml
- /root/gpufree-share/CrossModal-Defog-OVOD-satehaze1k_clean624_cos/configs/satehaze1k_clean624_cos/students/S0_baseline.yaml

## Acceptance observations

T_rgb finished with a 0.0642 dB last-five Val PSNR range. Its archived Test PSNR at Last minus Best was +0.7516 dB. Cosine Best minus fixed-LR Best on the archived Test was -0.2562 dB.

T_priv finished with a 0.0613 dB last-five Val PSNR range. Its archived Test PSNR at Last minus Best was +0.7761 dB. Cosine Best minus fixed-LR Best on the archived Test was -1.2151 dB.

The fixed-LR RGB reference resumed after epoch 32.

The nine Cosine configurations retain the specified validation-selected teacher checkpoints.
