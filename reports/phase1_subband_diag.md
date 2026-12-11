# Phase 1 frozen teacher diagnosis

NVIDIA GeForce RTX 4090. Frozen eval-mode teachers and fusion, FP32, full frames, no augmentation or clean identity sampling. Rank H within each image on the Haar LL grid, split into equal-count quintiles with stable raster-order ties, and pool per-position errors across validation images. HF MSE averages squared coefficients across all three detail bands and channels. Calibration e_LL is RGB mean absolute error at one LL position. Gamma is calibrated on train only.

SateHaze1k validation carries no official Thin/Moderate/Thick label. Low/Middle/High proxy groups use the aligned-pair low-pass input–GT L1 with train-only tercile cutoffs. No classification or teacher forward used any test image.

| Dataset | Split | Images | LL positions | Median | P75 | P90 | γ from train |
|---|---|---:|---:|---:|---:|---:|---:|
| SateHaze1k | train | 810 | 53084160 | 0.04038630 | 0.07101997 | 0.11201440 | 17.162928 |
| SateHaze1k | val | 90 | 5898240 | 0.04062521 | 0.07153960 | 0.11350697 | — |
| RICE1 | train | 360 | 23592960 | 0.02583838 | 0.04716365 | 0.07679264 | 26.826268 |
| RICE1 | val | 40 | 2621440 | 0.02956657 | 0.05734437 | 0.09615837 | — |

## SateHaze1k — Overall (90 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 1179720 | 0.0483425 / 0.0041812 | 0.0483341 / 0.0041705 | 0.0328103 / 0.0021523 | 0.0328795 / 0.0021544 |
| 20–40% | 1179630 | 0.0524079 / 0.0050195 | 0.0525857 / 0.0049875 | 0.0357661 / 0.0025988 | 0.0358341 / 0.0026025 |
| 40–60% | 1179630 | 0.0569016 / 0.0062834 | 0.0564998 / 0.0060710 | 0.0369219 / 0.0028675 | 0.0369886 / 0.0028710 |
| 60–80% | 1179630 | 0.0599281 / 0.0071409 | 0.0593799 / 0.0069628 | 0.0353102 / 0.0027491 | 0.0353680 / 0.0027527 |
| 80–100% | 1179630 | 0.0572432 / 0.0064495 | 0.0564560 / 0.0062200 | 0.0278834 / 0.0019106 | 0.0279356 / 0.0019105 |

## SateHaze1k — Low proxy (33 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 432564 | 0.0418657 / 0.0030990 | 0.0408064 / 0.0028790 | 0.0281784 / 0.0014967 | 0.0281733 / 0.0014903 |
| 20–40% | 432531 | 0.0404531 / 0.0028162 | 0.0408215 / 0.0028491 | 0.0274691 / 0.0014933 | 0.0275259 / 0.0014957 |
| 40–60% | 432531 | 0.0406023 / 0.0028542 | 0.0413726 / 0.0029514 | 0.0269266 / 0.0014825 | 0.0270194 / 0.0014890 |
| 60–80% | 432531 | 0.0408792 / 0.0029627 | 0.0417708 / 0.0030707 | 0.0250802 / 0.0013586 | 0.0251492 / 0.0013613 |
| 80–100% | 432531 | 0.0406679 / 0.0029964 | 0.0414659 / 0.0030971 | 0.0186998 / 0.0008330 | 0.0187513 / 0.0008348 |

## SateHaze1k — Middle proxy (31 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 406348 | 0.0496404 / 0.0042927 | 0.0503023 / 0.0044312 | 0.0356026 / 0.0024897 | 0.0356550 / 0.0024909 |
| 20–40% | 406317 | 0.0538928 / 0.0052131 | 0.0539405 / 0.0052018 | 0.0394612 / 0.0030075 | 0.0395168 / 0.0030092 |
| 40–60% | 406317 | 0.0605423 / 0.0072784 | 0.0590558 / 0.0067498 | 0.0414367 / 0.0033624 | 0.0414923 / 0.0033638 |
| 60–80% | 406317 | 0.0615718 / 0.0071374 | 0.0601295 / 0.0067791 | 0.0391266 / 0.0030471 | 0.0391919 / 0.0030509 |
| 80–100% | 406317 | 0.0585492 / 0.0062024 | 0.0561140 / 0.0055790 | 0.0306755 / 0.0020883 | 0.0307348 / 0.0020872 |

## SateHaze1k — High proxy (26 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 340808 | 0.0550154 / 0.0054217 | 0.0555417 / 0.0054986 | 0.0353598 / 0.0025822 | 0.0355435 / 0.0025960 |
| 20–40% | 340782 | 0.0658107 / 0.0075853 | 0.0659018 / 0.0074462 | 0.0418913 / 0.0035148 | 0.0419881 / 0.0035222 |
| 40–60% | 340782 | 0.0732483 / 0.0094494 | 0.0726523 / 0.0092212 | 0.0442253 / 0.0040353 | 0.0442722 / 0.0040374 |
| 60–80% | 340782 | 0.0821458 / 0.0124483 | 0.0808363 / 0.0121217 | 0.0437441 / 0.0041588 | 0.0437786 / 0.0041634 |
| 80–100% | 340782 | 0.0767241 / 0.0111268 | 0.0758895 / 0.0109481 | 0.0362105 / 0.0030665 | 0.0362549 / 0.0030652 |

## RICE1 — Overall (40 images)

| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |
|---|---:|---:|---:|---:|---:|
| 0–20% | 524320 | 0.0460045 / 0.0045123 | 0.0480773 / 0.0045815 | 0.0096072 / 0.0002524 | 0.0093734 / 0.0002383 |
| 20–40% | 524280 | 0.0438095 / 0.0042936 | 0.0437119 / 0.0037676 | 0.0083077 / 0.0001916 | 0.0081558 / 0.0001820 |
| 40–60% | 524280 | 0.0418083 / 0.0039598 | 0.0423516 / 0.0035154 | 0.0077050 / 0.0001621 | 0.0076023 / 0.0001565 |
| 60–80% | 524280 | 0.0434833 / 0.0043340 | 0.0435702 / 0.0036522 | 0.0071072 / 0.0001380 | 0.0070417 / 0.0001344 |
| 80–100% | 524280 | 0.0495053 / 0.0067627 | 0.0455452 / 0.0040618 | 0.0062107 / 0.0001048 | 0.0061765 / 0.0001040 |

## Phase 2 scaffolding verification

- Config entry point: scripts/prepare_phase2_configs.py. The inherited E2 settings include the student, teachers, frequency coefficients, preprocessing, seed and training budget. The generator writes five configs into fresh output paths and uses only the train-derived gamma for the reliability variants. Both SateHaze1k and RICE1 configs were generated in the isolated cloud snapshot.
- The GPU smoke used one shared real batch and separate in-memory initialization for each arm. An initial E2 parity run found equal scalar losses but failed bitwise gradient comparison under the default CUDA settings. The deterministic rerun used torch.use_deterministic_algorithms and CUBLAS_WORKSPACE_CONFIG=:4096:8. It passed bitwise comparison with the pre-change E2 code and yielded 174 finite gradient tensors per arm. See phase1_gpu_smoke.json.
- The reported gamma values describe the original splits and checkpoints. Recompute gamma on the new training split if scene regrouping changes the training set or teacher. The SateHaze1k split audit found registered overlap across all three split comparisons.
