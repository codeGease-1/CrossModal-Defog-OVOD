# Phase 1.5 SateHaze1k scene audit and clean split

Only the existing SateHaze1k RGB package was audited on the RTX 4090. This run generated an independent manifest. No model training or RICE1 work ran.

## Provenance of the archive split

The source package already separates the 900 mixed pairs under Distributed_haze1k/train from the 135 pairs under test_thin, test_moderate and test_thick. Both raw input and target directory inventories matched the historical manifest. The original prepare_satehaze1k_split.py shuffles only the 900 train records into 810 train and 90 validation. Thus the seven cross-test pairs confirmed in Phase 1 were already between this archive's train and test folders. The seed-42 script only determined which five appeared as train–test and which two as validation–test.

The WACV paper describes geographically aligned sliding crops and a 1,200-pair release. This workspace's 1,035-pair RGB package is a community copy. The author's original ZIP or source-scene ID list was unavailable for an author-fold-level comparison. The finding is conclusive for the package used by PPHD. [WACV dataset description](https://openaccess.thecvf.com/content_WACV_2020/papers/Huang_Single_Satellite_Optical_Imagery_Dehazing_using_SAR_Image_Prior_Based_WACV_2020_paper.pdf#page=4)

All seven earlier registered cross-test pairs were re-confirmed by the exhaustive scan.

Independent test-mirror corroboration used the SHA-256 IDs in the public mirror’s published file metadata. The comparison does not require fetching mirror images. [Mirror metadata source](https://huggingface.co/datasets/zzqsb/restoration_test_data/tree/main/dehazing/Haze1k)

| Tier | Input SHA-256 matches | GT SHA-256 matches |
|---|---:|---:|
| Thin | 45/45 | 45/45 |
| Moderate | 45/45 | 45/45 |
| Thick | 45/45 | 45/45 |

## Exhaustive scene graph

1,035 images, 535,095 low-resolution pairs and 535,095 native FFT checks in 121.7 s on NVIDIA GeForce RTX 4090. Low-resolution 32×32 cosine and 63-bit DCT pHash plus 64×64 phase peaks order the checks. The final pass checks every remaining pair. Decoded RGB hashes confirm exact duplicates. For translated pairs, the same-resolution integer phase peak supplies candidate shifts. After sparse checks on the aligned overlap, confirmation requires at least 20% overlap, luminance cosine ≥ 0.94 and cosine ≥ 0.65 for both directional image gradients over the full overlap.

| Retrieval pass | Checked pairs | Newly confirmed pairs |
|---|---:|---:|
| 1 | 11,334 | 10,938 |
| 2 | 3,947 | 3,758 |
| 3 | 5,822 | 2,900 |
| 4 | 56,682 | 2,952 |
| 5 | 457,310 | 1,880 |

| Native phase peak floor | Cumulative confirmed | Newly confirmed |
|---:|---:|---:|
| 0.160 | 16,354 | 16,354 |
| 0.100 | 20,390 | 4,036 |
| 0.075 | 21,647 | 1,257 |
| 0.050 | 22,225 | 578 |
| 0.035 | 22,362 | 137 |
| 0.020 | 22,418 | 56 |
| 0.015 | 22,423 | 5 |
| 0.010 | 22,428 | 5 |
| 0.005 | 22,428 | 0 |
| 0.000 | 22,428 | 0 |

6 connected components cover all 1,035 images. 6 components have multiple members. The 22,428 direct edges include 2 exact RGB pairs. Lowering the native phase floor to 0.005 and then 0.000 recovered zero additional confirmed pairs.

| Old split comparison | Confirmed direct pairs |
|---|---:|
| train–val | 3,626 |
| train–test | 251 |
| val–test | 101 |

| Scene ID | Old train | Old val | Archived test | Assigned after cleaning |
|---|---:|---:|---|---|
| scene-691652a2b319ebab | 391 | 53 | — | train |
| scene-d760d1a8b97e1c58 | 103 | 15 | Moderate 45 | test + excluded from pool |
| scene-4522ea28bd177291 | 145 | 13 | — | train |
| scene-185392683962be5a | 96 | 4 | — | train |
| scene-c196cad8c931951d | 0 | 0 | Thick 45, Thin 45 | test |
| scene-0cbc25aa99b7ac53 | 75 | 5 | — | val |

The 118 removed train-pool members include 103 historical train and 15 historical validation pairs. They connect to the Moderate test scene. The manifest records each removed input, target and connected scene ID.

## New manifest and independent rescan

Manifest SHA-256 92b5039fb69690b9ffc64911ec4b4fd46831fd13edb69d5e9434587d97f94a10. The test entries match the parent manifest verbatim, including its 45 inputs and targets per haze tier.

| Eligible scene | Members | Thin proxy | Moderate proxy | Thick proxy |
|---|---:|---:|---:|---:|
| scene-691652a2b319ebab | 444 | 168 | 102 | 174 |
| scene-4522ea28bd177291 | 158 | 69 | 31 | 58 |
| scene-185392683962be5a | 100 | 0 | 74 | 26 |
| scene-0cbc25aa99b7ac53 | 80 | 24 | 53 | 3 |

| Split | Images | Scenes | Thin | Moderate | Thick | Tier source |
|---|---:|---:|---:|---:|---:|---|
| train | 702 | 3 | 237 | 207 | 258 | Low-pass residual proxy |
| val | 80 | 1 | 24 | 53 | 3 | Low-pass residual proxy |
| test | 135 | 2 | 45 | 45 | 45 | Archival labels |

The mixed archive’s per-file train labels were unavailable. A 15×15 low-pass paired RGB residual cut at eligible-pool terciles 0.182286 and 0.283246 defines the stratification proxy. No test pixels informed these cutoffs. Four retained scene sizes of 444, 158, 100 and 80 constrain validation. Exact enumeration chose 80 images from one whole scene by minimum total absolute deviation from 30 per tier. The other whole-scene options provide no comparable 30/30/30 solution. The Thick proxy has three validation images. Manifest metadata records each tier and its source. The current legacy loader can read the paired paths and manifest hash and reports these train/validation rows as Mixed.

| Independently rescanned split pair | Native FFT pairs | Confirmed overlap |
|---|---:|---:|
| train–val | 56,160 | 0 |
| train–test | 94,770 | 0 |
| val–test | 10,800 | 0 |
| Total | 161,730 | 0 |

The rescan decoded the retained images and reran the native checks from the new manifest in 22.1 s. No connected scene ID appears in multiple splits. The audit targets verified spatial overlap. Its guarantee does not extend to disjoint crops from one unrecorded acquisition or to transformations beyond the registration model. The archived test remains an already exposed benchmark.

## Haar and reliability calibration units

diagnose_teacher_subband_errors.py directly imports _dwt_bands from pphd.losses.distill. That helper calls the same haar_dwt2d, whose LL coefficient is half the sum of four pixels, with replicate padding on odd dimensions. Both the diagnostic and reliability gate use the RGB mean of absolute LL residuals per spatial position in FP32. A numerical check on odd-sized RGB tensors matched the diagnostic LL reduction. The spatial logit offset for stable normalisation cancels in the division by mean weight. Phase 1 median residuals were 0.04038630 train and 0.04062521 validation. Gamma must use the new training split and new frozen teacher.

## 4090 rebuild estimate

One GPU and one seed, sequential jobs with the historical batch sizes. Nominal training time scales measured elapsed time by the ratio of new to old training batches. The old 810/90 files become 702/80. Batch 4 changes from 203 to 176 steps, batch 8 from 102 to 88, and FFA-Net retains BF16 and micro-batch 2, from 405 to 351 micro-batches. Epoch logs include validation; because they do not time it separately, the range below brackets scaling the mixed time entirely by training batches and entirely by validation image count. The interval is a slow/fast scaling sensitivity, not a confidence interval.

| Stage | Epochs | Archived sec/epoch | Nominal sec | Scaled lower–upper sec | Timing source |
|---|---:|---:|---:|---:|---|
| H calibration | 15 | 3.754 | 48.6 | 48.6–48.6 | gate2_students_v2/calibration log |
| T_rgb (marginal estimate) | 100 | 17.391 | 1507.8 | 1507.8–1545.9 | gate1_teachers_v2 two-teacher elapsed less T_priv v3 |
| T_priv v3 | 100 | 15.804 | 1370.2 | 1370.2–1404.8 | gate1_tpriv_v3 |
| Train-only γ (one frozen forward pass) | — | — | 30.0 | 0–54.0 | Planning allowance from the earlier 1300-image combined diagnostic; no isolated timer |
| S0 | 100 | 15.183 | 1309.9 | 1309.9–1349.6 | gate2_students_v2/S0_baseline |
| E0 | 100 | 12.416 | 1071.1 | 1071.1–1103.6 | gate2_students_v3/E0_rgb_distill_ctrl |
| E1 | 100 | 15.693 | 1353.9 | 1353.9–1395.0 | gate2_students_v3/E1_priv_uniform |
| E2 | 100 | 13.089 | 1129.3 | 1129.3–1163.5 | gate2_students_v3/E2_priv_freq_H |
| E2 no LL H | 100 | 13.089 | 1129.3 | 1129.3–1163.5 | E2 same-path proxy, only smoke measured |
| E2 HF teacher | 100 | 13.089 | 1129.3 | 1129.3–1163.5 | E2 same-path proxy, only smoke measured |
| E2 LL ground truth | 100 | 13.089 | 1129.3 | 1129.3–1163.5 | E2 same-path proxy, only smoke measured |
| E2 LL reliability | 100 | 13.089 | 1129.3 | 1129.3–1163.5 | E2 same-path proxy, only smoke measured |
| E2 LL H × reliability | 100 | 13.089 | 1129.3 | 1129.3–1163.5 | E2 same-path proxy, only smoke measured |
| AOD-Net | 100 | 6.831 | 589.3 | 589.3–607.2 | sota_and_figs/satehaze1k/AOD-Net/training_summary.json |
| GridDehazeNet | 100 | 12.038 | 1038.5 | 1038.5–1070.0 | sota_and_figs/satehaze1k/GridDehazeNet/training_summary.json |
| FFA-Net | 100 | 53.387 | 4626.8 | 4626.8–4745.5 | sota_and_figs/satehaze1k/FFA-Net/training_summary.json |
| DehazeFormer-S | 100 | 27.921 | 2408.9 | 2408.9–2481.9 | sota_and_figs/satehaze1k/DehazeFormer-S/training_summary.json |

**Core chain** 13467.1 s (3 h 44 m 27 s), batch-count sensitivity 13437.1–13882.3 s.

**External comparisons** 8663.6 s (2 h 24 m 24 s), batch-count sensitivity 8663.6–8904.6 s.

**Combined on one GPU** 22130.7 s (6 h 08 m 51 s), batch-count sensitivity 22100.7–22786.8 s.

The archive has no isolated full T_rgb timer for the historical paired setup, and no 100-epoch timings for Phase 2 variants. Their rows are projections. GPU contention, checkpoint export, final test inference and repeated seeds are outside these totals.

## Reproduction evidence on the persistent volume

- /root/gpufree-share/pphd-phase1-5-20261211.s7j6zo/evidence/full_scene_scan_zero_floor.json — SHA-256 802d8da37b00d356b3f471d6ee8bb6e74788e98ff143dde458c294cec3575ae4
- /root/gpufree-share/pphd-phase1-5-20261211.s7j6zo/evidence/clean_cross_split_rescan.json — SHA-256 2d8a7ce40e4ea1e9959dc2eaf4f5e543bb67752b3f4f413138b71e2f4d64119d
- /root/gpufree-share/pphd-phase1-5-20261211.s7j6zo/evidence/historic_timing.json — SHA-256 cb358a7340ca33a24349fc38a7b8fbb7afc51d252c375d4d195da51cf04f3980
- /root/gpufree-share/pphd-phase1-5-20261211.s7j6zo/evidence/source_provenance.json — SHA-256 5d3e320f7cadc50f71e8d07aef7ee59c1c1f4bc2112497f396a99ff41f0a0586
- /root/gpufree-share/pphd-phase1-5-20261211.s7j6zo/evidence/consistency_checks.log — SHA-256 24ebd589e1b59ae86aa26d5c704f666935338948b5159edd3b63889a04d688e7

## Phase 2A final locked validation scene

The 702/80 candidate above remains archived. The final clean624 manifest holds out scene-4522ea28bd177291, with 624 train, 158 validation and the same 135 archived test pairs. Final proxy tier counts for train are 192/229/203 and for validation are 69/31/58. The 118 exclusions from the original archive pool are unchanged.

Final manifest SHA-256 3c860f51fddfb144fc43ac4755cc3a19d1a12ff8700445cb32961ef506580fce. The fresh 4090 rescan checked 98,592 train–validation pairs, 84,240 train–test pairs and 21,330 validation–test pairs. All 204,162 pairs were checked, with zero confirmed overlap. This supersedes the provisional validation scene for Phase 2; the earlier measurement and its original manifest remain auditable.
