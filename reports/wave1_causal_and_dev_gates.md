# Wave 1 | Scene exposure, paired guidance and aerial detection

Single seed 42. All restoration cells are PSNR (dB) / SSIM. Last is primary. Best is selected on the unchanged validation set. All deltas use unrounded values.
The same paired teacher is frozen for oracle and zero. Only its input veil changes. The zero arm is still a teacher trained with paired guidance. It is distinct from RGB-KD.
Extra width-48 zero arm is triggered by a Last improvement of at least 0.30 dB over E0. This practical screening rule does not establish statistical significance.

## SateHaze1k clean624, 135 Test

| Weight | Arm | Thin | Moderate | Thick | Overall | vs RGB-KD at same width |
|---|---|---|---|---|---|---|
| last | E0_u80 | 22.5138/0.8342 | 25.8993/0.9159 | 20.8216/0.7298 | 23.0782/0.8267 | +0.0000 |
| last | E_lupi | 22.3050/0.8327 | 26.0448/0.9157 | 20.4868/0.7261 | 22.9455/0.8248 | -0.1327 |
| last | E_lupi_zero | 22.5828/0.8346 | 25.2355/0.9149 | 20.5811/0.7275 | 22.7998/0.8257 | -0.2784 |
| last | E0_w48 | 23.2500/0.8411 | 26.0889/0.9161 | 21.1176/0.7365 | 23.4855/0.8312 | +0.0000 |
| last | E_lupi_w48 | 22.7727/0.8388 | 26.2203/0.9168 | 20.8262/0.7345 | 23.2731/0.8300 | -0.2124 |
| best | E0_u80 | 22.2717/0.8336 | 25.9752/0.9170 | 20.3922/0.7258 | 22.8797/0.8254 | +0.0000 |
| best | E_lupi | 22.4048/0.8335 | 26.0665/0.9162 | 20.3034/0.7246 | 22.9249/0.8248 | +0.0452 |
| best | E_lupi_zero | 21.4150/0.8278 | 24.2648/0.9107 | 19.4151/0.7168 | 21.6983/0.8184 | -1.1814 |
| best | E0_w48 | 22.5103/0.8356 | 25.9160/0.9140 | 20.2107/0.7267 | 22.8790/0.8254 | +0.0000 |
| best | E_lupi_w48 | 22.6598/0.8384 | 26.1836/0.9169 | 20.7582/0.7335 | 23.2006/0.8296 | +0.3216 |

Width 48, deployed RGB student only, RTX 4090 eager FP32, TF32 off, batch one, 50 warmup, 200 timed. 3,375,174 parameters, 10.4332 GMACs at 256, 512 latency 13.503 / 13.522 ms (median / p95).

512 mean latency 13.5079 ms under the historical convention.
Under Last the paired input helps relative to zero within the same teacher, but falls below the separate RGB teacher at both widths. At width 48 the sign flips with Best. One seed and one held-out validation scene limit inference.

## Zero-shot Last, RRSHID 440 and RICE1 100

| Domain | Arm | Thin | Moderate | Thick | Overall | vs E0 |
|---|---|---|---|---|---|---|
| rrshid | E0_u80 | 12.2502/0.4889 | 7.9477/0.4159 | 6.4502/0.4041 | 8.2745/0.4241 | +0.0000 |
| rrshid | E_lupi | 11.8881/0.4833 | 7.7995/0.4127 | 6.3961/0.4030 | 8.1138/0.4210 | -0.1606 |
| rrshid | E_lupi_zero | 11.4494/0.4722 | 7.6644/0.4090 | 6.2772/0.3998 | 7.9384/0.4163 | -0.3361 |
| rice | E0_u80 | - | - | - | 18.4628/0.8108 | +0.0000 |
| rice | E_lupi | - | - | - | 18.7629/0.8129 | +0.3001 |
| rice | E_lupi_zero | - | - | - | 18.5245/0.8107 | +0.0617 |

## Archive audit, left pool / Test unique images

| Dataset | Pool | Edges | Sizes | Direct | Same component |
|---|---|---|---|---|---|
| sate | train | 251 | 810 / 135 | 57 / 45 | 103 / 45 |
| sate | val | 101 | 90 / 135 | 10 / 43 | 15 / 45 |
| sate | train+val | 352 | 900 / 135 | 67 / 45 | 118 / 45 |
| rrshid | train | 1068 | 2441 / 304 | 875 / 304 | 2441 / 304 |
| rrshid | val | 125 | 308 / 304 | 113 / 108 | 308 / 304 |
| rrshid | train+val | 1193 | 2749 / 304 | 988 / 304 | 2749 / 304 |

Sate rows refer to the old mixed 810/90 split and their 900-image union. RRSHID uses the official split. Integer registration edges and connected components are distinct.
Controlled exposure only. Val 158 and Test 135 are fixed. The 624 training positions retain 192/229/203 proxy tiers. Replace 118 samples with the nearest available score in the same tier, using seeded incoming order. Inserted Thin/Moderate/Thick counts are 1/59/58. Only the Moderate test scene is exposed. Changing the training scenes also changes content. These comparisons do not isolate a universal leakage effect.

## Exposure sensitivity, PSNR changes

| Weight | Model | Clean | Overlap | Thin | Moderate | Thick | Overall |
|---|---|---|---|---|---|---|---|
| last | S0_hold80 | 20.8287/0.8096 | 21.2858/0.8123 | +0.8573 | +0.3169 | +0.1970 | +0.4571 |
| last | GridDehazeNet | 22.6042/0.8237 | 22.8896/0.8287 | +0.4341 | +0.1319 | +0.2904 | +0.2854 |
| last | DehazeFormer-S | 24.5881/0.8397 | 24.5383/0.8401 | +0.2441 | -0.5100 | +0.1168 | -0.0497 |
| best | S0_hold80 | 18.3584/0.7790 | 20.0329/0.8000 | +2.5078 | +1.7103 | +0.8054 | +1.6745 |
| best | GridDehazeNet | 22.8487/0.8285 | 22.7157/0.8323 | -0.6940 | +0.8056 | -0.5106 | -0.1330 |
| best | DehazeFormer-S | 24.4655/0.8381 | 24.2920/0.8375 | -0.7056 | +0.9003 | -0.7151 | -0.1735 |

Overall Last ordering is unchanged. S0 and Grid gain, DehazeFormer-S loses slightly. In the directly exposed Moderate tier, DehazeFormer-S loses under Last and gains under Best. The three arms do not support a blanket claim that exposure inflates every score.

## Detector protocol

Ultralytics 8.3.203, AdamW auto, initial rate 0.001429, momentum 0.9, weight decay 0.0005, batch 16, 640, AMP, seed 42. Both clean splits use SHA-256 checked local copies. Original COCO classes 2/7/5 map to car/truck/bus. Adapted classes use 0/1/2.

YOLO11s COCO and a clear-only 15-epoch adaptation selected on 1,000 clear validation images. 8,000 clear training images. Frozen RRSHID Last front ends. Development only, 400 real training images. 16 swapped dimensions use actual JPEG extents, boxes unchanged. Restore on a 640 letterboxed canvas, retain original padding for detection. FP32, confidence 0.001, NMS IoU 0.70, up to 300 mapped boxes. COCOeval maxDets 100, recall averaged over categories at IoU 0.50.

## HazyDet development

| Detector | Front | AP50 | AP50:95 | Car | Truck | Bus | R50 |
|---|---|---|---|---|---|---|---|
| COCO | Raw | 0.2713 | 0.1735 | 0.3859 | 0.1031 | 0.3249 | 0.4703 |
| COCO | S0 | 0.2104 | 0.1317 | 0.3037 | 0.0749 | 0.2526 | 0.3722 |
| COCO | E0_u80 | 0.2250 | 0.1425 | 0.3150 | 0.0874 | 0.2726 | 0.3790 |
| COCO | E1_u80 | 0.2202 | 0.1408 | 0.3264 | 0.0807 | 0.2535 | 0.3920 |
| COCO | MixDehazeNet-S | 0.2084 | 0.1329 | 0.3098 | 0.0670 | 0.2485 | 0.3805 |
| COCO | DehazeFormer-S | 0.2256 | 0.1436 | 0.3248 | 0.0889 | 0.2631 | 0.4001 |
| clear | Raw | 0.3605 | 0.2457 | 0.6795 | 0.1462 | 0.2558 | 0.5411 |
| clear | S0 | 0.3282 | 0.2106 | 0.6662 | 0.1228 | 0.1955 | 0.5356 |
| clear | E0_u80 | 0.3234 | 0.2127 | 0.6700 | 0.1067 | 0.1936 | 0.5279 |
| clear | E1_u80 | 0.3343 | 0.2168 | 0.6852 | 0.1077 | 0.2099 | 0.5150 |
| clear | MixDehazeNet-S | 0.2815 | 0.1841 | 0.6086 | 0.0815 | 0.1543 | 0.4822 |
| clear | DehazeFormer-S | 0.3121 | 0.2055 | 0.6515 | 0.1046 | 0.1803 | 0.5158 |

RTX 4090, batch one, TF32 disabled. 30 warmups then 120 distinct paired frames from the development set resized to source dimensions before timing. GPU tensors through native restoration, GPU letterbox to 640, detector, NMS and class selection with CUDA synchronization. Excludes decoding, initial upload and rendering. Each entry is p50 / p95 ms.

Pilot using Ultralytics Python-loop TorchNMS on clear 640 FP32 had Raw p50 57.42 ms. The JSON retains that pilot. The complete matrix below uses torchvision CUDA NMS at the same thresholds for every arm. Development AP used the original Ultralytics NMS path.

## clear detector latency

| Front | 640 FP16 | 640 FP32 | 720p FP16 | 720p FP32 | 720p FP16 p95 |
|---|---|---|---|---|---|
| Raw | 8.233/8.366 | 6.834/6.971 | 8.397/8.890 | 6.992/7.599 | pass |
| S0 | 12.332/12.556 | 16.455/16.580 | 19.566/19.674 | 40.839/40.977 | pass |
| E0_u80 | 12.442/14.031 | 16.465/16.564 | 19.541/19.632 | 40.853/41.036 | pass |
| E1_u80 | 12.367/12.581 | 16.522/16.624 | 19.574/19.674 | 40.853/40.951 | pass |
| MixDehazeNet-S | 25.729/25.835 | 49.553/49.717 | 60.122/60.245 | 116.658/116.901 | miss |
| DehazeFormer-S | 25.493/28.144 | 51.272/51.571 | 64.272/64.371 | 138.884/139.084 | miss |

## COCO detector latency

| Front | 640 FP16 | 640 FP32 | 720p FP16 | 720p FP32 | 720p FP16 p95 |
|---|---|---|---|---|---|
| Raw | 8.358/8.768 | 6.944/7.044 | 8.354/10.111 | 7.055/7.467 | pass |
| S0 | 12.543/13.438 | 16.520/16.628 | 19.566/19.646 | 40.853/40.947 | pass |
| E0_u80 | 12.541/13.223 | 16.505/16.609 | 19.570/19.660 | 40.870/40.997 | pass |
| E1_u80 | 12.521/13.169 | 16.507/16.596 | 19.571/19.654 | 40.884/40.981 | pass |
| MixDehazeNet-S | 25.689/25.780 | 49.608/49.711 | 60.158/60.318 | 116.698/117.068 | miss |
| DehazeFormer-S | 25.465/26.127 | 51.376/51.452 | 64.291/64.426 | 138.889/139.008 | miss |

## Development decision

All five front ends reduce AP50 and AP50:95 versus Raw for both detectors. The adapted Raw score exceeds the COCO Raw score. This is evidence against claiming detection gains from these fixed satellite restorers under this development protocol. At 720p FP16 with the adapted detector, E0 and E1 pass the p95 deadline, and both external restorers miss it. Passing latency does not compensate for a drop in detection quality.

## Reproduction

Run scripts/wave1_queue.sh from the cloud checkout with the Phase 4A Python environment and the matching Polars runtime. The script assumes the archived input weights, cache indices, edge tables and manifests are present. Use a fresh output namespace for independent replications. The embedded split is intentionally contaminated. Keep it out of clean benchmark selection.

## Verification

38 passed, 3 warnings in 69.24s (0:01:09)

The JSON includes final weight and evaluation digests, training histories by digest, raw latency samples, and both clean and exposed test metrics. No real test images entered Wave 1.
