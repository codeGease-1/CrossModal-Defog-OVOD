# ICME SOTA comparison tables (2026-12-05)

Protocol: 100 epochs, seed 42, 256×256 aligned random crops, flips/rotations, AdamW (lr 2e-4, weight decay 1e-4), and best selection on validation PSNR. FFA-Net uses the full 3×19-block architecture with effective batch 8, micro-batch 2 gradient accumulation, and BF16 autocast to fit the RTX 4090. Other baselines use batch 8 FP32. Parameter counts are reported as instantiated.

The SateHaze1k official test and RICE1 sealed test were evaluated in earlier PPHD runs. These tables are same-protocol comparisons, not first-use confirmation-set results.

## Table 1 SateHaze1k — best

| Model | Thin | Moderate | Thick | Overall |
|---|---:|---:|---:|---:|
| AOD-Net | 19.63 / 0.7951 | 20.53 / 0.8819 | 16.12 / 0.6606 | 18.76 / 0.7792 |
| GridDehazeNet | 23.38 / 0.8490 | 25.45 / 0.9094 | 19.90 / 0.7422 | 22.91 / 0.8335 |
| FFA-Net | 23.14 / 0.8481 | 26.08 / 0.9129 | 20.41 / 0.7427 | 23.21 / 0.8346 |
| DehazeFormer-S | 24.92 / 0.8521 | 26.30 / 0.9195 | 22.28 / 0.7486 | 24.50 / 0.8401 |
| T_rgb | 24.23 / 0.8530 | 25.88 / 0.9154 | 21.78 / 0.7543 | 23.96 / 0.8409 |
| T_priv_v3 | 24.16 / 0.8492 | 27.45 / 0.9156 | 21.88 / 0.7506 | 24.50 / 0.8384 |
| S0_baseline | 21.68 / 0.8305 | 25.09 / 0.9140 | 19.72 / 0.7165 | 22.17 / 0.8204 |
| E0_rgb_distill_ctrl | 23.71 / 0.8453 | 25.74 / 0.9168 | 21.57 / 0.7407 | 23.67 / 0.8343 |
| E1_priv_uniform | 24.22 / 0.8463 | 25.63 / 0.9165 | 21.78 / 0.7392 | 23.88 / 0.8340 |
| E2_priv_freq_H | 24.20 / 0.8457 | 26.02 / 0.9182 | 21.59 / 0.7356 | 23.94 / 0.8331 |

```latex
\begin{table*}[t]
\centering
\caption{SateHaze1k best checkpoint, PSNR / SSIM.}
\begin{tabular}{lcccc}
\toprule
Model & Thin & Moderate & Thick & Overall \\
\midrule
AOD\text{-}Net & 19.63 / 0.7951 & 20.53 / 0.8819 & 16.12 / 0.6606 & 18.76 / 0.7792 \\
GridDehazeNet & 23.38 / 0.8490 & 25.45 / 0.9094 & 19.90 / 0.7422 & 22.91 / 0.8335 \\
FFA\text{-}Net & 23.14 / 0.8481 & 26.08 / 0.9129 & 20.41 / 0.7427 & 23.21 / 0.8346 \\
DehazeFormer\text{-}S & 24.92 / 0.8521 & 26.30 / 0.9195 & 22.28 / 0.7486 & 24.50 / 0.8401 \\
T\_rgb & 24.23 / 0.8530 & 25.88 / 0.9154 & 21.78 / 0.7543 & 23.96 / 0.8409 \\
T\_priv\_v3 & 24.16 / 0.8492 & 27.45 / 0.9156 & 21.88 / 0.7506 & 24.50 / 0.8384 \\
S0\_baseline & 21.68 / 0.8305 & 25.09 / 0.9140 & 19.72 / 0.7165 & 22.17 / 0.8204 \\
E0\_rgb\_distill\_ctrl & 23.71 / 0.8453 & 25.74 / 0.9168 & 21.57 / 0.7407 & 23.67 / 0.8343 \\
E1\_priv\_uniform & 24.22 / 0.8463 & 25.63 / 0.9165 & 21.78 / 0.7392 & 23.88 / 0.8340 \\
E2\_priv\_freq\_H & 24.20 / 0.8457 & 26.02 / 0.9182 & 21.59 / 0.7356 & 23.94 / 0.8331 \\
\bottomrule
\end{tabular}
\end{table*}
```

## Table 1 SateHaze1k — last

| Model | Thin | Moderate | Thick | Overall |
|---|---:|---:|---:|---:|
| AOD-Net | 19.02 / 0.7875 | 20.09 / 0.8796 | 17.29 / 0.6734 | 18.80 / 0.7802 |
| GridDehazeNet | 24.72 / 0.8558 | 25.23 / 0.9105 | 21.80 / 0.7594 | 23.92 / 0.8419 |
| FFA-Net | 18.04 / 0.7378 | 18.26 / 0.7921 | 13.61 / 0.4795 | 16.64 / 0.6698 |
| DehazeFormer-S | 24.95 / 0.8502 | 27.36 / 0.9211 | 22.46 / 0.7475 | 24.92 / 0.8396 |
| T_rgb | 24.23 / 0.8530 | 25.88 / 0.9154 | 21.78 / 0.7543 | 23.96 / 0.8409 |
| T_priv_v3 | 24.16 / 0.8492 | 27.45 / 0.9156 | 21.88 / 0.7506 | 24.50 / 0.8384 |
| S0_baseline | 21.68 / 0.8305 | 25.09 / 0.9140 | 19.72 / 0.7165 | 22.17 / 0.8204 |
| E0_rgb_distill_ctrl | 22.70 / 0.8384 | 25.69 / 0.9135 | 20.78 / 0.7314 | 23.06 / 0.8278 |
| E1_priv_uniform | 22.62 / 0.8377 | 25.65 / 0.9129 | 20.43 / 0.7297 | 22.90 / 0.8268 |
| E2_priv_freq_H | 22.69 / 0.8368 | 26.46 / 0.9145 | 20.59 / 0.7275 | 23.25 / 0.8263 |

```latex
\begin{table*}[t]
\centering
\caption{SateHaze1k last checkpoint, PSNR / SSIM.}
\begin{tabular}{lcccc}
\toprule
Model & Thin & Moderate & Thick & Overall \\
\midrule
AOD\text{-}Net & 19.02 / 0.7875 & 20.09 / 0.8796 & 17.29 / 0.6734 & 18.80 / 0.7802 \\
GridDehazeNet & 24.72 / 0.8558 & 25.23 / 0.9105 & 21.80 / 0.7594 & 23.92 / 0.8419 \\
FFA\text{-}Net & 18.04 / 0.7378 & 18.26 / 0.7921 & 13.61 / 0.4795 & 16.64 / 0.6698 \\
DehazeFormer\text{-}S & 24.95 / 0.8502 & 27.36 / 0.9211 & 22.46 / 0.7475 & 24.92 / 0.8396 \\
T\_rgb & 24.23 / 0.8530 & 25.88 / 0.9154 & 21.78 / 0.7543 & 23.96 / 0.8409 \\
T\_priv\_v3 & 24.16 / 0.8492 & 27.45 / 0.9156 & 21.88 / 0.7506 & 24.50 / 0.8384 \\
S0\_baseline & 21.68 / 0.8305 & 25.09 / 0.9140 & 19.72 / 0.7165 & 22.17 / 0.8204 \\
E0\_rgb\_distill\_ctrl & 22.70 / 0.8384 & 25.69 / 0.9135 & 20.78 / 0.7314 & 23.06 / 0.8278 \\
E1\_priv\_uniform & 22.62 / 0.8377 & 25.65 / 0.9129 & 20.43 / 0.7297 & 22.90 / 0.8268 \\
E2\_priv\_freq\_H & 22.69 / 0.8368 & 26.46 / 0.9145 & 20.59 / 0.7275 & 23.25 / 0.8263 \\
\bottomrule
\end{tabular}
\end{table*}
```

## Table 2 RICE1 — best

| Model | Overall |
|---|---:|
| AOD-Net | 24.01 / 0.8451 |
| GridDehazeNet | 29.84 / 0.9263 |
| FFA-Net | 31.38 / 0.9384 |
| DehazeFormer-S | 32.22 / 0.9278 |
| T_rgb | 31.00 / 0.9307 |
| T_priv_v3 | 31.26 / 0.9310 |
| S0_baseline | 30.17 / 0.9092 |
| E0_rgb_distill_ctrl | 30.45 / 0.8946 |
| E1_priv_uniform | 30.66 / 0.9110 |
| E2_priv_freq_H | 30.82 / 0.9114 |

```latex
\begin{table*}[t]
\centering
\caption{RICE1 best checkpoint, PSNR / SSIM.}
\begin{tabular}{lc}
\toprule
Model & Overall \\
\midrule
AOD\text{-}Net & 24.01 / 0.8451 \\
GridDehazeNet & 29.84 / 0.9263 \\
FFA\text{-}Net & 31.38 / 0.9384 \\
DehazeFormer\text{-}S & 32.22 / 0.9278 \\
T\_rgb & 31.00 / 0.9307 \\
T\_priv\_v3 & 31.26 / 0.9310 \\
S0\_baseline & 30.17 / 0.9092 \\
E0\_rgb\_distill\_ctrl & 30.45 / 0.8946 \\
E1\_priv\_uniform & 30.66 / 0.9110 \\
E2\_priv\_freq\_H & 30.82 / 0.9114 \\
\bottomrule
\end{tabular}
\end{table*}
```

## Table 2 RICE1 — last

| Model | Overall |
|---|---:|
| AOD-Net | 24.08 / 0.8473 |
| GridDehazeNet | 29.47 / 0.9280 |
| FFA-Net | 30.50 / 0.9361 |
| DehazeFormer-S | 31.02 / 0.9255 |
| T_rgb | 30.05 / 0.9274 |
| T_priv_v3 | 30.73 / 0.9294 |
| S0_baseline | 30.24 / 0.9082 |
| E0_rgb_distill_ctrl | 30.27 / 0.8936 |
| E1_priv_uniform | 30.66 / 0.9110 |
| E2_priv_freq_H | 30.44 / 0.9098 |

```latex
\begin{table*}[t]
\centering
\caption{RICE1 last checkpoint, PSNR / SSIM.}
\begin{tabular}{lc}
\toprule
Model & Overall \\
\midrule
AOD\text{-}Net & 24.08 / 0.8473 \\
GridDehazeNet & 29.47 / 0.9280 \\
FFA\text{-}Net & 30.50 / 0.9361 \\
DehazeFormer\text{-}S & 31.02 / 0.9255 \\
T\_rgb & 30.05 / 0.9274 \\
T\_priv\_v3 & 30.73 / 0.9294 \\
S0\_baseline & 30.24 / 0.9082 \\
E0\_rgb\_distill\_ctrl & 30.27 / 0.8936 \\
E1\_priv\_uniform & 30.66 / 0.9110 \\
E2\_priv\_freq\_H & 30.44 / 0.9098 \\
\bottomrule
\end{tabular}
\end{table*}
```

## Unified RTX 4090 efficiency benchmark

PyTorch 2.7.1+cu128, CUDA 12.8, cuDNN 90701. All seven Eager rows use FP32 with TF32 and autocast disabled, batch 1, `torch.inference_mode()`, 50 warmups, and the mean of 200 timed forwards per input size. Each timed forward includes `torch.cuda.synchronize()`. The T_priv row includes prior fusion and restoration. GMACs cover convolution, linear, and window-attention QK/AV operations. Elementwise operations, pooling, and resize are excluded from GMACs.

| Model | Parameters (M) | GMACs @256 | Eager @256 (ms) | Eager @512 (ms) |
|---|---:|---:|---:|---:|
| S0_baseline | 1.5118 | 4.7408 | 3.4987 | 6.8603 |
| E2_priv_freq_H | 1.5118 | 4.7408 | 3.4753 | 6.8484 |
| T_priv_v3 | 3.3783 | 10.4564 | 5.6350 | 15.2121 |
| AOD-Net | 0.0018 | 0.1144 | 0.2517 | 0.4344 |
| GridDehazeNet | 0.9581 | 19.2036 | 15.9422 | 70.3017 |
| FFA-Net | 4.4559 | 287.2816 | 18.0768 | 100.0004 |
| DehazeFormer-S | 1.2849 | 15.4750 | 11.9416 | 27.1418 |

S0 and E2 share 1,511,814 parameters and 4.7408 GMACs at 256 pixels. With alternating timing order, the E2-minus-S0 differences were -0.0234 ms at 256 and -0.0119 ms at 512 (-0.67% and -0.17%).

The efficiency figure uses their shared Eager mean of 3.4870 ms for the two same-architecture markers. The table and JSON retain the individually measured Eager means.

Separate E2 TorchScript results: **2.1630 ms at 256×256** and **5.3899 ms at 512×512**.

Training records

| Dataset | Model | Epochs | Best epoch | Seconds | Peak GPU MiB | Batch | Micro batch | AMP |
|---|---|---:|---:|---:|---:|---:|---:|---|
| satehaze1k | AOD-Net | 100 | 93 | 683.1 | 1421.2 | 8 | pending | none |
| satehaze1k | GridDehazeNet | 100 | 86 | 1203.8 | 7179.7 | 8 | pending | none |
| satehaze1k | FFA-Net | 100 | 68 | 5338.7 | 6011.6 | 8 | 2 | bf16 |
| satehaze1k | DehazeFormer-S | 100 | 97 | 2792.1 | 12681.7 | 8 | 8 | none |
| rice1 | AOD-Net | 100 | 98 | 199.4 | 1434.2 | 8 | 8 | none |
| rice1 | GridDehazeNet | 100 | 95 | 592.1 | 7179.7 | 8 | 8 | none |
| rice1 | FFA-Net | 100 | 93 | 2524.3 | 6011.6 | 8 | 2 | bf16 |
| rice1 | DehazeFormer-S | 100 | 84 | 1235.9 | 12681.7 | 8 | 8 | none |

Failed and superseded attempts remain under `runs/sota_and_figs/failed/` and their paths and reasons are listed in the JSON companion.

Training stability note: SateHaze1k FFA-Net validation PSNR dropped abruptly at epoch 74 and stayed near 16.1 dB through epoch 99 after a train-loss spike at epoch 75. The selected best checkpoint is epoch 68. Both best and last test metrics are shown, and all epoch records are archived.

The earlier RICE report text states 22.70 ms, while its adjacent export JSON records 2.7001 ms. The Gate 2 export JSON records 2.8520 ms. The exporter source uses the same 256×256, batch-1 inference-mode protocol with 50 warmups and 200 synchronized timings, so the 22.70 ms prose figure is a decimal-place reporting error. The newly measured 256×256 and 512×512 figures are listed above.

Exact training times, peak GPU allocation, checkpoint hashes, and failure-attempt records are included in the JSON companion.

## Paper figures and selected samples

- reports/paper_figures/fig_ablation_ladder.png and reports/paper_figures/fig_ablation_ladder.pdf
- reports/paper_figures/fig_efficiency_tradeoff.png and reports/paper_figures/fig_efficiency_tradeoff.pdf
- reports/paper_figures/fig_prior_weights.png and reports/paper_figures/fig_prior_weights.pdf
- reports/paper_figures/fig_qualitative_rice1.png and reports/paper_figures/fig_qualitative_rice1.pdf
- reports/paper_figures/fig_qualitative_satehaze1k.png and reports/paper_figures/fig_qualitative_satehaze1k.pdf

### rice1_qualitative_samples

| Sample | Subset | Visual reference | E2 minus S0 PSNR (dB) |
|---|---|---|---:|
| 134 | RICE1 | GridDehazeNet / DehazeFormer-S | +2.8625 |
| 220 | RICE1 | GridDehazeNet / DehazeFormer-S | +3.2179 |

### satehaze1k_qualitative_samples

| Sample | Subset | Visual reference | E2 minus S0 PSNR (dB) |
|---|---|---|---:|
| 040 | Moderate | GridDehazeNet / DehazeFormer-S | +2.3004 |
| 023 | Thick | GridDehazeNet / DehazeFormer-S | +2.4415 |

## Raw visual material export

Exported 15 ranked 512×512 samples under `reports/raw_visual_pack/`, with eight PNG images, one float32 `H_map.npy`, and per-image PSNR/SSIM JSON per sample. SateHaze1k contains three samples each for Thin, Moderate, and Thick ranked by E2−S0 PSNR. RICE1 contains six top-ranked samples. The pullable archive is `reports/raw_visual_pack.tar.gz`. See `reports/raw_visual_pack/manifest.json` for exact filenames and metrics.

## Selection previews (2026-12-07)

The candidate pack contains 12 RICE1 samples, six SateHaze1k Moderate samples, and six SateHaze1k Thick samples. Candidate ranking uses per-image E2–S0 PSNR gains on already evaluated test sets. ROI coordinates, H statistics, and metrics are in the pack manifest.

- `reports/paper_figures/select_grid_rice1.png`
- `reports/paper_figures/select_grid_satehaze1k.png`
- `reports/raw_visual_pack/manifest.json`
