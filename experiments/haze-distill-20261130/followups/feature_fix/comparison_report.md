# Seed42 mechanism-repair validation

Single-seed development screening. The previously exposed 989-pair test split was not read.

## Protocol

All groups use the same seed42 data/crop/augmentation trace 5bcb7abaaeee677eecba545437b8ac4eabb58ccf8316fdbf25c8daa916ba5694 and student initialization 5fa22dc970d1ebb13ea8f511c801fdd7728bc08656ebf6d2fdad4e8dfc3c64ab. Group A was reused without retraining.
One coefficient 0.53970371 was calibrated from B_fixed's first batch to a weighted feature-to-pixel student-gradient norm ratio of 0.1500, then frozen across B_fixed/C_fixed/D_fixed.
Pixel loss remains uniform Charbonnier + 0.05 edge loss. Feature imitation uses encoder_half and bottleneck_quarter, Conv-GELU-Conv adapters, channelwise L2-normalized features, and zero feature weight for clear identity samples.

## Best and step-8000 metrics

| Group | Best step | Best macro PSNR | Best macro SSIM | Best clear MAE | Last macro PSNR | Last clear MAE | GPU sec | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 7000 | 19.4804 dB | 0.83721 | 0.02053 | 19.3333 dB | 0.01930 | 517.1 | 0.82 GiB |
| B_fixed | 3000 | 17.9756 dB | 0.81942 | 0.03475 | 17.5880 dB | 0.01976 | 469.7 | 1.18 GiB |
| C_fixed | 5000 | 18.0707 dB | 0.82450 | 0.02851 | 17.6127 dB | 0.02007 | 473.7 | 1.18 GiB |
| D_fixed | 5000 | 18.0740 dB | 0.82494 | 0.02830 | 17.6078 dB | 0.01998 | 517.3 | 1.19 GiB |

## Paired differences

### Best checkpoint

| Difference | Macro PSNR | Macro SSIM | Clear MAE | G PSNR | L PSNR | S PSNR |
|---|---:|---:|---:|---:|---:|---:|
| B fixed minus A | -1.5048 dB | -0.01779 | +0.01422 | -3.1691 | -2.2111 | +0.8659 |
| D fixed minus B fixed | +0.0984 dB | +0.00551 | -0.00645 | +0.3967 | +0.1856 | -0.2871 |
| D fixed minus C fixed | +0.0033 dB | +0.00044 | -0.00021 | -0.0336 | +0.0650 | -0.0215 |

### Step 8000

| Difference | Macro PSNR | Macro SSIM | Clear MAE | G PSNR | L PSNR | S PSNR |
|---|---:|---:|---:|---:|---:|---:|
| B fixed minus A | -1.7453 dB | -0.01696 | +0.00046 | -2.4525 | -2.1422 | -0.6412 |
| D fixed minus B fixed | +0.0198 dB | +0.00020 | +0.00022 | +0.0180 | +0.0567 | -0.0151 |
| D fixed minus C fixed | -0.0049 dB | -0.00014 | -0.00009 | -0.0005 | -0.0183 | +0.0042 |

## Traces and deployment

Each group records exact losses and separate student-backbone gradient norms at steps 1, 100, 1000, 3000, 7000, and 8000, plus per-layer losses, prompt-weight statistics, development curves, clear-input metrics, and high/low-H region metrics.
The old B run has no step-100 record and no separate pixel/feature backbone gradients. Recoverable interval means and limitations are saved in legacy_b_diagnostic.json.
The offline development H mask is reused read-only after checking its manifest, frozen-estimator hash, file hash, range, and one live hazy-RGB probe.
Each fixed group exports best and step-8000 RGB-only students. Exports contain no teacher, H estimator, or training adapter. Benchmark files report parameter count, latency, peak memory, and TorchScript parity.
This seed42 development screen does not establish multi-seed stability or external-domain generalization.

Per-image and per-subset details are in the group CSV files and comparison_report.json.
