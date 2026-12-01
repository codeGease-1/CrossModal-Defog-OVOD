# Strong-teacher seed42 development screening

Protocol result type: single-seed development screening. The exposed 989-pair historical test set was not read.

| Group | Best step | Best macro PSNR | Best macro SSIM | G PSNR | L PSNR | S PSNR | Clear-input MAE | High-H MSE | Low-H MSE | Train sec | Peak VRAM GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_residual | 8000 | 26.6312 | 0.90877 | 24.5724 | 26.8747 | 28.4466 | 0.01937 | 0.008696 | 0.001623 | reused | existing |
| T_rgb_strong | 8000 | 28.1727 | 0.92591 | 26.2085 | 27.7071 | 30.6026 | 0.01271 | 0.005760 | 0.001092 | 912.6 | 1.60 |
| T_priv_strong | 8000 | 28.0114 | 0.92488 | 26.3811 | 27.1668 | 30.4863 | 0.01372 | 0.006272 | 0.001168 | 1002.2 | 1.69 |
| D_priv_strong | 8000 | 27.1593 | 0.91319 | 25.2189 | 27.0227 | 29.2363 | 0.01499 | 0.008040 | 0.001375 | 581.4 | 1.50 |

## Paired differences

- T_rgb_strong − A_residual: +1.5415 dB.
- T_priv_strong − T_rgb_strong: -0.1613 dB.
- T_priv_strong − A_residual: +1.3802 dB.
- D_priv_strong best − A_residual: +0.5280 dB.
- D_priv_strong step 8000 − A_residual: +0.5280 dB.
- D_priv_strong best − T_priv_strong: -0.8521 dB.

Release gate: passed using the best D_priv_strong checkpoint. Best PSNR gain is +0.5280 dB and macro high-H MSE is 0.008040.

For each trained group, the complete best and step-8000 metrics, per-image rows, per-content-group rows, clear-input MAE, region metrics, training curve, recoverable latest checkpoint, source fingerprints and configuration are stored under the experiment root.

## TorchScript export note

The traced RGB-only artifacts passed eager-versus-TorchScript parity. PyTorch torch.jit.freeze raised an internal frozen-convolution-folding assertion, so the verified traced modules are saved without freeze.


## Full G/L/S metrics

All three trained groups selected step 8000 as best, so their best and fixed-step-8000 metrics are identical. A_residual is the existing 8000-step checkpoint re-evaluated on the same development arrays.

| Group | Step | Macro PSNR / SSIM | G PSNR / SSIM | L PSNR / SSIM | S PSNR / SSIM | Clear MAE | High-H MSE | Low-H MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_residual | 8000 | 26.6312 / 0.90877 | 24.5724 / 0.93854 | 26.8747 / 0.84587 | 28.4466 / 0.94189 | 0.01937 | 0.008696 | 0.001623 |
| T_rgb_strong | 8000 | 28.1727 / 0.92591 | 26.2085 / 0.95543 | 27.7071 / 0.86153 | 30.6026 / 0.96078 | 0.01271 | 0.005760 | 0.001092 |
| T_priv_strong | 8000 | 28.0114 / 0.92488 | 26.3811 / 0.95331 | 27.1668 / 0.86274 | 30.4863 / 0.95860 | 0.01372 | 0.006272 | 0.001168 |
| D_priv_strong | 8000 | 27.1593 / 0.91319 | 25.2189 / 0.93994 | 27.0227 / 0.85239 | 29.2363 / 0.94722 | 0.01499 | 0.008040 | 0.001375 |

## RGB-only deployment export

| Checkpoint | Input signature | Parameters | Latency at 256 x 256 |
|---|---|---:|---:|
| best | `forward(__torch__.RGBOnlyExport self, Tensor rgb) -> Tensor` | 934,275 | 0.8450 ms |
| last | `forward(__torch__.___torch_mangle_212.RGBOnlyExport self, Tensor rgb) -> Tensor` | 934,275 | 0.7782 ms |
