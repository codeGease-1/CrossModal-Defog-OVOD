# Strong-teacher H attribution, seed 42

The experiment used the 6088-pair training and 983-pair development groups. The previously exposed 989-pair test group was not read.

## Best-checkpoint comparison

| Group | Checkpoint | Macro PSNR | Macro SSIM | Clear MAE | High-H MSE | Low-H MSE | Train min | Peak GiB |
|---|---|---|---|---|---|---|---|---|
| A_residual | step_8000 | 26.6312 | 0.90877 | 0.01937 | 0.008696 | 0.001623 | 6.9 | 1.01 |
| T_rgb_strong | best | 28.1727 | 0.92591 | 0.01271 | 0.005760 | 0.001092 | 15.2 | 1.60 |
| T_priv_strong | best | 28.0114 | 0.92488 | 0.01372 | 0.006272 | 0.001168 | 16.7 | 1.69 |
| D_priv_strong | best | 27.1593 | 0.91319 | 0.01499 | 0.008040 | 0.001375 | 9.7 | 1.50 |
| D_rgb_strong | best | 27.3585 | 0.91276 | 0.01498 | 0.007111 | 0.001295 | 11.9 | 1.49 |
| D_rgb_strong | step_8000 | 27.3585 | 0.91276 | 0.01498 | 0.007111 | 0.001295 | 11.9 | 1.49 |
| D_rgb_hweight | best | 27.3577 | 0.91288 | 0.01510 | 0.007141 | 0.001294 | 9.6 | 1.51 |
| D_rgb_hweight | step_8000 | 27.3577 | 0.91288 | 0.01510 | 0.007141 | 0.001294 | 9.6 | 1.51 |

## G/L/S development results

| Group | Checkpoint | G PSNR / SSIM | L PSNR / SSIM | S PSNR / SSIM |
|---|---|---|---|---|
| A_residual | step_8000 | 24.5724 / 0.93854 | 26.8747 / 0.84587 | 28.4466 / 0.94189 |
| T_rgb_strong | best | 26.2085 / 0.95543 | 27.7071 / 0.86153 | 30.6026 / 0.96078 |
| T_priv_strong | best | 26.3811 / 0.95331 | 27.1668 / 0.86274 | 30.4863 / 0.95860 |
| D_priv_strong | best | 25.2189 / 0.93994 | 27.0227 / 0.85239 | 29.2363 / 0.94722 |
| D_rgb_strong | best | 25.2728 / 0.94122 | 27.1691 / 0.84674 | 29.6336 / 0.95032 |
| D_rgb_strong | step_8000 | 25.2728 / 0.94122 | 27.1691 / 0.84674 | 29.6336 / 0.95032 |
| D_rgb_hweight | best | 25.2780 / 0.94144 | 27.1705 / 0.84691 | 29.6246 / 0.95029 |
| D_rgb_hweight | step_8000 | 25.2780 / 0.94144 | 27.1705 / 0.84691 | 29.6246 / 0.95029 |

## H-weighting attribution

- Best checkpoint H-weighted minus uniform macro PSNR was -0.0008 dB and macro SSIM was +0.000116.
- Step 8000 H-weighted minus uniform macro PSNR was -0.0008 dB and macro SSIM was +0.000116.
- Best-checkpoint G/L/S PSNR changes were +0.0052 / +0.0014 / -0.0090 dB.
- Clear-input MAE changed by +0.000123. High-H region MSE changed by +0.000030 and low-H region MSE changed by -0.000001.
- D_priv_strong minus D_rgb_strong was -0.1992 dB, with G/L/S changes of -0.0540 / -0.1464 / -0.3973 dB and high-H MSE change +0.000929.
- T_priv_strong minus T_rgb_strong was -0.1613 dB, with G/L/S changes of +0.1726 / -0.5402 / -0.1163 dB.

Both attribution groups used the same frozen RGB-only T_rgb_strong teacher, base-24 student initialization, projection-head initialization, fixed sample and augmentation trace, optimizer, 8000 updates, loss coefficients, reliability mask, and zero auxiliary weight for clear identity samples. The spatial weighting of bottleneck features and output soft labels was the only difference.

The shared feature-loss coefficient was 8.066134, reused from the frozen strong-teacher calibration. Lambda-out was 0.200.

The seed-42 screen does not show a consistent H-weighting gain over the same-teacher uniform control across best, step 8000, and all G/L/S subsets. Do not treat this run as confirmation of an independent H benefit.

Training protocol SHA256 873cd9344ffba11d09cb5b4d514ab70495c301f65bd374c54ef995ff4d2c9fb3
RGB teacher checkpoint SHA256 10ab6f0b667bc023766943f3d241975c234ecbc188b58ce5bb5e12da30efef7d
H estimator SHA256 a94bd3c8db28358bc4743081fcc6bf4fd7ae263fa1fb68f380c777cce25bd800
