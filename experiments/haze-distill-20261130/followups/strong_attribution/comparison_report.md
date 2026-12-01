# Strong-teacher H attribution, seed 42

This is a development-set screening result. The historical 989-pair test split was not read.

## Matched comparison

| Group | Checkpoint | Macro PSNR | Macro SSIM | G / L / S PSNR | Clear-input MAE | High / low H MSE | Train min | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A_residual | 8000 | 26.6312 | 0.90877 | 24.5724 / 26.8747 / 28.4466 | 0.01937 | 0.008696 / 0.001623 | 6.9 | 1.01 |
| T_rgb_strong | 8000 | 28.1727 | 0.92591 | 26.2085 / 27.7071 / 30.6026 | 0.01271 | 0.005760 / 0.001092 | 15.2 | 1.60 |
| T_priv_strong | 8000 | 28.0114 | 0.92488 | 26.3811 / 27.1668 / 30.4863 | 0.01372 | 0.006272 / 0.001168 | 16.7 | 1.69 |
| D_priv_strong | 8000 | 27.1593 | 0.91319 | 25.2189 / 27.0227 / 29.2363 | 0.01499 | 0.008040 / 0.001375 | 9.7 | 1.50 |
| D_rgb_strong | best 8000 | 27.3585 | 0.91276 | 25.2728 / 27.1691 / 29.6336 | 0.01498 | 0.007111 / 0.001295 | 11.9 | 1.49 |
| D_rgb_strong | 8000 | 27.3585 | 0.91276 | 25.2728 / 27.1691 / 29.6336 | 0.01498 | 0.007111 / 0.001295 | 11.9 | 1.49 |
| D_rgb_hweight | best 8000 | 27.3577 | 0.91288 | 25.2780 / 27.1705 / 29.6246 | 0.01510 | 0.007141 / 0.001294 | 9.6 | 1.51 |
| D_rgb_hweight | 8000 | 27.3577 | 0.91288 | 25.2780 / 27.1705 / 29.6246 | 0.01510 | 0.007141 / 0.001294 | 9.6 | 1.51 |

## H-weighting attribution

- Best checkpoint D_rgb_hweight − D_rgb_strong: -0.0008 dB.
- Step 8000 D_rgb_hweight − D_rgb_strong: -0.0008 dB.
- Best-checkpoint G/L/S changes: +0.0052 / +0.0014 / -0.0090 dB.
- Clear-input MAE change: +0.000123.

## Privileged-teacher comparison

- D_priv_strong − D_rgb_strong at best: -0.1992 dB.
- D_priv_strong − D_rgb_hweight at best: -0.1984 dB.

## Decision

The seed-42 screen does not show a consistent H-weighting gain over the same-teacher uniform control across best, step 8000, and all G/L/S subsets. Do not treat this run as confirmation of an independent H benefit.

The H effect is isolated by D_rgb_hweight versus D_rgb_strong. Both use the same frozen RGB teacher, student and projection initializations, sample and augmentation trace, optimizer, update budget, loss coefficients, reliability rule, and clear-identity auxiliary masking. Only the spatial weights on feature and output distillation differ.

Training protocol SHA256: 873cd9344ffba11d09cb5b4d514ab70495c301f65bd374c54ef995ff4d2c9fb3
Frozen RGB teacher SHA256: 10ab6f0b667bc023766943f3d241975c234ecbc188b58ce5bb5e12da30efef7d
Frozen H estimator SHA256: a94bd3c8db28358bc4743081fcc6bf4fd7ae263fa1fb68f380c777cce25bd800
