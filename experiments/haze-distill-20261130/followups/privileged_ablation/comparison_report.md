# Seed-42 privileged residual distillation ablation

Single-seed development screening on the verified attempt_03 cache. The previously exposed 989-pair test group remained sealed.

Frozen H SHA256 a94bd3c8db28358bc4743081fcc6bf4fd7ae263fa1fb68f380c777cce25bd800.
Frozen T_priv checkpoint SHA256 7a3db04dd4e6bab4ca18c129d0eff22d23c1815d4398d7316ae60a41399eb547 with step-8000 development macro PSNR 26.8034 dB.
Training trace 5bcb7abaaeee677eecba545437b8ac4eabb58ccf8316fdbf25c8daa916ba5694.

## Best development checkpoints

| Group | Step | Macro PSNR | Macro SSIM | Clear MAE | High-H MSE | Low-H MSE | G PSNR | L PSNR | S PSNR | GPU s | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_residual | 8000 | 26.6312 | 0.90877 | 0.01937 | 0.008696 | 0.001623 | 24.572 | 26.875 | 28.446 | 416.0 | 1.01 |
| T_priv | 8000 | 26.8034 | 0.90551 | 0.01724 | 0.008089 | 0.001492 | 25.003 | 26.203 | 29.204 | 559.9 | 1.03 |
| D_priv | 8000 | 26.5126 | 0.90058 | 0.01587 | 0.009129 | 0.001618 | 24.357 | 26.604 | 28.577 | 571.3 | 1.27 |
| D_priv_unweighted | 8000 | 26.5316 | 0.90092 | 0.01562 | 0.009082 | 0.001609 | 24.350 | 26.575 | 28.670 | 565.1 | 1.22 |
| D_priv_bottleneck_out | 8000 | 26.6562 | 0.90713 | 0.01560 | 0.009030 | 0.001561 | 24.571 | 26.641 | 28.757 | 536.4 | 1.09 |

## Fixed step-8000 checkpoints

| Group | Macro PSNR | Macro SSIM | Clear MAE | High-H MSE | Low-H MSE | G/L/S PSNR |
|---|---:|---:|---:|---:|---:|---|
| A_residual | 26.6312 | 0.90877 | 0.01937 | 0.008696 | 0.001623 | 24.572/26.875/28.446 |
| T_priv | 26.8034 | 0.90551 | 0.01724 | 0.008089 | 0.001492 | 25.003/26.203/29.204 |
| D_priv | 26.5126 | 0.90058 | 0.01587 | 0.009129 | 0.001618 | 24.357/26.604/28.577 |
| D_priv_unweighted | 26.5316 | 0.90092 | 0.01562 | 0.009082 | 0.001609 | 24.350/26.575/28.670 |
| D_priv_bottleneck_out | 26.6562 | 0.90713 | 0.01560 | 0.009030 | 0.001561 | 24.571/26.641/28.757 |

## Matched differences versus the existing D_priv checkpoint

Positive PSNR/SSIM and negative clear MAE or region MSE favor the first group.

| Comparison | Macro PSNR dB | Macro SSIM | Clear MAE | High-H MSE | Low-H MSE | G/L/S PSNR dB |
|---|---:|---:|---:|---:|---:|---|
| A_residual - D_priv (best) | +0.1186 | +0.00819 | +0.00350 | -0.000433 | +0.000006 | +0.216/+0.270/-0.131 |
| D_priv_unweighted - D_priv (best) | +0.0189 | +0.00034 | -0.00025 | -0.000046 | -0.000008 | -0.007/-0.029/+0.092 |
| D_priv_bottleneck_out - D_priv (best) | +0.1435 | +0.00654 | -0.00028 | -0.000099 | -0.000057 | +0.214/+0.036/+0.180 |
| A_residual - D_priv (last) | +0.1186 | +0.00819 | +0.00350 | -0.000433 | +0.000006 | +0.216/+0.270/-0.131 |
| D_priv_unweighted - D_priv (last) | +0.0189 | +0.00034 | -0.00025 | -0.000046 | -0.000008 | -0.007/-0.029/+0.092 |
| D_priv_bottleneck_out - D_priv (last) | +0.1435 | +0.00654 | -0.00028 | -0.000099 | -0.000057 | +0.214/+0.036/+0.180 |

## RGB-only deployment latency

Final deployment exports use contiguous NCHW parameters and input. Each uses a GPU-resident 1x3x256x256 input, 50 warmups, 200 timed forwards, inference mode, and synchronization after every forward. CUDA-event time measures the forward on the GPU stream. Host-synchronized time also includes Python dispatch and synchronization overhead. CPU-to-GPU transfer is excluded.

| Group/checkpoint | Parameters | CUDA event mean ms | CUDA event P95 ms | Host-synchronized mean ms | Eager/TorchScript parity max abs |
|---|---:|---:|---:|---:|---:|
| A_residual/best | 934,275 | 0.892 | 0.896 | 0.910 | 2.02e-06 |
| A_residual/last | 934,275 | 0.877 | 0.876 | 0.895 | 2.02e-06 |
| D_priv_unweighted/best | 934,275 | 0.857 | 0.866 | 0.874 | 2.76e-06 |
| D_priv_unweighted/last | 934,275 | 0.862 | 0.874 | 0.879 | 2.76e-06 |
| D_priv_bottleneck_out/best | 934,275 | 0.860 | 0.868 | 0.877 | 6.10e-06 |
| D_priv_bottleneck_out/last | 934,275 | 0.861 | 0.869 | 0.878 | 6.10e-06 |
| D_priv_attempt_03/best | 934,275 | 0.858 | 0.865 | 0.876 | 2.66e-06 |

GPU: NVIDIA GeForce RTX 4090.

The earlier attempt_03 exports stored convolution weights in channels-last memory format and timed a channels-last input, giving about 34.6 ms. The stage1 smoke export stored weights contiguously in NCHW and measured about 0.9 ms with the same model size. Re-exporting the trained RGB students with contiguous NCHW weights reproduces the fast path. Input layout alone did not explain the gap: the channels-last-weight exports remained about 34.6 ms with both NCHW and channels-last inputs. The new NCHW exports retain the same learned values, accept only RGB, and exclude H, T_priv, and projection heads.

The original channels-last exports and all earlier timing artifacts remain preserved alongside the NCHW exports.

This is a seed-42 development screening result. It does not establish multi-seed stability or external-domain generalization.
