# Topology-fix seed42 development screening

This is a single-seed development result. The previously exposed 989-pair test set was not read.

## Protocol

RSHaze+ uses the existing grouped training/development protocol with 6088/983 pairs. All groups share the frozen seed42 sample, crop, rotation, and flip trace 5bcb7abaaeee677eecba545437b8ac4eabb58ccf8316fdbf25c8daa916ba5694.
A_direct and D_direct share one direct-RGB initialization. T_priv uses the original residual topology with four-channel [I,H] input. D_priv uses the original RGB residual student and the frozen best T_priv teacher.
All groups use 8000 AdamW updates, batch 8, 256 crops, lr 0.0003 with cosine decay to 0.000001, and the uniform Charbonnier + 0.05 edge reconstruction loss. Clear identity samples retain this pixel loss.
D_direct and D_priv align encoder_half, bottleneck_quarter, and decoder_half with channel-wise L2-normalized L1 feature distance and two-layer 1x1 Conv-GELU-Conv adapters. H is estimated from hazy RGB only, detached, resized per layer, and normalized as (1+H)/mean_xy(1+H). Clear identity feature weights are zero. Each distillation coefficient is calibrated once to a 0.15 feature/pixel backbone gradient ratio and then frozen.

## Best and step-8000 metrics

| Group | Best step | Best macro PSNR | Best SSIM | Clear MAE | High-H MSE | Low-H MSE | G/L/S PSNR | GPU seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| A legacy | 7000 | 19.4804 dB | 0.83721 | 0.02053 | 0.048736 | 0.007399 | 23.921/16.831/17.690 | 517.1 | 0.82 |
| A_direct | 8000 | 26.2692 dB | 0.91524 | 0.01984 | 0.008529 | 0.001820 | 24.553/26.691/27.564 | 424.5 | 1.01 |
| D_direct | 8000 | 25.9247 dB | 0.91101 | 0.02057 | 0.009262 | 0.001935 | 24.153/26.547/27.074 | 575.2 | 1.27 |
| T_priv | 8000 | 26.8034 dB | 0.90551 | 0.01724 | 0.008089 | 0.001492 | 25.003/26.203/29.204 | 559.9 | 1.03 |
| D_priv | 8000 | 26.5126 dB | 0.90058 | 0.01587 | 0.009129 | 0.001618 | 24.357/26.604/28.577 | 571.3 | 1.27 |

## G/L/S subset PSNR, SSIM, and MAE at selected best checkpoints

Values use the existing content-group aggregation within each haze subset.

| Group | G PSNR / SSIM / MAE | L PSNR / SSIM / MAE | S PSNR / SSIM / MAE |
|---|---|---|---|
| A legacy | 23.921 / 0.91157 / 0.05216 | 16.831 / 0.76185 / 0.15059 | 17.690 / 0.83821 / 0.12536 |
| A_direct | 24.553 / 0.95566 / 0.04794 | 26.691 / 0.86029 / 0.04213 | 27.564 / 0.92977 / 0.03711 |
| D_direct | 24.153 / 0.95197 / 0.05006 | 26.547 / 0.85673 / 0.04239 | 27.074 / 0.92433 / 0.03936 |
| T_priv | 25.003 / 0.93120 / 0.04446 | 26.203 / 0.84265 / 0.04381 | 29.204 / 0.94266 / 0.03025 |
| D_priv | 24.357 / 0.92336 / 0.04738 | 26.604 / 0.84265 / 0.04169 | 28.577 / 0.93574 / 0.03385 |

## Fixed-step 8000 metrics

| Group | Macro PSNR | SSIM | Clear MAE | High-H MSE | Low-H MSE | G/L/S PSNR |
|---|---:|---:|---:|---:|---:|---|
| A legacy | 19.3333 dB | 0.83558 | 0.01930 | 0.051794 | 0.007739 | 23.992/16.336/17.672 |
| A_direct | 26.2692 dB | 0.91524 | 0.01984 | 0.008529 | 0.001820 | 24.553/26.691/27.564 |
| D_direct | 25.9247 dB | 0.91101 | 0.02057 | 0.009262 | 0.001935 | 24.153/26.547/27.074 |
| T_priv | 26.8034 dB | 0.90551 | 0.01724 | 0.008089 | 0.001492 | 25.003/26.203/29.204 |
| D_priv | 26.5126 dB | 0.90058 | 0.01587 | 0.009129 | 0.001618 | 24.357/26.604/28.577 |

## Paired differences

Positive PSNR/SSIM differences favor the first method. Lower clear MAE and regional MSE are favorable.

| Comparison | Checkpoint | Macro PSNR dB | SSIM | Clear MAE | High-H MSE | Low-H MSE | G/L/S PSNR difference |
|---|---|---:|---:|---:|---:|---:|---|
| D_direct - A_direct | best | -0.3445 | -0.00423 | +0.00074 | +0.000733 | +0.000115 | -0.400/-0.144/-0.490 |
| T_priv - legacy A | best | +7.3230 | +0.06830 | -0.00329 | -0.040647 | -0.005907 | +1.082/+9.373/+11.514 |
| D_priv - legacy A | best | +7.0323 | +0.06337 | -0.00466 | -0.039607 | -0.005781 | +0.436/+9.774/+10.887 |
| D_priv - T_priv | best | -0.2907 | -0.00492 | -0.00137 | +0.001040 | +0.000126 | -0.646/+0.401/-0.627 |
| D_direct - A_direct | last | -0.3445 | -0.00423 | +0.00074 | +0.000733 | +0.000115 | -0.400/-0.144/-0.490 |
| T_priv - legacy A | last | +7.4701 | +0.06993 | -0.00206 | -0.043706 | -0.006247 | +1.011/+9.867/+11.532 |
| D_priv - legacy A | last | +7.1794 | +0.06501 | -0.00343 | -0.042666 | -0.006121 | +0.364/+10.268/+10.905 |
| D_priv - T_priv | last | -0.2907 | -0.00492 | -0.00137 | +0.001040 | +0.000126 | -0.646/+0.401/-0.627 |

## Training trajectory and deployment

Verified persistent cache mirror at /root/gpufree-share/caches/haze-distill-topology-fix-seed42-attempt-03/abcd_dataset_cache. Per-file SHA256 values are recorded in durable_cache_mirror.json.

Every update is recorded in loss_trace.jsonl. Development metrics are evaluated every 1000 steps, including steps 3000–5000. Per-image and per-content-group CSVs are under each group's evaluations directory.

![Development macro PSNR by training step](development_psnr_curves.svg)
D_priv RGB-only exports: /root/gpufree-share/experiments/haze-distill-topology-fix-seed42/attempt_03/groups/D_priv/exports/best/rgb_student.ts and /root/gpufree-share/experiments/haze-distill-topology-fix-seed42/attempt_03/groups/D_priv/exports/last/rgb_student.ts.
Best export latency at batch 1 and 256x256 was 34.551 ms with 934,275 parameters.

These are seed42 development results. They do not establish multi-seed stability or external-domain generalization.
