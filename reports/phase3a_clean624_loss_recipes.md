# Phase 3A student loss recipes

All five recipes use the same student architecture. Write P for its output, J for the clear reference, and T_rgb/T_priv for the frozen teacher outputs. Pixel and output Charbonnier losses use epsilon 0.001. Feature terms apply a learned MiniKTM projection on the student and use channel-normalized cosine distance at enc_1 and bottleneck. Each enabled feature tap contributes its own coefficient of 0.10.

| Recipe | Pixel and edge on J | Feature distillation | Spatial RGB KD | Spatial privileged KD | Low-frequency supervision | High-frequency supervision |
|---|---|---|---|---|---|---|
| S0 | Charbonnier 1.00 + gradient L1 0.05 | off | off | off | off | off |
| E0 | same | T_rgb, 0.10 per tap | Charbonnier to T_rgb, 0.10 | off | off | off |
| E1 | same | T_priv, 0.10 per tap | off | uniform Charbonnier to T_priv, 0.10 | off | off |
| E2 | same | T_priv, 0.10 per tap | off | off | Charbonnier to LL(T_priv), 0.10, norm(1 + H) | Charbonnier to HF(J), 0.10, norm(2 - H) |
| E2_LL_J | same | T_priv, 0.10 per tap | off | off | Charbonnier to LL(J), 0.10, norm(1 + H) | Charbonnier to HF(J), 0.10, norm(2 - H) |

The LL loss is logged as privileged_output_ll for both frequency-split recipes. In E2_LL_J the numerical LL target is J. E1 logs privileged_output and consumes H in the privileged teacher forward pass. Its output loss uses a uniform spatial mean. The feature losses in these five recipes use a uniform spatial mean. The frequency terms use bilinearly resized detached H, normalization to unit per-image spatial mean, and unit weights for clear-identity samples. HF concatenates the three Haar detail bands on the channel axis. All five recipes have zero standalone L1 or SSIM coefficients. None of their active losses uses the reliability gamma.
