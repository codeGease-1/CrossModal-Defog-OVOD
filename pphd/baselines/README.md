# Baseline models

`dehazeformer_official.py` adapts IDKiro/DehazeFormer at upstream commit `5af7c34d6f8e0784a88a2132a7add296bf99ca9c`. The `DehazeFormer-S` factory uses the upstream small-model definition and the upstream MIT license is included as `LICENSE_DehazeFormer.md`.

`GridDehazeNet` follows the authors' 3-row × 6-column attention grid, 4-layer residual dense blocks, and growth rate 16. Its measured count is 958,051 parameters. `FFA-Net` uses 3 groups × 19 blocks with 64 feature channels and has 4,455,913 parameters. These implementations are based on the authors' published architectures and public project references at `proteus1991/GridDehazeNet` and `zhilin007/FFA-Net`.

`AOD-Net` uses the five-layer K-estimation and image reconstruction formulation and has 1,761 parameters. All model counts are computed from instantiated trainable modules and recorded in the experiment reports. FFA-Net uses BF16 autocast and batch size 2 to fit the complete model on the 24-GiB RTX 4090. No block or channel reduction is used.

MixDehazeNet-S vendors the upstream AmeryXiong/MixDehazeNet model at 90a04740bf9d4443a0ac8f78d8bca3c5f81650cc with LICENSE_MixDehazeNet.md. Its RGB adapter implements upstream normalization using native PyTorch operators.
