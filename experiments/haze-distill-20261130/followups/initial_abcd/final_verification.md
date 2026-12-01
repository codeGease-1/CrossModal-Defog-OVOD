# Final verification addendum

Experiment root: /root/gpufree-share/experiments/haze-distill-abcd-seed42-20261201

- A, B, C and D all completed 8000 optimizer updates.
- Every group has best.pth, last.pth, latest.pth and COMPLETE.json.
- Every group has best and last RGB-only exports with benchmark.json.
- run.log has no failure, exception, or recovery record.
- Train and development counts are 6088 and 983. Historical exposed test pairs: 989. Read: false.

## Final comparison

| method | best step | best macro PSNR | best macro SSIM | clear-input MAE | high-H MSE | low-H MSE | step-8000 PSNR | step-8000 SSIM | train sec | peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 7000 | 19.480365 | 0.837210 | 0.020532 | 0.04873587 | 0.00739864 | 19.333266 | 0.835576 | 517.13 | 0.819 |
| B | 3000 | 17.935539 | 0.819631 | 0.030986 | 0.06844862 | 0.01011862 | 17.135387 | 0.814152 | 566.79 | 1.105 |
| C | 3000 | 17.979222 | 0.820592 | 0.031168 | 0.06777701 | 0.00996181 | 17.173329 | 0.814855 | 453.56 | 1.108 |
| D | 3000 | 17.944705 | 0.819973 | 0.030844 | 0.06818388 | 0.01007226 | 17.154649 | 0.814479 | 482.18 | 1.111 |

Pairwise deltas, best and step-8000 respectively:
- B-A: -1.544826, -2.197879
- D-B: +0.009166, +0.019262
- D-C: -0.034516, -0.018680

## RGB-only deployment

All best exports use input [1,3,256,256], 934275 parameters, and contain no teacher, H estimator, or projection head.

- A 1.6073 ms mean latency, 212319232 bytes peak
- B 1.5782 ms mean latency, 219817984 bytes peak
- C 1.5950 ms mean latency, 223567360 bytes peak
- D 1.6047 ms mean latency, 201071104 bytes peak

## Decision

D is slightly above B but below C at both selection points. The current H-weighted configuration is not validated as the best method and should not advance directly to multi-seed confirmation. The next H study should change the distillation target or prompt use before repeating the same A-D protocol.

Frozen H SHA256: a94bd3c8db28358bc4743081fcc6bf4fd7ae263fa1fb68f380c777cce25bd800
Frozen teacher SHA256: 3441b670738e862348f7c5657fc2cd5b67f3cbb373936fdeabe4b9e61b34495b
Training trace SHA256: 5bcb7abaaeee677eecba545437b8ac4eabb58ccf8316fdbf25c8daa916ba5694
Base HEAD: d3b057966e5d59a0e6947a3b489c1e1f82c11d5b
Branch: codex/haze-distill
