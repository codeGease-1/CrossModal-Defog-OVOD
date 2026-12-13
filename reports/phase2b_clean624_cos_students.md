# Phase 2B clean624 Cosine students from epoch-100 teachers

SateHaze1k manifest 3c860f51fddfb144fc43ac4755cc3a19d1a12ff8700445cb32961ef506580fce fixes the 624/158/135 split. The runs use seed 42, 256 crops, 100 epochs and AdamW CosineAnnealingLR from 2e-4 to 1e-6. RGB-KD and privileged KD use the verified epoch-100 teacher weights. The two reliability variants use gamma 16.52925366 and the privileged variants reuse the frozen H.

## Last checkpoints at epoch 100

| Arm | Thin | Moderate | Thick | Overall | Overall ΔPSNR vs S0 | Overall ΔPSNR vs E2 |
|---|---:|---:|---:|---:|---:|---:|
| S0 | 19.3696 / 0.8103 | 23.6759 / 0.9085 | 16.5998 / 0.6756 | 19.8818 / 0.7981 | +0.0000 | -1.9601 |
| E0 | 20.9525 / 0.8225 | 24.9634 / 0.9145 | 19.1878 / 0.7087 | 21.7012 / 0.8153 | +1.8195 | -0.1407 |
| E1 | 21.1212 / 0.8239 | 25.5193 / 0.9148 | 19.6584 / 0.7147 | 22.0996 / 0.8178 | +2.2179 | +0.2577 |
| E2 | 20.8768 / 0.8225 | 25.2884 / 0.9153 | 19.3604 / 0.7118 | 21.8419 / 0.8165 | +1.9601 | +0.0000 |
| E2_no_LL_H | 20.9684 / 0.8230 | 25.2332 / 0.9150 | 19.2370 / 0.7104 | 21.8129 / 0.8162 | +1.9311 | -0.0290 |
| E2_HF_Tpriv | 20.9669 / 0.8237 | 25.4594 / 0.9157 | 19.5771 / 0.7156 | 22.0011 / 0.8183 | +2.1194 | +0.1593 |
| E2_LL_J | 21.2793 / 0.8262 | 25.2583 / 0.9146 | 19.7142 / 0.7178 | 22.0840 / 0.8195 | +2.2022 | +0.2421 |
| E2_LL_rel | 20.7803 / 0.8220 | 25.3219 / 0.9150 | 19.2782 / 0.7105 | 21.7935 / 0.8158 | +1.9117 | -0.0484 |
| E2_LL_H_rel | 21.1219 / 0.8246 | 25.3930 / 0.9149 | 19.3973 / 0.7126 | 21.9707 / 0.8174 | +2.0890 | +0.1288 |

## Best checkpoints selected on Val

| Arm | Thin | Moderate | Thick | Overall | Overall ΔPSNR vs S0 | Overall ΔPSNR vs E2 | Epoch | Val final-five range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 | 18.8379 / 0.8053 | 23.3944 / 0.9068 | 16.4584 / 0.6737 | 19.5636 / 0.7953 | +0.0000 | -2.2046 | 76 | 0.0776 |
| E0 | 20.2658 / 0.8175 | 24.6782 / 0.9124 | 18.5797 / 0.7013 | 21.1746 / 0.8104 | +1.6110 | -0.5936 | 73 | 0.0854 |
| E1 | 20.9910 / 0.8230 | 25.5013 / 0.9146 | 19.6735 / 0.7148 | 22.0553 / 0.8175 | +2.4917 | +0.2871 | 92 | 0.1703 |
| E2 | 20.7246 / 0.8214 | 25.2488 / 0.9151 | 19.3312 / 0.7114 | 21.7682 / 0.8160 | +2.2046 | +0.0000 | 92 | 0.1601 |
| E2_no_LL_H | 20.8432 / 0.8222 | 25.1978 / 0.9148 | 19.2400 / 0.7104 | 21.7603 / 0.8158 | +2.1968 | -0.0079 | 92 | 0.1513 |
| E2_HF_Tpriv | 20.0697 / 0.8170 | 25.0535 / 0.9141 | 18.1688 / 0.7001 | 21.0974 / 0.8104 | +1.5338 | -0.6708 | 63 | 0.1614 |
| E2_LL_J | 21.1030 / 0.8250 | 25.2618 / 0.9144 | 19.6386 / 0.7169 | 22.0011 / 0.8188 | +2.4375 | +0.2329 | 92 | 0.1463 |
| E2_LL_rel | 20.6156 / 0.8208 | 25.3233 / 0.9149 | 19.2388 / 0.7101 | 21.7259 / 0.8152 | +2.1623 | -0.0423 | 92 | 0.1725 |
| E2_LL_H_rel | 20.9996 / 0.8238 | 25.3679 / 0.9147 | 19.4425 / 0.7129 | 21.9367 / 0.8171 | +2.3731 | +0.1685 | 92 | 0.1383 |

## Prespecified comparisons

| Comparison | Last ΔThick | Last ΔOverall | Best ΔThick | Best ΔOverall |
|---|---:|---:|---:|---:|
| E2_no_LL_H vs E2 | -0.1234 / -0.0013 | -0.0290 / -0.0004 | -0.0912 / -0.0010 | -0.0079 / -0.0002 |
| E2_HF_Tpriv vs E2 | +0.2167 / +0.0038 | +0.1593 / +0.0018 | -1.1624 / -0.0113 | -0.6708 / -0.0056 |
| E2_LL_J vs E2 | +0.3538 / +0.0060 | +0.2421 / +0.0030 | +0.3073 / +0.0056 | +0.2329 / +0.0028 |
| E2_LL_rel vs E2 | -0.0822 / -0.0012 | -0.0484 / -0.0007 | -0.0925 / -0.0013 | -0.0423 / -0.0007 |
| E2_LL_H_rel vs E2 | +0.0369 / +0.0008 | +0.1288 / +0.0008 | +0.1113 / +0.0015 | +0.1685 / +0.0012 |
| E2_LL_H_rel vs E2_LL_rel | +0.1191 / +0.0020 | +0.1773 / +0.0015 | +0.2038 / +0.0028 | +0.2108 / +0.0019 |
| E2_LL_H_rel vs E2_LL_J | -0.3169 / -0.0052 | -0.1132 / -0.0022 | -0.1960 / -0.0040 | -0.0644 / -0.0017 |
| E2_LL_H_rel vs E0 | +0.2096 / +0.0038 | +0.2695 / +0.0021 | +0.8628 / +0.0116 | +0.7621 / +0.0067 |

For last, E2_no_LL_H has the largest observed Thick PSNR loss against E2 (-0.1234 dB) among the five tested changes.

For best, E2_HF_Tpriv has the largest observed Thick PSNR loss against E2 (-1.1624 dB) among the five tested changes.

## Measured training time

| Arm | Training wall |
|---|---:|
| S0 | 00:53:10 |
| E0 | 00:20:35 |
| E1 | 00:23:40 |
| E2 | 00:19:56 |
| E2_no_LL_H | 00:20:00 |
| E2_HF_Tpriv | 00:18:53 |
| E2_LL_J | 00:18:51 |
| E2_LL_rel | 00:20:41 |
| E2_LL_H_rel | 00:19:07 |

Serial training time 03:34:54.

Each Test entry averages per-image PSNR and SSIM. The diagnostics describe the measured seed-42 run on the locked three-tier archive.

S0 read the persistent dataset directly. The other eight arms used a node-local read cache of 1,564 byte-verified Train/Val files sourced from the same locked manifest. Test evaluation read the archived test pairs directly.

## Thick comparison against the uniform privileged baseline

For last, E2 is -0.2980 dB relative to E1 on Thick. Switching only the LL target to the clean reference changes E2 by +0.3538 dB, while switching only the HF target to the teacher changes E2 by +0.2167 dB.

For best, E2 is -0.3423 dB relative to E1 on Thick. Switching only the LL target to the clean reference changes E2 by +0.3073 dB, while switching only the HF target to the teacher changes E2 by -1.1624 dB.
