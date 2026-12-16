# Wave 2 final results

Seeds 42, 123 and 2026. Sample SD (ddof=1), conditional on fixed seed 42 teacher checkpoints. Last is primary. Best measures validation selection sensitivity. Independent units are student seeds. Evaluation domains and image crops do not supply additional seed replicates. Positive/tied/negative counts use unrounded differences. The measurements do not test equivalence.

Per-image metrics are in wave2_tier1_images.csv, wave2_tier2_images.csv. JSON includes all verification digests, per-seed summaries, selection epochs, paired differences and source paths. Seed 42 is re-evaluated with the shared code. Maximum absolute aggregate difference from archive 0.00091638. Grid uses a generator seeded per replicate.

Overlap-118 measures controlled sensitivity to training-set scene exposure. Moderate and Exposed45 coincide. Unexposed90 combines Thin and Thick. Replacement changes training content. DehazeFormer-S is exploratory (Wave 1 only).

## Paired PSNR with complementary SSIM

| Source>target | A minus B | Subset | 42 | 123 | 2026 | PSNR mean +/- SD | W/T/L | SSIM mean +/- SD |
|---|---|---|---|---|---|---|---|---|
| sate>sate/last | E_lupi - E_lupi_zero | Overall | +0.1462 | -0.4381 | -0.2964 | -0.1961 +/- 0.3048 | 1/0/2 | -0.0023 +/- 0.0018 |
| sate>sate/last | E_lupi - E0_u80 | Overall | -0.1322 | -0.4048 | -0.2719 | -0.2696 +/- 0.1363 | 0/0/3 | -0.0021 +/- 0.0003 |
| sate>sate/last | E1_u80 - E0_u80 | Overall | -0.0852 | +0.0106 | +0.0843 | 0.0032 +/- 0.0850 | 2/0/1 | -0.0004 +/- 0.0006 |
| sate>sate/last | E0_u80 - S0_hold80 | Overall | +2.2495 | +1.9351 | +2.0924 | 2.0923 +/- 0.1572 | 3/0/0 | 0.0162 +/- 0.0013 |
| sate>sate/last | S0_hold80_ov118 - S0_hold80 | Overall | +0.4571 | +0.7622 | +0.6143 | 0.6112 +/- 0.1526 | 3/0/0 | 0.0056 +/- 0.0026 |
| sate>sate/last | S0_hold80_ov118 - S0_hold80 | Thin | +0.8573 | +0.9991 | +0.8729 | 0.9098 +/- 0.0778 | 3/0/0 | 0.0071 +/- 0.0018 |
| sate>sate/last | S0_hold80_ov118 - S0_hold80 | Moderate | +0.3169 | +0.9255 | +0.5293 | 0.5906 +/- 0.3089 | 3/0/0 | 0.0040 +/- 0.0016 |
| sate>sate/last | S0_hold80_ov118 - S0_hold80 | Thick | +0.1970 | +0.3619 | +0.4405 | 0.3332 +/- 0.1243 | 3/0/0 | 0.0058 +/- 0.0043 |
| sate>sate/last | S0_hold80_ov118 - S0_hold80 | Exposed45 | +0.3169 | +0.9255 | +0.5293 | 0.5906 +/- 0.3089 | 3/0/0 | 0.0040 +/- 0.0016 |
| sate>sate/last | S0_hold80_ov118 - S0_hold80 | Unexposed90 | +0.5272 | +0.6805 | +0.6567 | 0.6215 +/- 0.0825 | 3/0/0 | 0.0065 +/- 0.0031 |
| sate>sate/last | GridDehazeNet_ov118 - GridDehazeNet | Overall | +0.2855 | -0.1767 | +0.4663 | 0.1917 +/- 0.3316 | 2/0/1 | 0.0013 +/- 0.0038 |
| sate>sate/last | GridDehazeNet_ov118 - GridDehazeNet | Thin | +0.4332 | -0.1620 | +1.6433 | 0.6382 +/- 0.9199 | 2/0/1 | 0.0028 +/- 0.0043 |
| sate>sate/last | GridDehazeNet_ov118 - GridDehazeNet | Moderate | +0.1326 | -0.1905 | -1.0611 | -0.3730 +/- 0.6174 | 1/0/2 | 0.0014 +/- 0.0026 |
| sate>sate/last | GridDehazeNet_ov118 - GridDehazeNet | Thick | +0.2906 | -0.1776 | +0.8168 | 0.3100 +/- 0.4975 | 2/0/1 | -0.0003 +/- 0.0062 |
| sate>sate/last | GridDehazeNet_ov118 - GridDehazeNet | Exposed45 | +0.1326 | -0.1905 | -1.0611 | -0.3730 +/- 0.6174 | 1/0/2 | 0.0014 +/- 0.0026 |
| sate>sate/last | GridDehazeNet_ov118 - GridDehazeNet | Unexposed90 | +0.3619 | -0.1698 | +1.2301 | 0.4741 +/- 0.7066 | 2/0/1 | 0.0013 +/- 0.0050 |
| sate>sate/best | E_lupi - E_lupi_zero | Overall | +1.2268 | -0.5465 | -0.6337 | 0.0155 +/- 1.0499 | 1/0/2 | -0.0001 +/- 0.0058 |
| sate>sate/best | E_lupi - E0_u80 | Overall | +0.0454 | -0.6332 | -0.6251 | -0.4043 +/- 0.3895 | 1/0/2 | -0.0026 +/- 0.0025 |
| sate>sate/best | E1_u80 - E0_u80 | Overall | -0.3831 | -0.9039 | +0.1678 | -0.3731 +/- 0.5359 | 1/0/2 | -0.0028 +/- 0.0030 |
| sate>sate/best | E0_u80 - S0_hold80 | Overall | +4.5213 | +2.0237 | +1.9140 | 2.8197 +/- 1.4747 | 3/0/0 | 0.0268 +/- 0.0170 |
| sate>sate/best | S0_hold80_ov118 - S0_hold80 | Overall | +1.6745 | +0.4996 | +0.5049 | 0.8930 +/- 0.6768 | 3/0/0 | 0.0109 +/- 0.0087 |
| sate>sate/best | S0_hold80_ov118 - S0_hold80 | Thin | +2.5078 | +0.7264 | +0.5756 | 1.2700 +/- 1.0747 | 3/0/0 | 0.0140 +/- 0.0143 |
| sate>sate/best | S0_hold80_ov118 - S0_hold80 | Moderate | +1.7103 | +0.7475 | +0.5299 | 0.9959 +/- 0.6282 | 3/0/0 | 0.0072 +/- 0.0048 |
| sate>sate/best | S0_hold80_ov118 - S0_hold80 | Thick | +0.8054 | +0.0247 | +0.4091 | 0.4131 +/- 0.3904 | 3/0/0 | 0.0116 +/- 0.0073 |
| sate>sate/best | S0_hold80_ov118 - S0_hold80 | Exposed45 | +1.7103 | +0.7475 | +0.5299 | 0.9959 +/- 0.6282 | 3/0/0 | 0.0072 +/- 0.0048 |
| sate>sate/best | S0_hold80_ov118 - S0_hold80 | Unexposed90 | +1.6566 | +0.3756 | +0.4923 | 0.8415 +/- 0.7083 | 3/0/0 | 0.0128 +/- 0.0107 |
| sate>sate/best | GridDehazeNet_ov118 - GridDehazeNet | Overall | -0.1336 | +0.1905 | -0.4030 | -0.1154 +/- 0.2971 | 1/0/2 | 0.0025 +/- 0.0012 |
| sate>sate/best | GridDehazeNet_ov118 - GridDehazeNet | Thin | -0.6948 | +0.4877 | -0.4288 | -0.2120 +/- 0.6204 | 1/0/2 | 0.0015 +/- 0.0014 |
| sate>sate/best | GridDehazeNet_ov118 - GridDehazeNet | Moderate | +0.8050 | -0.4564 | -0.1181 | 0.0768 +/- 0.6529 | 1/0/2 | 0.0039 +/- 0.0038 |
| sate>sate/best | GridDehazeNet_ov118 - GridDehazeNet | Thick | -0.5111 | +0.5401 | -0.6619 | -0.2110 +/- 0.6548 | 1/0/2 | 0.0022 +/- 0.0033 |
| sate>sate/best | GridDehazeNet_ov118 - GridDehazeNet | Exposed45 | +0.8050 | -0.4564 | -0.1181 | 0.0768 +/- 0.6529 | 1/0/2 | 0.0039 +/- 0.0038 |
| sate>sate/best | GridDehazeNet_ov118 - GridDehazeNet | Unexposed90 | -0.6029 | +0.5139 | -0.5454 | -0.2115 +/- 0.6288 | 1/0/2 | 0.0018 +/- 0.0020 |
| sate>rrshid/last | E_lupi - E_lupi_zero | Overall | +0.1754 | -0.0762 | -0.2586 | -0.0531 +/- 0.2179 | 1/0/2 | -0.0010 +/- 0.0053 |
| sate>rrshid/last | E_lupi - E0_u80 | Overall | -0.1607 | -0.2747 | -0.3096 | -0.2483 +/- 0.0779 | 0/0/3 | -0.0055 +/- 0.0021 |
| sate>rrshid/last | E1_u80 - E0_u80 | Overall | -0.0562 | -0.0773 | -0.0538 | -0.0624 +/- 0.0129 | 0/0/3 | -0.0011 +/- 0.0004 |
| sate>rrshid/last | E0_u80 - S0_hold80 | Overall | +0.0510 | +0.1212 | -0.2304 | -0.0194 +/- 0.1861 | 2/0/1 | 0.0004 +/- 0.0035 |
| sate>rice/last | E_lupi - E_lupi_zero | Overall | +0.2385 | +0.1814 | -0.2661 | 0.0513 +/- 0.2763 | 2/0/1 | 0.0014 +/- 0.0033 |
| sate>rice/last | E_lupi - E0_u80 | Overall | +0.3003 | -0.0066 | -0.6214 | -0.1092 +/- 0.4693 | 1/0/2 | -0.0016 +/- 0.0037 |
| sate>rice/last | E1_u80 - E0_u80 | Overall | +0.1655 | +0.0376 | -0.3489 | -0.0486 +/- 0.2678 | 2/0/1 | 0.0011 +/- 0.0045 |
| sate>rice/last | E0_u80 - S0_hold80 | Overall | +0.0233 | -0.2198 | +0.4848 | 0.0961 +/- 0.3579 | 2/0/1 | 0.0080 +/- 0.0160 |
| rrshid>rrshid/last | E1_u80 - E0_u80 | Overall | -0.0204 | -0.0593 | -0.1246 | -0.0681 +/- 0.0526 | 0/0/3 | -0.0007 +/- 0.0012 |
| rrshid>rrshid/last | E1_u80 - E0_u80 | Thick | +0.2287 | -0.5277 | -0.5467 | -0.2819 +/- 0.4423 | 1/0/2 | -0.0012 +/- 0.0053 |
| rrshid>rrshid/best | E1_u80 - E0_u80 | Overall | -0.4658 | -0.1010 | +0.2423 | -0.1082 +/- 0.3541 | 1/0/2 | -0.0026 +/- 0.0066 |
| rrshid>rrshid/best | E1_u80 - E0_u80 | Thick | -0.9426 | +0.2507 | +0.2995 | -0.1308 +/- 0.7035 | 2/0/1 | -0.0017 +/- 0.0107 |
| rrshid>sate/last | E1_u80 - E0_u80 | Overall | -0.4802 | -0.6532 | +0.7162 | -0.1391 +/- 0.7457 | 1/0/2 | 0.0022 +/- 0.0456 |
| rrshid>rice/last | E1_u80 - E0_u80 | Overall | -0.5615 | -0.8081 | -0.4158 | -0.5951 +/- 0.1983 | 0/0/3 | -0.0267 +/- 0.0064 |

## Aggregate by source, evaluation domain and checkpoint

| Source>target | Model | Subset | PSNR | SSIM |
|---|---|---|---|---|
| sate>sate/last | S0_hold80 | Overall | 20.9088 +/- 0.1042 | 0.8097 +/- 0.0006 |
| sate>sate/last | S0_hold80 | Thin | 20.1556 +/- 0.2647 | 0.8173 +/- 0.0015 |
| sate>sate/last | S0_hold80 | Moderate | 24.4037 +/- 0.1024 | 0.9106 +/- 0.0010 |
| sate>sate/last | S0_hold80 | Thick | 18.1671 +/- 0.0555 | 0.7012 +/- 0.0005 |
| sate>sate/last | E0_u80 | Overall | 23.0011 +/- 0.0668 | 0.8259 +/- 0.0008 |
| sate>sate/last | E0_u80 | Thin | 22.5910 +/- 0.1136 | 0.8340 +/- 0.0004 |
| sate>sate/last | E0_u80 | Moderate | 25.6325 +/- 0.2379 | 0.9149 +/- 0.0012 |
| sate>sate/last | E0_u80 | Thick | 20.7799 +/- 0.0521 | 0.7287 +/- 0.0013 |
| sate>sate/last | E1_u80 | Overall | 23.0043 +/- 0.0389 | 0.8254 +/- 0.0002 |
| sate>sate/last | E1_u80 | Thin | 22.5816 +/- 0.0529 | 0.8335 +/- 0.0010 |
| sate>sate/last | E1_u80 | Moderate | 25.6298 +/- 0.1422 | 0.9147 +/- 0.0009 |
| sate>sate/last | E1_u80 | Thick | 20.8016 +/- 0.0289 | 0.7281 +/- 0.0004 |
| sate>sate/last | E_lupi | Overall | 22.7315 +/- 0.1976 | 0.8237 +/- 0.0011 |
| sate>sate/last | E_lupi | Thin | 22.3445 +/- 0.0979 | 0.8325 +/- 0.0007 |
| sate>sate/last | E_lupi | Moderate | 25.3710 +/- 0.5882 | 0.9131 +/- 0.0023 |
| sate>sate/last | E_lupi | Thick | 20.4790 +/- 0.0380 | 0.7257 +/- 0.0008 |
| sate>sate/last | E_lupi_zero | Overall | 22.9276 +/- 0.1107 | 0.8260 +/- 0.0009 |
| sate>sate/last | E_lupi_zero | Thin | 22.7084 +/- 0.1234 | 0.8351 +/- 0.0008 |
| sate>sate/last | E_lupi_zero | Moderate | 25.4143 +/- 0.2394 | 0.9151 +/- 0.0010 |
| sate>sate/last | E_lupi_zero | Thick | 20.6599 +/- 0.1323 | 0.7279 +/- 0.0009 |
| sate>sate/last | S0_hold80_ov118 | Overall | 21.5199 +/- 0.2533 | 0.8153 +/- 0.0028 |
| sate>sate/last | S0_hold80_ov118 | Thin | 21.0654 +/- 0.3403 | 0.8244 +/- 0.0030 |
| sate>sate/last | S0_hold80_ov118 | Moderate | 24.9942 +/- 0.3432 | 0.9145 +/- 0.0012 |
| sate>sate/last | S0_hold80_ov118 | Thick | 18.5003 +/- 0.1796 | 0.7070 +/- 0.0047 |
| sate>sate/last | GridDehazeNet | Overall | 23.0434 +/- 0.4676 | 0.8301 +/- 0.0056 |
| sate>sate/last | GridDehazeNet | Thin | 23.5200 +/- 0.7829 | 0.8461 +/- 0.0042 |
| sate>sate/last | GridDehazeNet | Moderate | 25.1167 +/- 0.4964 | 0.9029 +/- 0.0033 |
| sate>sate/last | GridDehazeNet | Thick | 20.4934 +/- 0.5308 | 0.7412 +/- 0.0100 |
| sate>sate/last | GridDehazeNet_ov118 | Overall | 23.2351 +/- 0.3032 | 0.8314 +/- 0.0027 |
| sate>sate/last | GridDehazeNet_ov118 | Thin | 24.1582 +/- 0.6383 | 0.8490 +/- 0.0029 |
| sate>sate/last | GridDehazeNet_ov118 | Moderate | 24.7437 +/- 0.1611 | 0.9043 +/- 0.0006 |
| sate>sate/last | GridDehazeNet_ov118 | Thick | 20.8033 +/- 0.3380 | 0.7409 +/- 0.0047 |
| sate>sate/best | S0_hold80 | Overall | 19.8636 +/- 1.3068 | 0.7973 +/- 0.0159 |
| sate>sate/best | S0_hold80 | Thin | 18.8380 +/- 1.6229 | 0.8029 +/- 0.0189 |
| sate>sate/best | S0_hold80 | Moderate | 23.4536 +/- 1.2092 | 0.9043 +/- 0.0071 |
| sate>sate/best | S0_hold80 | Thick | 17.2991 +/- 1.1138 | 0.6846 +/- 0.0217 |
| sate>sate/best | E0_u80 | Overall | 22.6832 +/- 0.2255 | 0.8241 +/- 0.0013 |
| sate>sate/best | E0_u80 | Thin | 22.1824 +/- 0.3392 | 0.8317 +/- 0.0024 |
| sate>sate/best | E0_u80 | Moderate | 25.4230 +/- 0.4817 | 0.9144 +/- 0.0022 |
| sate>sate/best | E0_u80 | Thick | 20.4444 +/- 0.0720 | 0.7262 +/- 0.0005 |
| sate>sate/best | E1_u80 | Overall | 22.3102 +/- 0.4202 | 0.8213 +/- 0.0026 |
| sate>sate/best | E1_u80 | Thin | 21.5563 +/- 0.4324 | 0.8273 +/- 0.0030 |
| sate>sate/best | E1_u80 | Moderate | 25.1839 +/- 0.4354 | 0.9135 +/- 0.0018 |
| sate>sate/best | E1_u80 | Thick | 20.1904 +/- 0.4102 | 0.7230 +/- 0.0037 |
| sate>sate/best | E_lupi | Overall | 22.2789 +/- 0.5778 | 0.8215 +/- 0.0037 |
| sate>sate/best | E_lupi | Thin | 21.7347 +/- 0.5835 | 0.8288 +/- 0.0042 |
| sate>sate/best | E_lupi | Moderate | 24.9707 +/- 0.9902 | 0.9115 +/- 0.0047 |
| sate>sate/best | E_lupi | Thick | 20.1315 +/- 0.2538 | 0.7242 +/- 0.0040 |
| sate>sate/best | E_lupi_zero | Overall | 22.2634 +/- 0.4995 | 0.8216 +/- 0.0030 |
| sate>sate/best | E_lupi_zero | Thin | 21.9157 +/- 0.4474 | 0.8300 +/- 0.0025 |
| sate>sate/best | E_lupi_zero | Moderate | 24.8995 +/- 0.6720 | 0.9129 +/- 0.0026 |
| sate>sate/best | E_lupi_zero | Thick | 19.9750 +/- 0.5231 | 0.7219 +/- 0.0044 |
| sate>sate/best | S0_hold80_ov118 | Overall | 20.7566 +/- 0.6332 | 0.8082 +/- 0.0072 |
| sate>sate/best | S0_hold80_ov118 | Thin | 20.1079 +/- 0.6582 | 0.8170 +/- 0.0057 |
| sate>sate/best | S0_hold80_ov118 | Moderate | 24.4495 +/- 0.5931 | 0.9115 +/- 0.0024 |
| sate>sate/best | S0_hold80_ov118 | Thick | 17.7122 +/- 0.7994 | 0.6962 +/- 0.0147 |
| sate>sate/best | GridDehazeNet | Overall | 23.0022 +/- 0.1593 | 0.8305 +/- 0.0020 |
| sate>sate/best | GridDehazeNet | Thin | 23.4778 +/- 0.3785 | 0.8464 +/- 0.0006 |
| sate>sate/best | GridDehazeNet | Moderate | 25.3229 +/- 0.8043 | 0.9046 +/- 0.0042 |
| sate>sate/best | GridDehazeNet | Thick | 20.2059 +/- 0.1046 | 0.7407 +/- 0.0038 |
| sate>sate/best | GridDehazeNet_ov118 | Overall | 22.8868 +/- 0.4123 | 0.8331 +/- 0.0007 |
| sate>sate/best | GridDehazeNet_ov118 | Thin | 23.2658 +/- 0.6603 | 0.8479 +/- 0.0009 |
| sate>sate/best | GridDehazeNet_ov118 | Moderate | 25.3997 +/- 0.1612 | 0.9084 +/- 0.0019 |
| sate>sate/best | GridDehazeNet_ov118 | Thick | 19.9949 +/- 0.5555 | 0.7429 +/- 0.0005 |
| sate>rrshid/last | S0_hold80 | Overall | 8.2850 +/- 0.1382 | 0.4233 +/- 0.0027 |
| sate>rrshid/last | S0_hold80 | Thin | 12.1281 +/- 0.1871 | 0.4850 +/- 0.0038 |
| sate>rrshid/last | S0_hold80 | Moderate | 7.9506 +/- 0.1389 | 0.4151 +/- 0.0028 |
| sate>rrshid/last | S0_hold80 | Thick | 6.5852 +/- 0.1155 | 0.4058 +/- 0.0023 |
| sate>rrshid/last | E0_u80 | Overall | 8.2656 +/- 0.0489 | 0.4238 +/- 0.0008 |
| sate>rrshid/last | E0_u80 | Thin | 12.2694 +/- 0.0990 | 0.4899 +/- 0.0013 |
| sate>rrshid/last | E0_u80 | Moderate | 7.9446 +/- 0.0515 | 0.4156 +/- 0.0010 |
| sate>rrshid/last | E0_u80 | Thick | 6.4007 +/- 0.0430 | 0.4027 +/- 0.0012 |
| sate>rrshid/last | E1_u80 | Overall | 8.2032 +/- 0.0388 | 0.4226 +/- 0.0004 |
| sate>rrshid/last | E1_u80 | Thin | 11.9408 +/- 0.0133 | 0.4831 +/- 0.0014 |
| sate>rrshid/last | E1_u80 | Moderate | 7.9142 +/- 0.0576 | 0.4151 +/- 0.0009 |
| sate>rrshid/last | E1_u80 | Thick | 6.4257 +/- 0.0089 | 0.4035 +/- 0.0001 |
| sate>rrshid/last | E_lupi | Overall | 8.0173 +/- 0.1063 | 0.4183 +/- 0.0026 |
| sate>rrshid/last | E_lupi | Thin | 11.7309 +/- 0.1369 | 0.4782 +/- 0.0044 |
| sate>rrshid/last | E_lupi | Moderate | 7.7218 +/- 0.0988 | 0.4106 +/- 0.0024 |
| sate>rrshid/last | E_lupi | Thick | 6.2799 +/- 0.1291 | 0.4002 +/- 0.0029 |
| sate>rrshid/last | E_lupi_zero | Overall | 8.0704 +/- 0.1172 | 0.4193 +/- 0.0027 |
| sate>rrshid/last | E_lupi_zero | Thin | 11.7679 +/- 0.2778 | 0.4787 +/- 0.0059 |
| sate>rrshid/last | E_lupi_zero | Moderate | 7.7860 +/- 0.1086 | 0.4119 +/- 0.0026 |
| sate>rrshid/last | E_lupi_zero | Thick | 6.3071 +/- 0.0303 | 0.4007 +/- 0.0008 |
| sate>rice/last | S0_hold80 | Overall | 18.6310 +/- 0.2046 | 0.8058 +/- 0.0184 |
| sate>rice/last | E0_u80 | Overall | 18.7271 +/- 0.3264 | 0.8137 +/- 0.0030 |
| sate>rice/last | E1_u80 | Overall | 18.6785 +/- 0.0588 | 0.8148 +/- 0.0015 |
| sate>rice/last | E_lupi | Overall | 18.6179 +/- 0.1462 | 0.8121 +/- 0.0007 |
| sate>rice/last | E_lupi_zero | Overall | 18.5666 +/- 0.1533 | 0.8107 +/- 0.0031 |
| rrshid>rrshid/last | E0_u80 | Overall | 21.9975 +/- 0.0435 | 0.6741 +/- 0.0015 |
| rrshid>rrshid/last | E0_u80 | Thin | 23.6560 +/- 0.0971 | 0.7336 +/- 0.0013 |
| rrshid>rrshid/last | E0_u80 | Moderate | 21.9955 +/- 0.0267 | 0.6701 +/- 0.0011 |
| rrshid>rrshid/last | E0_u80 | Thick | 20.7751 +/- 0.2669 | 0.6437 +/- 0.0032 |
| rrshid>rrshid/last | E1_u80 | Overall | 21.9294 +/- 0.0545 | 0.6734 +/- 0.0012 |
| rrshid>rrshid/last | E1_u80 | Thin | 23.7378 +/- 0.1623 | 0.7342 +/- 0.0029 |
| rrshid>rrshid/last | E1_u80 | Moderate | 21.9573 +/- 0.0380 | 0.6692 +/- 0.0011 |
| rrshid>rrshid/last | E1_u80 | Thick | 20.4932 +/- 0.2534 | 0.6425 +/- 0.0025 |
| rrshid>rrshid/best | E0_u80 | Overall | 21.4784 +/- 0.2101 | 0.6640 +/- 0.0056 |
| rrshid>rrshid/best | E0_u80 | Thin | 22.9968 +/- 0.2472 | 0.7201 +/- 0.0076 |
| rrshid>rrshid/best | E0_u80 | Moderate | 21.6287 +/- 0.1753 | 0.6616 +/- 0.0051 |
| rrshid>rrshid/best | E0_u80 | Thick | 19.8367 +/- 0.3584 | 0.6305 +/- 0.0064 |
| rrshid>rrshid/best | E1_u80 | Overall | 21.3702 +/- 0.1471 | 0.6614 +/- 0.0012 |
| rrshid>rrshid/best | E1_u80 | Thin | 22.7963 +/- 0.1390 | 0.7144 +/- 0.0009 |
| rrshid>rrshid/best | E1_u80 | Moderate | 21.5471 +/- 0.1555 | 0.6594 +/- 0.0017 |
| rrshid>rrshid/best | E1_u80 | Thick | 19.7059 +/- 0.3947 | 0.6289 +/- 0.0048 |
| rrshid>sate/last | E0_u80 | Overall | 15.6033 +/- 0.5832 | 0.5303 +/- 0.0275 |
| rrshid>sate/last | E0_u80 | Thin | 15.4113 +/- 1.0585 | 0.5908 +/- 0.0321 |
| rrshid>sate/last | E0_u80 | Moderate | 16.7400 +/- 0.5616 | 0.5716 +/- 0.0472 |
| rrshid>sate/last | E0_u80 | Thick | 14.6585 +/- 0.3070 | 0.4286 +/- 0.0183 |
| rrshid>sate/last | E1_u80 | Overall | 15.4642 +/- 0.1862 | 0.5325 +/- 0.0205 |
| rrshid>sate/last | E1_u80 | Thin | 15.1439 +/- 0.2570 | 0.5880 +/- 0.0249 |
| rrshid>sate/last | E1_u80 | Moderate | 16.7910 +/- 0.1940 | 0.5913 +/- 0.0215 |
| rrshid>sate/last | E1_u80 | Thick | 14.4576 +/- 0.1874 | 0.4183 +/- 0.0185 |
| rrshid>rice/last | E0_u80 | Overall | 16.2467 +/- 0.1781 | 0.6966 +/- 0.0085 |
| rrshid>rice/last | E1_u80 | Overall | 15.6516 +/- 0.0937 | 0.6699 +/- 0.0020 |

## NMS on cloned raw predictions, 400 development frames

| Arm | NMS (clear = CUDA) | AP50 | AP50:95 | Car | Truck | Bus | Boxes | Max AP gap |
|---|---|---|---|---|---|---|---|---|
| Raw | legacy | 0.360495 | 0.245738 | 0.679534 | 0.146166 | 0.255787 | 73444 | 0.00000000 |
| Raw | clear | 0.360495 | 0.245738 | 0.679534 | 0.146166 | 0.255787 | 73444 | 0.00000000 |
| E1_u80 | legacy | 0.334260 | 0.216813 | 0.685239 | 0.107680 | 0.209862 | 72270 | 0.00000000 |
| E1_u80 | clear | 0.334260 | 0.216813 | 0.685239 | 0.107680 | 0.209862 | 72270 | 0.00000000 |

NMS passed. 4 swapped dimensions in 200 test images. Use JPEG geometry with unchanged annotations. Detector AP uses a 640 letterboxed canvas. YOLO11s clear is primary. NMS thresholds and mapping follow Wave 1.

## One-shot development-independent evaluation

| Detector | Front | AP50 | AP50:95 | Car | Truck | Bus | Recall50 | AP50 delta pp |
|---|---|---|---|---|---|---|---|---|
| clear | Raw | 0.3129 | 0.2091 | 0.6304 | 0.0582 | 0.2500 | 0.4964 | +0.000 |
| clear | S0 | 0.3214 | 0.2052 | 0.6231 | 0.0871 | 0.2539 | 0.5285 | +0.847 |
| clear | E0_u80 | 0.3158 | 0.2075 | 0.6326 | 0.0704 | 0.2442 | 0.5043 | +0.288 |
| clear | E1_u80 | 0.3077 | 0.2029 | 0.6407 | 0.0596 | 0.2227 | 0.5053 | -0.520 |
| clear | MixDehazeNet-S | 0.2523 | 0.1659 | 0.5415 | 0.0458 | 0.1697 | 0.4541 | -6.056 |
| clear | DehazeFormer-S | 0.2940 | 0.1932 | 0.5977 | 0.0593 | 0.2250 | 0.4823 | -1.888 |
| COCO | Raw | 0.3189 | 0.2176 | 0.4136 | 0.1448 | 0.3983 | 0.5225 | +0.000 |
| COCO | S0 | 0.2557 | 0.1716 | 0.3514 | 0.1092 | 0.3064 | 0.4104 | -6.322 |
| COCO | E0_u80 | 0.2696 | 0.1839 | 0.3586 | 0.1066 | 0.3436 | 0.4203 | -4.930 |
| COCO | E1_u80 | 0.2682 | 0.1828 | 0.3692 | 0.1026 | 0.3327 | 0.4213 | -5.072 |
| COCO | MixDehazeNet-S | 0.2618 | 0.1757 | 0.3514 | 0.1034 | 0.3306 | 0.4269 | -5.708 |
| COCO | DehazeFormer-S | 0.2792 | 0.1920 | 0.3611 | 0.1105 | 0.3659 | 0.4401 | -3.972 |

RTX 4090, batch one, 30 warmup and 120 paired measured frames. GPU-resident 720p FP16, restoration at input size, letterbox to 640, clear detector, CUDA NMS and class mapping. Synchronized wall time excludes host transfer and video I/O.

## Latency

| Front | p50 ms | p95 ms | 33.33 ms p95 |
|---|---|---|---|
| Raw | 7.926 | 8.274 | pass |
| E0_u80 | 19.533 | 19.630 | pass |
| MixDehazeNet-S | 60.034 | 60.184 | miss |
| DehazeFormer-S | 64.038 | 64.185 | miss |

## Locked questions

- H1 sate>sate/last E_lupi - E_lupi_zero Overall -0.1961 +/- 0.3048 dB (mixed or tied) · sate>sate/best E_lupi - E_lupi_zero Overall 0.0155 +/- 1.0499 dB (mixed or tied)
- H2 sate>sate/last E_lupi - E0_u80 Overall -0.2696 +/- 0.1363 dB (negative 3/3) · sate>sate/best E_lupi - E0_u80 Overall -0.4043 +/- 0.3895 dB (mixed or tied)
- H3 sate>sate/last E1_u80 - E0_u80 Overall 0.0032 +/- 0.0850 dB (mixed or tied) · sate>sate/best E1_u80 - E0_u80 Overall -0.3731 +/- 0.5359 dB (mixed or tied) · rrshid>rrshid/last E1_u80 - E0_u80 Overall -0.0681 +/- 0.0526 dB (negative 3/3) · rrshid>rrshid/last E1_u80 - E0_u80 Thick -0.2819 +/- 0.4423 dB (mixed or tied)
- H4 sate>sate/last S0_hold80_ov118 - S0_hold80 Overall 0.6112 +/- 0.1526 dB (positive 3/3) · sate>sate/last GridDehazeNet_ov118 - GridDehazeNet Overall 0.1917 +/- 0.3316 dB (mixed or tied)
- H5 clear ap50, 2/5 above Raw, delta range -6.056 to +0.847 pp. · clear ap5095, 0/5 above Raw, delta range -4.323 to -0.158 pp. · COCO ap50, 0/5 above Raw, delta range -6.322 to -3.972 pp. · COCO ap5095, 0/5 above Raw, delta range -4.604 to -2.556 pp. · Deadline met by Raw, E0_u80.

Elapsed wall time 8.366 h.
