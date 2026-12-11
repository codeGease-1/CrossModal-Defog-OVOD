# Phase 1 scene-overlap audit

Both original split scripts shuffle image pairs. No source-scene or geographic grouping key is present. SateHaze1k train and validation have mixed and unlabelled haze severity. The tracked RICE1 manifest records filenames, paired paths and split membership.

Read only clear targets from the existing train, validation and historically evaluated test splits. Used SHA-256 of decoded RGB with dimensions, 32×32 mean-centred grayscale cosine and 63 AC-coefficient DCT pHash bits. Top 20 per split pair, sorted by exact match, cosine and Hamming distance.

Exact matches confirm shared clear targets. A second pass registers each top-20 pair with full-resolution grayscale phase correlation and requires at least 80% overlap, phase peak ≥ 0.30 and aligned mean-centred cosine ≥ 0.95. This verifies shared image content past simple file duplication. Whole-tile retrieval and top-20 registration cannot rule out additional overlap, especially displaced, adjacent or disjoint crops.

## SateHaze1k

Manifest: 4ed0fd03f6478206e5f2a3d253b74707deca46d2fa51bb2872c3f5dc951a1dc5. Counts: train=810, val=90, test=135.

### train vs val

72900 pairs. Exact RGB duplicates: **1** involving **1 train** and **1 val** entries. Same stem: **0** pairs (0 exact). Non-identical candidates with cosine ≥ 0.95 and Hamming ≤ 8: **2**.

<details><summary>All exact duplicate target pairs</summary>

- Distributed_haze1k/train/target/702.png ↔ Distributed_haze1k/train/target/100.png

</details>

| Left GT (haze tier) | Right GT (haze tier) | Cosine | pHash Hamming / 63 | Exact RGB |
|---|---|---:|---:|---|
| Distributed_haze1k/train/target/702.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/100.png (Mixed (unlabelled)) | 1.000000 | 0 | yes |
| Distributed_haze1k/train/target/086.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/778.png (Mixed (unlabelled)) | 0.998497 | 2 |  |
| Distributed_haze1k/train/target/879.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/604.png (Mixed (unlabelled)) | 0.984418 | 4 |  |
| Distributed_haze1k/train/target/058.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/047.png (Mixed (unlabelled)) | 0.947432 | 4 |  |
| Distributed_haze1k/train/target/730.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/104.png (Mixed (unlabelled)) | 0.941986 | 6 |  |
| Distributed_haze1k/train/target/674.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/734.png (Mixed (unlabelled)) | 0.917467 | 2 |  |
| Distributed_haze1k/train/target/099.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/105.png (Mixed (unlabelled)) | 0.904474 | 2 |  |
| Distributed_haze1k/train/target/139.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/430.png (Mixed (unlabelled)) | 0.877080 | 0 |  |
| Distributed_haze1k/train/target/283.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/282.png (Mixed (unlabelled)) | 0.863300 | 8 |  |
| Distributed_haze1k/train/target/505.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/759.png (Mixed (unlabelled)) | 0.838794 | 10 |  |
| Distributed_haze1k/train/target/126.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/104.png (Mixed (unlabelled)) | 0.811967 | 8 |  |
| Distributed_haze1k/train/target/127.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/072.png (Mixed (unlabelled)) | 0.807001 | 18 |  |
| Distributed_haze1k/train/target/093.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/655.png (Mixed (unlabelled)) | 0.804780 | 18 |  |
| Distributed_haze1k/train/target/631.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/095.png (Mixed (unlabelled)) | 0.797410 | 22 |  |
| Distributed_haze1k/train/target/101.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/090.png (Mixed (unlabelled)) | 0.783738 | 8 |  |
| Distributed_haze1k/train/target/864.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/604.png (Mixed (unlabelled)) | 0.781506 | 12 |  |
| Distributed_haze1k/train/target/320.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/234.png (Mixed (unlabelled)) | 0.765576 | 10 |  |
| Distributed_haze1k/train/target/269.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/651.png (Mixed (unlabelled)) | 0.758394 | 18 |  |
| Distributed_haze1k/train/target/127.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/082.png (Mixed (unlabelled)) | 0.742368 | 20 |  |
| Distributed_haze1k/train/target/071.png (Mixed (unlabelled)) | Distributed_haze1k/train/target/095.png (Mixed (unlabelled)) | 0.739947 | 18 |  |

Registered matches in the top-20 shortlist: **19 pairs** involving **18 train** and **16 val** entries.

| Left GT | Right GT | Shift (y, x) in pixels | Overlap | Phase peak | Aligned cosine |
|---|---|---:|---:|---:|---:|
| Distributed_haze1k/train/target/702.png | Distributed_haze1k/train/target/100.png | (0, 0) | 1.000 | 1.000 | 1.000000 |
| Distributed_haze1k/train/target/086.png | Distributed_haze1k/train/target/778.png | (0, 1) | 0.998 | 0.731 | 0.990059 |
| Distributed_haze1k/train/target/879.png | Distributed_haze1k/train/target/604.png | (-1, -4) | 0.990 | 0.690 | 0.986436 |
| Distributed_haze1k/train/target/058.png | Distributed_haze1k/train/target/047.png | (6, -6) | 0.977 | 0.785 | 0.983384 |
| Distributed_haze1k/train/target/730.png | Distributed_haze1k/train/target/104.png | (-3, -6) | 0.982 | 0.678 | 0.986766 |
| Distributed_haze1k/train/target/674.png | Distributed_haze1k/train/target/734.png | (-4, -6) | 0.981 | 0.650 | 0.984958 |
| Distributed_haze1k/train/target/099.png | Distributed_haze1k/train/target/105.png | (5, 10) | 0.971 | 0.684 | 0.988656 |
| Distributed_haze1k/train/target/139.png | Distributed_haze1k/train/target/430.png | (11, 0) | 0.979 | 0.722 | 0.980798 |
| Distributed_haze1k/train/target/283.png | Distributed_haze1k/train/target/282.png | (-9, 9) | 0.965 | 0.607 | 0.988325 |
| Distributed_haze1k/train/target/505.png | Distributed_haze1k/train/target/759.png | (-6, 20) | 0.950 | 0.661 | 0.987427 |
| Distributed_haze1k/train/target/126.png | Distributed_haze1k/train/target/104.png | (-4, 11) | 0.971 | 0.683 | 0.986824 |
| Distributed_haze1k/train/target/127.png | Distributed_haze1k/train/target/072.png | (-26, 24) | 0.905 | 0.696 | 0.991142 |
| Distributed_haze1k/train/target/093.png | Distributed_haze1k/train/target/655.png | (29, 16) | 0.914 | 0.689 | 0.990597 |
| Distributed_haze1k/train/target/631.png | Distributed_haze1k/train/target/095.png | (28, 5) | 0.936 | 0.677 | 0.990369 |
| Distributed_haze1k/train/target/101.png | Distributed_haze1k/train/target/090.png | (-12, 15) | 0.948 | 0.626 | 0.987147 |
| Distributed_haze1k/train/target/864.png | Distributed_haze1k/train/target/604.png | (-13, 18) | 0.940 | 0.669 | 0.986212 |
| Distributed_haze1k/train/target/269.png | Distributed_haze1k/train/target/651.png | (-38, -17) | 0.895 | 0.594 | 0.987874 |
| Distributed_haze1k/train/target/127.png | Distributed_haze1k/train/target/082.png | (-40, 36) | 0.857 | 0.652 | 0.990935 |
| Distributed_haze1k/train/target/071.png | Distributed_haze1k/train/target/095.png | (-18, 36) | 0.897 | 0.646 | 0.990337 |

### train vs test

109350 pairs. Exact RGB duplicates: **0** involving **0 train** and **0 test** entries. Same stem: **117** pairs (0 exact). Non-identical candidates with cosine ≥ 0.95 and Hamming ≤ 8: **0**.

| Left GT (haze tier) | Right GT (haze tier) | Cosine | pHash Hamming / 63 | Exact RGB |
|---|---|---:|---:|---|
| Distributed_haze1k/train/target/395.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/036.png (Moderate) | 0.784830 | 12 |  |
| Distributed_haze1k/train/target/240.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/003.png (Moderate) | 0.731540 | 24 |  |
| Distributed_haze1k/train/target/240.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/021.png (Moderate) | 0.710382 | 14 |  |
| Distributed_haze1k/train/target/245.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/004.png (Moderate) | 0.695562 | 12 |  |
| Distributed_haze1k/train/target/739.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/043.png (Moderate) | 0.647824 | 22 |  |
| Distributed_haze1k/train/target/541.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/036.png (Moderate) | 0.646736 | 30 |  |
| Distributed_haze1k/train/target/488.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/015.png (Moderate) | 0.633990 | 12 |  |
| Distributed_haze1k/train/target/574.png (Mixed (unlabelled)) | Distributed_haze1k/test_thin/target/025.png (Thin) | 0.630886 | 26 |  |
| Distributed_haze1k/train/target/739.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/034.png (Moderate) | 0.630759 | 20 |  |
| Distributed_haze1k/train/target/552.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/036.png (Moderate) | 0.626704 | 28 |  |
| Distributed_haze1k/train/target/679.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/014.png (Moderate) | 0.618229 | 24 |  |
| Distributed_haze1k/train/target/001.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/036.png (Moderate) | 0.616279 | 26 |  |
| Distributed_haze1k/train/target/591.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/036.png (Moderate) | 0.615670 | 26 |  |
| Distributed_haze1k/train/target/379.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/016.png (Moderate) | 0.613959 | 12 |  |
| Distributed_haze1k/train/target/320.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/008.png (Moderate) | 0.607845 | 12 |  |
| Distributed_haze1k/train/target/279.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/036.png (Moderate) | 0.598939 | 28 |  |
| Distributed_haze1k/train/target/679.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/045.png (Moderate) | 0.594054 | 22 |  |
| Distributed_haze1k/train/target/137.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/014.png (Moderate) | 0.591820 | 18 |  |
| Distributed_haze1k/train/target/474.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/043.png (Moderate) | 0.591601 | 22 |  |
| Distributed_haze1k/train/target/383.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/004.png (Moderate) | 0.589782 | 16 |  |

Registered matches in the top-20 shortlist: **5 pairs** involving **4 train** and **4 test** entries.

| Left GT | Right GT | Shift (y, x) in pixels | Overlap | Phase peak | Aligned cosine |
|---|---|---:|---:|---:|---:|
| Distributed_haze1k/train/target/395.png | Distributed_haze1k/test_moderate/target/036.png | (8, -25) | 0.936 | 0.674 | 0.983060 |
| Distributed_haze1k/train/target/240.png | Distributed_haze1k/test_moderate/target/003.png | (-49, -7) | 0.892 | 0.619 | 0.976501 |
| Distributed_haze1k/train/target/240.png | Distributed_haze1k/test_moderate/target/021.png | (-19, -22) | 0.922 | 0.641 | 0.976219 |
| Distributed_haze1k/train/target/245.png | Distributed_haze1k/test_moderate/target/004.png | (6, 20) | 0.950 | 0.657 | 0.969878 |
| Distributed_haze1k/train/target/383.png | Distributed_haze1k/test_moderate/target/004.png | (-7, 32) | 0.925 | 0.681 | 0.972060 |

### val vs test

12150 pairs. Exact RGB duplicates: **0** involving **0 val** and **0 test** entries. Same stem: **18** pairs (0 exact). Non-identical candidates with cosine ≥ 0.95 and Hamming ≤ 8: **0**.

| Left GT (haze tier) | Right GT (haze tier) | Cosine | pHash Hamming / 63 | Exact RGB |
|---|---|---:|---:|---|
| Distributed_haze1k/train/target/465.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/014.png (Moderate) | 0.616403 | 26 |  |
| Distributed_haze1k/train/target/465.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/045.png (Moderate) | 0.603649 | 28 |  |
| Distributed_haze1k/train/target/433.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/021.png (Moderate) | 0.567864 | 32 |  |
| Distributed_haze1k/train/target/433.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/003.png (Moderate) | 0.563945 | 28 |  |
| Distributed_haze1k/train/target/095.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/014.png (Moderate) | 0.540267 | 28 |  |
| Distributed_haze1k/train/target/234.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/008.png (Moderate) | 0.531057 | 16 |  |
| Distributed_haze1k/train/target/128.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/041.png (Moderate) | 0.529583 | 24 |  |
| Distributed_haze1k/train/target/349.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/036.png (Moderate) | 0.524766 | 32 |  |
| Distributed_haze1k/train/target/082.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/045.png (Moderate) | 0.522819 | 36 |  |
| Distributed_haze1k/train/target/072.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/045.png (Moderate) | 0.512850 | 38 |  |
| Distributed_haze1k/train/target/082.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/014.png (Moderate) | 0.496144 | 36 |  |
| Distributed_haze1k/train/target/678.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/003.png (Moderate) | 0.495412 | 38 |  |
| Distributed_haze1k/train/target/095.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/045.png (Moderate) | 0.493961 | 30 |  |
| Distributed_haze1k/train/target/271.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/036.png (Moderate) | 0.492439 | 28 |  |
| Distributed_haze1k/train/target/465.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/028.png (Moderate) | 0.491174 | 26 |  |
| Distributed_haze1k/train/target/072.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/041.png (Moderate) | 0.488068 | 34 |  |
| Distributed_haze1k/train/target/082.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/041.png (Moderate) | 0.485782 | 30 |  |
| Distributed_haze1k/train/target/128.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/045.png (Moderate) | 0.481341 | 26 |  |
| Distributed_haze1k/train/target/234.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/005.png (Moderate) | 0.480530 | 18 |  |
| Distributed_haze1k/train/target/465.png (Mixed (unlabelled)) | Distributed_haze1k/test_moderate/target/041.png (Moderate) | 0.479481 | 32 |  |

Registered matches in the top-20 shortlist: **2 pairs** involving **1 val** and **2 test** entries.

| Left GT | Right GT | Shift (y, x) in pixels | Overlap | Phase peak | Aligned cosine |
|---|---|---:|---:|---:|---:|
| Distributed_haze1k/train/target/234.png | Distributed_haze1k/test_moderate/target/008.png | (5, -30) | 0.932 | 0.640 | 0.965401 |
| Distributed_haze1k/train/target/234.png | Distributed_haze1k/test_moderate/target/005.png | (21, 26) | 0.910 | 0.629 | 0.965638 |

Unique split entries with an exact duplicate across a split: **2**.
Unique split entries across registered top-20 pairs: **45**. Counts are lower bounds for the full collection.

## RICE1

Manifest: 0d9801f45def70ddffddc976164a37d2fe6b93da3ef993a531dd0e05cea3e147. Counts: train=360, val=40, test=100.

### train vs val

14400 pairs. Exact RGB duplicates: **0** involving **0 train** and **0 val** entries. Same stem: **0** pairs (0 exact). Non-identical candidates with cosine ≥ 0.95 and Hamming ≤ 8: **0**.

| Left GT (haze tier) | Right GT (haze tier) | Cosine | pHash Hamming / 63 | Exact RGB |
|---|---|---:|---:|---|
| RICE1/label/101.png (RICE1) | RICE1/label/92.png (RICE1) | 0.593765 | 26 |  |
| RICE1/label/101.png (RICE1) | RICE1/label/196.png (RICE1) | 0.525077 | 30 |  |
| RICE1/label/473.png (RICE1) | RICE1/label/177.png (RICE1) | 0.517062 | 26 |  |
| RICE1/label/482.png (RICE1) | RICE1/label/437.png (RICE1) | 0.514986 | 34 |  |
| RICE1/label/458.png (RICE1) | RICE1/label/440.png (RICE1) | 0.511590 | 36 |  |
| RICE1/label/120.png (RICE1) | RICE1/label/440.png (RICE1) | 0.495345 | 30 |  |
| RICE1/label/197.png (RICE1) | RICE1/label/219.png (RICE1) | 0.487882 | 34 |  |
| RICE1/label/451.png (RICE1) | RICE1/label/211.png (RICE1) | 0.481280 | 28 |  |
| RICE1/label/190.png (RICE1) | RICE1/label/440.png (RICE1) | 0.471271 | 34 |  |
| RICE1/label/462.png (RICE1) | RICE1/label/440.png (RICE1) | 0.466116 | 28 |  |
| RICE1/label/105.png (RICE1) | RICE1/label/379.png (RICE1) | 0.461183 | 20 |  |
| RICE1/label/327.png (RICE1) | RICE1/label/344.png (RICE1) | 0.460222 | 24 |  |
| RICE1/label/451.png (RICE1) | RICE1/label/196.png (RICE1) | 0.455024 | 32 |  |
| RICE1/label/332.png (RICE1) | RICE1/label/440.png (RICE1) | 0.452353 | 30 |  |
| RICE1/label/143.png (RICE1) | RICE1/label/440.png (RICE1) | 0.451570 | 26 |  |
| RICE1/label/449.png (RICE1) | RICE1/label/92.png (RICE1) | 0.451474 | 32 |  |
| RICE1/label/190.png (RICE1) | RICE1/label/196.png (RICE1) | 0.448796 | 32 |  |
| RICE1/label/175.png (RICE1) | RICE1/label/177.png (RICE1) | 0.447405 | 22 |  |
| RICE1/label/487.png (RICE1) | RICE1/label/440.png (RICE1) | 0.445371 | 32 |  |
| RICE1/label/75.png (RICE1) | RICE1/label/440.png (RICE1) | 0.444325 | 28 |  |

Registered matches in the top-20 shortlist: **0 pairs** involving **0 train** and **0 val** entries.

### train vs test

36000 pairs. Exact RGB duplicates: **0** involving **0 train** and **0 test** entries. Same stem: **0** pairs (0 exact). Non-identical candidates with cosine ≥ 0.95 and Hamming ≤ 8: **0**.

| Left GT (haze tier) | Right GT (haze tier) | Cosine | pHash Hamming / 63 | Exact RGB |
|---|---|---:|---:|---|
| RICE1/label/371.png (RICE1) | RICE1/label/345.png (RICE1) | 0.679792 | 26 |  |
| RICE1/label/91.png (RICE1) | RICE1/label/100.png (RICE1) | 0.560765 | 28 |  |
| RICE1/label/167.png (RICE1) | RICE1/label/210.png (RICE1) | 0.558394 | 26 |  |
| RICE1/label/481.png (RICE1) | RICE1/label/47.png (RICE1) | 0.557091 | 26 |  |
| RICE1/label/337.png (RICE1) | RICE1/label/330.png (RICE1) | 0.553480 | 14 |  |
| RICE1/label/473.png (RICE1) | RICE1/label/210.png (RICE1) | 0.551455 | 30 |  |
| RICE1/label/197.png (RICE1) | RICE1/label/100.png (RICE1) | 0.544285 | 32 |  |
| RICE1/label/482.png (RICE1) | RICE1/label/263.png (RICE1) | 0.543145 | 32 |  |
| RICE1/label/188.png (RICE1) | RICE1/label/100.png (RICE1) | 0.535402 | 36 |  |
| RICE1/label/482.png (RICE1) | RICE1/label/480.png (RICE1) | 0.529401 | 32 |  |
| RICE1/label/479.png (RICE1) | RICE1/label/257.png (RICE1) | 0.528702 | 26 |  |
| RICE1/label/165.png (RICE1) | RICE1/label/257.png (RICE1) | 0.509382 | 30 |  |
| RICE1/label/327.png (RICE1) | RICE1/label/205.png (RICE1) | 0.496046 | 26 |  |
| RICE1/label/215.png (RICE1) | RICE1/label/202.png (RICE1) | 0.492225 | 30 |  |
| RICE1/label/254.png (RICE1) | RICE1/label/210.png (RICE1) | 0.489922 | 30 |  |
| RICE1/label/197.png (RICE1) | RICE1/label/202.png (RICE1) | 0.481900 | 28 |  |
| RICE1/label/259.png (RICE1) | RICE1/label/210.png (RICE1) | 0.476427 | 26 |  |
| RICE1/label/483.png (RICE1) | RICE1/label/263.png (RICE1) | 0.476269 | 36 |  |
| RICE1/label/481.png (RICE1) | RICE1/label/257.png (RICE1) | 0.473953 | 28 |  |
| RICE1/label/197.png (RICE1) | RICE1/label/144.png (RICE1) | 0.467381 | 22 |  |

Registered matches in the top-20 shortlist: **0 pairs** involving **0 train** and **0 test** entries.

### val vs test

4000 pairs. Exact RGB duplicates: **0** involving **0 val** and **0 test** entries. Same stem: **0** pairs (0 exact). Non-identical candidates with cosine ≥ 0.95 and Hamming ≤ 8: **0**.

| Left GT (haze tier) | Right GT (haze tier) | Cosine | pHash Hamming / 63 | Exact RGB |
|---|---|---:|---:|---|
| RICE1/label/440.png (RICE1) | RICE1/label/205.png (RICE1) | 0.580463 | 26 |  |
| RICE1/label/177.png (RICE1) | RICE1/label/210.png (RICE1) | 0.546324 | 40 |  |
| RICE1/label/440.png (RICE1) | RICE1/label/448.png (RICE1) | 0.477060 | 32 |  |
| RICE1/label/211.png (RICE1) | RICE1/label/499.png (RICE1) | 0.467435 | 24 |  |
| RICE1/label/437.png (RICE1) | RICE1/label/263.png (RICE1) | 0.433840 | 26 |  |
| RICE1/label/328.png (RICE1) | RICE1/label/345.png (RICE1) | 0.433700 | 32 |  |
| RICE1/label/196.png (RICE1) | RICE1/label/205.png (RICE1) | 0.426261 | 34 |  |
| RICE1/label/211.png (RICE1) | RICE1/label/434.png (RICE1) | 0.416130 | 24 |  |
| RICE1/label/440.png (RICE1) | RICE1/label/90.png (RICE1) | 0.414993 | 32 |  |
| RICE1/label/196.png (RICE1) | RICE1/label/111.png (RICE1) | 0.411828 | 24 |  |
| RICE1/label/92.png (RICE1) | RICE1/label/448.png (RICE1) | 0.406349 | 22 |  |
| RICE1/label/177.png (RICE1) | RICE1/label/171.png (RICE1) | 0.400274 | 34 |  |
| RICE1/label/92.png (RICE1) | RICE1/label/145.png (RICE1) | 0.392780 | 34 |  |
| RICE1/label/344.png (RICE1) | RICE1/label/205.png (RICE1) | 0.383036 | 30 |  |
| RICE1/label/92.png (RICE1) | RICE1/label/205.png (RICE1) | 0.380021 | 30 |  |
| RICE1/label/92.png (RICE1) | RICE1/label/480.png (RICE1) | 0.374345 | 28 |  |
| RICE1/label/211.png (RICE1) | RICE1/label/388.png (RICE1) | 0.373997 | 30 |  |
| RICE1/label/196.png (RICE1) | RICE1/label/448.png (RICE1) | 0.364234 | 26 |  |
| RICE1/label/99.png (RICE1) | RICE1/label/205.png (RICE1) | 0.363971 | 26 |  |
| RICE1/label/440.png (RICE1) | RICE1/label/198.png (RICE1) | 0.363600 | 26 |  |

Registered matches in the top-20 shortlist: **0 pairs** involving **0 val** and **0 test** entries.

Unique split entries with an exact duplicate across a split: **0**.
Unique split entries across registered top-20 pairs: **0**. Counts are lower bounds for the full collection.
