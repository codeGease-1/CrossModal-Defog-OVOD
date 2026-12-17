# ICME figure verification

Font selected: DejaVu Serif. Matplotlib 3.11.2. PDF and PS font type 42. Raster export 600 dpi. All plotted values below use full precision.

## Sources

- W2  /root/gpufree-share/CrossModal-Defog-OVOD/reports/wave2_final_3seed_and_closure.json
  SHA-256 70349e007ec8a50ce74cdd9538e2da0eddc8f384a6afd7f522a7f66661f3e294
- W1  /root/gpufree-share/CrossModal-Defog-OVOD/reports/wave1_causal_and_dev_gates.json
  SHA-256 fb7c8deb58f13d84269d862cb645c24818697ad3ea8466267ed65985c7407a68
- RR  /root/gpufree-share/CrossModal-Defog-OVOD/configs/rrshid_clean_cluster_split_seed42.json
  SHA-256 284ea75f646935ac7e27bb288dc7669735bf44c9413fa2fac2ca4ba9e6ce1594
- SAT  /root/gpufree-share/CrossModal-Defog-OVOD/configs/satehaze1k_clean_split_manifest_seed42.json
  SHA-256 2730b6c55bb88543a7786a10940d77b114c8fb37aee6b8a282fb8d78b827274a
- RICE  /root/gpufree-share/CrossModal-Defog-OVOD/reports/phase1_split_audit.md
  SHA-256 9d45787578b5951ac6ee9cd8a213226b0844575c139a8556fe21a5b7ba168678
- RE  /root/gpufree-share/CrossModal-Defog-OVOD/runs/hold80_cos20/rrshid_cluster_audit.json
  SHA-256 b02884c0a4a264b4ec67a53fbc5a25f95708eac4a2d65eb9236ead02bf74c218
- SE  /root/gpufree-share/pphd-phase1-5-20261211.s7j6zo/evidence/full_scene_scan_zero_floor.json
  SHA-256 802d8da37b00d356b3f471d6ee8bb6e74788e98ff143dde458c294cec3575ae4
- C  /root/gpufree-share/CrossModal-Defog-OVOD/reports/phase3c2_external_sota_closure.json
  SHA-256 eeed4196ad0ea1084f433481b94d78294b0e02030ebd8664aad4cde4593a1730
- A  /root/gpufree-share/CrossModal-Defog-OVOD/reports/phase4a_ood_sft_hazydet_probe.json
  SHA-256 7fd7aa152528968dc71270a8097a912660f91f3b0a487c2cce86020d738a65ff
- L  /root/gpufree-share/CrossModal-Defog-OVOD/reports/phase4_pivot_truelupi_v2_gate.json
  SHA-256 af8ede8072e6d441f2ae0f62a76a972b8bd1d84366b216f6f15b3d38e594a790

## fig1_scene_overlap_audit

RRSHID official train versus test. SateHaze1k uses the archived 900-image training pool. RICE1 is a top-20 registration screen from the archived Phase 1 Markdown report, not an exhaustive scan. Panel a is schematic. Panel b shows Train left, Test right. Offsets place Test relative to Train, positive right and down. Boxes in native pixels, x,y,width,height. RR example maximizes texture among top 16 gradient matches at axial 179/180 px. Sate example maximizes Moderate gradient correlation. Stacked bars show within-cluster fractions in Train, Val, Test order.

Embedded TrueType: BHRTQS+DejaVuSerif, ETTSJE+DejaVuSerif-Bold, GGGFFG+DejaVuSerif, HCCVHN+DejaVuSerif-Bold
PDF 1,546,052 bytes, 7.1600 x 3.9967 in. PNG 1,988,873 bytes, 4296 x 2398 px.

| Dataset | dx | dy | Area fraction | Luma | Gradient |
|---|---|---|---|---|---|
| RRSHID | -179 | 0 | 0.30078125 | 1.0 | 1.0 |
| SateHaze1k | -152 | 336 | 0.24169921875 | 0.9978798115685381 | 0.992924561496483 |

| RR cluster | Train | Val | Test | Reassigned to |
|---|---|---|---|---|
| 1 | 765 | 83 | 95 | train |
| 2 | 350 | 49 | 41 | train |
| 3 | 268 | 41 | 41 | train |
| 4 | 169 | 26 | 25 | test |
| 5 | 175 | 26 | 19 | train |
| 6 | 180 | 19 | 21 | test |
| 7 | 185 | 18 | 17 | train |
| 8 | 173 | 23 | 24 | val |
| 9 | 176 | 23 | 21 | val |

| Dataset | Matched | Test | Percent |
|---|---|---|---|
| RRSHID | 304 | 304 | 100.0 |
| SateHaze1k | 45 | 135 | 33.333333333333336 |
| RICE1 shortlist | 0 | 100 | 0.0 |

~~~json
{
  "sources": [
    "RR",
    "SAT",
    "RE",
    "SE",
    "RICE",
    "W1"
  ],
  "examples": [
    {
      "dataset": "RRSHID",
      "dx": -179,
      "dy": 0,
      "area": 0.30078125,
      "luma": 1.0,
      "gradient": 1.0,
      "edge": [
        133,
        2760
      ],
      "images": [
        {
          "image_id": "thin_fog/train/gt/1616.png",
          "file": "RRSHID_left.png",
          "box_xywh": [
            0,
            0,
            77,
            256
          ],
          "sha256": "d46769bb8389b0c45eb7cc19e18b6c615da82ae66ee76d024fab1ff86956705b"
        },
        {
          "image_id": "thin_fog/test/gt/1615.png",
          "file": "RRSHID_right.png",
          "box_xywh": [
            179,
            0,
            77,
            256
          ],
          "sha256": "217739738d8ee6bb6a99e916f20ea4972ec8c0eda2ff2d9d74684c4e20f10a36"
        }
      ]
    },
    {
      "dataset": "SateHaze1k",
      "dx": -152,
      "dy": 336,
      "area": 0.24169921875,
      "luma": 0.9978798115685381,
      "gradient": 0.992924561496483,
      "edge": [
        388,
        945
      ],
      "images": [
        {
          "image_id": "Distributed_haze1k/train/target/161.png",
          "file": "SateHaze1k_left.png",
          "box_xywh": [
            0,
            336,
            360,
            176
          ],
          "sha256": "7546f2bcc9f65ac015f7e780e04f4b3f2c46524dfae7849ce68b482a00ae7df1"
        },
        {
          "image_id": "Distributed_haze1k/test_moderate/target/001.png",
          "file": "SateHaze1k_right.png",
          "box_xywh": [
            152,
            0,
            360,
            176
          ],
          "sha256": "b2d00b34975f1f9a024fc1740ba212b4dce2390dad90a9747f72b30b09b9f8c6"
        }
      ]
    }
  ],
  "clusters": [
    {
      "cluster": 1,
      "official": [
        765,
        83,
        95
      ],
      "new": "train"
    },
    {
      "cluster": 2,
      "official": [
        350,
        49,
        41
      ],
      "new": "train"
    },
    {
      "cluster": 3,
      "official": [
        268,
        41,
        41
      ],
      "new": "train"
    },
    {
      "cluster": 4,
      "official": [
        169,
        26,
        25
      ],
      "new": "test"
    },
    {
      "cluster": 5,
      "official": [
        175,
        26,
        19
      ],
      "new": "train"
    },
    {
      "cluster": 6,
      "official": [
        180,
        19,
        21
      ],
      "new": "test"
    },
    {
      "cluster": 7,
      "official": [
        185,
        18,
        17
      ],
      "new": "train"
    },
    {
      "cluster": 8,
      "official": [
        173,
        23,
        24
      ],
      "new": "val"
    },
    {
      "cluster": 9,
      "official": [
        176,
        23,
        21
      ],
      "new": "val"
    }
  ],
  "new_counts": [
    2173,
    440,
    440
  ],
  "cross": 0,
  "sate_clusters": 6,
  "sate_counts": [
    624,
    158,
    135
  ],
  "coverage": [
    [
      304,
      304
    ],
    [
      45,
      135
    ],
    [
      0,
      100
    ]
  ],
  "sate_direct": 67,
  "sate_closure": 118,
  "package": 1035
}
~~~

## fig2_prior_ablation_and_intervention

Teacher rows Prior then Oracle, columns normal, zero, shuffled. Test pair Oracle then RGB. Student figures use Last, paired PSNR, sample SD, fixed teachers. No Test points on the Val axis.

Embedded TrueType: CAIWFN+DejaVuSerif, GRZSEO+DejaVuSerif, VUVWDT+DejaVuSerif-Bold, XGYCXM+DejaVuSerif-Bold
PDF 47,584 bytes, 7.1600 x 2.6911 in. PNG 558,082 bytes, 4296 x 1614 px.

| Val PSNR | Normal | Zero | Shuffle | Zero delta | Shuffle delta |
|---|---|---|---|---|---|
| Prior | 24.11588549312157 | 23.908433998687357 | 24.070064267025717 | -0.2074514944342134 | -0.04582122609585326 |
| Oracle | 27.444012762625007 | 24.25558364240429 | 18.902696561209762 | -3.188429120220718 | -8.541316201415246 |

Oracle minus RGB teacher (Test only) = 3.14575302689164 dB.

| Last | 42 | 123 | 2026 | Mean | SD |
|---|---|---|---|---|---|
| RGB Student | 20.828725447478117 | 21.02663712678132 | 20.87095376473886 | 20.908772112999433 | 0.10423496918031848 |
| RGB-KD | 23.07821956210666 | 22.961759906344945 | 22.963363675717954 | 23.001114381389854 | 0.0667798599061058 |
| Prior-KD | 22.992971180103442 | 22.972347725762262 | 23.04769953974971 | 23.004339481871806 | 0.038941015415910975 |
| Oracle-KD | 22.94598624617965 | 22.556996253684716 | 22.69143179434317 | 22.73147143140251 | 0.19756184592978776 |
| Zero-KD | 22.799789810180663 | 22.995104415328413 | 22.987824814407915 | 22.927573013305665 | 0.11072334170379057 |

| Paired difference | 42 | 123 | 2026 | Mean | SD | W/L |
|---|---|---|---|---|---|---|
| sate Overall Prior-KD minus RGB-KD | -0.08524838200321838 | 0.010587819417317235 | 0.08433586403175752 | 0.0032251004819521256 | 0.0850315314951089 | 2/1 |
| sate Overall Oracle-KD minus RGB-KD | -0.13223331592701015 | -0.40476365266022896 | -0.2719318813747833 | -0.2696429499873408 | 0.13627958583424268 | 0/3 |
| sate Overall Oracle-KD minus Zero-KD | 0.1461964359989878 | -0.43810816164369726 | -0.29639302006474466 | -0.19610158190315138 | 0.30478967359965714 | 1/2 |
| rrshid Overall Prior-KD minus RGB-KD | -0.02040145830674689 | -0.059281513907691874 | -0.12455523230812915 | -0.06807940150752263 | 0.05263130512677027 | 0/3 |
| rrshid Thick Prior-KD minus RGB-KD | 0.22867384517894251 | -0.5276923572315866 | -0.5466670092414425 | -0.28189517376469553 | 0.4422675114492648 | 1/2 |

~~~json
{
  "sources": [
    "W2",
    "C",
    "A",
    "L"
  ],
  "teacher_val": [
    [
      24.11588549312157,
      23.908433998687357,
      24.070064267025717
    ],
    [
      27.444012762625007,
      24.25558364240429,
      18.902696561209762
    ]
  ],
  "rgb_val": 24.0755908579766,
  "teacher_deltas": [
    [
      -0.2074514944342134,
      -0.04582122609585326
    ],
    [
      -3.188429120220718,
      -8.541316201415246
    ]
  ],
  "teacher_test": [
    26.902167270801687,
    23.756414243910047
  ],
  "rr_shuffle": 0.004051944342528202,
  "students": {
    "RGB Student": {
      "values": [
        20.828725447478117,
        21.02663712678132,
        20.87095376473886
      ],
      "mean": 20.908772112999433,
      "sd": 0.10423496918031848
    },
    "RGB-KD": {
      "values": [
        23.07821956210666,
        22.961759906344945,
        22.963363675717954
      ],
      "mean": 23.001114381389854,
      "sd": 0.0667798599061058
    },
    "Prior-KD": {
      "values": [
        22.992971180103442,
        22.972347725762262,
        23.04769953974971
      ],
      "mean": 23.004339481871806,
      "sd": 0.038941015415910975
    },
    "Oracle-KD": {
      "values": [
        22.94598624617965,
        22.556996253684716,
        22.69143179434317
      ],
      "mean": 22.73147143140251,
      "sd": 0.19756184592978776
    },
    "Zero-KD": {
      "values": [
        22.799789810180663,
        22.995104415328413,
        22.987824814407915
      ],
      "mean": 22.927573013305665,
      "sd": 0.11072334170379057
    }
  },
  "seeds": [
    42,
    123,
    2026
  ],
  "gain": 2.0923422683904214,
  "pairs": [
    {
      "domain": "sate",
      "left": "Prior-KD",
      "right": "RGB-KD",
      "tier": "Overall",
      "values": [
        -0.08524838200321838,
        0.010587819417317235,
        0.08433586403175752
      ],
      "mean": 0.0032251004819521256,
      "sd": 0.0850315314951089,
      "wins": 2,
      "losses": 1
    },
    {
      "domain": "sate",
      "left": "Oracle-KD",
      "right": "RGB-KD",
      "tier": "Overall",
      "values": [
        -0.13223331592701015,
        -0.40476365266022896,
        -0.2719318813747833
      ],
      "mean": -0.2696429499873408,
      "sd": 0.13627958583424268,
      "wins": 0,
      "losses": 3
    },
    {
      "domain": "sate",
      "left": "Oracle-KD",
      "right": "Zero-KD",
      "tier": "Overall",
      "values": [
        0.1461964359989878,
        -0.43810816164369726,
        -0.29639302006474466
      ],
      "mean": -0.19610158190315138,
      "sd": 0.30478967359965714,
      "wins": 1,
      "losses": 2
    },
    {
      "domain": "rrshid",
      "left": "Prior-KD",
      "right": "RGB-KD",
      "tier": "Overall",
      "values": [
        -0.02040145830674689,
        -0.059281513907691874,
        -0.12455523230812915
      ],
      "mean": -0.06807940150752263,
      "sd": 0.05263130512677027,
      "wins": 0,
      "losses": 3
    },
    {
      "domain": "rrshid",
      "left": "Prior-KD",
      "right": "RGB-KD",
      "tier": "Thick",
      "values": [
        0.22867384517894251,
        -0.5276923572315866,
        -0.5466670092414425
      ],
      "mean": -0.28189517376469553,
      "sd": 0.4422675114492648,
      "wins": 1,
      "losses": 2
    }
  ]
}
~~~

## fig3_efficiency_and_deployment

Last only. C efficiency rows supply all standalone latencies. RGB-KD shares Prior-KD timing. Raw student uses S0 measurement. CPU plotting only. Bubble area proportional to parameters. Frontier uses the plotted means, not uncertainty. Detection AP in percent, 33.33 ms budget.

Embedded TrueType: DCXNVK+DejaVuSerif-Bold, GGGFFG+DejaVuSerif, GLZJVE+DejaVuSerif
PDF 38,951 bytes, 7.1600 x 2.7606 in. PNG 547,313 bytes, 4296 x 1656 px.

| RRSHID Last | ms | Params | PSNR | SD | Source key |
|---|---|---|---|---|---|
| RGB-KD | 6.836019996553659 | 1511814 | 21.997465632178567 | 0.043511733823670504 | E1_u80 |
| Prior-KD | 6.836019996553659 | 1511814 | 21.929386230671042 | 0.054532932298245546 | E1_u80 |
| RGB Student | 6.805974647868425 | 1511814 | 21.36723003170707 | single | S0_baseline |
| GridDehazeNet | 69.13206640747376 | 958051 | 21.464920529452236 | single | GridDehazeNet |
| MixDehazeNet-S | 26.20483282371424 | 3164944 | 21.876944689317185 | single | MixDehazeNet-S |
| DehazeFormer-S | 26.26668038428761 | 1284884 | 21.856540092554958 | single | DehazeFormer-S |

| Front | p95 ms | AP50 (%) | AP50:95 (%) |
|---|---|---|---|
| Raw | 8.273975804331712 | 31.28829674700896 | 20.912113922831505 |
| RGB-KD | 19.630165652779397 | 31.57585041560714 | 20.754573863516452 |
| MixDehazeNet-S | 60.18426520895446 | 25.232075259117938 | 16.588684650784106 |
| DehazeFormer-S | 64.18453220685478 | 29.400638108379052 | 19.322600337973224 |

~~~json
{
  "sources": [
    "C",
    "W2"
  ],
  "restoration": {
    "RGB-KD": {
      "ms": 6.836019996553659,
      "params": 1511814,
      "timing_source": "E1_u80",
      "values": [
        21.95396720712835,
        22.040990662574767,
        21.99743902683258
      ],
      "mean": 21.997465632178567,
      "sd": 0.043511733823670504
    },
    "Prior-KD": {
      "ms": 6.836019996553659,
      "params": 1511814,
      "timing_source": "E1_u80",
      "values": [
        21.933565748821604,
        21.981709148667075,
        21.87288379452445
      ],
      "mean": 21.929386230671042,
      "sd": 0.054532932298245546
    },
    "RGB Student": {
      "ms": 6.805974647868425,
      "params": 1511814,
      "timing_source": "S0_baseline",
      "mean": 21.36723003170707
    },
    "GridDehazeNet": {
      "ms": 69.13206640747376,
      "params": 958051,
      "timing_source": "GridDehazeNet",
      "mean": 21.464920529452236
    },
    "MixDehazeNet-S": {
      "ms": 26.20483282371424,
      "params": 3164944,
      "timing_source": "MixDehazeNet-S",
      "mean": 21.876944689317185
    },
    "DehazeFormer-S": {
      "ms": 26.26668038428761,
      "params": 1284884,
      "timing_source": "DehazeFormer-S",
      "mean": 21.856540092554958
    }
  },
  "deployment": {
    "Raw": {
      "ms": 8.273975804331712,
      "ap50": 31.28829674700896,
      "ap": 20.912113922831505
    },
    "RGB-KD": {
      "ms": 19.630165652779397,
      "ap50": 31.57585041560714,
      "ap": 20.754573863516452
    },
    "MixDehazeNet-S": {
      "ms": 60.18426520895446,
      "ap50": 25.232075259117938,
      "ap": 16.588684650784106
    },
    "DehazeFormer-S": {
      "ms": 64.18453220685478,
      "ap50": 29.400638108379052,
      "ap": 19.322600337973224
    }
  },
  "savings": {
    "MixDehazeNet-S": 73.91313257924182,
    "DehazeFormer-S": 73.97455675197206
  },
  "blind_n": 200
}
~~~

## fig_s1_exposure_and_selection

Exposure order Overall, Exposed45, Unexposed90. Selection order Last, Best. Sample SD, ddof=1. Best denotes validation selection over the full training run, not early stopping.

Embedded TrueType: BCFMVZ+DejaVuSerif, CGLNUE+DejaVuSerif-Bold
PDF 31,724 bytes, 7.1600 x 2.5522 in. PNG 370,218 bytes, 4296 x 1531 px.

| Exposure | 42 | 123 | 2026 | Mean | SD |
|---|---|---|---|---|---|
| RGB Student overall | 0.4570681536639185 | 0.762195346973563 | 0.6142550009268284 | 0.61117283385477 | 0.15258694518093724 |
| RGB Student exposed | 0.3168729146321638 | 0.9255071004231787 | 0.5293175591362846 | 0.5905658580638757 | 0.3089051773918909 |
| RGB Student unexposed | 0.5271657731797958 | 0.6805394702487497 | 0.6567237218221038 | 0.6214763217502165 | 0.08253882205980753 |
| GridDehazeNet overall | 0.28546228762025905 | -0.17668746665671975 | 0.46633437827781066 | 0.19170306641378332 | 0.33160574020466754 |
| GridDehazeNet exposed | 0.13259442647298414 | -0.19052331712510906 | -1.0610998789469406 | -0.3730095898663552 | 0.617415948532457 |
| GridDehazeNet unexposed | 0.36189621819390183 | -0.1697695414225251 | 1.2300515068901916 | 0.4740593945538561 | 0.7066188331931113 |

| Test SD | Last | Best |
|---|---|---|
| RGB Student | 0.10423496918031848 | 1.3068399217107378 |
| RGB-KD | 0.0667798599061058 | 0.2254781895656691 |
| Prior-KD | 0.038941015415910975 | 0.4201839408828283 |
| Oracle-KD | 0.19756184592978776 | 0.5777932169046357 |
| Zero-KD | 0.11072334170379057 | 0.49954571048460106 |

~~~json
{
  "sources": [
    "W1",
    "W2"
  ],
  "exposure": {
    "RGB Student": [
      {
        "values": [
          0.4570681536639185,
          0.762195346973563,
          0.6142550009268284
        ],
        "mean": 0.61117283385477,
        "sd": 0.15258694518093724,
        "wins": 3,
        "losses": 0
      },
      {
        "values": [
          0.3168729146321638,
          0.9255071004231787,
          0.5293175591362846
        ],
        "mean": 0.5905658580638757,
        "sd": 0.3089051773918909,
        "wins": 3,
        "losses": 0
      },
      {
        "values": [
          0.5271657731797958,
          0.6805394702487497,
          0.6567237218221038
        ],
        "mean": 0.6214763217502165,
        "sd": 0.08253882205980753,
        "wins": 3,
        "losses": 0
      }
    ],
    "GridDehazeNet": [
      {
        "values": [
          0.28546228762025905,
          -0.17668746665671975,
          0.46633437827781066
        ],
        "mean": 0.19170306641378332,
        "sd": 0.33160574020466754,
        "wins": 2,
        "losses": 1
      },
      {
        "values": [
          0.13259442647298414,
          -0.19052331712510906,
          -1.0610998789469406
        ],
        "mean": -0.3730095898663552,
        "sd": 0.617415948532457,
        "wins": 1,
        "losses": 2
      },
      {
        "values": [
          0.36189621819390183,
          -0.1697695414225251,
          1.2300515068901916
        ],
        "mean": 0.4740593945538561,
        "sd": 0.7066188331931113,
        "wins": 2,
        "losses": 1
      }
    ]
  },
  "exploratory": -0.04971415201823248,
  "selection": {
    "RGB Student": [
      0.10423496918031848,
      1.3068399217107378
    ],
    "RGB-KD": [
      0.0667798599061058,
      0.2254781895656691
    ],
    "Prior-KD": [
      0.038941015415910975,
      0.4201839408828283
    ],
    "Oracle-KD": [
      0.19756184592978776,
      0.5777932169046357
    ],
    "Zero-KD": [
      0.11072334170379057,
      0.49954571048460106
    ]
  }
}
~~~
