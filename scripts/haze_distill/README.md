# Haze-distill training code

This directory contains the reproducible data, training, export, and evaluation entry points for the H-guided paired-supervision experiments.

The initial smoke-test route is configured in config.json. Later matched seed42 studies use their own frozen configurations, including config_abcd_seed42.json, config_stage1_fix_seed42.json, config_topology_fix_seed42_attempt_03.json, config_priv_ablation_seed42.json, and config_strong_teacher_seed42.json.

The final seed42 screening trained a same-capacity RGB teacher, an H-gated privileged residual teacher, and an RGB-only student. The student used bottleneck feature imitation and reliability-filtered teacher-output distillation. The paired pixel reconstruction loss remained spatially uniform. The deployment export contains only the RGB student.

The full experimental sequence and archived reports are indexed in experiments/haze-distill-20261130/followups/README.md. Raw weights, caches, per-step traces, and TorchScript files remain on the persistent cloud volume. The exposed 989-pair historical test set was not read.
