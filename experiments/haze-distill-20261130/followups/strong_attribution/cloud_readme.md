# Strong-teacher H attribution seed42

The experiment outputs are on the JuiceFS persistent volume at this directory.

## Main results

- Uniform strong RGB teacher distillation reached 27.3585 dB macro PSNR.
- H-weighted strong RGB teacher distillation reached 27.3577 dB macro PSNR.
- H weighting versus its same-teacher uniform control changed macro PSNR by -0.0008 dB.

## Important files

- attempt_02/attribution_summary.md contains the detailed macro and G/L/S comparison.
- attempt_02/comparison_report.json contains best and step-8000 metrics for A_residual, T_rgb_strong, T_priv_strong, D_priv_strong, D_rgb_strong, and D_rgb_hweight.
- attempt_02/training_curves.csv contains the development trajectory at each 1000-step evaluation.
- attempt_02/detailed_comparison.csv contains the macro, G/L/S, clear-input, H-region, time, and memory metrics.
- attempt_02/weight_statistics.json records the feature-weight quantiles for uniform and H-weighted groups.
- attempt_02/groups contains best, last, latest checkpoints, per-image metrics, per-content-group metrics, and training logs.
- attempt_02/protocol.json records the exact data, initialization, code, teacher, estimator, and trace hashes.
- artifact_manifest.json records hashes for the archived files and frozen inputs.

The root preflight and source snapshot are retained as attempt 01. A code review found an H-shape access in the uniform training branch before any optimizer update. The corrected runner was preflighted and trained under attempt_02.

The seed-42 result is a development-set attribution screen. It does not support an independent H-weighting benefit or a claim of generalization.
