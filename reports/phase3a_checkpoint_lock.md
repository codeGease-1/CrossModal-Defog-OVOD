# Phase 3A milestone and locked Phase 3B recipe

The clean624 scene split removes confirmed cross-split overlap while retaining the archived Test membership. The Phase 2A and Phase 2B reports retain constant-LR, Cosine, teacher checkpoint selection and single-factor evidence. The Phase 3A report contains three paired seeds and both checkpoint selections. Experimental snapshots and full checkpoints remain separately preserved on the persistent volume.

On 2026-12-13 the project selected E2_LL_J for Phase 3B. It uses frozen T_priv feature distillation at enc_1 and bottleneck, and H-weighted LL(J) and HF(J) output supervision. The optimization recipe is seed 42, AdamW with 100 Cosine epochs from 2e-4 to 1e-6, and 256 crops. The new RICE1 domain run uses its own Train-only H calibration and frozen epoch-100 teachers.

The fixed-LR and Best-teacher Cosine configurations are retained as historical records. Their absolute paths identify the original cloud runs.
