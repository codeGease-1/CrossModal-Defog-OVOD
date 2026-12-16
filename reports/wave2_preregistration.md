# Wave 2 prospective analysis plan
Base bbc5a8b9. Seed 42 results and satellite evaluations were previously observed. This plan is prospective for the two added seeds and locks the first real-world test evaluation before access. No retuning, endpoint switching or extra runs based on outcomes.

## Population and outcomes
Use fixed archived splits, architectures and recipes. Pair seeds 42, 123 and 2026 across arms, conditional on fixed seed 42 teacher checkpoints and frozen fusion. Last (epoch 100) mean per-image PSNR is primary. SSIM is complementary. Best by validation PSNR describes selection sensitivity. Use Last only for cross-domain transfers. Report each seed, mean and sample SD (ddof=1) of within-seed differences and positive/tie/negative counts using unrounded metrics. Three consistent directions indicate replication in this sample, mixed signs indicate sensitivity. No significance or equivalence claims. Neither crops nor transfer domains are independent training repeats.

## Locked questions
- H1. SateHaze1k E_lupi minus E_lupi_zero, fixed paired teacher. Does access help the student?
- H2. SateHaze1k E_lupi minus E0, net benefit relative to RGB distillation. Report E0 minus S0 as a reference.
- H3. E1 minus E0 on SateHaze1k and RRSHID, with prespecified RRSHID Thick and OOD contrasts.
- H4. Controlled sensitivity to training-set scene exposure. Overlap-118 minus Clean-0 for S0 and GridDehazeNet. Fixed composition by proxy tiers, 624/158/135. Report overall, tiers and scene membership (45 vs 90). Exposure coincides with Moderate. Replacement changes scene content. DehazeFormer-S remains exploratory, seed 42 only.
- H5. Cross-view restoration, detection and latency. No sign requirement. Compare all front ends to Raw on both frozen detectors, clear-adapted YOLO11s primary. Report AP50, AP50:95, per-class AP50 and COCO R50 at maxDets 100.

## Detection gate and blind evaluation
First compare both NMS paths on identical cloned pre-NMS predictions from Raw and E1, clear detector, 400 development images. Require absolute AP50 and AP50:95 differences <= 0.002 for both arms and no material per-class discrepancy (absolute AP50 difference <= 0.002). Record counts and maximum metric gaps. Failure blocks all blind access.
Only after passage check real test metadata, using actual JPEG geometry and unchanged boxes for swapped dimensions. Evaluate all 200 once, no previews. Apply Wave 1 640 canvas protocol, confidence 0.001, IoU 0.70 and torchvision CUDA NMS. Use RRSHID seed 42 Last for S0, E0, E1, MixDehazeNet-S and DehazeFormer-S. Also evaluate Raw. Time Raw, E0 and both external models with the clear detector on real 720p GPU-resident FP16 frames, batch one, 30 warmup then 120 measured with CUDA synchronization. P95 <= 33.33 ms is the deadline including GPU resizing, decoding of detector outputs and NMS, excluding disk and host upload. Stop after this protocol regardless of results.
