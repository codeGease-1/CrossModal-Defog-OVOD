# Phase 1 external benchmark protocol

## Inventory on 2026-12-11

| Surface checked | RRSHID | HazyDet |
|---|---|---|
| Local Phase 1 repository and neighbouring project names through depth 3 | No named dataset or result. The sibling CrossModal-Defog-OVOD-haze-distill-sync contains literature references and draft protocols. Its stage_2_research_review.md says the real-haze validation was not run. | No named dataset or evaluation log found in the scanned locations. |
| RTX 4090 /root/gpufree-share through depth 5, plus existing PPHD reports and run-log text through depth 4 | No named dataset or historical evaluation log found. | No named dataset or historical evaluation log found. |

The scan checked names and existing text logs. Team-wide previous exposure and differently named archives remain to be verified. Phase 1 did not open new external test images or labels.

## RRSHID

- Confirm dataset version and official splits, record checksums and acquisition/scene grouping metadata, and verify team access history before using the term "unexposed".
- Predeclare a source-only or in-domain training protocol. Keep any target-domain development on the designated train or validation split and check source/target scene overlap using geolocation and source IDs where available.
- Freeze candidate method, calibration, model and checkpoint hashes, input sizing, metric aggregation, primary comparisons and example selection before the one-time test. Record all fixed candidates and failed examples. The official paper reports 304 test pairs. Paired references can differ in acquisition date, and author haze tiers are not independent physical ground truth for a DCP-based cue. [RRSHID paper](https://arxiv.org/html/2503.17966v2#S4)
- Keep the test unopened and record any exposure. A split used for choosing models, calibration or examples becomes development evidence.

## HazyDet v2

- Verify the release and source-scene grouping against the v2 protocol of 400 real training images and 200 real test images. Limit real-domain engineering and pilot work to the 400 real training images, grouped by source scene where possible. Keep the 200 real test images and labels isolated until the evaluator and model are frozen. [HazyDet v2](https://arxiv.org/html/2409.19833v2#S3)
- Fix the detection checkpoint and AP protocol, RGB input sizing, precision and postprocessing for all front ends. Predefine real-domain metrics and benchmark timing at actual deployment resolution with on-device tensor handoff. Record p50/p95 and throughput.
- Log raw hazy, S0 and the frozen PPHD variant and reference under the same condition. Record all compared evaluation conditions and report negative as well as positive results.
