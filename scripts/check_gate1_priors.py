#!/usr/bin/env python3
"""Calibrate from train inputs, then inspect initialized priors on exposed test data."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pphd.data import SateHaze1k
from pphd.engine.trainer import _calibrate_training_prior_scales, _teacher_suite


def summarize(chunks: list[torch.Tensor]) -> dict[str, float]:
    values = torch.cat(chunks)
    quantiles = torch.quantile(values, torch.tensor([0.1, 0.5, 0.9]))
    return {
        "mean": float(values.mean()),
        "p10": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p90": float(quantiles[2]),
    }


def main() -> None:
    config_path = Path(sys.argv[1] if len(sys.argv) > 1 else "configs/gate1_teachers_v2.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("the prior health check requires CUDA")
    device = torch.device("cuda")
    torch.set_num_threads(2)

    fusion, _ = _teacher_suite(config)
    fusion.to(device).eval()
    started_calibration = time.perf_counter()
    calibration = _calibrate_training_prior_scales(config, fusion, device)
    calibration_seconds = time.perf_counter() - started_calibration

    data_config = config["data"]
    root = os.path.expandvars(data_config["root"])
    test_set = SateHaze1k(
        root,
        split=data_config.get("test_split", "test"),
        subsets=data_config.get("subsets", "all"),
        crop_size=None,
        augment=False,
        clear_fraction=0.0,
        split_manifest=data_config.get("split_manifest"),
    )
    collections: dict[str, dict[str, list[torch.Tensor]]] = {}
    subsets = ("Thin", "Moderate", "Thick")
    for subset in subsets:
        collections[subset] = {
            name: [] for name in ("p1_dcp", "p2_contrast", "p3_color", "H")
        }
    captured: dict[str, tuple[torch.Tensor, ...]] = {}

    def capture_priors(module, inputs, outputs):
        captured["priors"] = outputs

    handle = fusion.fixed_priors.register_forward_hook(capture_priors)
    started_test = time.perf_counter()
    with torch.inference_mode():
        for input_path, _, subset, _ in test_set.samples:
            rgb = test_set._read_rgb(input_path).unsqueeze(0).to(device)
            guidance, _ = fusion(rgb, return_weights=True)
            priors = captured["priors"]
            for name, value in zip(
                ("p1_dcp", "p2_contrast", "p3_color"), priors
            ):
                collections[subset][name].append(value.float().cpu().reshape(-1))
            collections[subset]["H"].append(guidance.float().cpu().reshape(-1))
    handle.remove()
    test_seconds = time.perf_counter() - started_test

    summaries = {
        subset: {
            name: summarize(chunks)
            for name, chunks in values.items()
        }
        for subset, values in collections.items()
    }
    h_means = [summaries[subset]["H"]["mean"] for subset in subsets]
    ordered = h_means[0] < h_means[1] < h_means[2]
    healthy = all(0.2 <= value <= 0.8 for value in h_means)
    report = {
        "calibration_source": "810 train input images from split_manifest_seed42.json",
        "calibration": calibration,
        "calibration_seconds": calibration_seconds,
        "test_set_role": "previously exposed development reference",
        "test_images_per_tier": {
            subset: sum(record[2] == subset for record in test_set.samples)
            for subset in subsets
        },
        "test_inference_seconds": test_seconds,
        "initialized_fusion_logits": "zero initialized, weights=[1/3,1/3,1/3]",
        "distributions": summaries,
        "checks": {
            "H_mean_Thin_lt_Moderate_lt_Thick": ordered,
            "H_mean_in_0.2_to_0.8": healthy,
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not (ordered and healthy):
        raise SystemExit("prior health checks failed; Gate 1 v2 training was not started")


if __name__ == "__main__":
    main()
