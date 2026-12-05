#!/usr/bin/env python3
"""Evaluate frozen Gate 1 best/last teachers on official test tiers."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pphd.data import SateHaze1k
from pphd.engine.trainer import _metric_batch, _teacher_suite


TEACHER_KEYS = {
    "T_priv": "privileged",
    "T_clean": "clean",
    "T_rgb": "rgb",
    "T_gray": "gray",
}
SUBSETS = ("Thin", "Moderate", "Thick")
HISTOGRAM_BINS = 4096


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json_lines(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def elapsed_from_markers(output_dir: Path) -> float | None:
    start_path = output_dir / "started_at.txt"
    finish_path = output_dir / "finished_at.txt"
    if not start_path.is_file() or not finish_path.is_file():
        return None
    started = datetime.fromisoformat(start_path.read_text().strip())
    finished = datetime.fromisoformat(finish_path.read_text().strip())
    return (finished - started).total_seconds()


def new_histogram() -> dict:
    return {
        "histogram": torch.zeros(HISTOGRAM_BINS, dtype=torch.int64),
        "sum": 0.0,
        "count": 0,
        "min": 1.0,
        "max": 0.0,
    }


def add_guidance(histogram: dict, guidance: torch.Tensor) -> None:
    values = guidance.detach().float().cpu().clamp_(0.0, 1.0).reshape(-1)
    histogram["histogram"] += torch.histc(
        values, bins=HISTOGRAM_BINS, min=0.0, max=1.0
    ).to(torch.int64)
    histogram["sum"] += float(values.sum())
    histogram["count"] += values.numel()
    histogram["min"] = min(histogram["min"], float(values.min()))
    histogram["max"] = max(histogram["max"], float(values.max()))


def finish_histogram(histogram: dict) -> dict:
    counts = histogram["histogram"]
    cumulative = counts.cumsum(0)

    def quantile(value: float) -> float:
        target = max(1, math.ceil(value * histogram["count"]))
        index = int(torch.searchsorted(cumulative, torch.tensor(target)).item())
        return min(1.0, (index + 0.5) / HISTOGRAM_BINS)

    return {
        "pixel_count": histogram["count"],
        "mean": histogram["sum"] / histogram["count"],
        "min": histogram["min"],
        "max": histogram["max"],
        "p05": quantile(0.05),
        "p25": quantile(0.25),
        "p50": quantile(0.50),
        "p75": quantile(0.75),
        "p95": quantile(0.95),
        "histogram_bins": HISTOGRAM_BINS,
    }


def fusion_parameter_delta(
    initial: dict[str, torch.Tensor], current: dict[str, torch.Tensor], parameter_names: set[str]
) -> dict:
    squared_delta = 0.0
    squared_initial = 0.0
    maximum_absolute_delta = 0.0
    changed_tensors = 0
    for name in sorted(parameter_names):
        before = initial[name].float()
        after = current[name].detach().cpu().float()
        difference = after - before
        squared_delta += float(difference.square().sum())
        squared_initial += float(before.square().sum())
        maximum_absolute_delta = max(maximum_absolute_delta, float(difference.abs().max()))
        changed_tensors += int(not torch.equal(before, after))
    delta_l2 = math.sqrt(squared_delta)
    initial_l2 = math.sqrt(squared_initial)
    return {
        "parameter_count": len(parameter_names),
        "changed_parameter_tensors": changed_tensors,
        "delta_l2": delta_l2,
        "initial_l2": initial_l2,
        "relative_delta_l2": delta_l2 / max(initial_l2, 1e-12),
        "max_absolute_delta": maximum_absolute_delta,
    }


def evaluate_checkpoint(
    metric_name: str,
    checkpoint: dict,
    teachers: dict[str, torch.nn.Module],
    fusion: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict, dict | None]:
    teacher = teachers[TEACHER_KEYS[metric_name]]
    teacher.load_state_dict(checkpoint["model"])
    teacher.eval()
    is_privileged = metric_name == "T_priv"
    if is_privileged:
        fusion.load_state_dict(checkpoint["fusion"])
        fusion.eval()

    sums: dict[str, list[float]] = {}
    h_histograms = {subset: new_histogram() for subset in SUBSETS} if is_privileged else None
    weight_sums = {subset: [0.0, 0.0, 0.0, 0.0] for subset in SUBSETS} if is_privileged else None
    processed = 0
    with torch.inference_mode():
        for batch in loader:
            rgb = batch["input"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            subset = batch["subset"][0]
            if is_privileged:
                guidance, weights = fusion(rgb, return_weights=True)
                add_guidance(h_histograms[subset], guidance)
                for index, sample_subset in enumerate(batch["subset"]):
                    for prior_index in range(3):
                        weight_sums[sample_subset][prior_index] += float(
                            weights[index, prior_index].mean()
                        )
                    weight_sums[sample_subset][3] += 1.0
                prediction = teacher(rgb, guidance)
            elif metric_name == "T_clean":
                prediction = teacher(target)
            else:
                prediction = teacher(rgb)
            if not torch.isfinite(prediction).all():
                raise FloatingPointError(f"non-finite output from {metric_name}")
            psnr, ssim = _metric_batch(prediction, target)
            values = sums.setdefault(subset, [0.0, 0.0, 0.0])
            values[0] += float(psnr[0])
            values[1] += float(ssim[0])
            values[2] += 1.0
            processed += 1
            if processed % 15 == 0:
                print(f"{metric_name}: evaluated {processed}/{len(loader)}", flush=True)

    by_subset = {
        subset: {
            "count": int(values[2]),
            "psnr": values[0] / values[2],
            "ssim": values[1] / values[2],
        }
        for subset, values in sorted(sums.items())
    }
    overall = {
        "psnr": sum(row["psnr"] for row in by_subset.values()) / len(by_subset),
        "ssim": sum(row["ssim"] for row in by_subset.values()) / len(by_subset),
    }
    h_summary = (
        {subset: finish_histogram(histogram) for subset, histogram in h_histograms.items()}
        if h_histograms is not None
        else None
    )
    weight_summary = (
        {
            subset: {
                "DCP": values[0] / values[3],
                "contrast": values[1] / values[3],
                "color": values[2] / values[3],
            }
            for subset, values in weight_sums.items()
            if values[3] > 0
        }
        if weight_sums is not None
        else None
    )
    return {"by_subset": by_subset, "overall_macro": overall}, h_summary, weight_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gate1_teachers.yaml")
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--reuse-clean-gray-from",
        help="read T_clean and T_gray checkpoints from a prior run directory",
    )
    arguments = parser.parse_args()
    config_path = Path(arguments.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    training = config["training"]
    output_dir = Path(arguments.output_dir or os.path.expandvars(training["output_dir"]))

    exit_path = output_dir / "exit_code.txt"
    if not exit_path.is_file() or exit_path.read_text().strip() != "0":
        raise RuntimeError("Gate 1 training has not completed successfully")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("official Gate 1 evaluation requires CUDA")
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
    subset_counts = Counter(record[2] for record in test_set.samples)
    expected_counts = {subset: 45 for subset in SUBSETS}
    if dict(subset_counts) != expected_counts:
        raise ValueError(f"official test counts differ from 45 per tier: {dict(subset_counts)}")
    workers = min(4, training.get("num_workers", 4))
    loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=True,
    )

    fusion, teachers = _teacher_suite(config)
    fusion.to(device)
    teachers = {name: model.to(device) for name, model in teachers.items()}
    reuse_dir = (
        Path(arguments.reuse_clean_gray_from)
        if arguments.reuse_clean_gray_from
        else None
    )
    initial_state = torch.load(
        output_dir / "initial_fusion.pt", map_location="cpu", weights_only=False
    )["fusion"]
    parameter_names = set(dict(fusion.named_parameters()))

    result = {
        "test_protocol": "previously exposed official test split used as a development reference",
        "initial_prior_weights": [1 / 3, 1 / 3, 1 / 3],
        "manifest_path": str(Path(root) / data_config.get("split_manifest", "split_manifest_seed42.json")),
        "manifest_sha256": json.loads(
            (Path(root) / data_config.get("split_manifest", "split_manifest_seed42.json")).read_text(encoding="utf-8")
        )["manifest_sha256"],
        "test_pair_counts": dict(subset_counts),
        "teachers": {},
        "joint_three_prior_fusion": {
            "H_distribution": {},
            "weight_mean": {},
            "parameter_delta": {},
        },
        "checkpoint_sha256": {},
    }

    for metric_name in TEACHER_KEYS:
        result["teachers"][metric_name] = {}
        source_dir = (
            reuse_dir
            if reuse_dir is not None and metric_name in ("T_clean", "T_gray")
            else output_dir
        )
        for checkpoint_kind in ("best", "last"):
            checkpoint_path = source_dir / "checkpoints" / metric_name / f"{checkpoint_kind}.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            metrics, h_summary, weight_summary = evaluate_checkpoint(
                metric_name, checkpoint, teachers, fusion, loader, device
            )
            result["teachers"][metric_name][checkpoint_kind] = {
                "source_run": str(source_dir),
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "epoch": checkpoint["epoch"],
                "validation_overall_psnr": checkpoint["validation_overall_psnr"],
                **metrics,
            }
            result["checkpoint_sha256"][str(checkpoint_path)] = result["teachers"][metric_name][checkpoint_kind]["checkpoint_sha256"]
            if metric_name == "T_priv":
                result["joint_three_prior_fusion"]["H_distribution"][checkpoint_kind] = h_summary
                result["joint_three_prior_fusion"]["weight_mean"][checkpoint_kind] = weight_summary
                result["joint_three_prior_fusion"]["parameter_delta"][checkpoint_kind] = fusion_parameter_delta(
                    initial_state, checkpoint["fusion"], parameter_names
                )

    for name in ("best.pt", "last.pt"):
        path = output_dir / "checkpoints" / name
        if path.is_file():
            result["checkpoint_sha256"][str(path)] = sha256_file(path)

    records = read_json_lines(output_dir / "metrics.jsonl")
    result["training"] = {
        "epochs_logged": len(records),
        "elapsed_seconds_from_log": records[-1].get("training_elapsed_seconds") if records else None,
        "peak_gpu_allocated_mib": max((row.get("peak_gpu_allocated_mib", 0.0) for row in records), default=0.0),
        "peak_gpu_reserved_mib": max((row.get("peak_gpu_reserved_mib", 0.0) for row in records), default=0.0),
        "wall_seconds_from_markers": elapsed_from_markers(output_dir),
    }
    output_path = output_dir / "test_metrics.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"saved {output_path}", flush=True)


if __name__ == "__main__":
    main()
