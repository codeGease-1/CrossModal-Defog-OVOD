"""Seed-42 residual privileged-distillation ablation on the verified attempt_03 cache."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.dehazing import common
from scripts.dehazing.train import edge_loss
from scripts.haze_distill import run_abcd_seed42 as base
from scripts.haze_distill import run_topology_fix_seed42 as topology

GROUPS = ("A_residual", "D_priv_unweighted", "D_priv_bottleneck_out")
PROBE_STEPS = (1, 100, 1000, 3000, 5000, 7000, 8000)
CHECKPOINT_EVERY = 500
SUBSETS = base.SUBSETS


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    common.write(path, value)


def hash_file(path):
    return common.digest(path)


def hash_state(state):
    result = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        result.update(name.encode("utf-8"))
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def clone_state(module):
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def grad_norm(loss, parameters):
    gradients = torch.autograd.grad(
        loss, tuple(parameters), retain_graph=True, allow_unused=True
    )
    squared = [
        float(gradient.detach().float().square().sum())
        for gradient in gradients
        if gradient is not None
    ]
    return math.sqrt(sum(squared))


def stored_grad_norm(parameters):
    return math.sqrt(sum(
        float(parameter.grad.detach().float().square().sum())
        for parameter in parameters
        if parameter.grad is not None
    ))


def normalized_weight(hint, size, clear_mask):
    hint = hint.detach().float()
    if hint.shape[-2:] != tuple(size):
        hint = F.interpolate(
            hint, size=size, mode="bilinear", align_corners=False
        )
    raw = 1.0 + hint.clamp(0.0, 1.0)
    weight = raw / raw.mean(dim=(2, 3), keepdim=True)
    active = (~clear_mask.to(device=hint.device, dtype=torch.bool)).view(-1, 1, 1, 1)
    return torch.where(active, weight, torch.zeros_like(weight)).detach()


class BottleneckAdapter(nn.Module):
    """Training-only projection for the quarter-resolution feature."""

    def __init__(self, initial_state, device):
        super().__init__()
        self.adapters = nn.ModuleDict({
            "bottleneck_quarter": nn.Sequential(
                nn.Conv2d(96, 96, 1),
                nn.GELU(),
                nn.Conv2d(96, 96, 1),
            )
        })
        selected = {
            key: value
            for key, value in initial_state.items()
            if key.startswith("adapters.bottleneck_quarter.")
        }
        self.load_state_dict(selected, strict=True)
        self.to(device)

    def forward(self, student_features, teacher_features, hint, clear_mask,
                capture_stats=False):
        name = "bottleneck_quarter"
        projected = self.adapters[name](student_features[name])
        teacher = teacher_features[name].detach()
        student_unit = F.normalize(projected.float(), dim=1)
        teacher_unit = F.normalize(teacher.float(), dim=1)
        weight = normalized_weight(hint, teacher.shape[-2:], clear_mask)
        loss = (weight * (student_unit - teacher_unit).abs()).mean()
        active = weight[~clear_mask.to(weight.device)].flatten()
        stats = {
            "active_mean": float(active.mean().detach()) if active.numel() else 0.0,
            "active_min": float(active.min().detach()) if active.numel() else 0.0,
            "active_max": float(active.max().detach()) if active.numel() else 0.0,
            "clear_weight_mean": 0.0,
        }
        if capture_stats and active.numel():
            values = torch.quantile(
                active,
                torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=active.device),
            )
            stats.update({
                f"active_q{percent:02d}": float(values[index].detach())
                for index, percent in enumerate((5, 25, 50, 75, 95))
            })
        return loss, {name: loss}, {name: stats}


def load_initialization(path, expected_hash):
    bundle = common.load_own(path)
    if bundle.get("sha256") != expected_hash:
        raise ValueError(f"Initialization hash mismatch: {path}")
    if hash_state(bundle["state"]) != expected_hash:
        raise ValueError(f"Initialization state hash mismatch: {path}")
    return bundle["state"]


def source_paths(config_path):
    return [
        Path(__file__).resolve(),
        Path(config_path).resolve(),
        ROOT / "scripts/dehazing/common.py",
        ROOT / "scripts/dehazing/train.py",
        ROOT / "scripts/haze_distill/data.py",
        ROOT / "scripts/haze_distill/run_abcd_seed42.py",
        ROOT / "scripts/haze_distill/run_topology_fix_seed42.py",
        ROOT / "src/models/dehazing/compact.py",
    ]


def build_protocol(cfg, config_path, cache_meta, trace, hashes):
    repo = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=ROOT, text=True
    ).strip()
    source_hashes = {
        str(path.relative_to(ROOT)): hash_file(path)
        for path in source_paths(config_path)
    }
    return {
        "format": "privileged_residual_ablation_seed42_v1",
        "base_commit": repo,
        "branch": branch,
        "persistent_mount": "JuiceFS:/root/gpufree-share",
        "output_root": cfg["experiment_root"],
        "config_sha256": hash_file(config_path),
        "source_sha256": source_hashes,
        "manifest_sha256": cache_meta["manifest_sha256"],
        "cache_dir": cfg["cache_dir"],
        "cache_file_sha256": hashes,
        "cache_pairs": cache_meta["counts"],
        "trace_sha256": hash_file(Path(cfg["attempt03_root"]) / "training_trace.json"),
        "trace_stream_sha256": trace["stream_sha256"],
        "seed": cfg["seed"],
        "steps_per_group": cfg["steps"],
        "batch_size": cfg["batch_size"],
        "crop": cfg["patch"],
        "clear_identity_fraction": cfg["clear_fraction"],
        "optimizer": "AdamW",
        "learning_rate": cfg["student_lr"],
        "weight_decay": cfg["weight_decay"],
        "scheduler": "CosineAnnealingLR(T_max=8000, eta_min=1e-6)",
        "amp": "bfloat16 autocast, as attempt_03",
        "uniform_pixel_loss": "Charbonnier + 0.05 * edge_loss over all pixels",
        "groups": {
            "A_residual": "RGB residual CompactDehazer, uniform paired reconstruction only",
            "D_priv_unweighted": {
                "teacher": "frozen T_priv(I,H)",
                "layers": list(cfg["feature_layers_unweighted"]),
                "distance": "channel-L2-normalized L1",
                "spatial_weight": "ones (alpha=0)",
                "lambda_feature": cfg["lambda_feature_unweighted"],
                "clear_identity_feature_weight": 0,
            },
            "D_priv_bottleneck_out": {
                "teacher": "frozen T_priv(I,H)",
                "feature_layers": list(cfg["feature_layers_bottleneck_out"]),
                "feature_distance": "channel-L2-normalized L1",
                "feature_spatial_weight": "stopgrad((1+H)/mean_xy(1+H)), alpha=1",
                "lambda_feature": "calibrated once to 0.15 of step-1 pixel backbone gradient",
                "output_loss": "H-normalized spatially weighted Charbonnier against detached T_priv output",
                "lambda_out": cfg["lambda_out"],
                "clear_identity_auxiliary_weights": 0,
            },
        },
        "student_initial_sha256": cfg["expected_student_initial_sha256"],
        "unweighted_adapter_initial_sha256": cfg["expected_three_layer_adapter_initial_sha256"],
        "frozen_H_checkpoint_sha256": cfg["expected_h_sha256"],
        "frozen_T_priv_checkpoint_sha256": cfg["expected_privileged_teacher_sha256"],
        "frozen_H_used_for_training": "H(I) only, no clear target or synthetic t/A",
        "historical_test_data_read": False,
        "historical_test_policy": cfg["historical_test_policy"],
        "selection": cfg["selection"],
        "evaluation_every_steps": cfg["eval_every"],
        "development_pairs": 983,
    }


def prepare(cfg, config_path):
    persistent = Path(cfg["persistent_root"]).resolve()
    out = Path(cfg["experiment_root"]).resolve()
    if not out.is_relative_to(persistent):
        raise ValueError(f"Output escaped persistent volume: {out}")
    out.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(cfg["cache_dir"]).resolve()
    attempt = Path(cfg["attempt03_root"]).resolve()
    manifest_path = Path(cfg["train_dev_manifest"]).resolve()
    if hash_file(manifest_path) != cfg["expected_manifest_sha256"]:
        raise ValueError("Grouped train/development manifest changed")
    manifest = base.read_train_dev_manifest(manifest_path)
    counts = {split: len(rows) for split, rows in manifest.items()}
    if counts != {"train": 6088, "development": 983}:
        raise ValueError(f"Unexpected train/development counts: {counts}")
    if set(manifest) != {"train", "development"}:
        raise ValueError("Manifest contains a split outside train/development")

    mirror = read_json(cfg["cache_mirror_record"])
    if mirror.get("status") != "verified":
        raise ValueError("attempt_03 cache mirror was not previously verified")
    cache_meta = read_json(cache_dir / "COMPLETE.json")
    if cache_meta["manifest_sha256"] != cfg["expected_manifest_sha256"]:
        raise ValueError("Cache manifest hash does not match the grouped manifest")
    if cache_meta["counts"] != counts:
        raise ValueError("Cache metadata counts do not match the manifest")

    actual_cache_hashes = {}
    for filename, expected in cfg["cache_file_sha256"].items():
        actual = hash_file(cache_dir / filename)
        actual_cache_hashes[filename] = actual
        if actual != expected or mirror["files_sha256"].get(filename) != expected:
            raise ValueError(f"Persistent cache hash mismatch for {filename}")

    for key, path in (
        ("h_estimator", cfg["h_estimator_checkpoint"]),
        ("privileged_teacher", cfg["privileged_teacher_checkpoint"]),
    ):
        expected = (
            cfg["expected_h_sha256"] if key == "h_estimator"
            else cfg["expected_privileged_teacher_sha256"]
        )
        if hash_file(path) != expected:
            raise ValueError(f"Frozen {key} checkpoint hash mismatch")

    trace_source = attempt / "training_trace.json"
    trace = read_json(trace_source)
    if trace["stream_sha256"] != cfg["expected_trace_stream_sha256"]:
        raise ValueError("attempt_03 seed42 sample/augmentation trace changed")
    expected_spec = {
        "seed": cfg["seed"],
        "data_seed": cfg["seed"] + cfg["data_seed_offset"],
        "steps": cfg["steps"],
        "batch_size": cfg["batch_size"],
        "patch": cfg["patch"],
        "clear_fraction": cfg["clear_fraction"],
        "manifest_sha256": cfg["expected_manifest_sha256"],
        "protocol": "grouped_pair_batch compatible, step=1..steps",
    }
    if trace.get("spec") != expected_spec:
        raise ValueError("attempt_03 training trace spec does not match this run")
    trace_out = out / "training_trace.json"
    if trace_out.exists() and read_json(trace_out)["stream_sha256"] != trace["stream_sha256"]:
        raise ValueError("Refusing to replace a different training trace")
    if not trace_out.exists():
        shutil.copy2(trace_source, trace_out)

    h_bundle = common.load_own(cfg["h_estimator_checkpoint"])
    h_estimator = base.FrozenSharedHEstimator(h_bundle).cuda().eval().requires_grad_(False)

    rgb_initial_path = attempt / "initialization/rgb_residual_student_initial.pth"
    adapter_initial_path = attempt / "initialization/three_layer_adapter_initial.pth"
    teacher_initial_path = attempt / "initialization/privileged_teacher_initial.pth"
    rgb_initial = load_initialization(rgb_initial_path, cfg["expected_student_initial_sha256"])
    adapter_bundle = common.load_own(adapter_initial_path)
    if adapter_bundle.get("sha256") != cfg["expected_three_layer_adapter_initial_sha256"]:
        raise ValueError("attempt_03 three-layer adapter initialization hash mismatch")
    adapter_initial = adapter_bundle["state"]
    teacher_initial_bundle = common.load_own(teacher_initial_path)
    teacher_initial = teacher_initial_bundle["state"]

    device = torch.device("cuda")
    teacher_checkpoint = common.load_own(cfg["privileged_teacher_checkpoint"])
    if teacher_checkpoint.get("group") != "T_priv" or int(teacher_checkpoint["step"]) != 8000:
        raise ValueError("Frozen T_priv checkpoint is not its selected step-8000 model")
    teacher_model = topology.instantiate_guided(cfg, teacher_initial, device)
    teacher_model.load_state_dict(teacher_checkpoint["model"])
    teacher_model.eval().requires_grad_(False)
    teacher_macro = float(
        teacher_checkpoint["development"]["subset_macro"]["group_psnr"]
    )
    if not math.isclose(
        teacher_macro, cfg["expected_privileged_teacher_macro_psnr"], abs_tol=1e-5
    ):
        raise ValueError(f"T_priv metric changed: {teacher_macro:.8f} dB")

    h_sha = topology.hash_state(h_estimator.state_dict())
    teacher_sha = topology.hash_state(teacher_model.state_dict())
    context = {
        "h_estimator": h_estimator,
        "teacher": teacher_model,
        "h_state_sha256": h_sha,
        "teacher_state_sha256": teacher_sha,
        "student_initial": rgb_initial,
        "adapter_initial": adapter_initial,
        "teacher_initial": teacher_initial,
        "initial_hashes": {
            "student": hash_state(rgb_initial),
            "three_layer_adapter": hash_state(adapter_initial),
            "teacher_initial": hash_state(teacher_initial),
        },
        "teacher_checkpoint": teacher_checkpoint,
    }
    if context["initial_hashes"]["student"] != cfg["expected_student_initial_sha256"]:
        raise ValueError("Residual student initialization differs from attempt_03")

    dev_h_path = attempt / "evaluation/development_H.npy"
    dev_h = np.load(dev_h_path, mmap_mode="r")
    if dev_h.shape[0] != 983 or not np.isfinite(dev_h).all():
        raise ValueError("Frozen development H map shape or values are invalid")
    h_min, h_max = float(np.min(dev_h)), float(np.max(dev_h))
    if h_min < -1e-6 or h_max > 1.0 + 1e-6:
        raise ValueError(f"Development H range outside [0,1]: {h_min}, {h_max}")

    source_list = source_paths(config_path)
    source_hashes = {
        str(path.relative_to(ROOT)): hash_file(path) for path in source_list
    }
    snapshot_root = out / "source_snapshot"
    for source in source_list:
        destination = snapshot_root / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and hash_file(destination) != hash_file(source):
            raise ValueError(f"Frozen source snapshot differs: {destination}")
        if not destination.exists():
            shutil.copy2(source, destination)

    protocol = build_protocol(cfg, config_path, cache_meta, trace, actual_cache_hashes)
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        if read_json(protocol_path) != protocol:
            raise ValueError("Frozen protocol differs from the existing output")
    elif any(path.name not in {"source_snapshot", "training_trace.json", "failures.json"}
             for path in out.iterdir()):
        raise FileExistsError("Output directory has unrecognized existing files")
    else:
        write_json(protocol_path, protocol)
    if not (out / "source_sha256.json").exists():
        write_json(out / "source_sha256.json", source_hashes)

    cache_integrity = {
        "status": "passed",
        "cache_dir": str(cache_dir),
        "manifest_sha256": cache_meta["manifest_sha256"],
        "pairs": counts,
        "cache_file_sha256": actual_cache_hashes,
        "development_H_source": str(dev_h_path),
        "development_H_sha256": hash_file(dev_h_path),
        "development_H_range": [h_min, h_max],
        "historical_top_level_test_read": False,
    }
    write_json(out / "cache_integrity.json", cache_integrity)

    ctx_path = out / "prepare_summary.json"
    if not ctx_path.exists():
        write_json(ctx_path, {
            "status": "prepared",
            "protocol_sha256": hash_file(protocol_path),
            "source_sha256": source_hashes,
            "student_initial_sha256": context["initial_hashes"]["student"],
            "adapter_initial_sha256": context["initial_hashes"]["three_layer_adapter"],
            "frozen_H_checkpoint_sha256": cfg["expected_h_sha256"],
            "frozen_H_state_sha256": h_sha,
            "frozen_T_priv_checkpoint_sha256": cfg["expected_privileged_teacher_sha256"],
            "frozen_T_priv_state_sha256": teacher_sha,
            "T_priv_development_macro_psnr": teacher_macro,
            "trace_stream_sha256": trace["stream_sha256"],
            "trace_file_sha256": hash_file(trace_out),
            "historical_test_data_read": False,
        })
    return out, cache_meta, trace, context, dev_h


def make_model(cfg, context, device):
    return topology.instantiate_residual(cfg, context["student_initial"], device)


def make_adapter(group, context, device):
    if group == "D_priv_unweighted":
        adapter = topology.instantiate_adapter(context["adapter_initial"], device)
    elif group == "D_priv_bottleneck_out":
        adapter = BottleneckAdapter(context["adapter_initial"], device)
    else:
        return None
    return adapter.to(memory_format=torch.channels_last)


def calculate_losses(cfg, group, model, adapter, hazy, clean, clear,
                     context, capture=False):
    hint = None
    if group != "A_residual":
        hint = topology.estimate_h(context, hazy)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(cfg["amp"])):
        prediction, student_features = model.forward_with_features(hazy)
        pixel = topology.pixel_loss(prediction, clean, cfg["edge_weight"])
        feature = None
        output = None
        layer_losses = {}
        weight_stats = {}
        if group != "A_residual":
            with torch.no_grad():
                teacher_prediction, teacher_features = (
                    context["teacher"].forward_with_features(hazy, hint)
                )
            if group == "D_priv_unweighted":
                uniform_hint = torch.zeros_like(hint)
                feature, layer_losses, weight_stats = adapter(
                    student_features, teacher_features, uniform_hint, clear,
                    capture_stats=capture,
                )
            else:
                feature, layer_losses, weight_stats = adapter(
                    student_features, teacher_features, hint, clear,
                    capture_stats=capture,
                )
                output_weight = normalized_weight(
                    hint, teacher_prediction.shape[-2:], clear
                )
                charbonnier = (
                    (prediction.float() - teacher_prediction.detach().float()).square()
                    + 1e-6
                ).sqrt().mean(dim=1, keepdim=True)
                output = (output_weight * charbonnier).mean()
    return {
        "prediction": prediction,
        "hint": hint,
        "pixel": pixel,
        "feature": feature,
        "output": output,
        "layer_losses": layer_losses,
        "weight_stats": weight_stats,
    }


def calibrate_feature_lambda(cfg, group, model, adapter, batch, context, out):
    if group == "A_residual":
        return 0.0
    if group == "D_priv_unweighted":
        record = read_json(
            Path(cfg["attempt03_root"]) / "groups/D_priv/lambda_calibration.json"
        )
        coefficient = float(record["lambda_feature"])
        if not math.isclose(coefficient, cfg["lambda_feature_unweighted"], rel_tol=1e-9):
            raise ValueError("Unweighted D_priv coefficient differs from attempt_03")
        write_json(out / "groups/D_priv_unweighted/lambda_calibration.json", {
            "group": group,
            "lambda_feature": coefficient,
            "coefficient_source": str(
                Path(cfg["attempt03_root"]) / "groups/D_priv/lambda_calibration.json"
            ),
            "purpose": "Hold feature coefficient fixed to isolate spatial weighting",
        })
        return coefficient

    hazy, clean, clear = batch
    losses = calculate_losses(
        cfg, group, model, adapter, hazy, clean, clear, context, capture=True
    )
    pixel_gradient = grad_norm(losses["pixel"], model.parameters())
    feature_gradient = grad_norm(losses["feature"], model.parameters())
    if pixel_gradient <= 0 or feature_gradient <= 0:
        raise FloatingPointError("Invalid pixel or bottleneck feature gradient")
    coefficient = cfg["target_feature_gradient_ratio"] * pixel_gradient / feature_gradient
    output_gradient = grad_norm(losses["output"], model.parameters())
    write_json(out / "groups/D_priv_bottleneck_out/lambda_calibration.json", {
        "group": group,
        "calibration_step": 1,
        "pixel_loss": float(losses["pixel"].detach()),
        "feature_loss_unscaled": float(losses["feature"].detach()),
        "output_loss_unscaled": float(losses["output"].detach()),
        "pixel_backbone_gradient_l2": pixel_gradient,
        "feature_backbone_gradient_l2_unscaled": feature_gradient,
        "lambda_feature": coefficient,
        "weighted_feature_to_pixel_gradient_ratio": coefficient * feature_gradient / pixel_gradient,
        "output_backbone_gradient_l2_unscaled": output_gradient,
        "lambda_out": cfg["lambda_out"],
        "weighted_output_to_pixel_gradient_ratio": cfg["lambda_out"] * output_gradient / pixel_gradient,
        "weight_stats": losses["weight_stats"],
        "policy": "Calibrate bottleneck feature term once to 0.15 of pixel gradient; freeze",
    })
    return coefficient


def evaluate_model(cfg, group, model, cache_meta, dev_h, out, step):
    dev_hazy, dev_clean, dev_meta = base.fixed_development_arrays(cache_meta)
    metrics, regions = base.evaluate_model(
        model, dev_hazy, dev_clean, dev_meta, dev_h, torch.device("cuda")
    )
    clear_rows = base.evaluate_clear_input(
        model, dev_clean, dev_meta, torch.device("cuda")
    )
    summary = {
        "step": step,
        "development": base.aggregate_rows(metrics),
        "development_clear_input": base.aggregate_rows(clear_rows),
        "development_region": base.aggregate_region_rows(regions),
    }
    folder = out / "groups" / group / "evaluations" / f"step_{step:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    topology.save_csv(folder / "per_image.csv", metrics)
    topology.save_csv(folder / "per_content_group.csv", topology.content_group_rows(metrics))
    topology.save_csv(folder / "clear_per_image.csv", clear_rows)
    topology.save_csv(folder / "region_per_image.csv", regions)
    write_json(folder / "summary.json", summary)
    summary.update({
        "per_image_file": str(folder / "per_image.csv"),
        "per_content_group_file": str(folder / "per_content_group.csv"),
        "clear_per_image_file": str(folder / "clear_per_image.csv"),
        "region_per_image_file": str(folder / "region_per_image.csv"),
    })
    return summary


def checkpoint_payload(cfg, group, step, model, adapter, optimizer, scheduler,
                       best_score, elapsed, context, protocol_sha, trace_sha,
                       lambda_feature):
    return {
        "group": group,
        "step": step,
        "model": clone_state(model),
        "adapter": None if adapter is None else clone_state(adapter),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_score": best_score,
        "elapsed_seconds": elapsed,
        "rng": common.rng_state(),
        "protocol_sha256": protocol_sha,
        "trace_sha256": trace_sha,
        "student_initial_sha256": context["initial_hashes"]["student"],
        "h_state_sha256": context["h_state_sha256"],
        "teacher_state_sha256": context["teacher_state_sha256"],
        "lambda_feature": lambda_feature,
        "lambda_out": cfg["lambda_out"] if group == "D_priv_bottleneck_out" else 0.0,
    }


def train_group(cfg, group, cache_meta, trace, context, dev_h, out, protocol_sha):
    folder = out / "groups" / group
    folder.mkdir(parents=True, exist_ok=True)
    complete_path = folder / "COMPLETE.json"
    if complete_path.exists():
        completed = read_json(complete_path)
        if completed.get("protocol_sha256") == protocol_sha:
            return completed
        raise ValueError(f"Completed group protocol mismatch: {group}")

    common.seed_all(cfg["seed"])
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = make_model(cfg, context, device)
    adapter = make_adapter(group, context, device)
    parameters = list(model.parameters())
    if adapter is not None:
        parameters.extend(adapter.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=cfg["student_lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["steps"], eta_min=cfg["min_lr"]
    )
    if scheduler.T_max != 8000:
        raise AssertionError("The scheduler must span the full 8000 optimizer updates")

    trace_sha = trace["stream_sha256"]
    train_hazy, train_clean = base.make_memmaps(cache_meta, "train")
    first_batch = base.materialize_batch(
        trace["batches"][0], train_hazy, train_clean, cfg["patch"]
    )
    first_batch = (
        first_batch[0].to(device).contiguous(memory_format=torch.channels_last),
        first_batch[1].to(device).contiguous(memory_format=torch.channels_last),
        first_batch[2].to(device),
    )
    calibration_path = folder / "lambda_calibration.json"
    if calibration_path.exists():
        lambda_feature = float(read_json(calibration_path)["lambda_feature"])
    else:
        lambda_feature = calibrate_feature_lambda(
            cfg, group, model, adapter, first_batch, context, out
        )
        if group == "A_residual":
            write_json(calibration_path, {
                "group": group, "lambda_feature": 0.0,
                "policy": "No feature imitation",
            })

    latest_path = folder / "latest.pth"
    history_path = folder / "evaluation_history.json"
    gradient_path = folder / "gradient_trace.json"
    loss_path = folder / "loss_trace.jsonl"
    history = read_json(history_path) if history_path.exists() else []
    gradients = read_json(gradient_path) if gradient_path.exists() else []
    first_step, best_score, elapsed_base = 0, -1e9, 0.0
    if latest_path.exists():
        saved = common.load_own(latest_path)
        expected = {
            "group": group,
            "protocol_sha256": protocol_sha,
            "trace_sha256": trace_sha,
            "student_initial_sha256": context["initial_hashes"]["student"],
            "h_state_sha256": context["h_state_sha256"],
            "teacher_state_sha256": context["teacher_state_sha256"],
            "lambda_feature": lambda_feature,
        }
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Latest checkpoint does not match frozen run: {group}")
        model.load_state_dict(saved["model"])
        if adapter is not None:
            adapter.load_state_dict(saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        common.restore_rng(saved["rng"])
        first_step = int(saved["step"])
        best_score = float(saved["best_score"])
        elapsed_base = float(saved["elapsed_seconds"])
    elif loss_path.exists() and loss_path.stat().st_size:
        raise ValueError(f"Loss trace exists without resumable checkpoint: {group}")
    else:
        common.save_checkpoint(
            latest_path,
            checkpoint_payload(
                cfg, group, 0, model, adapter, optimizer, scheduler,
                best_score, elapsed_base, context, protocol_sha, trace_sha,
                lambda_feature,
            ),
        )

    model.train()
    if adapter is not None:
        adapter.train()
    context["h_estimator"].eval().requires_grad_(False)
    context["teacher"].eval().requires_grad_(False)
    frozen_hashes = (
        topology.hash_state(context["h_estimator"].state_dict()),
        topology.hash_state(context["teacher"].state_dict()),
    )
    timer = time.monotonic()
    peak_memory = 0
    with loss_path.open("a", encoding="utf-8") as log:
        for step in range(first_step + 1, cfg["steps"] + 1):
            hazy, clean, clear = base.materialize_batch(
                trace["batches"][step - 1], train_hazy, train_clean, cfg["patch"]
            )
            hazy = hazy.to(device).contiguous(memory_format=torch.channels_last)
            clean = clean.to(device).contiguous(memory_format=torch.channels_last)
            clear = clear.to(device)
            optimizer.zero_grad(set_to_none=True)
            capture = step in PROBE_STEPS or step % cfg["eval_every"] == 0
            losses = calculate_losses(
                cfg, group, model, adapter, hazy, clean, clear, context,
                capture=capture,
            )
            feature = losses["feature"]
            output = losses["output"]
            weighted_feature = (
                torch.zeros((), device=device)
                if feature is None else lambda_feature * feature
            )
            weighted_output = (
                torch.zeros((), device=device)
                if output is None else cfg["lambda_out"] * output
            )
            total = losses["pixel"] + weighted_feature + weighted_output
            if not torch.isfinite(total):
                raise FloatingPointError(f"Non-finite loss for {group} step {step}")

            if step in PROBE_STEPS:
                pixel_gradient = grad_norm(losses["pixel"], model.parameters())
                feature_gradient = 0.0 if feature is None else grad_norm(
                    feature, model.parameters()
                )
                output_gradient = 0.0 if output is None else grad_norm(
                    output, model.parameters()
                )
                record = {
                    "step": step,
                    "pixel_loss": float(losses["pixel"].detach()),
                    "feature_loss_unscaled": 0.0 if feature is None else float(feature.detach()),
                    "weighted_feature_loss": float(weighted_feature.detach()),
                    "output_loss_unscaled": 0.0 if output is None else float(output.detach()),
                    "weighted_output_loss": float(weighted_output.detach()),
                    "pixel_backbone_gradient_l2": pixel_gradient,
                    "feature_backbone_gradient_l2_unscaled": feature_gradient,
                    "weighted_feature_backbone_gradient_l2": lambda_feature * feature_gradient,
                    "weighted_feature_to_pixel_gradient_ratio": (
                        lambda_feature * feature_gradient / pixel_gradient
                        if pixel_gradient else None
                    ),
                    "output_backbone_gradient_l2_unscaled": output_gradient,
                    "weighted_output_backbone_gradient_l2": cfg["lambda_out"] * output_gradient,
                    "weighted_output_to_pixel_gradient_ratio": (
                        cfg["lambda_out"] * output_gradient / pixel_gradient
                        if pixel_gradient else None
                    ),
                    "layer_losses_unscaled": {
                        name: float(value.detach())
                        for name, value in losses["layer_losses"].items()
                    },
                    "weight_stats": losses["weight_stats"],
                    "clear_count": int(clear.sum()),
                    "H_range": None if losses["hint"] is None else [
                        float(losses["hint"].min()), float(losses["hint"].max())
                    ],
                }
                gradients = [row for row in gradients if row["step"] != step]
                gradients.append(record)
                write_json(gradient_path, sorted(gradients, key=lambda row: row["step"]))

            total.backward()
            if stored_grad_norm(model.parameters()) <= 0:
                raise FloatingPointError(f"Student gradient vanished: {group} step {step}")
            if adapter is not None and stored_grad_norm(adapter.parameters()) <= 0:
                raise FloatingPointError(f"Adapter gradient vanished: {group} step {step}")
            if any(
                parameter.grad is not None
                for module in (context["h_estimator"], context["teacher"])
                for parameter in module.parameters()
            ):
                raise AssertionError(f"Frozen H or T_priv received gradient: {group}")
            torch.nn.utils.clip_grad_norm_(parameters, cfg["grad_clip_norm"])
            optimizer.step()
            scheduler.step()

            row = {
                "step": step,
                "pixel_loss": float(losses["pixel"].detach()),
                "feature_loss_unscaled": 0.0 if feature is None else float(feature.detach()),
                "weighted_feature_loss": float(weighted_feature.detach()),
                "output_loss_unscaled": 0.0 if output is None else float(output.detach()),
                "weighted_output_loss": float(weighted_output.detach()),
                "total_loss": float(total.detach()),
                "lambda_feature": lambda_feature,
                "lambda_out": cfg["lambda_out"] if group == "D_priv_bottleneck_out" else 0.0,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "clear_count": int(clear.sum()),
                "H_min": None if losses["hint"] is None else float(losses["hint"].min()),
                "H_max": None if losses["hint"] is None else float(losses["hint"].max()),
                "layer_losses_unscaled": {
                    name: float(value.detach())
                    for name, value in losses["layer_losses"].items()
                },
                "weight_stats": losses["weight_stats"],
            }
            if step in PROBE_STEPS:
                row["gradient_probe"] = record
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if step % 50 == 0:
                log.flush()

            elapsed = elapsed_base + time.monotonic() - timer
            if step % cfg["eval_every"] == 0:
                evaluation = evaluate_model(
                    cfg, group, model, cache_meta, dev_h, out, step
                )
                history = [item for item in history if item["step"] != step]
                history.append(evaluation)
                history.sort(key=lambda item: item["step"])
                write_json(history_path, history)
                score = evaluation["development"]["subset_macro"]["group_psnr"]
                common_group = {
                    "group": group,
                    "step": step,
                    "model": clone_state(model),
                    "adapter": None if adapter is None else clone_state(adapter),
                    "development": evaluation["development"],
                    "development_clear_input": evaluation["development_clear_input"],
                    "development_region": evaluation["development_region"],
                    "protocol_sha256": protocol_sha,
                    "trace_sha256": trace_sha,
                    "student_initial_sha256": context["initial_hashes"]["student"],
                    "h_state_sha256": context["h_state_sha256"],
                    "teacher_state_sha256": context["teacher_state_sha256"],
                    "lambda_feature": lambda_feature,
                    "lambda_out": cfg["lambda_out"] if group == "D_priv_bottleneck_out" else 0.0,
                }
                if score > best_score:
                    best_score = score
                    common.save_checkpoint(folder / "best.pth", {
                        **common_group, "best_score": best_score,
                        "selection": "development content-group macro PSNR",
                    })
                if step == cfg["steps"]:
                    common.save_checkpoint(folder / "last.pth", {
                        **common_group, "selection": "fixed step 8000",
                    })
                peak_memory = torch.cuda.max_memory_allocated(device)
                common.save_checkpoint(
                    latest_path,
                    checkpoint_payload(
                        cfg, group, step, model, adapter, optimizer, scheduler,
                        best_score, elapsed, context, protocol_sha, trace_sha,
                        lambda_feature,
                    ),
                )
                write_json(folder / "progress.json", {
                    "group": group, "step": step, "steps": cfg["steps"],
                    "best_step": max(
                        history,
                        key=lambda item: item["development"]["subset_macro"]["group_psnr"],
                    )["step"],
                    "best_macro_psnr": best_score,
                    "last_macro_psnr": score,
                    "elapsed_seconds_including_eval_and_saves": elapsed,
                    "steps_per_second": step / max(elapsed, 1e-9),
                    "peak_memory_bytes": peak_memory,
                })
                print(
                    f"EVAL {group} step={step} macro_psnr={score:.5f} "
                    f"clear_mae={evaluation['development_clear_input']['subset_macro']['group_mae']:.5f} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )
            elif step % CHECKPOINT_EVERY == 0:
                log.flush()
                peak_memory = torch.cuda.max_memory_allocated(device)
                common.save_checkpoint(
                    latest_path,
                    checkpoint_payload(
                        cfg, group, step, model, adapter, optimizer, scheduler,
                        best_score, elapsed, context, protocol_sha, trace_sha,
                        lambda_feature,
                    ),
                )
                write_json(folder / "progress.json", {
                    "group": group, "step": step, "steps": cfg["steps"],
                    "best_macro_psnr": best_score,
                    "elapsed_seconds_including_saves": elapsed,
                    "peak_memory_bytes": peak_memory,
                })

            if step % 1000 == 0:
                current = (
                    topology.hash_state(context["h_estimator"].state_dict()),
                    topology.hash_state(context["teacher"].state_dict()),
                )
                if current != frozen_hashes:
                    raise AssertionError(f"Frozen H or T_priv changed during {group}")
        log.flush()

    best_checkpoint = common.load_own(folder / "best.pth")
    last_checkpoint = common.load_own(folder / "last.pth")
    elapsed = float(
        read_json(folder / "progress.json")["elapsed_seconds_including_eval_and_saves"]
    )
    result = {
        "group": group,
        "steps": cfg["steps"],
        "best_step": int(best_checkpoint["step"]),
        "best_macro_psnr": float(best_checkpoint["development"]["subset_macro"]["group_psnr"]),
        "last_macro_psnr": float(last_checkpoint["development"]["subset_macro"]["group_psnr"]),
        "seconds": elapsed,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "student_initial_sha256": context["initial_hashes"]["student"],
        "lambda_feature": lambda_feature,
        "lambda_out": cfg["lambda_out"] if group == "D_priv_bottleneck_out" else 0.0,
        "protocol_sha256": protocol_sha,
        "trace_sha256": trace_sha,
        "loss_trace_sha256": hash_file(loss_path),
        "historical_test_data_read": False,
    }
    write_json(complete_path, result)
    return result


def checkpoint_summary(checkpoint, group, training_seconds, peak_bytes):
    development = checkpoint["development"]
    clear = checkpoint["development_clear_input"]
    regions = checkpoint["development_region"]
    macro = development["subset_macro"]
    clear_macro = clear["subset_macro"]
    region_macro = regions["subset_macro"]
    return {
        "group": group,
        "step": int(checkpoint["step"]),
        "macro_psnr_db": float(macro["group_psnr"]),
        "macro_ssim": float(macro["group_ssim"]),
        "clear_input_mae": float(clear_macro["group_mae"]),
        "high_h_mse": float(region_macro["high_h_mse"]),
        "low_h_mse": float(region_macro["low_h_mse"]),
        "subset": {
            subset: {
                "psnr_db": float(development[subset]["group_psnr"]),
                "ssim": float(development[subset]["group_ssim"]),
                "mae": float(development[subset]["group_mae"]),
            }
            for subset in SUBSETS
        },
        "training_seconds": float(training_seconds),
        "peak_memory_bytes": int(peak_bytes),
        "checkpoint_path": checkpoint.get("_checkpoint_path"),
    }


def load_old_checkpoint(attempt, group, name):
    path = Path(attempt) / "groups" / group / f"{name}.pth"
    checkpoint = common.load_own(path)
    checkpoint["_checkpoint_path"] = str(path)
    complete = read_json(path.parent / "COMPLETE.json")
    return checkpoint, complete


def benchmark_torchscript(path, device, warmups=50, repeats=200):
    model = torch.jit.load(str(path), map_location=device).eval()
    sample = torch.rand(
        1, 3, 256, 256, device=device
    ).contiguous(memory_format=torch.channels_last)
    timings = []
    with torch.inference_mode():
        for _ in range(warmups):
            model(sample)
        torch.cuda.synchronize(device)
        for _ in range(repeats):
            started = time.perf_counter()
            model(sample)
            torch.cuda.synchronize(device)
            timings.append(1000.0 * (time.perf_counter() - started))
    values = np.asarray(timings, dtype=np.float64)
    return {
        "torchscript_path": str(path),
        "input_signature": str(model.forward.schema),
        "input_shape": [1, 3, 256, 256],
        "input_device": str(device),
        "input_memory_format": "channels_last",
        "warmup_calls": warmups,
        "timed_calls": repeats,
        "synchronize_after_each_forward": True,
        "inference_mode": True,
        "cpu_to_gpu_transfer_included": False,
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.quantile(values, 0.95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
    }


def export_student(cfg, out, group, name):
    folder = out / "groups" / group
    checkpoint_path = folder / f"{name}.pth"
    checkpoint = common.load_own(checkpoint_path)
    device = torch.device("cuda")
    initial_path = (
        Path(cfg["attempt03_root"])
        / "initialization/rgb_residual_student_initial.pth"
    )
    initial = common.load_own(initial_path)["state"]
    model = topology.instantiate_residual(cfg, initial, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    sample = torch.rand(
        1, 3, 256, 256, device=device
    ).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        expected = model(sample).float()
        traced = torch.jit.trace(model, sample, strict=False).eval()
        actual = traced(sample).float()
    parity = float((expected - actual).abs().max())
    if parity > 1e-6:
        raise AssertionError(f"TorchScript parity error for {group}/{name}: {parity}")
    schema = str(traced.forward.schema)
    if len(traced.forward.schema.arguments) != 2:
        raise AssertionError(f"Expected one RGB tensor input, got {schema}")
    graph = str(traced.inlined_graph).lower()
    if any(token in graph for token in ("teacher", "h_estimator", "adapter", "guide")):
        raise AssertionError("RGB-only export contains a training-only module")
    export_dir = folder / "exports" / name
    export_dir.mkdir(parents=True, exist_ok=True)
    state_path = export_dir / "rgb_student.pth"
    script_path = export_dir / "rgb_student.ts"
    common.save_checkpoint(state_path, {
        "model_state": clone_state(model),
        "input_signature": "forward(rgb: Tensor[N,3,H,W]) -> Tensor[N,3,H,W]",
        "checkpoint_step": int(checkpoint["step"]),
        "checkpoint_sha256": hash_file(checkpoint_path),
        "contains_teacher": False,
        "contains_H_estimator": False,
        "contains_training_projection": False,
    })
    traced.save(str(script_path))
    benchmark = benchmark_torchscript(script_path, device)
    benchmark.update({
        "group": group,
        "checkpoint_name": name,
        "checkpoint_step": int(checkpoint["step"]),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "torchscript_parity_max_abs": parity,
        "state_path": str(state_path),
        "state_sha256": hash_file(state_path),
        "torchscript_sha256": hash_file(script_path),
        "contains_teacher": False,
        "contains_H_estimator": False,
        "contains_training_projection": False,
    })
    write_json(export_dir / "benchmark.json", benchmark)
    return benchmark


def metric_delta(left, right):
    result = {
        key: left[key] - right[key]
        for key in (
            "macro_psnr_db", "macro_ssim", "clear_input_mae",
            "high_h_mse", "low_h_mse",
        )
    }
    result["subset_psnr_db"] = {
        subset: left["subset"][subset]["psnr_db"] - right["subset"][subset]["psnr_db"]
        for subset in SUBSETS
    }
    return result


def build_report(cfg, out, group_completions, exports, attempt):
    points = {"best": {}, "last": {}}
    for group in ("T_priv", "D_priv"):
        for name in ("best", "last"):
            checkpoint, complete = load_old_checkpoint(attempt, group, name)
            points[name][group] = checkpoint_summary(
                checkpoint, group, complete["seconds"], complete["peak_memory_bytes"]
            )
    for group in GROUPS:
        for name in ("best", "last"):
            checkpoint_path = out / "groups" / group / f"{name}.pth"
            checkpoint = common.load_own(checkpoint_path)
            checkpoint["_checkpoint_path"] = str(checkpoint_path)
            complete = group_completions[group]
            points[name][group] = checkpoint_summary(
                checkpoint, group, complete["seconds"], complete["peak_memory_bytes"]
            )

    comparisons = {}
    for checkpoint_name in ("best", "last"):
        baseline = points[checkpoint_name]["D_priv"]
        for group in ("A_residual", "D_priv_unweighted", "D_priv_bottleneck_out"):
            comparisons[f"{group}_minus_D_priv_{checkpoint_name}"] = metric_delta(
                points[checkpoint_name][group], baseline
            )
    report = {
        "status": "complete",
        "screening_scope": "single seed 42, development-set screening",
        "cache_dir": cfg["cache_dir"],
        "cache_sha256": cfg["cache_file_sha256"],
        "frozen_H_sha256": cfg["expected_h_sha256"],
        "frozen_T_priv_sha256": cfg["expected_privileged_teacher_sha256"],
        "protocol_sha256": hash_file(out / "protocol.json"),
        "trace_stream_sha256": cfg["expected_trace_stream_sha256"],
        "groups": points,
        "comparisons_to_existing_D_priv": comparisons,
        "deployment_benchmarks": exports,
        "historical_test_data_read": False,
        "historical_test_policy": cfg["historical_test_policy"],
    }
    write_json(out / "comparison_report.json", report)

    lines = [
        "# Seed-42 privileged residual distillation ablation",
        "",
        "Single-seed development screening on the verified attempt_03 cache. The previously exposed 989-pair test group remained sealed.",
        "",
        f"Frozen H SHA256 {cfg['expected_h_sha256']}.",
        f"Frozen T_priv checkpoint SHA256 {cfg['expected_privileged_teacher_sha256']} with step-8000 development macro PSNR {cfg['expected_privileged_teacher_macro_psnr']:.4f} dB.",
        f"Training trace {cfg['expected_trace_stream_sha256']}.",
        "",
        "## Best development checkpoints",
        "",
        "| Group | Step | Macro PSNR | Macro SSIM | Clear MAE | High-H MSE | Low-H MSE | G PSNR | L PSNR | S PSNR | GPU s | Peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    display_groups = ("A_residual", "T_priv", "D_priv", "D_priv_unweighted", "D_priv_bottleneck_out")
    for group in display_groups:
        item = points["best"][group]
        subset = item["subset"]
        lines.append(
            f"| {group} | {item['step']} | {item['macro_psnr_db']:.4f} | "
            f"{item['macro_ssim']:.5f} | {item['clear_input_mae']:.5f} | "
            f"{item['high_h_mse']:.6f} | {item['low_h_mse']:.6f} | "
            f"{subset['RSHaze_G']['psnr_db']:.3f} | {subset['RSHaze_L']['psnr_db']:.3f} | "
            f"{subset['RSHaze_S']['psnr_db']:.3f} | {item['training_seconds']:.1f} | "
            f"{item['peak_memory_bytes'] / (1024 ** 3):.2f} |"
        )
    lines.extend([
        "",
        "## Fixed step-8000 checkpoints",
        "",
        "| Group | Macro PSNR | Macro SSIM | Clear MAE | High-H MSE | Low-H MSE | G/L/S PSNR |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for group in display_groups:
        item = points["last"][group]
        subset = item["subset"]
        lines.append(
            f"| {group} | {item['macro_psnr_db']:.4f} | {item['macro_ssim']:.5f} | "
            f"{item['clear_input_mae']:.5f} | {item['high_h_mse']:.6f} | "
            f"{item['low_h_mse']:.6f} | {subset['RSHaze_G']['psnr_db']:.3f}/"
            f"{subset['RSHaze_L']['psnr_db']:.3f}/{subset['RSHaze_S']['psnr_db']:.3f} |"
        )
    lines.extend([
        "",
        "## Matched differences versus the existing D_priv checkpoint",
        "",
        "Positive PSNR/SSIM and negative clear MAE or region MSE favor the first group.",
        "",
        "| Comparison | Macro PSNR dB | Macro SSIM | Clear MAE | High-H MSE | Low-H MSE | G/L/S PSNR dB |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for name, group in (
        ("best", "A_residual"),
        ("best", "D_priv_unweighted"),
        ("best", "D_priv_bottleneck_out"),
        ("last", "A_residual"),
        ("last", "D_priv_unweighted"),
        ("last", "D_priv_bottleneck_out"),
    ):
        delta = comparisons[f"{group}_minus_D_priv_{name}"]
        subset_delta = delta["subset_psnr_db"]
        lines.append(
            f"| {group} - D_priv ({name}) | {delta['macro_psnr_db']:+.4f} | "
            f"{delta['macro_ssim']:+.5f} | {delta['clear_input_mae']:+.5f} | "
            f"{delta['high_h_mse']:+.6f} | {delta['low_h_mse']:+.6f} | "
            f"{subset_delta['RSHaze_G']:+.3f}/{subset_delta['RSHaze_L']:+.3f}/"
            f"{subset_delta['RSHaze_S']:+.3f} |"
        )
    lines.extend([
        "",
        "## RGB-only deployment latency",
        "",
        "Latency uses a preallocated GPU-resident 1x3x256x256 channels-last input, 50 warmups, inference mode, and 200 timed forwards with torch.cuda.synchronize() after each forward. CPU-to-GPU transfer is excluded.",
        "",
        "| Group/checkpoint | Parameters | Mean ms | Median ms | P95 ms | TorchScript parity max abs |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for key, result in exports.items():
        lines.append(
            f"| {key} | {result['parameter_count']:,} | {result['mean_ms']:.3f} | "
            f"{result['median_ms']:.3f} | {result['p95_ms']:.3f} | "
            f"{result['torchscript_parity_max_abs']:.2e} |"
        )
    lines.extend([
        "",
        "The attempt_03 latency code used a GPU-resident sample, so CPU/GPU transfer was not included. It performed 20 warmups, then timed calls outside inference_mode, which allowed autograd graph construction. The report therefore replaces the earlier 34.55 ms figure with the inference-mode synchronized measurement above.",
        "",
        "Per-image and per-content-group CSV files, evaluation histories, loss and gradient traces, latest checkpoints, and RGB-only exports are retained inside this output directory. Existing T_priv and D_priv evaluation files remain in the attempt_03 directory and are referenced from comparison_report.json.",
        "",
        "This is a seed-42 development screening result. It does not establish multi-seed stability or external-domain generalization.",
        "",
    ])
    (out / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def run_all(cfg, prepared):
    out, cache_meta, trace, context, dev_h = prepared
    protocol_sha = hash_file(out / "protocol.json")
    completions = {}
    for group in GROUPS:
        print(f"START {group}", flush=True)
        completions[group] = train_group(
            cfg, group, cache_meta, trace, context, dev_h, out, protocol_sha
        )
        print(
            f"COMPLETE {group} steps={completions[group]['steps']} "
            f"seconds={completions[group]['seconds']:.1f} "
            f"peak_gib={completions[group]['peak_memory_bytes'] / (1024**3):.2f}",
            flush=True,
        )

    exports = {}
    for group in GROUPS:
        for name in ("best", "last"):
            key = f"{group}/{name}"
            exports[key] = export_student(cfg, out, group, name)
    old_dpriv_export = (
        Path(cfg["attempt03_root"]) / "groups/D_priv/exports/best/rgb_student.ts"
    )
    old_latency = benchmark_torchscript(old_dpriv_export, torch.device("cuda"))
    old_model = torch.jit.load(str(old_dpriv_export), map_location="cuda").eval()
    old_latency.update({
        "group": "D_priv (attempt_03)",
        "checkpoint_name": "best",
        "parameter_count": sum(parameter.numel() for parameter in old_model.parameters()),
        "torchscript_parity_max_abs": 1.7881393432617188e-07,
    })
    exports["D_priv_attempt_03/best"] = old_latency
    write_json(out / "deployment_latency.json", exports)

    report = build_report(cfg, out, completions, exports, cfg["attempt03_root"])
    write_json(out / "COMPLETE.json", {
        "status": "complete",
        "groups": GROUPS,
        "steps_per_group": cfg["steps"],
        "protocol_sha256": protocol_sha,
        "report_json": str(out / "comparison_report.json"),
        "report_markdown": str(out / "comparison_report.md"),
        "deployment_latency_json": str(out / "deployment_latency.json"),
        "historical_test_data_read": False,
    })
    return report


def preflight(cfg, prepared):
    out, cache_meta, trace, context, dev_h = prepared
    device = torch.device("cuda")
    train_hazy, train_clean = base.make_memmaps(cache_meta, "train")
    batch = base.materialize_batch(trace["batches"][0], train_hazy, train_clean, cfg["patch"])
    batch = (
        batch[0].to(device).contiguous(memory_format=torch.channels_last),
        batch[1].to(device).contiguous(memory_format=torch.channels_last),
        batch[2].to(device),
    )
    records = []
    for group in GROUPS:
        common.seed_all(cfg["seed"])
        model = make_model(cfg, context, device)
        adapter = make_adapter(group, context, device)
        model.train()
        if adapter is not None:
            adapter.train()
        losses = calculate_losses(
            cfg, group, model, adapter, *batch, context, capture=True
        )
        pixel_gradient = grad_norm(losses["pixel"], model.parameters())
        feature_gradient = 0.0 if losses["feature"] is None else grad_norm(
            losses["feature"], model.parameters()
        )
        output_gradient = 0.0 if losses["output"] is None else grad_norm(
            losses["output"], model.parameters()
        )
        if pixel_gradient <= 0:
            raise FloatingPointError(f"Pixel gradient missing for {group}")
        total = losses["pixel"]
        if losses["feature"] is not None:
            total = total + losses["feature"]
        if losses["output"] is not None:
            total = total + cfg["lambda_out"] * losses["output"]
        total.backward()
        if stored_grad_norm(model.parameters()) <= 0:
            raise FloatingPointError(f"Student backward failed for {group}")
        if adapter is not None and stored_grad_norm(adapter.parameters()) <= 0:
            raise FloatingPointError(f"Adapter backward failed for {group}")
        if any(
            parameter.grad is not None
            for module in (context["h_estimator"], context["teacher"])
            for parameter in module.parameters()
        ):
            raise AssertionError("Frozen H/T_priv received gradient in preflight")
        records.append({
            "group": group,
            "pixel_loss": float(losses["pixel"].detach()),
            "feature_loss": 0.0 if losses["feature"] is None else float(losses["feature"].detach()),
            "output_loss": 0.0 if losses["output"] is None else float(losses["output"].detach()),
            "pixel_gradient_l2": pixel_gradient,
            "feature_gradient_l2": feature_gradient,
            "output_gradient_l2": output_gradient,
            "student_gradient_l2": stored_grad_norm(model.parameters()),
            "adapter_gradient_l2": 0.0 if adapter is None else stored_grad_norm(adapter.parameters()),
            "H_range": None if losses["hint"] is None else [
                float(losses["hint"].min()), float(losses["hint"].max())
            ],
            "weight_stats": losses["weight_stats"],
            "clear_count": int(batch[2].sum()),
            "frozen_H_state_sha256": context["h_state_sha256"],
            "frozen_T_priv_state_sha256": context["teacher_state_sha256"],
        })
        del model, adapter, losses
        torch.cuda.empty_cache()
    result = {
        "status": "passed",
        "one_batch_forward_backward": records,
        "frozen_weights_unchanged": (
            topology.hash_state(context["h_estimator"].state_dict()) == context["h_state_sha256"]
            and topology.hash_state(context["teacher"].state_dict()) == context["teacher_state_sha256"]
        ),
        "historical_test_data_read": False,
    }
    write_json(out / "preflight.json", result)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = read_json(config_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if cfg["steps"] != 8000 or cfg["batch_size"] != 8 or cfg["patch"] != 256:
        raise ValueError("Protocol requires 8000 updates, batch 8, and 256 crops")

    out = Path(cfg["experiment_root"])
    try:
        prepared = prepare(cfg, config_path)
        if args.preflight:
            preflight(cfg, prepared)
        if args.run:
            report = run_all(cfg, prepared)
            print(json.dumps({
                "status": report["status"],
                "report": str(out / "comparison_report.md"),
            }, indent=2))
        if not any((args.prepare, args.preflight, args.run)):
            print(json.dumps(read_json(out / "prepare_summary.json"), indent=2))
    except Exception as error:
        if out.exists():
            failures_path = out / "failures.json"
            failures = read_json(failures_path) if failures_path.exists() else []
            failures.append({
                "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                "exception_type": type(error).__name__,
                "message": str(error),
                "arguments": sys.argv[1:],
            })
            write_json(failures_path, failures)
        raise


if __name__ == "__main__":
    main()
