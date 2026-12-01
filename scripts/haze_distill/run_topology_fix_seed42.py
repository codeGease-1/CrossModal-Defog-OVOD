"""Topology-matched clean and privileged-teacher distillation screening for seed 42."""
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

from scripts.dehazing.common import (
    charbonnier, digest, load_own, restore_rng, save_checkpoint, seed_all, write,
)
from scripts.dehazing.train import edge_loss
from scripts.haze_distill import run_abcd_seed42 as base
from scripts.haze_distill import run_stage1_fix_seed42 as stage1
from scripts.haze_distill.data import audit_train_dev_paths, read_rgb, read_train_dev_manifest
from src.models.dehazing.clean_teacher import CleanImageAutoencoder
from src.models.dehazing.compact import build_model

GROUPS = ("A_direct", "D_direct", "T_priv", "D_priv")
DISTILL_GROUPS = ("D_direct", "D_priv")
GRADIENT_PROBES = (1, 100, 1000, 3000, 4000, 5000, 7000, 8000)
CHECKPOINT_EVERY = 500


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    write(path, value)


def hash_state(state):
    digest_state = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest_state.update(name.encode("utf-8"))
        digest_state.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest_state.hexdigest()


def clone_state(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def grad_norm(loss, parameters):
    grads = torch.autograd.grad(
        loss, tuple(parameters), retain_graph=True, allow_unused=True
    )
    return math.sqrt(sum(
        float(grad.detach().float().square().sum())
        for grad in grads if grad is not None
    ))


def stored_grad_norm(parameters):
    return math.sqrt(sum(
        float(param.grad.detach().float().square().sum())
        for param in parameters if param.grad is not None
    ))


def source_paths(config_path):
    return [
        Path(__file__).resolve(),
        Path(config_path).resolve(),
        Path(base.__file__).resolve(),
        Path(stage1.__file__).resolve(),
        ROOT / "scripts/dehazing/common.py",
        ROOT / "scripts/dehazing/train.py",
        ROOT / "scripts/haze_distill/data.py",
        ROOT / "src/models/dehazing/compact.py",
        ROOT / "src/models/dehazing/clean_teacher.py",
        ROOT / "src/models/dehazing/haze_distill_fixed.py",
    ]


def source_hashes(config_path):
    return {
        str(path.relative_to(ROOT)): digest(path)
        for path in source_paths(config_path)
    }


def snapshot_sources(out, config_path):
    hashes = source_hashes(config_path)
    for path in source_paths(config_path):
        relative = path.relative_to(ROOT)
        target = out / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and digest(target) != digest(path):
            attempt = 1
            archived = out / f"source_snapshot_attempt_{attempt:02d}" / relative
            while archived.exists() and digest(archived) != digest(target):
                attempt += 1
                archived = out / f"source_snapshot_attempt_{attempt:02d}" / relative
            if not archived.exists():
                archived.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, archived)
        if not target.exists() or digest(target) != digest(path):
            shutil.copy2(path, target)
    save_json(out / "source_sha256.json", hashes)
    return hashes


class ThreeLayerAdapter(nn.Module):
    """Training-only nonlinear projection and normalized spatial feature loss."""

    layer_names = ("encoder_half", "bottleneck_quarter", "decoder_half")

    def __init__(self, channels):
        super().__init__()
        self.adapters = nn.ModuleDict({
            name: nn.Sequential(
                nn.Conv2d(int(channels[name]), int(channels[name]), 1),
                nn.GELU(),
                nn.Conv2d(int(channels[name]), int(channels[name]), 1),
            )
            for name in self.layer_names
        })

    @staticmethod
    def normalized_weight(hint, size, clear_mask):
        if hint is None or hint.ndim != 4 or hint.shape[1] != 1:
            raise ValueError("H prompt must have shape N,1,H,W")
        hint = hint.detach().float()
        if not torch.isfinite(hint).all():
            raise ValueError("H prompt contains non-finite values")
        lower, upper = float(hint.min()), float(hint.max())
        if lower < -1e-6 or upper > 1.0 + 1e-6:
            raise ValueError(f"H prompt is outside [0,1]: [{lower}, {upper}]")
        if hint.shape[-2:] != tuple(size):
            hint = F.interpolate(hint, size=size, mode="bilinear", align_corners=False)
        raw = 1.0 + hint.clamp(0.0, 1.0)
        weight = raw / raw.mean(dim=(2, 3), keepdim=True)
        clear_mask = clear_mask.to(device=hint.device, dtype=torch.bool).view(-1)
        if clear_mask.numel() != hint.shape[0]:
            raise ValueError("clear_mask must contain one value per image")
        active = (~clear_mask).view(-1, 1, 1, 1)
        return torch.where(active, weight, torch.zeros_like(weight)).detach(), weight.detach()

    def forward(self, student_features, teacher_features, hint, clear_mask, capture_stats=False):
        layer_losses, weight_stats = {}, {}
        for name in self.layer_names:
            student = student_features[name]
            teacher = teacher_features[name].detach()
            if student.shape[0] != teacher.shape[0] or student.shape[-2:] != teacher.shape[-2:]:
                raise ValueError(f"Student/teacher shape mismatch at {name}")
            projected = self.adapters[name](student)
            if projected.shape != teacher.shape:
                raise ValueError(f"Adapter shape mismatch at {name}")
            student_unit = F.normalize(projected.float(), dim=1)
            teacher_unit = F.normalize(teacher.float(), dim=1)
            weight, unmasked = self.normalized_weight(
                hint, teacher.shape[-2:], clear_mask
            )
            layer_losses[name] = (weight * (student_unit - teacher_unit).abs()).mean()
            active_values = unmasked[~clear_mask.to(unmasked.device)].flatten()
            stats = {
                "active_mean": float(active_values.mean().detach()) if active_values.numel() else 0.0,
                "active_min": float(active_values.min().detach()) if active_values.numel() else 0.0,
                "active_max": float(active_values.max().detach()) if active_values.numel() else 0.0,
                "clear_weight_mean": 0.0,
            }
            if capture_stats and active_values.numel():
                quantiles = torch.quantile(
                    active_values,
                    torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=active_values.device),
                )
                stats.update({
                    f"active_q{percent:02d}": float(quantiles[index].detach())
                    for index, percent in enumerate((5, 25, 50, 75, 95))
                })
            weight_stats[name] = stats
        return sum(layer_losses.values()), layer_losses, weight_stats


class GuidedInference(nn.Module):
    """Evaluation wrapper for the four-channel privileged teacher."""

    def __init__(self, model, h_estimator):
        super().__init__()
        self.model = model
        self.h_estimator = h_estimator.eval().requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.h_estimator.eval()
        return self

    def forward(self, rgb):
        with torch.no_grad():
            hint = self.h_estimator(rgb.float()).detach()
        return self.model(rgb, hint)


def pixel_loss(prediction, target, edge_weight):
    return charbonnier(prediction.float(), target.float()) + edge_weight * edge_loss(
        prediction.float(), target.float()
    )


def estimate_h(context, hazy):
    with torch.no_grad():
        hint = context["h_estimator"](hazy.float()).detach().float()
    if hint.shape != (hazy.shape[0], 1, hazy.shape[2], hazy.shape[3]):
        raise ValueError(f"Unexpected H shape {tuple(hint.shape)} for RGB {tuple(hazy.shape)}")
    if not torch.isfinite(hint).all() or float(hint.min()) < -1e-6 or float(hint.max()) > 1.0 + 1e-6:
        raise ValueError("Frozen H estimator produced values outside finite [0,1]")
    return hint.clamp(0.0, 1.0).detach()


def make_direct_initial(cfg, device):
    with torch.random.fork_rng(devices=[device.index or 0]):
        torch.manual_seed(cfg["seed"] + cfg["model_seed_offset"])
        model = CleanImageAutoencoder(base=cfg["base"])
    return clone_state(model)


def make_residual_initial(cfg):
    model = build_model(
        cfg["base"], False, cfg["seed"] + cfg["model_seed_offset"]
    )
    return clone_state(model)


def make_guided_initial(cfg):
    model = build_model(
        cfg["base"], True, cfg["seed"] + cfg["model_seed_offset"]
    )
    return clone_state(model)


def make_adapter_initial(cfg, channels, device):
    with torch.random.fork_rng(devices=[device.index or 0]):
        torch.manual_seed(cfg["seed"] + cfg["projection_seed_offset"])
        adapter = ThreeLayerAdapter(channels).to(device)
    return clone_state(adapter)


def instantiate_direct(cfg, state, device):
    model = CleanImageAutoencoder(base=cfg["base"]).to(device)
    model.load_state_dict(state)
    return model.to(memory_format=torch.channels_last)


def instantiate_residual(cfg, state, device):
    model = build_model(cfg["base"], False, cfg["seed"] + cfg["model_seed_offset"])
    model.load_state_dict(state)
    return model.to(device).to(memory_format=torch.channels_last)


def instantiate_guided(cfg, state, device):
    model = build_model(cfg["base"], True, cfg["seed"] + cfg["model_seed_offset"])
    model.load_state_dict(state)
    return model.to(device).to(memory_format=torch.channels_last)


def instantiate_adapter(state, device):
    adapter = ThreeLayerAdapter({
        "encoder_half": 48,
        "bottleneck_quarter": 96,
        "decoder_half": 48,
    }).to(device)
    adapter.load_state_dict(state)
    return adapter


def build_context(cfg, out, config_path):
    device = torch.device("cuda")
    weight_info = base.verify_frozen_weights(cfg)
    h_bundle = load_own(cfg["h_estimator_checkpoint"])
    h_estimator = base.FrozenSharedHEstimator(h_bundle).to(device).eval().requires_grad_(False)
    clean_bundle = load_own(cfg["clean_teacher_checkpoint"])
    clean_teacher = CleanImageAutoencoder(base=cfg["base"]).to(device)
    clean_teacher.load_state_dict(clean_bundle["model"])
    clean_teacher.eval().requires_grad_(False)
    if base.state_hash(clean_teacher) != clean_bundle["frozen_state_sha256"]:
        raise ValueError("Frozen clean-teacher state hash mismatch")
    probe = torch.zeros(
        cfg["batch_size"], 3, cfg["patch"], cfg["patch"], device=device
    ).contiguous(memory_format=torch.channels_last)
    direct_probe = instantiate_direct(cfg, make_direct_initial(cfg, device), device)
    residual_probe = instantiate_residual(cfg, make_residual_initial(cfg), device)
    guided_probe = instantiate_guided(cfg, make_guided_initial(cfg), device)
    with torch.no_grad():
        _, direct_features = direct_probe.forward_with_features(probe)
        _, clean_features = clean_teacher.forward_with_features(probe)
        _, residual_features = residual_probe.forward_with_features(probe)
        _, guided_features = guided_probe.forward_with_features(probe, torch.zeros(
            cfg["batch_size"], 1, cfg["patch"], cfg["patch"], device=device
        ))
    for layer in ThreeLayerAdapter.layer_names:
        if direct_features[layer].shape != clean_features[layer].shape:
            raise ValueError(f"Direct student/clean teacher mismatch at {layer}")
        if residual_features[layer].shape != guided_features[layer].shape:
            raise ValueError(f"RGB/privileged teacher mismatch at {layer}")
    channels = {layer: direct_features[layer].shape[1] for layer in ThreeLayerAdapter.layer_names}
    if channels != {layer: guided_features[layer].shape[1] for layer in ThreeLayerAdapter.layer_names}:
        raise ValueError("Teacher/student feature channels differ")
    direct_initial = make_direct_initial(cfg, device)
    residual_initial = make_residual_initial(cfg)
    guided_initial = make_guided_initial(cfg)
    adapter_initial = make_adapter_initial(cfg, channels, device)
    initial_hashes = {
        "direct_student": hash_state(direct_initial),
        "rgb_residual_student": hash_state(residual_initial),
        "privileged_teacher": hash_state(guided_initial),
        "adapter": hash_state(adapter_initial),
    }
    if initial_hashes["rgb_residual_student"] != cfg["expected_student_initial_sha256"]:
        raise ValueError("RGB residual student initialization no longer matches seed42 A")
    init_dir = out / "initialization"
    init_dir.mkdir(parents=True, exist_ok=True)
    states = {
        "direct_student_initial.pth": direct_initial,
        "rgb_residual_student_initial.pth": residual_initial,
        "privileged_teacher_initial.pth": guided_initial,
        "three_layer_adapter_initial.pth": adapter_initial,
    }
    for filename, state in states.items():
        path = init_dir / filename
        value = hash_state(state)
        if path.exists():
            saved = load_own(path)
            if saved.get("sha256") != value or hash_state(saved["state"]) != value:
                raise ValueError(f"Saved initialization mismatch for {filename}")
        else:
            save_checkpoint(path, {"state": state, "sha256": value})
    context = {
        "h_estimator": h_estimator,
        "clean_teacher": clean_teacher,
        "direct_initial": direct_initial,
        "residual_initial": residual_initial,
        "guided_initial": guided_initial,
        "adapter_initial": adapter_initial,
        "initial_hashes": initial_hashes,
        "channels": channels,
        "h_state_sha256": base.state_hash(h_estimator),
        "clean_teacher_state_sha256": base.state_hash(clean_teacher),
        "weight_info": weight_info,
    }
    context["source_sha256"] = snapshot_sources(out, config_path)
    return context



def validate_cache_content(manifest, cache_meta, out, manifest_path):
    membership = {}
    summary = {}
    for split in ("train", "development"):
        rows = manifest[split]
        hazy, clean = base.make_memmaps(cache_meta, split)
        cached_rows = cache_meta["metadata"][split]
        counts = {}
        checked = {"hazy": 0, "clean": 0}
        for index, row in enumerate(rows):
            if cached_rows[index]["id"] != row["id"]:
                raise ValueError(f"Cache row order mismatch in {split} at {index}")
            source_split = str(row.get("split", "unspecified"))
            counts[source_split] = counts.get(source_split, 0) + 1
            for kind, array, key in (
                ("hazy", hazy, "hazy_pixel_sha256"),
                ("clean", clean, "clean_pixel_sha256"),
            ):
                expected = row.get(key)
                if expected is None and kind == "hazy":
                    expected = hashlib.sha256(
                        np.ascontiguousarray(read_rgb(row["hazy"])).tobytes()
                    ).hexdigest()
                if expected is None:
                    continue
                actual = hashlib.sha256(
                    np.ascontiguousarray(array[index]).tobytes()
                ).hexdigest()
                if actual != expected:
                    raise ValueError(
                        f"Cached {kind} pixels fail manifest SHA256 for "
                        f"{split}/{row['id']}: {actual} != {expected}"
                    )
                checked[kind] += 1
        membership[split] = counts
        summary[split] = {"pairs": len(rows), "pixel_hashes_checked": checked}
    result = {
        "status": "passed",
        "manifest_sha256": digest(manifest_path),
        "source_split_membership_within_grouped_manifest": membership,
        "splits": summary,
        "historical_top_level_test_read": False,
    }
    save_json(Path(out) / "cache_integrity.json", result)
    return result


def prepare(cfg, config_path):
    out = base.ensure_inside(Path(cfg["experiment_root"]), cfg["persistent_root"])
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(cfg["train_dev_manifest"]).resolve()
    manifest = read_train_dev_manifest(manifest_path)
    counts = audit_train_dev_paths(manifest, Path(cfg["dataset_root"]))
    if counts != {"train": 6088, "development": 983}:
        raise ValueError(f"Unexpected train/development groups: {counts}")
    if set(manifest) != {"train", "development"}:
        raise ValueError(f"Manifest contains unexpected split keys: {list(manifest)}")
    weight_info = base.verify_frozen_weights(cfg)
    source_sha = source_hashes(config_path)
    protocol = {
        "format": "topology_fix_seed42_v1",
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "branch": subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True
        ).strip(),
        "config_sha256": digest(config_path),
        "source_sha256": source_sha,
        "manifest_sha256": digest(manifest_path),
        "cache_dir": cfg["cache_dir"],
        "development_H_source": cfg["development_H_source"],
        "cache_content_check": "SHA256 each cached RGB image against grouped manifest",
        "frozen_H_file_sha256": weight_info["h_estimator_sha256"],
        "frozen_clean_teacher_file_sha256": weight_info["clean_teacher_sha256"],
        "seed": cfg["seed"],
        "steps_per_group": cfg["steps"],
        "batch_size": cfg["batch_size"],
        "patch": cfg["patch"],
        "clear_fraction": cfg["clear_fraction"],
        "optimizer": "AdamW",
        "initial_lr": cfg["student_lr"],
        "minimum_lr": cfg["min_lr"],
        "scheduler": "CosineAnnealingLR with T_max=steps",
        "pixel_loss": "full-image Charbonnier + 0.05 * edge_loss",
        "distillation_layers": list(ThreeLayerAdapter.layer_names),
        "feature_distance": "channel L2-normalized L1",
        "feature_adapter": "Conv2d(C,C,1) -> GELU -> Conv2d(C,C,1)",
        "spatial_weight": "stopgrad((1 + H) / mean_xy(1 + H)), alpha=1",
        "clear_identity_feature_weight": 0,
        "lambda_policy": "one-time step-1 backbone gradient ratio target 0.15, frozen per distillation group",
        "trace_expected_sha256": cfg["expected_trace_stream_sha256"],
        "historical_test_data_read": False,
        "historical_test_policy": "previously exposed 989 pairs remain sealed",
        "selection": "best development content-group macro PSNR; report step 8000 separately",
        "checkpoint_every": CHECKPOINT_EVERY,
    }
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        old = read_json(protocol_path)
        if old != protocol:
            groups = out / "groups"
            trained = groups.exists() and any(groups.rglob("latest.pth"))
            if trained or (out / "COMPLETE.json").exists():
                raise ValueError("Cannot alter frozen protocol after training artifacts exist")
            attempt = 1
            archive = out / f"protocol_preflight_attempt_{attempt:02d}.json"
            while archive.exists() and read_json(archive) != old:
                attempt += 1
                archive = out / f"protocol_preflight_attempt_{attempt:02d}.json"
            if not archive.exists():
                shutil.copy2(protocol_path, archive)
            save_json(protocol_path, protocol)
    elif any(out.iterdir()):
        raise FileExistsError(f"Refusing a nonempty output directory without protocol: {out}")
    else:
        save_json(protocol_path, protocol)

    cache = base.prepare_array_cache(cfg, manifest)
    cache_integrity = validate_cache_content(
        manifest, cache, out, manifest_path
    )
    trace = base.prepare_training_trace(cfg, manifest, cache, out)
    historical_trace = read_json(cfg["training_trace_source"])
    if trace["stream_sha256"] != cfg["expected_trace_stream_sha256"]:
        raise ValueError("Prepared seed42 batch/crop/augmentation trace hash mismatch")
    if historical_trace["stream_sha256"] != trace["stream_sha256"]:
        raise ValueError("Training trace differs from frozen seed42 baseline")
    context = build_context(cfg, out, config_path)
    h_eval = base.precompute_development_h(cfg, cache, out, context)
    summary = {
        "status": "prepared",
        "protocol": protocol,
        "counts": counts,
        "manifest_sha256": digest(manifest_path),
        "weight_info": weight_info,
        "cache": cache,
        "cache_integrity": cache_integrity,
        "trace_sha256": trace["stream_sha256"],
        "trace_file_sha256": digest(out / "training_trace.json"),
        "initial_hashes": context["initial_hashes"],
        "h_state_sha256": context["h_state_sha256"],
        "clean_teacher_state_sha256": context["clean_teacher_state_sha256"],
        "development_H": h_eval,
        "historical_test_data_read": False,
    }
    save_json(out / "prepare_summary.json", summary)
    return out, cache, trace, context


def make_training_parts(cfg, group, context, device):
    if group in ("A_direct", "D_direct"):
        model = instantiate_direct(cfg, context["direct_initial"], device)
    elif group == "T_priv":
        model = instantiate_guided(cfg, context["guided_initial"], device)
    elif group == "D_priv":
        model = instantiate_residual(cfg, context["residual_initial"], device)
    else:
        raise ValueError(group)
    adapter = None
    if group in DISTILL_GROUPS:
        adapter = instantiate_adapter(context["adapter_initial"], device)
    return model, adapter


def compute_hint_for_group(context, group, hazy):
    if group in ("D_direct", "T_priv", "D_priv"):
        return estimate_h(context, hazy)
    return None


def initial_gradient_calibration(cfg, group, cache, trace, context, out):
    if group not in DISTILL_GROUPS:
        return None
    h_train, clean_train = base.make_memmaps(cache, "train")
    device = torch.device("cuda")
    hazy, clean, clear = base.materialize_batch(
        trace["batches"][0], h_train, clean_train, cfg["patch"]
    )
    hazy = hazy.to(device).contiguous(memory_format=torch.channels_last)
    clean = clean.to(device).contiguous(memory_format=torch.channels_last)
    clear = clear.to(device)
    model, adapter = make_training_parts(cfg, group, context, device)
    hint = estimate_h(context, hazy)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"]):
        if group == "D_direct":
            prediction, student_features = model.forward_with_features(hazy)
            with torch.no_grad():
                _, teacher_features = context["clean_teacher"].forward_with_features(clean)
        else:
            prediction, student_features = model.forward_with_features(hazy)
            priv_teacher = context.get("priv_teacher")
            if priv_teacher is None:
                priv_teacher = instantiate_guided(
                    cfg, context["guided_initial"], device
                ).eval().requires_grad_(False)
            with torch.no_grad():
                _, teacher_features = priv_teacher.forward_with_features(hazy, hint)
        pixel = pixel_loss(prediction, clean, cfg["edge_weight"])
        feature, layer_losses, stats = adapter(
            student_features, teacher_features, hint, clear, capture_stats=True
        )
    pixel_gradient = grad_norm(pixel, model.parameters())
    feature_gradient = grad_norm(feature, model.parameters())
    if pixel_gradient <= 0 or feature_gradient <= 0:
        raise FloatingPointError(f"Invalid gradient probe for {group}")
    coefficient = cfg["target_feature_gradient_ratio"] * pixel_gradient / feature_gradient
    record = {
        "group": group,
        "step": 1,
        "pixel_loss": float(pixel.detach()),
        "feature_loss_unscaled": float(feature.detach()),
        "layer_losses_unscaled": {key: float(value.detach()) for key, value in layer_losses.items()},
        "pixel_backbone_gradient_l2": pixel_gradient,
        "feature_backbone_gradient_l2_unscaled": feature_gradient,
        "lambda_feature": coefficient,
        "weighted_feature_to_pixel_gradient_ratio": (
            coefficient * feature_gradient / pixel_gradient
        ),
        "weight_stats": stats,
        "prompt_range": [float(hint.min()), float(hint.max())],
        "clear_count": int(clear.sum()),
    }
    save_json(out / "groups" / group / "lambda_calibration.json", record)
    return coefficient


def preflight(cfg, prepared):
    out, cache, trace, context = prepared
    device = torch.device("cuda")
    hazy_store, clean_store = base.make_memmaps(cache, "train")
    hazy, clean, clear = base.materialize_batch(
        trace["batches"][0], hazy_store, clean_store, cfg["patch"]
    )
    hazy = hazy.to(device).contiguous(memory_format=torch.channels_last)
    clean = clean.to(device).contiguous(memory_format=torch.channels_last)
    clear = clear.to(device)
    frozen_before = {
        "h": base.state_hash(context["h_estimator"]),
        "clean_teacher": base.state_hash(context["clean_teacher"]),
    }
    results = {}
    for group in GROUPS:
        model, adapter = make_training_parts(cfg, group, context, device)
        hint = compute_hint_for_group(context, group, hazy)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"]):
            if group == "T_priv":
                prediction, _ = model.forward_with_features(hazy, hint)
                pixel = pixel_loss(prediction, clean, cfg["edge_weight"])
                feature, layers, stats = None, {}, {}
            else:
                prediction, student_features = model.forward_with_features(hazy)
                pixel = pixel_loss(prediction, clean, cfg["edge_weight"])
                feature, layers, stats = None, {}, {}
                if group in DISTILL_GROUPS:
                    if group == "D_direct":
                        with torch.no_grad():
                            _, teacher_features = context["clean_teacher"].forward_with_features(clean)
                    else:
                        teacher = instantiate_guided(
                            cfg, context["guided_initial"], device
                        ).eval().requires_grad_(False)
                        with torch.no_grad():
                            _, teacher_features = teacher.forward_with_features(hazy, hint)
                    feature, layers, stats = adapter(
                        student_features, teacher_features, hint, clear, capture_stats=True
                    )
        total = pixel if feature is None else pixel + 0.02 * feature
        if not torch.isfinite(total):
            raise FloatingPointError(f"Non-finite preflight loss for {group}")
        total.backward()
        model_grad = stored_grad_norm(model.parameters())
        adapter_grad = 0.0 if adapter is None else stored_grad_norm(adapter.parameters())
        if model_grad <= 0 or (adapter is not None and adapter_grad <= 0):
            raise AssertionError(f"Missing preflight gradients for {group}")
        if group in DISTILL_GROUPS:
            test_clear = clear.clone()
            test_clear[0] = True
            weight, _ = adapter.normalized_weight(hint, (64, 64), test_clear)
            if not torch.equal(weight[0], torch.zeros_like(weight[0])):
                raise AssertionError("Clear identity feature weights are not zero")
            if clear.any():
                active_mean = weight[~test_clear].mean(dim=(2, 3))
                if not torch.allclose(active_mean, torch.ones_like(active_mean), atol=1e-6, rtol=1e-6):
                    raise AssertionError("Active spatial weights do not have per-image mean one")
        results[group] = {
            "pixel_loss": float(pixel.detach()),
            "feature_loss": None if feature is None else float(feature.detach()),
            "layer_losses": {key: float(value.detach()) for key, value in layers.items()},
            "model_gradient_l2": model_grad,
            "adapter_gradient_l2": adapter_grad,
            "clear_count": int(clear.sum()),
            "H_range": None if hint is None else [float(hint.min()), float(hint.max())],
            "weight_stats": stats,
        }
    frozen_after = {
        "h": base.state_hash(context["h_estimator"]),
        "clean_teacher": base.state_hash(context["clean_teacher"]),
    }
    if frozen_before != frozen_after:
        raise AssertionError("Frozen H estimator or clean teacher changed in preflight")
    result = {
        "status": "passed",
        "optimizer_updates": 0,
        "groups": results,
        "frozen_before": frozen_before,
        "frozen_after": frozen_after,
        "historical_test_data_read": False,
    }
    save_json(out / "preflight.json", result)
    return result


def load_privileged_teacher(cfg, context, out, checkpoint_name="best"):
    path = out / "groups" / "T_priv" / f"{checkpoint_name}.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Privileged teacher checkpoint missing: {path}")
    checkpoint = load_own(path)
    model = instantiate_guided(cfg, context["guided_initial"], torch.device("cuda"))
    model.load_state_dict(checkpoint["model"])
    model.eval().requires_grad_(False)
    context["priv_teacher"] = model
    context["priv_teacher_checkpoint"] = str(path)
    context["priv_teacher_state_sha256"] = base.state_hash(model)
    return checkpoint


def save_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def content_group_rows(rows, metric_names=("psnr", "ssim", "mae")):
    grouped = {}
    for row in rows:
        key = (row["subset"], row["group_id"])
        grouped.setdefault(key, []).append(row)
    output = []
    for (subset, group_id), values in sorted(grouped.items()):
        record = {"subset": subset, "group_id": group_id, "images": len(values)}
        for metric in metric_names:
            record[metric] = float(np.mean([item[metric] for item in values]))
        output.append(record)
    return output


def evaluate_checkpoint(cfg, group, model, cache, out, step, context):
    dev_hazy, dev_clean, dev_meta = base.fixed_development_arrays(cache)
    dev_hints = np.load(cfg["development_H_source"], mmap_mode="r")
    evaluator = model
    if group == "T_priv":
        evaluator = GuidedInference(model, context["h_estimator"])
    metric_rows, region_rows = base.evaluate_model(
        evaluator, dev_hazy, dev_clean, dev_meta, dev_hints, torch.device("cuda")
    )
    clear_rows = base.evaluate_clear_input(
        evaluator, dev_clean, dev_meta, torch.device("cuda")
    )
    metric_summary = base.aggregate_rows(metric_rows)
    clear_summary = base.aggregate_rows(clear_rows)
    region_summary = base.aggregate_region_rows(region_rows)
    evaluation = {
        "step": step,
        "development": metric_summary,
        "development_clear_input": clear_summary,
        "development_region": region_summary,
        "per_image_file": f"step_{step:05d}/per_image.csv",
        "per_content_group_file": f"step_{step:05d}/per_content_group.csv",
        "clear_per_image_file": f"step_{step:05d}/clear_per_image.csv",
        "region_per_image_file": f"step_{step:05d}/region_per_image.csv",
    }
    folder = out / "groups" / group / "evaluations" / f"step_{step:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    save_csv(folder / "per_image.csv", metric_rows)
    save_csv(folder / "per_content_group.csv", content_group_rows(metric_rows))
    save_csv(folder / "clear_per_image.csv", clear_rows)
    save_csv(folder / "region_per_image.csv", region_rows)
    save_json(folder / "summary.json", evaluation)
    return evaluation


def build_checkpoint(group, step, model, adapter, optimizer, scheduler, best_score,
                     elapsed_seconds, context, protocol_sha, trace_sha, extra=None):
    checkpoint = {
        "group": group,
        "step": step,
        "model": clone_state(model),
        "adapter": None if adapter is None else clone_state(adapter),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_score": best_score,
        "elapsed_seconds": elapsed_seconds,
        "rng": base.rng_state(),
        "protocol_sha256": protocol_sha,
        "trace_sha256": trace_sha,
        "initial_hashes": context["initial_hashes"],
        "h_state_sha256": context["h_state_sha256"],
        "clean_teacher_state_sha256": context["clean_teacher_state_sha256"],
        "priv_teacher_state_sha256": context.get("priv_teacher_state_sha256"),
    }
    if extra:
        checkpoint.update(extra)
    return checkpoint


def trim_loss_trace(path, max_step):
    path = Path(path)
    if not path.exists():
        return
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(row["step"]) <= max_step:
                rows.append(row)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")



def train_group(cfg, group, cache, trace, context, out, protocol_sha):
    folder = out / "groups" / group
    folder.mkdir(parents=True, exist_ok=True)
    complete_path = folder / "COMPLETE.json"
    if complete_path.exists():
        completed = read_json(complete_path)
        if completed.get("protocol_sha256") != protocol_sha:
            raise ValueError(f"Completed group protocol mismatch for {group}")
        return completed
    seed_all(cfg["seed"])
    if group == "D_priv":
        load_privileged_teacher(cfg, context, out, "best")

    device = torch.device("cuda")
    model, adapter = make_training_parts(cfg, group, context, device)
    if group == "T_priv":
        model.train()
    optimizer_parameters = list(model.parameters())
    if adapter is not None:
        optimizer_parameters.extend(adapter.parameters())
    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=cfg["student_lr"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["steps"], eta_min=cfg["min_lr"]
    )
    if scheduler.T_max != cfg["steps"]:
        raise AssertionError("Cosine scheduler T_max must equal 8000")

    coefficient = initial_gradient_calibration(cfg, group, cache, trace, context, out)
    if coefficient is None:
        coefficient = 0.0
    calibration_path = folder / "lambda_calibration.json"
    if group in DISTILL_GROUPS and calibration_path.exists():
        saved_calibration = read_json(calibration_path)
        if not math.isclose(saved_calibration["lambda_feature"], coefficient, rel_tol=1e-6):
            raise ValueError(f"Feature-loss calibration changed for {group}")

    loss_trace_path = folder / "loss_trace.jsonl"
    gradient_path = folder / "gradient_trace.json"
    history_path = folder / "evaluation_history.json"
    history = read_json(history_path) if history_path.exists() else []
    gradients = (
        read_json(gradient_path) if gradient_path.exists() else []
    )
    latest_path = folder / "latest.pth"
    first_step, best_score, elapsed_base = 0, -1e9, 0.0
    trace_sha = trace["stream_sha256"]
    if latest_path.exists():
        saved = load_own(latest_path)
        expected = {
            "group": group,
            "protocol_sha256": protocol_sha,
            "trace_sha256": trace_sha,
            "initial_hashes": context["initial_hashes"],
            "priv_teacher_state_sha256": context.get("priv_teacher_state_sha256"),
        }
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Latest checkpoint does not match frozen run for {group}")
        if saved.get("lambda_feature") != coefficient:
            raise ValueError(f"Latest feature coefficient mismatch for {group}")
        model.load_state_dict(saved["model"])
        if adapter is not None:
            adapter.load_state_dict(saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        base.restore_rng(saved["rng"])
        first_step = int(saved["step"])
        best_score = float(saved["best_score"])
        elapsed_base = float(saved["elapsed_seconds"])
        if history_path.exists():
            history = read_json(history_path)
        if gradient_path.exists():
            gradients = [
                row for row in read_json(gradient_path)
                if int(row["step"]) <= first_step
            ]
        trim_loss_trace(loss_trace_path, first_step)
    elif loss_trace_path.exists() or history_path.exists():
        if loss_trace_path.exists() and loss_trace_path.stat().st_size == 0:
            loss_trace_path.unlink()
        else:
            raise ValueError(f"Run traces exist without latest checkpoint for {group}")

    if first_step == 0:
        save_checkpoint(latest_path, build_checkpoint(
            group, 0, model, adapter, optimizer, scheduler, best_score, elapsed_base,
            context, protocol_sha, trace_sha, {"lambda_feature": coefficient},
        ))

    hazy_store, clean_store = base.make_memmaps(cache, "train")
    dev_hazy, dev_clean, dev_meta = base.fixed_development_arrays(cache)
    dev_hints = np.load(cfg["development_H_source"], mmap_mode="r")
    started = time.monotonic()
    group_train_trace = loss_trace_path.open("a", encoding="utf-8")
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    if adapter is not None:
        adapter.train()
    if group in ("D_direct", "T_priv", "D_priv"):
        context["h_estimator"].eval().requires_grad_(False)
    frozen_hashes = {
        "h": context["h_state_sha256"],
        "clean_teacher": context["clean_teacher_state_sha256"],
        "priv_teacher": context.get("priv_teacher_state_sha256"),
    }

    try:
        for step in range(first_step + 1, cfg["steps"] + 1):
            hazy, clean, clear = base.materialize_batch(
                trace["batches"][step - 1], hazy_store, clean_store, cfg["patch"]
            )
            hazy = hazy.to(device).contiguous(memory_format=torch.channels_last)
            clean = clean.to(device).contiguous(memory_format=torch.channels_last)
            clear = clear.to(device)
            hint = compute_hint_for_group(context, group, hazy)
            optimizer.zero_grad(set_to_none=True)
            capture = step in GRADIENT_PROBES or step % cfg["eval_every"] == 0
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"]):
                if group == "T_priv":
                    prediction, _ = model.forward_with_features(hazy, hint)
                    pixel = pixel_loss(prediction, clean, cfg["edge_weight"])
                    feature, layer_losses, weight_stats = None, {}, {}
                else:
                    prediction, student_features = model.forward_with_features(hazy)
                    pixel = pixel_loss(prediction, clean, cfg["edge_weight"])
                    feature, layer_losses, weight_stats = None, {}, {}
                    if group in DISTILL_GROUPS:
                        if group == "D_direct":
                            with torch.no_grad():
                                _, teacher_features = context["clean_teacher"].forward_with_features(clean)
                        else:
                            with torch.no_grad():
                                _, teacher_features = context["priv_teacher"].forward_with_features(
                                    hazy, hint
                                )
                        feature, layer_losses, weight_stats = adapter(
                            student_features, teacher_features, hint, clear,
                            capture_stats=capture,
                        )
                weighted_feature = (
                    torch.zeros((), device=device)
                    if feature is None else coefficient * feature
                )
                total = pixel + weighted_feature
            if not torch.isfinite(total):
                raise FloatingPointError(f"Non-finite total loss in {group} at step {step}")

            gradient_record = None
            if step in GRADIENT_PROBES:
                pixel_gradient = grad_norm(pixel, model.parameters())
                feature_gradient = 0.0 if feature is None else grad_norm(feature, model.parameters())
                if pixel_gradient <= 0:
                    raise FloatingPointError(f"Pixel gradient vanished in {group} at step {step}")
                gradient_record = {
                    "step": step,
                    "pixel_loss": float(pixel.detach()),
                    "feature_loss_unscaled": 0.0 if feature is None else float(feature.detach()),
                    "weighted_feature_loss": float(weighted_feature.detach()),
                    "weighted_feature_to_pixel_loss_ratio": float(weighted_feature.detach() / pixel.detach()),
                    "pixel_backbone_gradient_l2": pixel_gradient,
                    "feature_backbone_gradient_l2_unscaled": feature_gradient,
                    "weighted_feature_backbone_gradient_l2": coefficient * feature_gradient,
                    "weighted_feature_to_pixel_gradient_l2_ratio": (
                        coefficient * feature_gradient / pixel_gradient
                    ),
                    "layer_losses_unscaled": {
                        key: float(value.detach()) for key, value in layer_losses.items()
                    },
                    "weight_stats": weight_stats,
                    "clear_count": int(clear.sum()),
                    "H_range": None if hint is None else [
                        float(hint.min()), float(hint.max())
                    ],
                }
                gradients = [row for row in gradients if row["step"] != step]
                gradients.append(gradient_record)
                save_json(gradient_path, gradients)

            total.backward()
            model_gradient = stored_grad_norm(model.parameters())
            adapter_gradient = 0.0 if adapter is None else stored_grad_norm(adapter.parameters())
            if model_gradient <= 0 or (adapter is not None and adapter_gradient <= 0):
                raise FloatingPointError(f"Missing model/adapter gradients in {group} at step {step}")
            frozen_modules = [context["h_estimator"], context["clean_teacher"]]
            if group == "D_priv":
                frozen_modules.append(context["priv_teacher"])
            if any(param.grad is not None for module in frozen_modules for param in module.parameters()):
                raise AssertionError(f"Frozen teacher or H estimator got gradients in {group}")
            torch.nn.utils.clip_grad_norm_(optimizer_parameters, cfg["grad_clip_norm"])
            optimizer.step()
            scheduler.step()
            row = {
                "step": step,
                "pixel_loss": float(pixel.detach()),
                "feature_loss_unscaled": 0.0 if feature is None else float(feature.detach()),
                "weighted_feature_loss": float(weighted_feature.detach()),
                "total_loss": float(total.detach()),
                "lambda_feature": coefficient,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "clear_count": int(clear.sum()),
                "H_min": None if hint is None else float(hint.min()),
                "H_max": None if hint is None else float(hint.max()),
                "layer_losses_unscaled": {
                    key: float(value.detach()) for key, value in layer_losses.items()
                },
            }
            if gradient_record is not None:
                row["gradient_probe"] = gradient_record
            group_train_trace.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if step % 50 == 0:
                group_train_trace.flush()

            if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
                elapsed = elapsed_base + time.monotonic() - started
                evaluation = evaluate_checkpoint(
                    cfg, group, model, cache, out, step, context
                )
                history = [item for item in history if item["step"] != step]
                history.append(evaluation)
                history.sort(key=lambda item: item["step"])
                save_json(history_path, history)
                score = evaluation["development"]["subset_macro"]["group_psnr"]
                model_state = clone_state(model)
                adapter_state = None if adapter is None else clone_state(adapter)
                common = {
                    "group": group,
                    "step": step,
                    "model": model_state,
                    "adapter": adapter_state,
                    "development": evaluation["development"],
                    "development_clear_input": evaluation["development_clear_input"],
                    "development_region": evaluation["development_region"],
                    "lambda_feature": coefficient,
                    "protocol_sha256": protocol_sha,
                    "trace_sha256": trace_sha,
                    "initial_hashes": context["initial_hashes"],
                    "priv_teacher_state_sha256": context.get("priv_teacher_state_sha256"),
                }
                if score > best_score:
                    best_score = score
                    save_checkpoint(folder / "best.pth", {
                        **common,
                        "best_score": best_score,
                        "selection": "development content-group macro PSNR",
                    })
                if step == cfg["steps"]:
                    save_checkpoint(folder / "last.pth", {
                        **common,
                        "selection": "fixed step 8000",
                    })
                group_train_trace.flush()
                save_checkpoint(latest_path, build_checkpoint(
                    group, step, model, adapter, optimizer, scheduler, best_score,
                    elapsed, context, protocol_sha, trace_sha,
                    {"lambda_feature": coefficient},
                ))
                save_json(folder / "progress.json", {
                    "group": group,
                    "step": step,
                    "steps": cfg["steps"],
                    "best_step": max(history, key=lambda item: item["development"]["subset_macro"]["group_psnr"])["step"],
                    "best_macro_psnr": best_score,
                    "last_macro_psnr": score,
                    "elapsed_seconds_including_evaluation_and_saves": elapsed,
                    "steps_per_second": step / max(elapsed, 1e-9),
                    "peak_memory_bytes": torch.cuda.max_memory_allocated(device),
                })
                print(
                    f"EVAL {group} step={step} macro_psnr={score:.5f} "
                    f"clear_mae={evaluation['development_clear_input']['subset_macro']['group_mae']:.5f} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )
            elif step % CHECKPOINT_EVERY == 0:
                elapsed = elapsed_base + time.monotonic() - started
                group_train_trace.flush()
                save_checkpoint(latest_path, build_checkpoint(
                    group, step, model, adapter, optimizer, scheduler, best_score,
                    elapsed, context, protocol_sha, trace_sha,
                    {"lambda_feature": coefficient},
                ))
                save_json(folder / "progress.json", {
                    "group": group,
                    "step": step,
                    "steps": cfg["steps"],
                    "best_macro_psnr": best_score,
                    "elapsed_seconds_including_saves": elapsed,
                    "peak_memory_bytes": torch.cuda.max_memory_allocated(device),
                })
            if step % 1000 == 0:
                current_frozen = {
                    "h": base.state_hash(context["h_estimator"]),
                    "clean_teacher": base.state_hash(context["clean_teacher"]),
                    "priv_teacher": context.get("priv_teacher_state_sha256"),
                }
                if current_frozen != frozen_hashes:
                    raise AssertionError(f"Frozen weights changed during {group}")
    finally:
        group_train_trace.flush()
        group_train_trace.close()

    if not (folder / "last.pth").is_file() or not (folder / "best.pth").is_file():
        raise FileNotFoundError(f"Best/last checkpoint missing for completed {group}")
    final = {
        "group": group,
        "steps": cfg["steps"],
        "best_step": int(load_own(folder / "best.pth")["step"]),
        "seconds": float(read_json(folder / "progress.json")["elapsed_seconds_including_evaluation_and_saves"]),
        "peak_memory_bytes": torch.cuda.max_memory_allocated(device),
        "student_initial_sha256": context["initial_hashes"][
            "direct_student" if group in ("A_direct", "D_direct") else "rgb_residual_student"
            if group == "D_priv" else "privileged_teacher"
        ],
        "lambda_feature": coefficient,
        "protocol_sha256": protocol_sha,
        "trace_sha256": trace_sha,
        "loss_trace_sha256": digest(loss_trace_path),
        "historical_test_data_read": False,
    }
    save_json(complete_path, final)
    return final



def checkpoint_result(folder, name):
    checkpoint = load_own(Path(folder) / f"{name}.pth")
    return {
        "step": int(checkpoint["step"]),
        "development": checkpoint["development"],
        "development_clear_input": checkpoint["development_clear_input"],
        "development_region": checkpoint["development_region"],
    }


def read_legacy_group_a(cfg):
    folder = Path(cfg["legacy_abcd_root"]) / "groups" / "A"
    best = read_json(folder / "best_development_summary.json")
    history = read_json(folder / "history.json")
    last = next(row for row in history if int(row["step"]) == int(cfg["steps"]))
    complete = read_json(folder / "COMPLETE.json")
    return {
        "best": {
            "step": int(best["step"]),
            "development": best["development"],
            "development_clear_input": best["development_clear_input"],
            "development_region": best["development_region"],
        },
        "last": {
            "step": int(last["step"]),
            "development": last["development"],
            "development_clear_input": last["development_clear_input"],
            "development_region": last["development_region"],
        },
        "training": {
            "seconds": complete["seconds"],
            "peak_memory_bytes": complete["peak_memory_bytes"],
            "student_initial_sha256": complete["student_initial_sha256"],
            "best_checkpoint_sha256": digest(folder / "best.pth"),
        },
    }


def metric_pack(point):
    macro = point["development"]["subset_macro"]
    clear = point["development_clear_input"]["subset_macro"]
    region = point["development_region"]["subset_macro"]
    subsets = point["development"]
    return {
        "macro_psnr_db": macro["group_psnr"],
        "macro_ssim": macro["group_ssim"],
        "clear_input_mae": clear["group_mae"],
        "high_h_mse": region["high_h_mse"],
        "low_h_mse": region["low_h_mse"],
        "subset_psnr_db": {
            subset: subsets[subset]["group_psnr"] for subset in base.SUBSETS
        },
        "subset_ssim": {
            subset: subsets[subset]["group_ssim"] for subset in base.SUBSETS
        },
        "subset_clear_mae": {
            subset: point["development_clear_input"][subset]["group_mae"]
            for subset in base.SUBSETS
        },
        "subset_high_h_mse": {
            subset: point["development_region"][subset]["high_h_mse"]
            for subset in base.SUBSETS
        },
        "subset_low_h_mse": {
            subset: point["development_region"][subset]["low_h_mse"]
            for subset in base.SUBSETS
        },
    }


def save_loss_curve_tables(out):
    rows, evaluations = [], []
    for group in GROUPS:
        folder = out / "groups" / group
        trace_path = folder / "loss_trace.jsonl"
        if trace_path.exists():
            with trace_path.open(encoding="utf-8") as handle:
                for line in handle:
                    rows.append({"group": group, **json.loads(line)})
        history_path = folder / "evaluation_history.json"
        if history_path.exists():
            for point in read_json(history_path):
                evaluations.append({
                    "group": group,
                    "step": point["step"],
                    "macro_psnr_db": point["development"]["subset_macro"]["group_psnr"],
                    "macro_ssim": point["development"]["subset_macro"]["group_ssim"],
                    "clear_input_mae": point["development_clear_input"]["subset_macro"]["group_mae"],
                    "high_h_mse": point["development_region"]["subset_macro"]["high_h_mse"],
                    "low_h_mse": point["development_region"]["subset_macro"]["low_h_mse"],
                })
    save_csv(out / "training_curve.csv", rows)
    save_csv(out / "development_curve.csv", evaluations)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        colors = {
            "A_direct": "#3366cc", "D_direct": "#dd7733",
            "T_priv": "#339966", "D_priv": "#aa4499",
        }
        for group in GROUPS:
            selected = [row for row in rows if row["group"] == group]
            if not selected:
                continue
            steps = [row["step"] for row in selected]
            axes[0].plot(
                steps, [row["pixel_loss"] for row in selected],
                label=group, color=colors[group], alpha=0.85,
            )
            feature_values = [row["weighted_feature_loss"] for row in selected]
            if any(value > 0 for value in feature_values):
                axes[1].plot(
                    steps, feature_values, label=group,
                    color=colors[group], alpha=0.85,
                )
        axes[0].set_ylabel("Uniform pixel loss")
        axes[1].set_ylabel("Weighted feature loss")
        axes[1].set_xlabel("Optimizer update")
        for axis in axes:
            axis.grid(True, alpha=0.25)
            axis.legend()
            axis.axvspan(3000, 5000, color="#bbbbbb", alpha=0.15)
        figure.tight_layout()
        figure.savefig(out / "training_curves.png", dpi=160)
        plt.close(figure)
    except ImportError:
        save_json(out / "training_curve_plot.json", {
            "status": "matplotlib unavailable",
            "csv": str(out / "training_curve.csv"),
        })


def export_dpriv(cfg, out, context):
    device = torch.device("cuda")
    folder = out / "groups" / "D_priv"
    exports = {}
    sample = torch.rand(
        1, 3, cfg["patch"], cfg["patch"], device=device
    ).contiguous(memory_format=torch.channels_last)
    for name in ("best", "last"):
        checkpoint = load_own(folder / f"{name}.pth")
        model = instantiate_residual(cfg, context["residual_initial"], device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        with torch.inference_mode():
            expected = model(sample).float()
            traced = torch.jit.trace(model, sample, strict=False).eval()
            actual = traced(sample).float()
        if expected.shape != (1, 3, cfg["patch"], cfg["patch"]):
            raise AssertionError(f"RGB export shape mismatch for D_priv {name}")
        max_error = float((expected - actual).abs().max())
        if max_error > 1e-6:
            raise AssertionError(f"TorchScript parity failed for D_priv {name}: {max_error}")
        schema = str(traced.forward.schema)
        if len(traced.forward.schema.arguments) != 2:
            raise AssertionError(f"RGB export must take one tensor input, got {schema}")
        graph = str(traced.inlined_graph)
        if any(token in graph.lower() for token in (
            "h_estimator", "teacher", "adapter", "guide"
        )):
            raise AssertionError("Export graph contains training-only module names")
        export_dir = folder / "exports" / name
        export_dir.mkdir(parents=True, exist_ok=True)
        state_path = export_dir / "rgb_student.pth"
        script_path = export_dir / "rgb_student.ts"
        save_checkpoint(state_path, {
            "model_state": clone_state(model),
            "input_signature": "forward(rgb: Tensor[N,3,H,W]) -> Tensor[N,3,H,W]",
            "checkpoint_step": checkpoint["step"],
            "checkpoint_sha256": digest(folder / f"{name}.pth"),
            "contains_teacher": False,
            "contains_H_estimator": False,
            "contains_adapter": False,
        })
        traced.save(str(script_path))
        for _ in range(20):
            traced(sample)
        torch.cuda.synchronize()
        start = time.perf_counter()
        repeats = int(cfg["inference_benchmark_repeats"])
        for _ in range(repeats):
            traced(sample)
        torch.cuda.synchronize()
        latency_ms = 1000.0 * (time.perf_counter() - start) / repeats
        exports[name] = {
            "checkpoint_step": int(checkpoint["step"]),
            "input_signature": schema,
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "torchscript_path": str(script_path),
            "state_path": str(state_path),
            "torchscript_sha256": digest(script_path),
            "state_sha256": digest(state_path),
            "torchscript_parity_max_abs": max_error,
            "latency_ms_batch1_256": latency_ms,
            "latency_repeats": repeats,
            "historical_test_data_read": False,
        }
        save_json(export_dir / "benchmark.json", exports[name])
    return exports


def compare_points(left, right):
    a, b = metric_pack(left), metric_pack(right)
    return {
        "macro_psnr_db": a["macro_psnr_db"] - b["macro_psnr_db"],
        "macro_ssim": a["macro_ssim"] - b["macro_ssim"],
        "clear_input_mae": a["clear_input_mae"] - b["clear_input_mae"],
        "high_h_mse": a["high_h_mse"] - b["high_h_mse"],
        "low_h_mse": a["low_h_mse"] - b["low_h_mse"],
        "subset_psnr_db": {
            subset: a["subset_psnr_db"][subset] - b["subset_psnr_db"][subset]
            for subset in base.SUBSETS
        },
    }


def make_report(cfg, out, context, group_results, export_results, legacy_a):
    report_groups = {}
    for group in GROUPS:
        folder = out / "groups" / group
        report_groups[group] = {
            "best": checkpoint_result(folder, "best"),
            "last": checkpoint_result(folder, "last"),
            "training": read_json(folder / "COMPLETE.json"),
            "lambda_calibration": (
                read_json(folder / "lambda_calibration.json")
                if (folder / "lambda_calibration.json").exists() else None
            ),
            "gradient_trace": (
                read_json(folder / "gradient_trace.json")
                if (folder / "gradient_trace.json").exists() else []
            ),
            "evaluation_history": read_json(folder / "evaluation_history.json"),
            "loss_trace": str(folder / "loss_trace.jsonl"),
        }
    baselines = {
        "A_legacy": legacy_a,
        "A_direct": report_groups["A_direct"],
        "D_direct": report_groups["D_direct"],
        "T_priv": report_groups["T_priv"],
        "D_priv": report_groups["D_priv"],
    }
    differences = {}
    for point in ("best", "last"):
        values = {name: value[point] for name, value in baselines.items()}
        differences[point] = {
            "D_direct_minus_A_direct": compare_points(
                values["D_direct"], values["A_direct"]
            ),
            "T_priv_minus_A_legacy": compare_points(
                values["T_priv"], values["A_legacy"]
            ),
            "D_priv_minus_A_legacy": compare_points(
                values["D_priv"], values["A_legacy"]
            ),
            "D_priv_minus_T_priv": compare_points(
                values["D_priv"], values["T_priv"]
            ),
        }
    report = {
        "status": "complete",
        "scope": "single-seed seed42 development-screening topology repair",
        "historical_test_data_read": False,
        "historical_test_policy": "previously exposed 989 pairs remain sealed",
        "protocol": read_json(out / "protocol.json"),
        "prepare_summary": read_json(out / "prepare_summary.json"),
        "frozen_weights": {
            "H_file": cfg["h_estimator_checkpoint"],
            "H_sha256": digest(cfg["h_estimator_checkpoint"]),
            "clean_teacher_file": cfg["clean_teacher_checkpoint"],
            "clean_teacher_sha256": digest(cfg["clean_teacher_checkpoint"]),
            "H_model_state_sha256": context["h_state_sha256"],
            "clean_teacher_state_sha256": context["clean_teacher_state_sha256"],
            "privileged_teacher_best_sha256": digest(out / "groups/T_priv/best.pth"),
        },
        "training_groups": report_groups,
        "legacy_A_baseline": legacy_a,
        "paired_differences": differences,
        "D_priv_rgb_only_exports": export_results,
        "training_curves": {
            "loss_csv": str(out / "training_curve.csv"),
            "development_csv": str(out / "development_curve.csv"),
            "plot": str(out / "training_curves.png")
                if (out / "training_curves.png").exists()
                else str(out / "training_curve_plot.json"),
        },
    }
    save_json(out / "comparison_report.json", report)
    lines = [
        "# Topology-fix seed42 development screening",
        "",
        "This is a single-seed development result. The previously exposed 989-pair test set was not read.",
        "",
        "## Protocol",
        "",
        f"RSHaze+ uses the existing grouped training/development protocol with 6088/983 pairs. All groups share the frozen seed42 sample, crop, rotation, and flip trace {cfg['expected_trace_stream_sha256']}.",
        "A_direct and D_direct share one direct-RGB initialization. T_priv uses the original residual topology with four-channel [I,H] input. D_priv uses the original RGB residual student and the frozen best T_priv teacher.",
        "All groups use 8000 AdamW updates, batch 8, 256 crops, lr 0.0003 with cosine decay to 0.000001, and the uniform Charbonnier + 0.05 edge reconstruction loss. Clear identity samples retain this pixel loss.",
        "D_direct and D_priv align encoder_half, bottleneck_quarter, and decoder_half with channel-wise L2-normalized L1 feature distance and two-layer 1x1 Conv-GELU-Conv adapters. H is estimated from hazy RGB only, detached, resized per layer, and normalized as (1+H)/mean_xy(1+H). Clear identity feature weights are zero. Each distillation coefficient is calibrated once to a 0.15 feature/pixel backbone gradient ratio and then frozen.",
        "",
        "## Best and step-8000 metrics",
        "",
        "| Group | Best step | Best macro PSNR | Best SSIM | Clear MAE | High-H MSE | Low-H MSE | G/L/S PSNR | GPU seconds | Peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    metric_sources = [
        ("A legacy", legacy_a["best"], legacy_a["training"]),
        ("A_direct", report_groups["A_direct"]["best"], report_groups["A_direct"]["training"]),
        ("D_direct", report_groups["D_direct"]["best"], report_groups["D_direct"]["training"]),
        ("T_priv", report_groups["T_priv"]["best"], report_groups["T_priv"]["training"]),
        ("D_priv", report_groups["D_priv"]["best"], report_groups["D_priv"]["training"]),
    ]
    for label, point, training in metric_sources:
        pack = metric_pack(point)
        seconds = training.get("seconds", 0.0)
        peak = training.get("peak_memory_bytes", 0)
        subset = pack["subset_psnr_db"]
        lines.append(
            f"| {label} | {point['step']} | {pack['macro_psnr_db']:.4f} dB | "
            f"{pack['macro_ssim']:.5f} | {pack['clear_input_mae']:.5f} | "
            f"{pack['high_h_mse']:.6f} | {pack['low_h_mse']:.6f} | "
            f"{subset['RSHaze_G']:.3f}/{subset['RSHaze_L']:.3f}/"
            f"{subset['RSHaze_S']:.3f} | {seconds:.1f} | {peak / 1024**3:.2f} |"
        )
    lines.extend([
        "",
        "## Fixed-step 8000 metrics",
        "",
        "| Group | Macro PSNR | SSIM | Clear MAE | High-H MSE | Low-H MSE | G/L/S PSNR |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    last_sources = [
        ("A legacy", legacy_a["last"]),
        ("A_direct", report_groups["A_direct"]["last"]),
        ("D_direct", report_groups["D_direct"]["last"]),
        ("T_priv", report_groups["T_priv"]["last"]),
        ("D_priv", report_groups["D_priv"]["last"]),
    ]
    for label, point in last_sources:
        pack = metric_pack(point)
        subset = pack["subset_psnr_db"]
        lines.append(
            f"| {label} | {pack['macro_psnr_db']:.4f} dB | "
            f"{pack['macro_ssim']:.5f} | {pack['clear_input_mae']:.5f} | "
            f"{pack['high_h_mse']:.6f} | {pack['low_h_mse']:.6f} | "
            f"{subset['RSHaze_G']:.3f}/{subset['RSHaze_L']:.3f}/"
            f"{subset['RSHaze_S']:.3f} |"
        )
    lines.extend([
        "",
        "## Paired differences",
        "",
        "Positive PSNR/SSIM differences favor the first method. Lower clear MAE "
        "and regional MSE are favorable.",
        "",
        "| Comparison | Checkpoint | Macro PSNR dB | SSIM | Clear MAE | "
        "High-H MSE | Low-H MSE | G/L/S PSNR difference |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    labels = (
        ("D_direct_minus_A_direct", "D_direct - A_direct"),
        ("T_priv_minus_A_legacy", "T_priv - legacy A"),
        ("D_priv_minus_A_legacy", "D_priv - legacy A"),
        ("D_priv_minus_T_priv", "D_priv - T_priv"),
    )
    for point_name in ("best", "last"):
        for key, label in labels:
            delta = differences[point_name][key]
            subset = delta["subset_psnr_db"]
            lines.append(
                f"| {label} | {point_name} | {delta['macro_psnr_db']:+.4f} | "
                f"{delta['macro_ssim']:+.5f} | {delta['clear_input_mae']:+.5f} | "
                f"{delta['high_h_mse']:+.6f} | {delta['low_h_mse']:+.6f} | "
                f"{subset['RSHaze_G']:+.3f}/{subset['RSHaze_L']:+.3f}/"
                f"{subset['RSHaze_S']:+.3f} |"
            )
    lines.extend([
        "",
        "## Training trajectory and deployment",
        "",
        "Every update is recorded in loss_trace.jsonl. Development metrics are "
        "evaluated every 1000 steps, including steps 3000–5000. Per-image and "
        "per-content-group CSVs are under each group's evaluations directory.",
        f"D_priv RGB-only exports: {export_results['best']['torchscript_path']} "
        f"and {export_results['last']['torchscript_path']}.",
        f"Best export latency at batch 1 and 256x256 was "
        f"{export_results['best']['latency_ms_batch1_256']:.3f} ms with "
        f"{export_results['best']['parameter_count']:,} parameters.",
        "",
        "These are seed42 development results. They do not establish multi-seed "
        "stability or external-domain generalization.",
        "",
    ])
    (out / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def run_all(cfg, prepared):
    out, cache, trace, context = prepared
    protocol_sha = digest(out / "protocol.json")
    results = {}
    for group in GROUPS:
        if group == "D_priv":
            load_privileged_teacher(cfg, context, out, "best")
        print(f"START {group}", flush=True)
        results[group] = train_group(
            cfg, group, cache, trace, context, out, protocol_sha
        )
        print(
            f"COMPLETE {group} seconds={results[group]['seconds']:.1f} "
            f"peak_gib={results[group]['peak_memory_bytes'] / 1024**3:.2f}",
            flush=True,
        )
    legacy_a = read_legacy_group_a(cfg)
    load_privileged_teacher(cfg, context, out, "best")
    exports = export_dpriv(cfg, out, context)
    save_loss_curve_tables(out)
    report = make_report(cfg, out, context, results, exports, legacy_a)
    save_json(out / "COMPLETE.json", {
        "status": "complete",
        "groups": GROUPS,
        "steps_per_group": cfg["steps"],
        "historical_test_data_read": False,
        "protocol_sha256": protocol_sha,
        "report_json": str(out / "comparison_report.json"),
        "report_markdown": str(out / "comparison_report.md"),
        "D_priv_exports": exports,
    })
    return report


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
        raise RuntimeError("CUDA GPU is required for this experiment")
    if cfg["base"] != 24 or tuple(cfg["feature_layers"]) != ThreeLayerAdapter.layer_names:
        raise ValueError("Protocol requires base 24 and its three feature layers")
    if cfg["steps"] != 8000 or cfg["batch_size"] != 8 or cfg["patch"] != 256:
        raise ValueError("Protocol requires 8000 steps, batch 8, and 256 crops")
    out = Path(cfg["experiment_root"])
    try:
        prepared = prepare(cfg, config_path)
        if args.preflight:
            result = preflight(cfg, prepared)
            print(json.dumps(result, indent=2))
        if args.run:
            result = run_all(cfg, prepared)
            print(json.dumps({
                "status": result["status"],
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
            save_json(failures_path, failures)
        raise


if __name__ == "__main__":
    main()
