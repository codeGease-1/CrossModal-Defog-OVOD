"""Strong privileged teacher seed-42 experiment on the verified attempt_03 cache."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.dehazing import common
from scripts.haze_distill import run_abcd_seed42 as base
from scripts.haze_distill import run_topology_fix_seed42 as topology
from src.models.dehazing.compact import CompactDehazer, build_model

CONFIG_PATH = ROOT / "scripts/haze_distill/config_strong_teacher_seed42.json"
GROUPS = ("D_rgb_strong", "D_rgb_hweight")
PROBE_STEPS = {1, 100, 1000, 3000, 5000, 7000, 8000}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_state(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def clone_state(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def trainable_grad_norm(parameters):
    values = [
        float(parameter.grad.detach().float().square().sum())
        for parameter in parameters
        if parameter.grad is not None
    ]
    return math.sqrt(sum(values))


def grad_norm(loss, parameters):
    gradients = torch.autograd.grad(
        loss, tuple(parameters), retain_graph=True, allow_unused=True
    )
    values = [
        float(gradient.detach().float().square().sum())
        for gradient in gradients
        if gradient is not None
    ]
    return math.sqrt(sum(values))


def make_weight(hint, size, clear_mask, weighted=True):
    clear_mask = clear_mask.to(dtype=torch.bool).view(-1)
    batch_size = clear_mask.numel()
    if weighted:
        if hint is None or hint.ndim != 4 or hint.shape[1] != 1:
            raise ValueError("H-weighted losses require a single-channel H map")
        hint = hint.detach().float()
        if not torch.isfinite(hint).all():
            raise ValueError("H contains non-finite values")
        if float(hint.min()) < -1e-6 or float(hint.max()) > 1.0 + 1e-6:
            raise ValueError("H values are outside [0,1]")
        if hint.shape[-2:] != tuple(size):
            hint = F.interpolate(hint, size=size, mode="bilinear", align_corners=False)
        raw = 1.0 + hint.clamp(0.0, 1.0)
        weight = raw / raw.mean(dim=(2, 3), keepdim=True)
        device = hint.device
    else:
        device = clear_mask.device
        weight = torch.ones((batch_size, 1, *size), device=device, dtype=torch.float32)
    active = (~clear_mask.to(device=device)).view(batch_size, 1, 1, 1)
    return torch.where(active, weight, torch.zeros_like(weight)).detach()


class SFTGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.modulation = nn.Conv2d(1, 2 * channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, feature, hint):
        hint = F.interpolate(
            hint.detach().to(dtype=feature.dtype),
            size=feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        scale, shift = self.modulation(hint).chunk(2, dim=1)
        return feature * (1.0 + scale) + shift


class PrivilegedSFTDehazer(nn.Module):
    """Base CompactDehazer with zero-initialized H-conditioned residual SFT at two scales."""
    def __init__(self, base_width=48):
        super().__init__()
        self.backbone = CompactDehazer(base=base_width, guided=False)
        self.sft_encoder_half = SFTGate(base_width * 2)
        self.sft_bottleneck_quarter = SFTGate(base_width * 4)

    def forward_with_features(self, rgb, hint):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("Expected N,3,H,W RGB")
        height, width = rgb.shape[-2:]
        pad_height, pad_width = (-height) % 4, (-width) % 4
        value = F.pad(rgb, (0, pad_width, 0, pad_height), mode="replicate")
        shallow = self.backbone.e1(self.backbone.stem(value))
        encoder_half = self.backbone.e2(self.backbone.down1(shallow))
        encoder_half = self.sft_encoder_half(encoder_half, hint)
        bottleneck = self.backbone.middle(self.backbone.down2(encoder_half))
        bottleneck = self.sft_bottleneck_quarter(bottleneck, hint)
        decoder_half = self.backbone.d2(
            self.backbone.up2(
                torch.cat(
                    (
                        F.interpolate(
                            bottleneck,
                            size=encoder_half.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                        encoder_half,
                    ),
                    dim=1,
                )
            )
        )
        decoder_full = self.backbone.d1(
            self.backbone.up1(
                torch.cat(
                    (
                        F.interpolate(
                            decoder_half,
                            size=shallow.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                        shallow,
                    ),
                    dim=1,
                )
            )
        )
        residual = self.backbone.head(decoder_full)[..., :height, :width]
        features = {
            "encoder_half": encoder_half,
            "bottleneck_quarter": bottleneck,
            "decoder_half": decoder_half,
            "decoder_full": decoder_full,
        }
        return rgb + residual, features

    def forward(self, rgb, hint):
        prediction, _ = self.forward_with_features(rgb, hint)
        return prediction


class PrivilegedInference(nn.Module):
    def __init__(self, model, h_estimator):
        super().__init__()
        self.model = model
        self.h_estimator = h_estimator
        self.eval()

    def forward(self, rgb):
        with torch.no_grad():
            hint = self.h_estimator(rgb.float()).detach()
        return self.model(rgb, hint)

    def train(self, mode=True):
        super().train(False)
        self.model.eval()
        self.h_estimator.eval()
        return self


class BottleneckAdapter(nn.Module):
    def __init__(self, student_channels=96, teacher_channels=192):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Conv2d(student_channels, teacher_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(teacher_channels, teacher_channels, kernel_size=1),
        )

    def forward(self, student, teacher):
        projected = self.adapter(student)
        student_unit = F.normalize(projected.float(), dim=1)
        teacher_unit = F.normalize(teacher.detach().float(), dim=1)
        return student_unit, teacher_unit


def expected_files(cfg):
    return {
        "development_clean": Path(cfg["cache_dir"]) / "development_clean.npy",
        "development_hazy": Path(cfg["cache_dir"]) / "development_hazy.npy",
        "train_clean": Path(cfg["cache_dir"]) / "train_clean.npy",
        "train_hazy": Path(cfg["cache_dir"]) / "train_hazy.npy",
    }


def make_initials(cfg, out, device):
    init_dir = out / "initialization"
    init_dir.mkdir(parents=True, exist_ok=True)

    student_bundle = common.load_own(cfg["initial_student_checkpoint"])
    if student_bundle.get("sha256") != cfg["initial_student_state_sha256"]:
        raise ValueError("Attempt_03 RGB student initialization bundle hash mismatch")
    if hash_state(student_bundle["state"]) != cfg["initial_student_state_sha256"]:
        raise ValueError("Attempt_03 RGB student initialization state hash mismatch")
    initial_student = student_bundle["state"]

    teacher_initial_path = init_dir / "base48_rgb_initial.pth"
    if teacher_initial_path.is_file():
        saved = common.load_own(teacher_initial_path)
        initial_teacher = saved["state"]
        if hash_state(initial_teacher) != saved["sha256"]:
            raise ValueError("Saved base-48 shared initialization is corrupt")
    else:
        initial_model = build_model(
            cfg["base_teacher"], False, cfg["seed"] + 601
        )
        initial_teacher = clone_state(initial_model)
        teacher_hash = hash_state(initial_teacher)
        common.save_checkpoint(
            teacher_initial_path,
            {"state": initial_teacher, "sha256": teacher_hash, "seed": cfg["seed"] + 601},
        )

    adapter_path = init_dir / "bottleneck_adapter_initial.pth"
    if adapter_path.is_file():
        adapter_bundle = common.load_own(adapter_path)
        initial_adapter = adapter_bundle["state"]
        if hash_state(initial_adapter) != adapter_bundle["sha256"]:
            raise ValueError("Saved student projection initialization is corrupt")
    else:
        with torch.random.fork_rng(devices=[device.index or 0]):
            torch.manual_seed(cfg["seed"] + 701)
            adapter_model = BottleneckAdapter().to(device)
        initial_adapter = clone_state(adapter_model)
        adapter_hash = hash_state(initial_adapter)
        common.save_checkpoint(
            adapter_path,
            {"state": initial_adapter, "sha256": adapter_hash, "seed": cfg["seed"] + 701},
        )

    student_copy = init_dir / "base24_rgb_student_initial.pth"
    if student_copy.exists():
        saved_copy = common.load_own(student_copy)
        if saved_copy.get("sha256") != hash_state(initial_student):
            raise ValueError("Saved base-24 initialization copy has changed")
    else:
        common.save_checkpoint(
            student_copy,
            {"state": initial_student, "sha256": hash_state(initial_student)},
        )
    return {
        "student_state": initial_student,
        "teacher_state": initial_teacher,
        "adapter_state": initial_adapter,
        "hashes": {
            "base24_rgb_student": hash_state(initial_student),
            "base48_shared_rgb_backbone": hash_state(initial_teacher),
            "bottleneck_adapter": hash_state(initial_adapter),
        },
    }


def validate_cache(cfg):
    mirror = read_json(cfg["cache_mirror_record"])
    if mirror.get("status") != "verified":
        raise ValueError("attempt_03 durable cache mirror record is not verified")
    if mirror.get("durable_mirror") != cfg["cache_dir"]:
        raise ValueError("Cache path does not match the verified durable mirror")
    recorded_hashes = {name.removesuffix(".npy"): value for name, value in mirror.get("files_sha256", {}).items()}
    if recorded_hashes != cfg["expected_cache_hashes"]:
        raise ValueError("Recorded durable cache hashes differ from the frozen protocol")
    actual = {key: hash_file(path) for key, path in expected_files(cfg).items()}
    if actual != cfg["expected_cache_hashes"]:
        raise ValueError(f"Durable cache content hash mismatch: {actual}")
    cache_meta = read_json(Path(cfg["cache_dir"]) / "COMPLETE.json")
    if cache_meta.get("counts") != {"train": 6088, "development": 983}:
        raise ValueError(f"Unexpected cache split counts: {cache_meta.get('counts')}")
    if set(cache_meta.get("metadata", {})) != {"train", "development"}:
        raise ValueError("Cache metadata includes an unexpected split")
    if cache_meta.get("manifest_sha256") != cfg["expected_manifest_sha256"]:
        raise ValueError("Cache manifest does not match the frozen attempt_03 protocol")
    return cache_meta, actual


def initialize(cfg, config_path):
    persistent_root = Path(cfg["persistent_root"]).resolve()
    out = Path(cfg["experiment_root"]).resolve()
    if not out.is_relative_to(persistent_root):
        raise ValueError(f"Experiment output escaped persistent root: {out}")
    if out.exists() and not (out / "protocol.json").is_file():
        allowed_before_protocol = {"failures.jsonl", "training_trace.json", "initialization", "protocol_preflight_attempt.json", "source_snapshot_preflight_attempt", "preflight.json", "config.json", "run.log", "run.pid"}
        unexpected = [entry.name for entry in out.iterdir() if entry.name not in allowed_before_protocol]
        if unexpected:
            raise FileExistsError(f"Refusing to use non-empty output without protocol: {out}")
    out.mkdir(parents=True, exist_ok=True)

    if hash_file(cfg["h_checkpoint"]) != cfg["h_sha256"]:
        raise ValueError("Frozen H checkpoint SHA256 mismatch")
    h_bundle = common.load_own(cfg["h_checkpoint"])
    h_estimator = base.FrozenSharedHEstimator(h_bundle).cuda().eval()
    h_estimator.requires_grad_(False)
    h_state_hash = base.state_hash(h_estimator)
    if h_state_hash != cfg["h_state_sha256"]:
        raise ValueError("Loaded frozen H estimator state hash mismatch")

    development_h_path = Path(cfg["development_h"])
    if hash_file(development_h_path) != cfg["development_h_sha256"]:
        raise ValueError("Frozen development H cache hash mismatch")
    development_h = np.load(development_h_path, mmap_mode="r")
    if tuple(development_h.shape) != (983, 1, 512, 512):
        raise ValueError(f"Unexpected development H shape {development_h.shape}")

    trace = read_json(cfg["training_trace"])
    if trace.get("stream_sha256") != cfg["training_trace_stream_sha256"]:
        raise ValueError("Training/augmentation trajectory hash mismatch")
    if len(trace.get("batches", [])) != cfg["steps"]:
        raise ValueError("Training trace has an unexpected number of updates")
    trace_path = out / "training_trace.json"
    if trace_path.exists():
        if hash_file(trace_path) != hash_file(cfg["training_trace"]):
            raise ValueError("Existing copied training trace differs from attempt_03")
    else:
        shutil.copy2(cfg["training_trace"], trace_path)

    cache_meta, cache_hashes = validate_cache(cfg)
    init = make_initials(cfg, out, torch.device("cuda"))

    baseline_complete = read_json(cfg["existing_a_complete"])
    if (
        baseline_complete.get("steps") != cfg["steps"]
        or baseline_complete.get("trace_sha256") != cfg["training_trace_stream_sha256"]
        or baseline_complete.get("historical_test_data_read") is not False
    ):
        raise ValueError("Existing A_residual baseline is not protocol-compatible")

    source_paths = [
        Path(__file__).resolve(),
        config_path.resolve(),
        ROOT / "scripts/dehazing/common.py",
        ROOT / "scripts/dehazing/train.py",
        ROOT / "scripts/haze_distill/data.py",
        ROOT / "scripts/haze_distill/run_abcd_seed42.py",
        ROOT / "scripts/haze_distill/run_topology_fix_seed42.py",
        ROOT / "src/models/dehazing/compact.py",
        ROOT / "src/models/haze_density/fast_candidates.py",
        ROOT / "src/models/haze_density/joint_correction.py",
        ROOT / "src/models/dehazing/strong_teacher_experiment.py",
    ]
    fingerprints = {
        str(path.relative_to(ROOT)): hash_file(path)
        for path in source_paths
        if path.is_file()
    }
    protocol = {
        "format": "strong_teacher_attribution_seed42_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_branch": subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True
        ).strip(),
        "working_tree_status": subprocess.check_output(
            ["git", "status", "--short"], cwd=ROOT, text=True
        ).strip().splitlines(),
        "persistent_mount": "JuiceFS:/root/gpufree-share",
        "output_root": str(out),
        "config_sha256": hash_file(config_path),
        "source_sha256": fingerprints,
        "cache_dir": cfg["cache_dir"],
        "cache_sha256": cache_hashes,
        "cache_manifest_sha256": cache_meta["manifest_sha256"],
        "cache_counts": cache_meta["counts"],
        "training_trace_stream_sha256": trace["stream_sha256"],
        "training_trace_file_sha256": hash_file(trace_path),
        "development_H_sha256": cfg["development_h_sha256"],
        "H_checkpoint_sha256": cfg["h_sha256"],
        "H_state_sha256": h_state_hash,
        "student_initial_sha256": init["hashes"]["base24_rgb_student"],
        "teacher_initial_sha256": init["hashes"]["base48_shared_rgb_backbone"],
        "projection_initial_sha256": init["hashes"]["bottleneck_adapter"],
        "existing_A_residual": {
            "checkpoint": cfg["existing_a_checkpoint"],
            "checkpoint_sha256": hash_file(cfg["existing_a_checkpoint"]),
            "complete": baseline_complete,
        },
        "protocol": {
            "seed": cfg["seed"],
            "steps_per_group": cfg["steps"],
            "batch_size": cfg["batch_size"],
            "patch": cfg["patch"],
            "clear_identity_fraction": cfg["clear_fraction"],
            "optimizer": "AdamW",
            "learning_rate": cfg["learning_rate"],
            "weight_decay": cfg["weight_decay"],
            "scheduler": "CosineAnnealingLR(T_max=8000, eta_min=1e-6)",
            "gradient_clip_norm": cfg["gradient_clip_norm"],
            "amp": cfg["amp_dtype"],
            "pixel_loss": "full-image Charbonnier + 0.05 * edge_loss",
            "training_order_and_augmentation": "attempt_03 fixed trace, shared by all groups",
            "rgb_teacher": {
                "group": "T_rgb_strong",
                "checkpoint": cfg["rgb_teacher_checkpoint"],
                "checkpoint_sha256": cfg["rgb_teacher_sha256"],
                "architecture": "CompactDehazer(base=48,guided=False), RGB only",
                "checkpoint_step": 8000,
            },
            "groups": {
                "D_rgb_strong": {
                    "teacher": "frozen T_rgb_strong",
                    "feature_layer": "bottleneck_quarter",
                    "feature_weight": "uniform 1 for hazy samples, 0 for clear identity samples",
                    "output_weight": "uniform 1 times M_reliable for hazy samples, 0 for clear identity samples",
                },
                "D_rgb_hweight": {
                    "teacher": "frozen T_rgb_strong",
                    "feature_layer": "bottleneck_quarter",
                    "feature_weight": "stopgrad((1+H)/mean_xy(1+H)), alpha=1, clear identity samples set to 0",
                    "output_weight": "same H weight times M_reliable, clear identity samples set to 0",
                },
            },
            "lambda_feature": cfg["lambda_feature"],
            "lambda_feature_source": cfg["lambda_calibration_source"],
            "lambda_out": cfg["lambda_out"],
            "selection": cfg["selection"],
            "evaluation_every": cfg["evaluation_every"],
            "historical_test_pairs": cfg["historical_test_pairs"],
            "historical_test_data_read": False,
        },
    }
    hash_payload = {key: value for key, value in protocol.items() if key != "created_utc"}
    protocol_hash = hashlib.sha256(
        json.dumps(hash_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    protocol["protocol_sha256"] = protocol_hash
    existing_protocol = out / "protocol.json"
    if existing_protocol.is_file():
        saved = read_json(existing_protocol)
        if saved.get("protocol_sha256") != protocol_hash:
            raise ValueError("Existing output protocol does not match this run")
    else:
        write_json(existing_protocol, protocol)
    config_copy = out / "config.json"
    if not config_copy.exists():
        shutil.copy2(config_path, config_copy)
    snapshot = out / "source_snapshot"
    for source in source_paths:
        if source.is_file():
            target = snapshot / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(source, target)

    return {
        "cfg": cfg,
        "out": out,
        "cache_meta": cache_meta,
        "trace": trace,
        "h_estimator": h_estimator,
        "development_h": development_h,
        "initial": init,
        "protocol": protocol,
        "protocol_hash": protocol_hash,
        "cache_hashes": cache_hashes,
    }


def make_base48_model(state, device):
    model = build_model(48, False, 643)
    model.load_state_dict(state)
    return model.to(device).to(memory_format=torch.channels_last)


def make_privileged_model(state, device):
    model = PrivilegedSFTDehazer(48)
    model.backbone.load_state_dict(state)
    return model.to(device).to(memory_format=torch.channels_last)


def make_student(state, device):
    model = build_model(24, False, 643)
    model.load_state_dict(state)
    return model.to(device).to(memory_format=torch.channels_last)


def make_adapter(state, device):
    adapter = BottleneckAdapter().to(device)
    adapter.load_state_dict(state)
    return adapter


def materialize(trace_batch, cache_meta, cfg):
    train_hazy, train_clean = base.make_memmaps(cache_meta, "train")
    return base.materialize_batch(trace_batch, train_hazy, train_clean, cfg["patch"])


def evaluate_and_save(model, group_name, cache_meta, dev_h, out, step, needs_h=False, h_estimator=None):
    dev_hazy, dev_clean, dev_meta = base.fixed_development_arrays(cache_meta)
    evaluator = model
    if needs_h:
        if h_estimator is None:
            raise ValueError("Privileged evaluation needs the frozen H estimator")
        evaluator = PrivilegedInference(model, h_estimator)
    metric_rows, region_rows = base.evaluate_model(
        evaluator,
        dev_hazy,
        dev_clean,
        dev_meta,
        dev_h,
        torch.device("cuda"),
    )
    clear_rows = base.evaluate_clear_input(
        evaluator,
        dev_clean,
        dev_meta,
        torch.device("cuda"),
    )
    summary = {
        "step": step,
        "development": base.aggregate_rows(metric_rows),
        "development_clear_input": base.aggregate_rows(clear_rows),
        "development_region": base.aggregate_region_rows(region_rows),
        "historical_test_data_read": False,
    }
    folder = out / "groups" / group_name / "evaluations" / f"step_{step:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    save_csv(folder / "per_image.csv", metric_rows)
    save_csv(folder / "per_content_group.csv", topology.content_group_rows(metric_rows))
    save_csv(folder / "clear_per_image.csv", clear_rows)
    save_csv(folder / "region_per_image.csv", region_rows)
    write_json(folder / "summary.json", summary)
    return summary


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def estimate_h(context, hazy):
    hint = context["h_estimator"](hazy.float()).detach().float()
    if hint.shape != (hazy.shape[0], 1, hazy.shape[2], hazy.shape[3]):
        raise ValueError(f"Unexpected H shape {tuple(hint.shape)}")
    if not torch.isfinite(hint).all() or float(hint.min()) < -1e-6 or float(hint.max()) > 1.0 + 1e-6:
        raise ValueError("H values are outside finite [0,1]")
    return hint.clamp(0.0, 1.0).detach()


def adapt_arrays(rgb, clear, cfg):
    rgb = rgb.to("cuda", non_blocking=True).contiguous(memory_format=torch.channels_last)
    clear = clear.to("cuda", non_blocking=True)
    return rgb, clear


def save_evaluation_history(group_dir, history):
    write_json(group_dir / "evaluation_history.json", history)


def eval_score(summary):
    return float(summary["development"]["subset_macro"]["group_psnr"])


def initialize_group_model(group, init, device):
    if group in GROUPS:
        return make_student(init["student_state"], device), make_adapter(init["adapter_state"], device)
    raise ValueError(group)


def teacher_outputs(model, hazy, hint):
    with torch.no_grad():
        return model.forward_with_features(hazy, hint)


def calibrate_student_lambda(cfg, student, adapter, teacher, h_estimator, trace, cache_meta):
    hazy, clean, clear = materialize(trace["batches"][0], cache_meta, cfg)
    hazy, clear = adapt_arrays(hazy, clear, cfg)
    clean = clean.to("cuda", non_blocking=True).contiguous(memory_format=torch.channels_last)
    hint = estimate_h({"h_estimator": h_estimator}, hazy)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction, student_features = student.forward_with_features(hazy)
        with torch.no_grad():
            teacher_prediction, teacher_features = teacher.forward_with_features(hazy, hint)
        pixel = topology.pixel_loss(prediction, clean, cfg["edge_loss_weight"])
        weight = make_weight(hint, teacher_features["bottleneck_quarter"].shape[-2:], clear)
        projected, teacher_unit = adapter(
            student_features["bottleneck_quarter"],
            teacher_features["bottleneck_quarter"],
        )
        feature = (weight * (projected - teacher_unit).abs()).mean()
        full_weight = make_weight(hint, hint.shape[-2:], clear)
        student_error = (prediction.float() - clean.float()).abs().mean(dim=1, keepdim=True)
        teacher_error = (teacher_prediction.float() - clean.float()).abs().mean(dim=1, keepdim=True)
        reliable = (teacher_error <= student_error).detach()
        output_map = ((prediction.float() - teacher_prediction.detach().float()).square() + 1e-6).sqrt().mean(dim=1, keepdim=True)
        output = (full_weight * reliable.float() * output_map).mean()
    pixel_gradient = grad_norm(pixel, student.parameters())
    feature_gradient = grad_norm(feature, student.parameters())
    output_gradient = grad_norm(output, student.parameters())
    if pixel_gradient <= 0.0 or feature_gradient <= 0.0:
        raise FloatingPointError("Step-1 pixel or feature gradient norm is zero")
    coefficient = cfg["target_feature_gradient_ratio"] * pixel_gradient / feature_gradient
    stats = {
        "step": 1,
        "pixel_loss": float(pixel.detach()),
        "feature_loss_unscaled": float(feature.detach()),
        "output_loss_unscaled": float(output.detach()),
        "pixel_backbone_gradient_l2": pixel_gradient,
        "feature_backbone_gradient_l2_unscaled": feature_gradient,
        "output_backbone_gradient_l2_unscaled": output_gradient,
        "lambda_feature": coefficient,
        "lambda_feature_gradient_ratio": coefficient * feature_gradient / pixel_gradient,
        "lambda_out": cfg["lambda_out"],
        "lambda_out_gradient_ratio": cfg["lambda_out"] * output_gradient / pixel_gradient,
        "reliable_pixel_fraction": float(reliable.float().mean()),
        "clear_count": int(clear.sum()),
        "H_range": [float(hint.min()), float(hint.max())],
        "feature_weight_quantiles": torch.quantile(
            weight[~clear].flatten(),
            torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=weight.device),
        ).detach().cpu().tolist(),
    }
    return coefficient, stats


def train_group(prepared, group):
    cfg = prepared["cfg"]
    out = prepared["out"]
    group_dir = out / "groups" / group
    group_dir.mkdir(parents=True, exist_ok=True)
    complete_path = group_dir / "COMPLETE.json"
    if complete_path.is_file():
        completed = read_json(complete_path)
        if completed.get("protocol_sha256") == prepared["protocol_hash"] and completed.get("steps") == cfg["steps"]:
            print(f"{group}: already complete, verified protocol", flush=True)
            return completed
        raise ValueError(f"{group} completion marker belongs to another protocol")

    device = torch.device("cuda")
    common.seed_all(cfg["seed"])
    model, adapter = initialize_group_model(group, prepared["initial"], device)
    optimizer_parameters = list(model.parameters())
    if adapter is not None:
        optimizer_parameters += list(adapter.parameters())
    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["steps"], eta_min=cfg["minimum_learning_rate"]
    )
    lambda_feature = 0.0
    teacher = None
    if group in GROUPS:
        teacher_checkpoint = Path(cfg["rgb_teacher_checkpoint"])
        if hash_file(teacher_checkpoint) != cfg["rgb_teacher_sha256"]:
            raise ValueError("Frozen T_rgb_strong checkpoint SHA256 mismatch")
        teacher_bundle = common.load_own(teacher_checkpoint, device=device)
        if teacher_bundle.get("group") != "T_rgb_strong" or teacher_bundle.get("step") != 8000:
            raise ValueError("RGB teacher checkpoint is not the frozen 8000-step T_rgb_strong model")
        teacher = make_base48_model(prepared["initial"]["teacher_state"], device)
        teacher.load_state_dict(teacher_bundle["model"])
        teacher.eval().requires_grad_(False)
        if hash_state(teacher.state_dict()) != teacher_bundle["model_sha256"]:
            raise ValueError("Loaded T_rgb_strong model state hash mismatch")
        if adapter is None:
            raise AssertionError("Student projection adapter is missing")
        calibration = read_json(cfg["lambda_calibration_source"])
        lambda_feature = float(cfg["lambda_feature"])
        if abs(float(calibration["lambda_feature"]) - lambda_feature) > 1e-12:
            raise ValueError("Frozen feature-loss coefficient differs from the strong-teacher calibration")
        write_json(group_dir / "lambda_calibration.json", {
            **calibration,
            "reused_from": cfg["lambda_calibration_source"],
            "shared_across_groups": list(GROUPS),
            "calibration_recomputed": False,
        })

    start_step = 1
    elapsed_before = 0.0
    best_score = -float("inf")
    best_step = 0
    evaluation_history = []
    trace_path = group_dir / "loss_trace.jsonl"
    if (group_dir / "latest.pth").is_file():
        saved = common.load_own(group_dir / "latest.pth", device=device)
        if saved.get("protocol_sha256") != prepared["protocol_hash"]:
            raise ValueError("Latest checkpoint belongs to a different protocol")
        model.load_state_dict(saved["model"])
        if adapter is not None:
            adapter.load_state_dict(saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_step = int(saved["step"]) + 1
        elapsed_before = float(saved.get("elapsed_seconds", 0.0))
        best_score = float(saved.get("best_score", -float("inf")))
        best_step = int(saved.get("best_step", 0))
        evaluation_history = saved.get("evaluation_history", [])
        lambda_feature = float(saved.get("lambda_feature", lambda_feature))
        common.restore_rng(saved["rng"])
        print(f"{group}: resuming at step {start_step}", flush=True)

    if start_step > cfg["steps"]:
        raise ValueError(f"{group} latest checkpoint is beyond the configured budget")

    train_hazy, train_clean = base.make_memmaps(prepared["cache_meta"], "train")
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    peak_memory = torch.cuda.max_memory_allocated(device)
    log_path = group_dir / "loss_trace.jsonl"
    mode = "a" if start_step > 1 else "w"
    with log_path.open(mode, encoding="utf-8") as log_handle:
        for step in range(start_step, cfg["steps"] + 1):
            hazy, clean, clear = base.materialize_batch(
                prepared["trace"]["batches"][step - 1],
                train_hazy,
                train_clean,
                cfg["patch"],
            )
            hazy, clear = adapt_arrays(hazy, clear, cfg)
            clean = clean.to("cuda", non_blocking=True).contiguous(memory_format=torch.channels_last)
            hint = None
            if group == "D_rgb_hweight":
                hint = estimate_h(prepared, hazy)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if group == "T_rgb_strong":
                    prediction, _ = model.forward_with_features(hazy)
                    pixel = topology.pixel_loss(prediction, clean, cfg["edge_loss_weight"])
                    total = pixel
                    feature = output_loss = None
                    reliable_fraction = None
                    weight_quantiles = None
                elif group == "T_priv_strong":
                    prediction, _ = model.forward_with_features(hazy, hint)
                    pixel = topology.pixel_loss(prediction, clean, cfg["edge_loss_weight"])
                    total = pixel
                    feature = output_loss = None
                    reliable_fraction = None
                    weight_quantiles = None
                else:
                    prediction, student_features = model.forward_with_features(hazy)
                    with torch.no_grad():
                        teacher_prediction, teacher_features = teacher.forward_with_features(hazy)
                    pixel = topology.pixel_loss(prediction, clean, cfg["edge_loss_weight"])
                    weight = make_weight(hint, teacher_features["bottleneck_quarter"].shape[-2:], clear, weighted=(group == "D_rgb_hweight"))
                    projected, teacher_unit = adapter(
                        student_features["bottleneck_quarter"],
                        teacher_features["bottleneck_quarter"],
                    )
                    feature = (weight * (projected - teacher_unit).abs()).mean()

                    full_weight = make_weight(hint, hazy.shape[-2:], clear, weighted=(group == "D_rgb_hweight"))
                    student_error = (prediction.float() - clean.float()).abs().mean(dim=1, keepdim=True)
                    teacher_error = (teacher_prediction.float() - clean.float()).abs().mean(dim=1, keepdim=True)
                    reliable = (teacher_error <= student_error).detach()
                    output_map = (
                        (prediction.float() - teacher_prediction.detach().float()).square() + 1e-6
                    ).sqrt().mean(dim=1, keepdim=True)
                    output_loss = (full_weight * reliable.float() * output_map).mean()
                    reliable_fraction = float(reliable.float().mean().detach())
                    active_weights = weight[~clear].flatten()
                    weight_quantiles = torch.quantile(
                        active_weights,
                        torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=device),
                    ).detach().cpu().tolist() if active_weights.numel() else []
                    total = pixel + lambda_feature * feature + cfg["lambda_out"] * output_loss

            if not torch.isfinite(total):
                raise FloatingPointError(f"{group} non-finite loss at step {step}")
            total.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                optimizer_parameters, cfg["gradient_clip_norm"]
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(f"{group} non-finite gradient at step {step}")
            optimizer.step()
            scheduler.step()
            peak_memory = max(peak_memory, torch.cuda.max_memory_allocated(device))
            row = {
                "step": step,
                "pixel_loss": float(pixel.detach()),
                "feature_loss_unscaled": None if feature is None else float(feature.detach()),
                "weighted_feature_loss": None if feature is None else float((lambda_feature * feature).detach()),
                "output_loss_unscaled": None if output_loss is None else float(output_loss.detach()),
                "weighted_output_loss": None if output_loss is None else float((cfg["lambda_out"] * output_loss).detach()),
                "total_loss": float(total.detach()),
                "gradient_norm_preclip": float(gradient_norm.detach()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "clear_count": int(clear.sum()),
                "H_range": None if hint is None else [float(hint.min()), float(hint.max())],
                "reliable_pixel_fraction": reliable_fraction,
                "feature_weight_quantiles_q05_q25_q50_q75_q95": weight_quantiles,
            }
            log_handle.write(json.dumps(row) + "\n")
            if step % 10 == 0 or step in PROBE_STEPS:
                log_handle.flush()

            if step % 100 == 0 or step in (1, cfg["steps"]):
                elapsed = elapsed_before + time.perf_counter() - started
                print(
                    f"{group} step={step}/{cfg['steps']} loss={row['total_loss']:.6f} "
                    f"pixel={row['pixel_loss']:.6f} lr={row['learning_rate']:.7g} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

            if step % cfg["evaluation_every"] == 0:
                model.eval()
                if adapter is not None:
                    adapter.eval()
                summary = evaluate_and_save(
                    model,
                    group,
                    prepared["cache_meta"],
                    prepared["development_h"],
                    out,
                    step,
                    needs_h=(group == "T_priv_strong"),
                    h_estimator=prepared["h_estimator"],
                )
                model.train()
                if adapter is not None:
                    adapter.train()
                score = eval_score(summary)
                entry = {"step": step, **summary, "development_macro_psnr": score}
                evaluation_history.append(entry)
                save_evaluation_history(group_dir, evaluation_history)
                if score > best_score:
                    best_score = score
                    best_step = step
                    best_bundle = {
                        "group": group,
                        "step": step,
                        "model": clone_state(model),
                        "adapter": None if adapter is None else clone_state(adapter),
                        "model_sha256": hash_state(model.state_dict()),
                        "protocol_sha256": prepared["protocol_hash"],
                        "evaluation": summary,
                    }
                    common.save_checkpoint(group_dir / "best.pth", best_bundle)
                if step == cfg["steps"]:
                    last_bundle = {
                        "group": group,
                        "step": step,
                        "model": clone_state(model),
                        "adapter": None if adapter is None else clone_state(adapter),
                        "model_sha256": hash_state(model.state_dict()),
                        "protocol_sha256": prepared["protocol_hash"],
                        "evaluation": summary,
                    }
                    common.save_checkpoint(group_dir / "last.pth", last_bundle)

            if step % cfg["checkpoint_every"] == 0 or step == cfg["steps"]:
                elapsed = elapsed_before + time.perf_counter() - started
                latest_bundle = {
                    "group": group,
                    "step": step,
                    "model": clone_state(model),
                    "adapter": None if adapter is None else clone_state(adapter),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": common.rng_state(),
                    "elapsed_seconds": elapsed,
                    "best_score": best_score,
                    "best_step": best_step,
                    "lambda_feature": lambda_feature,
                    "evaluation_history": evaluation_history,
                    "protocol_sha256": prepared["protocol_hash"],
                }
                common.save_checkpoint(group_dir / "latest.pth", latest_bundle)
                write_json(
                    group_dir / "progress.json",
                    {
                        "group": group,
                        "step": step,
                        "steps": cfg["steps"],
                        "elapsed_seconds": elapsed,
                        "best_step": best_step,
                        "best_macro_psnr": best_score,
                        "protocol_sha256": prepared["protocol_hash"],
                    },
                )

    elapsed = elapsed_before + time.perf_counter() - started
    best_path = group_dir / "best.pth"
    best_bundle = common.load_own(best_path)
    last_bundle = common.load_own(group_dir / "last.pth")
    complete = {
        "group": group,
        "status": "complete",
        "steps": cfg["steps"],
        "best_step": best_bundle["step"],
        "best_macro_psnr": best_bundle["evaluation"]["development"]["subset_macro"]["group_psnr"],
        "last_macro_psnr": last_bundle["evaluation"]["development"]["subset_macro"]["group_psnr"],
        "seconds": elapsed,
        "peak_memory_bytes": peak_memory,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "lambda_feature": lambda_feature,
        "lambda_out": cfg["lambda_out"] if group in GROUPS else 0.0,
        "protocol_sha256": prepared["protocol_hash"],
        "trace_sha256": prepared["trace"]["stream_sha256"],
        "historical_test_data_read": False,
    }
    write_json(complete_path, complete)
    print(f"{group} complete best_step={complete['best_step']} macro_psnr={complete['best_macro_psnr']:.6f} seconds={elapsed:.1f}", flush=True)
    return complete


def evaluate_baseline_a(prepared):
    cfg, out = prepared["cfg"], prepared["out"]
    summary_path = out / "groups/A_residual_baseline/evaluations/step_08000/summary.json"
    if summary_path.is_file():
        return read_json(summary_path)

    complete = read_json(cfg["existing_a_complete"])
    checkpoint = common.load_own(cfg["existing_a_checkpoint"])
    if checkpoint.get("protocol_sha256") != complete.get("protocol_sha256"):
        raise ValueError("A_residual checkpoint/protocol mismatch")
    model = make_student(prepared["initial"]["student_state"], torch.device("cuda"))
    model.load_state_dict(checkpoint["model"])
    summary = evaluate_and_save(
        model,
        "A_residual_baseline",
        prepared["cache_meta"],
        prepared["development_h"],
        out,
        8000,
        needs_h=False,
    )
    write_json(
        out / "groups/A_residual_baseline/COMPLETE.json",
        {
            "group": "A_residual",
            "source_checkpoint": cfg["existing_a_checkpoint"],
            "source_checkpoint_sha256": hash_file(cfg["existing_a_checkpoint"]),
            "source_macro_psnr_recorded": complete["best_macro_psnr"],
            "re_evaluated_macro_psnr": summary["development"]["subset_macro"]["group_psnr"],
            "protocol_sha256": prepared["protocol_hash"],
            "historical_test_data_read": False,
        },
    )
    return summary


def export_student(prepared):
    cfg, out = prepared["cfg"], prepared["out"]
    group_dir = out / "groups/D_priv_strong"
    results = {}
    for checkpoint_name in ("best", "last"):
        checkpoint_path = group_dir / f"{checkpoint_name}.pth"
        checkpoint = common.load_own(checkpoint_path)
        student = make_student(prepared["initial"]["student_state"], torch.device("cuda"))
        student.load_state_dict(checkpoint["model"])
        student.eval()
        export_dir = group_dir / "exports" / checkpoint_name
        export_dir.mkdir(parents=True, exist_ok=True)
        state_path = export_dir / "rgb_student.pth"
        common.save_checkpoint(
            state_path,
            {
                "model": clone_state(student),
                "model_sha256": hash_state(student.state_dict()),
                "source_checkpoint": str(checkpoint_path),
                "source_step": checkpoint["step"],
                "input": "RGB only, NCHW float32 in [0,1]",
                "historical_test_data_read": False,
            },
        )
        example = torch.rand(1, 3, 256, 256, device="cuda").contiguous()
        with torch.inference_mode():
            eager = student(example)
            traced = torch.jit.trace(student, example, check_trace=True)
            traced = torch.jit.freeze(traced.eval())
            script_prediction = traced(example)
        parity = float((eager - script_prediction).abs().max())
        if not torch.allclose(eager, script_prediction, atol=2e-6, rtol=2e-6):
            raise AssertionError(f"TorchScript parity failure for {checkpoint_name}")
        ts_path = export_dir / "rgb_student.ts"
        traced.save(str(ts_path))
        loaded = torch.jit.load(str(ts_path), map_location="cuda").eval()
        signature = str(loaded.forward.schema)
        param_count = sum(parameter.numel() for parameter in student.parameters())
        if param_count != 934275:
            raise AssertionError(f"Unexpected RGB student parameter count: {param_count}")
        if not example.is_contiguous():
            raise AssertionError("Benchmark input is not NCHW-contiguous")
        for _ in range(50):
            loaded(example)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(200):
            loaded(example)
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000.0 / 200.0
        results[checkpoint_name] = {
            "checkpoint_step": checkpoint["step"],
            "input_signature": signature,
            "input_layout": "NCHW contiguous",
            "parameters": param_count,
            "torchscript_path": str(ts_path),
            "torchscript_sha256": hash_file(ts_path),
            "state_path": str(state_path),
            "state_sha256": hash_state(student.state_dict()),
            "parity_max_abs": parity,
            "latency_ms_batch1_256": latency_ms,
            "warmup_iterations": 50,
            "timed_iterations": 200,
            "input_transfer_included": False,
            "historical_test_data_read": False,
        }
    write_json(group_dir / "exports/export_summary.json", results)
    return results


def make_report(prepared, baseline, group_completions, exports):
    out = prepared["out"]
    metrics = {
        "A_residual": baseline,
    }
    for group in GROUPS:
        group_dir = out / "groups" / group
        complete = read_json(group_dir / "COMPLETE.json")
        best = common.load_own(group_dir / "best.pth")
        last = common.load_own(group_dir / "last.pth")
        metrics[group] = {
            "best": best["evaluation"],
            "last": last["evaluation"],
            "complete": complete,
        }

    baseline_score = metrics["A_residual"]["development"]["subset_macro"]["group_psnr"]
    t_rgb_score = metrics["T_rgb_strong"]["best"]["development"]["subset_macro"]["group_psnr"]
    t_priv_score = metrics["T_priv_strong"]["best"]["development"]["subset_macro"]["group_psnr"]
    d_best = metrics["D_priv_strong"]["best"]["development"]["subset_macro"]
    d_last = metrics["D_priv_strong"]["last"]["development"]["subset_macro"]
    d_region = metrics["D_priv_strong"]["best"]["development_region"]["subset_macro"]
    d_delta = d_best["group_psnr"] - baseline_score
    threshold_pass = d_delta > 0.20 and d_region["high_h_mse"] < 0.008696

    report = {
        "status": "complete",
        "scope": "seed42 development-set screening",
        "metrics": metrics,
        "comparisons_db": {
            "T_rgb_strong_minus_A_residual": t_rgb_score - baseline_score,
            "T_priv_strong_minus_T_rgb_strong": t_priv_score - t_rgb_score,
            "T_priv_strong_minus_A_residual": t_priv_score - baseline_score,
            "D_priv_strong_best_minus_A_residual": d_delta,
            "D_priv_strong_last_minus_A_residual": d_last["group_psnr"] - baseline_score,
            "D_priv_strong_best_minus_T_priv_strong": d_best["group_psnr"] - t_priv_score,
        },
        "release_gate": {
            "required_macro_psnr_gain_over_A_db": 0.20,
            "required_high_H_region_mse_upper_bound": 0.008696,
            "best_gain_db": d_delta,
            "best_high_H_region_mse": d_region["high_h_mse"],
            "passed": threshold_pass,
            "recommendation": "Proceed to multi-seed confirmation" if threshold_pass else "Do not release to multi-seed confirmation yet",
        },
        "exports": exports,
        "training_cost": {
            group: {
                "seconds": group_completions[group]["seconds"],
                "peak_memory_bytes": group_completions[group]["peak_memory_bytes"],
            }
            for group in GROUPS
        },
        "historical_test_pairs": 989,
        "historical_test_data_read": False,
        "interpretation": "All comparisons use the previously exposed 989-pair test set only as a sealed historical record. This report uses the 983-pair development split and is not a confirmation result.",
    }
    write_json(out / "comparison_report.json", report)

    lines = [
        "# Strong-teacher seed42 development screening",
        "",
        "Protocol result type: single-seed development screening. The exposed 989-pair historical test set was not read.",
        "",
        "| Group | Best step | Best macro PSNR | Best macro SSIM | G PSNR | L PSNR | S PSNR | Clear-input MAE | High-H MSE | Low-H MSE | Train sec | Peak VRAM GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [("A_residual", metrics["A_residual"], None)]
    for group in GROUPS:
        rows.append((group, metrics[group]["best"], metrics[group]["complete"]))
    for name, item, complete in rows:
        if name == "A_residual":
            eval_summary = item
            best_step = 8000
            seconds = None
            peak = None
        else:
            eval_summary = item
            best_step = item["step"]
            seconds = complete["seconds"]
            peak = complete["peak_memory_bytes"] / (1024 ** 3)
        dev = eval_summary["development"]
        clear = eval_summary["development_clear_input"]
        region = eval_summary["development_region"]
        macro = dev["subset_macro"]
        g = dev["RSHaze_G"]
        l = dev["RSHaze_L"]
        s = dev["RSHaze_S"]
        lines.append(
            f"| {name} | {best_step} | {macro['group_psnr']:.4f} | {macro['group_ssim']:.5f} | "
            f"{g['group_psnr']:.4f} | {l['group_psnr']:.4f} | {s['group_psnr']:.4f} | "
            f"{clear['subset_macro']['group_mae']:.5f} | {region['subset_macro']['high_h_mse']:.6f} | "
            f"{region['subset_macro']['low_h_mse']:.6f} | "
            f"{'reused' if seconds is None else f'{seconds:.1f}'} | "
            f"{'existing' if peak is None else f'{peak:.2f}'} |"
        )
    lines.extend([
        "",
        "## Paired differences",
        "",
        f"- T_rgb_strong − A_residual: {report['comparisons_db']['T_rgb_strong_minus_A_residual']:+.4f} dB.",
        f"- T_priv_strong − T_rgb_strong: {report['comparisons_db']['T_priv_strong_minus_T_rgb_strong']:+.4f} dB.",
        f"- T_priv_strong − A_residual: {report['comparisons_db']['T_priv_strong_minus_A_residual']:+.4f} dB.",
        f"- D_priv_strong best − A_residual: {report['comparisons_db']['D_priv_strong_best_minus_A_residual']:+.4f} dB.",
        f"- D_priv_strong step 8000 − A_residual: {report['comparisons_db']['D_priv_strong_last_minus_A_residual']:+.4f} dB.",
        f"- D_priv_strong best − T_priv_strong: {report['comparisons_db']['D_priv_strong_best_minus_T_priv_strong']:+.4f} dB.",
        "",
        f"Release gate: {'passed' if threshold_pass else 'not passed'} using the best D_priv_strong checkpoint. Best PSNR gain is {d_delta:+.4f} dB and macro high-H MSE is {d_region['high_h_mse']:.6f}.",
        "",
        "For each trained group, the complete best and step-8000 metrics, per-image rows, per-content-group rows, clear-input MAE, region metrics, training curve, recoverable latest checkpoint, source fingerprints and configuration are stored under the experiment root.",
        "",
    ])
    (out / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def preflight(prepared):
    cfg = prepared["cfg"]
    device = torch.device("cuda")
    trace_batch = prepared["trace"]["batches"][0]
    hazy, clean, clear = materialize(trace_batch, prepared["cache_meta"], cfg)
    hazy, clear = adapt_arrays(hazy, clear, cfg)
    clean = clean.to(device).contiguous(memory_format=torch.channels_last)

    h_before = hash_state(prepared["h_estimator"].state_dict())
    hint = estimate_h(prepared, hazy)
    if not torch.isfinite(hint).all():
        raise AssertionError("H contains non-finite values")

    base48 = make_base48_model(prepared["initial"]["teacher_state"], device).eval()
    privileged = make_privileged_model(prepared["initial"]["teacher_state"], device).eval()
    with torch.no_grad():
        base_output, base_features = base48.forward_with_features(hazy)
        priv_output, priv_features = privileged.forward_with_features(hazy, hint)
    output_parity = float((base_output - priv_output).abs().max())
    feature_parity = max(
        float((base_features[name] - priv_features[name]).abs().max())
        for name in ("encoder_half", "bottleneck_quarter", "decoder_half")
    )
    if output_parity > 1e-6 or feature_parity > 1e-6:
        raise AssertionError("Zero-initialized SFT does not preserve the RGB function")

    spatial_weight = make_weight(hint, (64, 64), clear)
    if clear.any() and not torch.equal(
        spatial_weight[clear], torch.zeros_like(spatial_weight[clear])
    ):
        raise AssertionError("Clear identity auxiliary weights are not zero")
    active = ~clear
    if active.any():
        means = spatial_weight[active].mean(dim=(2, 3))
        if not torch.allclose(means, torch.ones_like(means), atol=1e-6, rtol=1e-6):
            raise AssertionError("H spatial weights are not per-image mean one")

    student = make_student(prepared["initial"]["student_state"], device)
    adapter = make_adapter(prepared["initial"]["adapter_state"], device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction, student_features = student.forward_with_features(hazy)
        with torch.no_grad():
            teacher_prediction, teacher_features = privileged.forward_with_features(hazy, hint)
        pixel = topology.pixel_loss(prediction, clean, cfg["edge_loss_weight"])
        projected, teacher_unit = adapter(
            student_features["bottleneck_quarter"],
            teacher_features["bottleneck_quarter"],
        )
        feature = (
            make_weight(hint, teacher_unit.shape[-2:], clear)
            * (projected - teacher_unit).abs()
        ).mean()
        student_error = (prediction.float() - clean.float()).abs().mean(dim=1, keepdim=True)
        teacher_error = (teacher_prediction.float() - clean.float()).abs().mean(dim=1, keepdim=True)
        reliable = (teacher_error <= student_error).detach()
        output_map = (
            (prediction.float() - teacher_prediction.detach().float()).square() + 1e-6
        ).sqrt().mean(dim=1, keepdim=True)
        output_loss = (
            make_weight(hint, hint.shape[-2:], clear) * reliable.float() * output_map
        ).mean()
        total = pixel + 0.02 * feature + cfg["lambda_out"] * output_loss
    total.backward()
    student_grad = trainable_grad_norm(student.parameters())
    adapter_grad = trainable_grad_norm(adapter.parameters())
    if not torch.isfinite(total) or student_grad <= 0.0 or adapter_grad <= 0.0:
        raise AssertionError("D_priv_strong preflight gradient or loss check failed")
    h_after = hash_state(prepared["h_estimator"].state_dict())
    if h_before != h_after or h_before != cfg["h_state_sha256"]:
        raise AssertionError("Frozen H estimator changed during preflight")

    output = {
        "status": "passed",
        "optimizer_updates": 0,
        "cache_counts": prepared["cache_meta"]["counts"],
        "cache_sha256": prepared["cache_hashes"],
        "trace_stream_sha256": prepared["trace"]["stream_sha256"],
        "H_range": [float(hint.min()), float(hint.max())],
        "H_stop_gradient": hint.grad_fn is None,
        "SFT_zero_initialization_output_max_abs_difference": output_parity,
        "SFT_zero_initialization_feature_max_abs_difference": feature_parity,
        "H_weight_mean_active": float(means.mean()) if active.any() else None,
        "clear_auxiliary_weights_zero": bool(
            not clear.any() or torch.equal(spatial_weight[clear], torch.zeros_like(spatial_weight[clear]))
        ),
        "D_priv_strong_pixel_loss": float(pixel.detach()),
        "D_priv_strong_feature_loss_unscaled": float(feature.detach()),
        "D_priv_strong_output_loss_unscaled": float(output_loss.detach()),
        "D_priv_strong_reliable_pixel_fraction": float(reliable.float().mean()),
        "D_priv_strong_student_gradient_l2": student_grad,
        "D_priv_strong_projection_gradient_l2": adapter_grad,
        "H_state_sha256_before": h_before,
        "H_state_sha256_after": h_after,
        "student_parameters": sum(parameter.numel() for parameter in student.parameters()),
        "historical_test_data_read": False,
    }
    write_json(prepared["out"] / "preflight.json", output)
    return output


def run_all(prepared):
    report_file = prepared["out"] / "comparison_report.json"
    if report_file.is_file():
        existing = read_json(report_file)
        if existing.get("status") == "complete":
            print("Experiment report already complete for this protocol", flush=True)
            return existing

    preflight_file = prepared["out"] / "preflight.json"
    if not preflight_file.is_file():
        result = preflight(prepared)
        print(f"Preflight passed H_range={result['H_range']} SFT_parity={result['SFT_zero_initialization_output_max_abs_difference']}", flush=True)
    elif read_json(preflight_file).get("status") != "passed":
        raise ValueError("Existing preflight result is not passed")

    baseline = evaluate_baseline_a(prepared)
    print(
        "A_residual re-evaluated macro PSNR="
        f"{baseline['development']['subset_macro']['group_psnr']:.6f}",
        flush=True,
    )

    completions = {}
    for group in GROUPS:
        completions[group] = train_group(prepared, group)
    exports = export_student(prepared)
    return make_report(prepared, baseline, completions, exports)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--mode", choices=("preflight", "run"), default="preflight")
    args = parser.parse_args()
    cfg = read_json(args.config)
    prepared = initialize(cfg, args.config)
    if args.mode == "preflight":
        print(json.dumps(preflight(prepared), indent=2), flush=True)
    else:
        run_all(prepared)



def attribution_preflight(prepared):
    cfg = prepared["cfg"]
    device = torch.device("cuda")
    batch = prepared["trace"]["batches"][0]
    hazy, clean, clear = materialize(batch, prepared["cache_meta"], cfg)
    hazy, clear = adapt_arrays(hazy, clear, cfg)
    clean = clean.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)

    teacher_checkpoint = Path(cfg["rgb_teacher_checkpoint"])
    if hash_file(teacher_checkpoint) != cfg["rgb_teacher_sha256"]:
        raise ValueError("Frozen T_rgb_strong checkpoint SHA256 mismatch")
    teacher_bundle = common.load_own(teacher_checkpoint, device=device)
    if teacher_bundle.get("group") != "T_rgb_strong" or teacher_bundle.get("step") != 8000:
        raise ValueError("Expected the completed T_rgb_strong step-8000 checkpoint")
    teacher = make_base48_model(prepared["initial"]["teacher_state"], device)
    teacher.load_state_dict(teacher_bundle["model"])
    teacher.eval().requires_grad_(False)
    teacher_before = hash_state(teacher.state_dict())
    h_before = hash_state(prepared["h_estimator"].state_dict())

    group_checks = {}
    for group in GROUPS:
        student, adapter = initialize_group_model(group, prepared["initial"], device)
        student.train()
        adapter.train()
        hint = estimate_h(prepared, hazy) if group == "D_rgb_hweight" else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction, student_features = student.forward_with_features(hazy)
            with torch.no_grad():
                teacher_prediction, teacher_features = teacher.forward_with_features(hazy)
            pixel = topology.pixel_loss(prediction, clean, cfg["edge_loss_weight"])
            feature_weight = make_weight(
                hint,
                teacher_features["bottleneck_quarter"].shape[-2:],
                clear,
                weighted=(group == "D_rgb_hweight"),
            )
            projected, teacher_unit = adapter(
                student_features["bottleneck_quarter"],
                teacher_features["bottleneck_quarter"],
            )
            feature = (feature_weight * (projected - teacher_unit).abs()).mean()
            output_weight = make_weight(
                hint,
                hint.shape[-2:] if hint is not None else hazy.shape[-2:],
                clear,
                weighted=(group == "D_rgb_hweight"),
            )
            student_error = (prediction.float() - clean.float()).abs().mean(dim=1, keepdim=True)
            teacher_error = (teacher_prediction.float() - clean.float()).abs().mean(dim=1, keepdim=True)
            reliable = (teacher_error <= student_error).detach()
            output_map = ((prediction.float() - teacher_prediction.detach().float()).square() + 1e-6).sqrt().mean(dim=1, keepdim=True)
            output = (output_weight * reliable.float() * output_map).mean()
            total = pixel + cfg["lambda_feature"] * feature + cfg["lambda_out"] * output
        total.backward()

        active = ~clear
        active_means = feature_weight[active].mean(dim=(2, 3)) if active.any() else torch.empty(0, device=device)
        if active_means.numel() and not torch.allclose(active_means, torch.ones_like(active_means), atol=1e-6, rtol=1e-6):
            raise AssertionError(f"{group} active spatial weights do not have per-image mean one")
        if clear.any() and torch.count_nonzero(feature_weight[clear]).item():
            raise AssertionError(f"{group} clear identity feature weights are not zero")
        if clear.any() and torch.count_nonzero(output_weight[clear]).item():
            raise AssertionError(f"{group} clear identity output weights are not zero")
        student_grad = trainable_grad_norm(student.parameters())
        adapter_grad = trainable_grad_norm(adapter.parameters())
        if not torch.isfinite(total) or student_grad <= 0 or adapter_grad <= 0:
            raise AssertionError(f"{group} smoke gradient check failed")
        group_checks[group] = {
            "pixel_loss": float(pixel.detach()),
            "feature_loss_unscaled": float(feature.detach()),
            "output_loss_unscaled": float(output.detach()),
            "student_gradient_l2": student_grad,
            "projection_gradient_l2": adapter_grad,
            "clear_count": int(clear.sum()),
            "active_spatial_weight_mean": float(active_means.mean()) if active_means.numel() else None,
            "active_spatial_weight_min": float(feature_weight[active].min()) if active.any() else None,
            "active_spatial_weight_max": float(feature_weight[active].max()) if active.any() else None,
            "uses_H_for_training_weight": group == "D_rgb_hweight",
            "H_range": None if hint is None else [float(hint.min()), float(hint.max())],
            "reliable_pixel_fraction": float(reliable.float().mean()),
        }
        del student, adapter, hint, prediction, student_features, teacher_prediction, teacher_features
        torch.cuda.empty_cache()

    teacher_after = hash_state(teacher.state_dict())
    h_after = hash_state(prepared["h_estimator"].state_dict())
    if teacher_before != teacher_after or teacher_before != teacher_bundle["model_sha256"]:
        raise AssertionError("Frozen T_rgb_strong changed during the preflight")
    if h_before != h_after or h_before != cfg["h_state_sha256"]:
        raise AssertionError("Frozen H estimator changed during the preflight")
    output = {
        "status": "passed",
        "optimizer_updates": 0,
        "groups": group_checks,
        "student_initial_sha256": prepared["initial"]["hashes"]["base24_rgb_student"],
        "adapter_initial_sha256": prepared["initial"]["hashes"]["bottleneck_adapter"],
        "teacher_checkpoint_sha256": cfg["rgb_teacher_sha256"],
        "teacher_state_sha256": teacher_after,
        "H_state_sha256": h_after,
        "cache_counts": prepared["cache_meta"]["counts"],
        "cache_sha256": prepared["cache_hashes"],
        "trace_stream_sha256": prepared["trace"]["stream_sha256"],
        "historical_test_data_read": False,
    }
    write_json(prepared["out"] / "preflight.json", output)
    return output


def attribution_report(prepared, baseline):
    cfg, out = prepared["cfg"], prepared["out"]
    prior = read_json(cfg["strong_teacher_report"])
    metrics = {"A_residual": baseline}
    for name in ("T_rgb_strong", "T_priv_strong", "D_priv_strong"):
        metrics[name] = prior["metrics"][name]
    completions = {}
    for group in GROUPS:
        group_dir = out / "groups" / group
        best = common.load_own(group_dir / "best.pth")
        last = common.load_own(group_dir / "last.pth")
        complete = read_json(group_dir / "COMPLETE.json")
        metrics[group] = {
            "best": best["evaluation"],
            "last": last["evaluation"],
            "complete": complete,
        }
        completions[group] = complete

    def macro(summary, metric="group_psnr"):
        return float(summary["development"]["subset_macro"][metric])

    strong = metrics["D_rgb_strong"]
    hweighted = metrics["D_rgb_hweight"]
    strong_best, strong_last = strong["best"], strong["last"]
    h_best, h_last = hweighted["best"], hweighted["last"]
    h_effect_best = macro(h_best) - macro(strong_best)
    h_effect_last = macro(h_last) - macro(strong_last)
    subset_effects = {
        subset: float(h_best["development"][subset]["group_psnr"] - strong_best["development"][subset]["group_psnr"])
        for subset in ("RSHaze_G", "RSHaze_L", "RSHaze_S")
    }
    clear_mae_strong = float(strong_best["development_clear_input"]["subset_macro"]["group_mae"])
    clear_mae_h = float(h_best["development_clear_input"]["subset_macro"]["group_mae"])
    consistent = h_effect_best > 0 and h_effect_last > 0 and all(value > 0 for value in subset_effects.values())
    recommendation = (
        "D_rgb_hweight is the candidate to take into 3-seed confirmation because H weighting beats its same-teacher uniform control at best and step 8000, with positive best-checkpoint changes on G/L/S."
        if consistent
        else "The seed-42 screen does not show a consistent H-weighting gain over the same-teacher uniform control across best, step 8000, and all G/L/S subsets. Do not treat this run as confirmation of an independent H benefit."
    )
    report = {
        "status": "complete",
        "scope": "seed42 development-set attribution screen",
        "metrics": metrics,
        "comparisons_db": {
            "D_rgb_hweight_minus_D_rgb_strong_best": h_effect_best,
            "D_rgb_hweight_minus_D_rgb_strong_step8000": h_effect_last,
            "D_priv_strong_minus_D_rgb_strong_best": macro(metrics["D_priv_strong"]["best"]) - macro(strong_best),
            "D_priv_strong_minus_D_rgb_hweight_best": macro(metrics["D_priv_strong"]["best"]) - macro(h_best),
            "D_rgb_strong_minus_A_residual_best": macro(strong_best) - macro(baseline),
            "D_rgb_hweight_minus_A_residual_best": macro(h_best) - macro(baseline),
        },
        "D_rgb_hweight_minus_D_rgb_strong_best_by_subset_db": subset_effects,
        "clear_input_mae": {
            "D_rgb_strong_best": clear_mae_strong,
            "D_rgb_hweight_best": clear_mae_h,
            "D_rgb_hweight_minus_D_rgb_strong": clear_mae_h - clear_mae_strong,
        },
        "training_cost": {
            group: {
                "seconds": completions[group]["seconds"],
                "peak_memory_bytes": completions[group]["peak_memory_bytes"],
            }
            for group in GROUPS
        },
        "selection": "best development content-group macro PSNR, with fixed step-8000 metrics also reported",
        "protocol_sha256": prepared["protocol_hash"],
        "teacher_checkpoint_sha256": cfg["rgb_teacher_sha256"],
        "H_checkpoint_sha256": cfg["h_sha256"],
        "cache_sha256": prepared["cache_hashes"],
        "training_trace_stream_sha256": prepared["trace"]["stream_sha256"],
        "historical_test_pairs": 989,
        "historical_test_data_read": False,
        "recommendation_for_three_seed_confirmation": recommendation,
    }
    write_json(out / "comparison_report.json", report)

    def score(summary, subset, metric):
        item = summary["development"][subset]
        return float(item.get("group_" + metric, item.get(metric)))

    def row(name, summary, complete, step_label):
        macro_summary = summary["development"]["subset_macro"]
        clear = summary["development_clear_input"]["subset_macro"]
        region = summary["development_region"]["subset_macro"]
        subset_values = [
            score(summary, key, "psnr")
            for key in ("RSHaze_G", "RSHaze_L", "RSHaze_S")
        ]
        return (
            f"| {name} | {step_label} | {macro_summary['group_psnr']:.4f} | "
            f"{macro_summary['group_ssim']:.5f} | "
            f"{subset_values[0]:.4f} / {subset_values[1]:.4f} / {subset_values[2]:.4f} | "
            f"{clear['group_mae']:.5f} | {region['high_h_mse']:.6f} / {region['low_h_mse']:.6f} | "
            f"{complete.get('seconds', 0) / 60.0:.1f} | {complete.get('peak_memory_bytes', 0) / 1024**3:.2f} |"
        )

    rows = [
        "| Group | Checkpoint | Macro PSNR | Macro SSIM | G / L / S PSNR | Clear-input MAE | High / low H MSE | Train min | Peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows.append(row("A_residual", baseline, read_json(cfg["existing_a_complete"]), "8000"))
    for name in ("T_rgb_strong", "T_priv_strong", "D_priv_strong"):
        item = metrics[name]
        rows.append(row(name, item["best"], item["complete"], str(item["complete"].get("best_step", "best"))))
    for name in GROUPS:
        item = metrics[name]
        rows.append(row(name, item["best"], item["complete"], f"best {item['complete']['best_step']}"))
        rows.append(row(name, item["last"], item["complete"], "8000"))

    md = [
        "# Strong-teacher H attribution, seed 42",
        "",
        "This is a development-set screening result. The historical 989-pair test split was not read.",
        "",
        "## Matched comparison",
        "",
        *rows,
        "",
        "## H-weighting attribution",
        "",
        f"- Best checkpoint D_rgb_hweight − D_rgb_strong: {h_effect_best:+.4f} dB.",
        f"- Step 8000 D_rgb_hweight − D_rgb_strong: {h_effect_last:+.4f} dB.",
        f"- Best-checkpoint G/L/S changes: {subset_effects['RSHaze_G']:+.4f} / {subset_effects['RSHaze_L']:+.4f} / {subset_effects['RSHaze_S']:+.4f} dB.",
        f"- Clear-input MAE change: {clear_mae_h - clear_mae_strong:+.6f}.",
        "",
        "## Privileged-teacher comparison",
        "",
        f"- D_priv_strong − D_rgb_strong at best: {report['comparisons_db']['D_priv_strong_minus_D_rgb_strong_best']:+.4f} dB.",
        f"- D_priv_strong − D_rgb_hweight at best: {report['comparisons_db']['D_priv_strong_minus_D_rgb_hweight_best']:+.4f} dB.",
        "",
        "## Decision",
        "",
        recommendation,
        "",
        "The H effect is isolated by D_rgb_hweight versus D_rgb_strong. Both use the same frozen RGB teacher, student and projection initializations, sample and augmentation trace, optimizer, update budget, loss coefficients, reliability rule, and clear-identity auxiliary masking. Only the spatial weights on feature and output distillation differ.",
        "",
        f"Training protocol SHA256: {prepared['protocol_hash']}",
        f"Frozen RGB teacher SHA256: {cfg['rgb_teacher_sha256']}",
        f"Frozen H estimator SHA256: {cfg['h_sha256']}",
        "",
    ]
    (out / "comparison_report.md").write_text("\n".join(md), encoding="utf-8")
    return report


def preflight(prepared):
    return attribution_preflight(prepared)


def run_all(prepared):
    report_path = prepared["out"] / "comparison_report.json"
    if report_path.is_file():
        existing = read_json(report_path)
        if existing.get("status") == "complete" and existing.get("protocol_sha256") == prepared["protocol_hash"]:
            return existing
    preflight_result = preflight(prepared)
    if preflight_result.get("status") != "passed":
        raise ValueError("Attribution preflight did not pass")
    baseline = evaluate_baseline_a(prepared)
    for group in GROUPS:
        train_group(prepared, group)
    return attribution_report(prepared, baseline)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "scripts/haze_distill/config_strong_attribution_seed42.json")
    parser.add_argument("--mode", choices=("preflight", "run"), default="preflight")
    args = parser.parse_args()
    cfg = read_json(args.config)
    prepared = initialize(cfg, args.config)
    if args.mode == "preflight":
        print(json.dumps(preflight(prepared), indent=2), flush=True)
    else:
        print(json.dumps(run_all(prepared), indent=2), flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        output = Path("/root/gpufree-share/experiments/haze-distill-strong-attribution-seed42")
        output.mkdir(parents=True, exist_ok=True)
        failures_path = output / "failures.jsonl"
        with failures_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "error": repr(error),
                "traceback": traceback.format_exc(),
            }) + "\n")
        raise
