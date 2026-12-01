"""Matched A-D RGB-student feature-imitation experiment for seed 42."""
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
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.dehazing.common import (
    charbonnier,
    digest,
    load_own,
    metric_rows,
    read,
    restore_rng,
    rng_state,
    save_checkpoint,
    seed_all,
    write,
)
from scripts.dehazing.train import edge_loss
from scripts.haze_distill.data import (
    SUBSETS,
    apply_spatial_transform,
    audit_train_dev_paths,
    group_records,
    read_rgb,
    read_train_dev_manifest,
)
from src.models.dehazing.clean_teacher import CleanImageAutoencoder
from src.models.dehazing.compact import build_model
from src.models.dehazing.haze_distill import (
    HWeightedFeatureImitationLoss,
    compute_normalized_spatial_weight,
)
from src.models.haze_density.fast_candidates import FastCandidates
from src.models.haze_density.joint_correction import JointCorrection
from src.models.haze_density.learned_correction import observed_context

METHODS = ("A", "B", "C", "D")
METHOD_NAMES = {
    "A": "RGB uniform reconstruction",
    "B": "uniform clean-teacher feature imitation",
    "C": "normalized matched grayscale-difference control",
    "D": "normalized three-prior H weighting",
}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def state_hash(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def state_hash_dict(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode("utf-8"))
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def ensure_inside(path, root):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Path escapes persistent root: {resolved}")
    return resolved


def write_csv(path, rows):
    path = Path(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def source_paths():
    paths = [
        Path(__file__).resolve(),
        ROOT / "scripts/haze_distill/config_abcd_seed42.json",
        ROOT / "scripts/haze_distill/data.py",
        ROOT / "scripts/dehazing/common.py",
        ROOT / "scripts/dehazing/train.py",
        ROOT / "src/models/dehazing/compact.py",
        ROOT / "src/models/dehazing/clean_teacher.py",
        ROOT / "src/models/dehazing/haze_distill.py",
        ROOT / "src/models/haze_density/fast_candidates.py",
        ROOT / "src/models/haze_density/joint_correction.py",
        ROOT / "src/models/haze_density/learned_correction.py",
    ]
    return [path for path in paths if path.is_file()]


def source_fingerprints():
    return {str(path.relative_to(ROOT)): digest(path) for path in source_paths()}


class FrozenSharedHEstimator(torch.nn.Module):
    def __init__(self, bundle):
        super().__init__()
        self.extractor = FastCandidates(bundle["calibration"])
        self.corrector = JointCorrection([0.9, 0.05, 0.05], dynamic=True)
        self.corrector.load_state_dict(bundle["network"])
        self.requires_grad_(False)
        self.eval()

    def forward(self, hazy_rgb):
        with torch.no_grad():
            features, _ = self.extractor(hazy_rgb.float())
            features = torch.cat(
                (features, observed_context(hazy_rgb.float())), dim=1
            )
            hint, _ = self.corrector(features)
        return hint.detach()


def verify_frozen_weights(cfg):
    h_path = Path(cfg["h_estimator_checkpoint"]).resolve()
    teacher_path = Path(cfg["clean_teacher_checkpoint"]).resolve()
    if digest(h_path) != cfg["expected_h_sha256"]:
        raise ValueError("Frozen H estimator hash does not match the recorded value")
    if digest(teacher_path) != cfg["expected_teacher_sha256"]:
        raise ValueError("Frozen clean teacher hash does not match the recorded value")
    if not Path(cfg["h_estimator_complete"]).is_file():
        raise FileNotFoundError(cfg["h_estimator_complete"])
    if not Path(cfg["clean_teacher_complete"]).is_file():
        raise FileNotFoundError(cfg["clean_teacher_complete"])
    return {
        "h_estimator": str(h_path),
        "h_estimator_sha256": digest(h_path),
        "clean_teacher": str(teacher_path),
        "clean_teacher_sha256": digest(teacher_path),
    }


def prepare_array_cache(cfg, manifest):
    cache = ensure_inside(
        Path(cfg["cache_dir"]) / "abcd_dataset_cache", cfg.get("cache_persistent_root", cfg["persistent_root"])
    )
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(cfg["train_dev_manifest"]).resolve()
    source_hash = digest(manifest_path)
    marker = cache / "COMPLETE.json"
    if marker.is_file():
        saved = read(marker)
        if saved.get("manifest_sha256") == source_hash:
            return saved
        raise FileExistsError("Dataset cache exists for a different manifest")
    arrays = {}
    metadata = {}
    for split in ("train", "development"):
        rows = manifest[split]
        first = read_rgb(rows[0]["hazy"])
        if first.ndim != 3 or first.shape[2] != 3:
            raise ValueError("Expected RGB images")
        shape = (len(rows), *first.shape)
        hazy_path = cache / f"{split}_hazy.npy"
        clean_path = cache / f"{split}_clean.npy"
        hazy = np.lib.format.open_memmap(
            hazy_path, mode="w+", dtype=np.uint8, shape=shape
        )
        clean = np.lib.format.open_memmap(
            clean_path, mode="w+", dtype=np.uint8, shape=shape
        )
        for index, row in enumerate(rows):
            h = read_rgb(row["hazy"])
            c = read_rgb(row["clean"])
            if h.shape != first.shape or c.shape != first.shape:
                raise ValueError(f"Shape mismatch in {split} record {row['id']}")
            hazy[index] = h
            clean[index] = c
        hazy.flush()
        clean.flush()
        del hazy, clean
        arrays[split] = {
            "hazy": str(hazy_path),
            "clean": str(clean_path),
            "shape": list(shape),
        }
        metadata[split] = [
            {
                "id": row["id"],
                "subset": row["subset"],
                "group_id": row["group_id"],
                "clean": row["clean"],
                "hazy": row["hazy"],
            }
            for row in rows
        ]
    result = {
        "manifest_sha256": source_hash,
        "arrays": arrays,
        "metadata": metadata,
        "historical_test_data_read": False,
        "counts": {split: len(manifest[split]) for split in ("train", "development")},
    }
    write(cache / "metadata.json", result)
    write(marker, result)
    return result


def make_memmaps(cache_meta, split):
    spec = cache_meta["arrays"][split]
    shape = tuple(spec["shape"])
    hazy = np.load(spec["hazy"], mmap_mode="r")
    clean = np.load(spec["clean"], mmap_mode="r")
    if tuple(hazy.shape) != shape or tuple(clean.shape) != shape:
        raise ValueError(f"Cached array shape mismatch for {split}")
    return hazy, clean


def prepare_training_trace(cfg, manifest, cache_meta, out):
    trace_path = out / "training_trace.json"
    expected = {
        "seed": cfg["seed"],
        "data_seed": cfg["seed"] + cfg["data_seed_offset"],
        "steps": cfg["steps"],
        "batch_size": cfg["batch_size"],
        "patch": cfg["patch"],
        "clear_fraction": cfg["clear_fraction"],
        "manifest_sha256": cache_meta["manifest_sha256"],
        "protocol": "grouped_pair_batch compatible, step=1..steps",
    }
    if trace_path.is_file():
        saved = read(trace_path)
        if saved.get("spec") != expected:
            raise ValueError("Existing training trace does not match this protocol")
        return saved
    train_rows = manifest["train"]
    train_meta = cache_meta["metadata"]["train"]
    id_to_index = {row["id"]: index for index, row in enumerate(train_meta)}
    groups = group_records(train_rows)
    rng = np.random.default_rng(cfg["seed"] + cfg["data_seed_offset"])
    shape = tuple(cache_meta["arrays"]["train"]["shape"])
    height, width = shape[1:3]
    batches = []
    stream = hashlib.sha256()
    for step in range(1, cfg["steps"] + 1):
        batch = []
        for slot in range(cfg["batch_size"]):
            subset = SUBSETS[(step * cfg["batch_size"] + slot) % len(SUBSETS)]
            group_ids = tuple(groups[subset])
            group_id = group_ids[int(rng.integers(0, len(group_ids)))]
            candidates = groups[subset][group_id]
            row = candidates[int(rng.integers(0, len(candidates)))]
            clear_input = bool(rng.random() < cfg["clear_fraction"])
            top = int(rng.integers(0, height - cfg["patch"] + 1))
            left = int(rng.integers(0, width - cfg["patch"] + 1))
            rotation = int(rng.integers(0, 4))
            horizontal_flip = bool(rng.random() < 0.5)
            item = {
                "id": row["id"],
                "record_index": id_to_index[row["id"]],
                "group_id": row["group_id"],
                "subset": subset,
                "top": top,
                "left": left,
                "rotation": rotation,
                "horizontal_flip": horizontal_flip,
                "clear_input": clear_input,
            }
            batch.append(item)
        batches.append(batch)
        stream.update(canonical(batch).encode("utf-8"))
    result = {"spec": expected, "stream_sha256": stream.hexdigest(), "batches": batches}
    write(trace_path, result)
    return result


def materialize_batch(trace_batch, hazy_store, clean_store, patch):
    hazy_batch = []
    clean_batch = []
    clear_flags = []
    for item in trace_batch:
        index = item["record_index"]
        hazy = hazy_store[index]
        clean = clean_store[index]
        hazy, clean = apply_spatial_transform(
            (hazy, clean),
            item["top"],
            item["left"],
            patch,
            item["rotation"],
            item["horizontal_flip"],
        )
        if item["clear_input"]:
            hazy = clean.copy()
        hazy_batch.append(hazy)
        clean_batch.append(clean)
        clear_flags.append(item["clear_input"])
    hazy = torch.from_numpy(np.stack(hazy_batch).astype(np.float32) / 255.0)
    clean = torch.from_numpy(np.stack(clean_batch).astype(np.float32) / 255.0)
    return (
        hazy.permute(0, 3, 1, 2).contiguous(),
        clean.permute(0, 3, 1, 2).contiguous(),
        torch.tensor(clear_flags, dtype=torch.bool),
    )


def fixed_development_arrays(cache_meta):
    hazy, clean = make_memmaps(cache_meta, "development")
    metadata = cache_meta["metadata"]["development"]
    return hazy, clean, metadata


def gray_difference(hazy, clean):
    gray_hazy = (
        0.299 * hazy[:, 0:1] + 0.587 * hazy[:, 1:2] + 0.114 * hazy[:, 2:3]
    )
    gray_clean = (
        0.299 * clean[:, 0:1] + 0.587 * clean[:, 1:2] + 0.114 * clean[:, 2:3]
    )
    return (gray_hazy - gray_clean).abs().clamp(0.0, 1.0).detach()


def aggregate_rows(rows):
    result = {}
    for subset in (*SUBSETS, "all_image_weighted"):
        values = rows if subset == "all_image_weighted" else [
            row for row in rows if row["subset"] == subset
        ]
        groups = {}
        for row in values:
            groups.setdefault(row["group_id"], []).append(row)
        if not values:
            raise ValueError(f"No rows for {subset}")
        result[subset] = {
            "images": len(values),
            "content_groups": len(groups),
        }
        for metric in ("psnr", "ssim", "mae"):
            result[subset][metric] = float(np.mean([row[metric] for row in values]))
            result[subset]["group_" + metric] = float(np.mean([
                np.mean([row[metric] for row in group])
                for group in groups.values()
            ]))
    result["subset_macro"] = {
        key: float(np.mean([result[subset][key] for subset in SUBSETS]))
        for key in (
            "psnr", "ssim", "mae", "group_psnr", "group_ssim", "group_mae"
        )
    }
    return result


def aggregate_region_rows(rows, keys=("high_h_mse", "low_h_mse")):
    result = {}
    for subset in (*SUBSETS, "all_image_weighted"):
        values = rows if subset == "all_image_weighted" else [
            row for row in rows if row["subset"] == subset
        ]
        groups = {}
        for row in values:
            groups.setdefault(row["group_id"], []).append(row)
        result[subset] = {
            key: float(np.mean([
                np.mean([row[key] for row in group]) for group in groups.values()
            ]))
            for key in keys
        }
        result[subset]["images"] = len(values)
        result[subset]["content_groups"] = len(groups)
    result["subset_macro"] = {
        key: float(np.mean([result[subset][key] for subset in SUBSETS]))
        for key in keys
    }
    return result


def region_rows_from_batch(prediction, target, haze_hint, metadata):
    residual = (prediction.float().clamp(0.0, 1.0) - target.float()).square().mean(
        dim=1, keepdim=True
    )
    height, width = residual.shape[-2:]
    if height % 16 or width % 16:
        raise ValueError("Region evaluation expects dimensions divisible by 16")
    pooled_hint = torch.nn.functional.avg_pool2d(haze_hint.float(), 16, 16)
    pooled_error = torch.nn.functional.avg_pool2d(residual, 16, 16)
    rows = []
    for index, meta in enumerate(metadata):
        hint = pooled_hint[index, 0]
        error = pooled_error[index, 0]
        q25, q75 = torch.quantile(
            hint.flatten(), torch.tensor([0.25, 0.75], device=hint.device)
        )
        high = error[hint >= q75]
        low = error[hint <= q25]
        rows.append({
            "id": meta["id"],
            "subset": meta["subset"],
            "group_id": meta["group_id"],
            "high_h_mse": float(high.mean().detach().cpu()),
            "low_h_mse": float(low.mean().detach().cpu()),
            "h_q25": float(q25.detach().cpu()),
            "h_q75": float(q75.detach().cpu()),
        })
    return rows


def evaluate_model(model, dev_hazy, dev_clean, dev_meta, dev_hints, device):
    model.eval()
    metric_rows_out = []
    region_rows_out = []
    with torch.inference_mode():
        for start in range(0, len(dev_meta), 4):
            stop = min(start + 4, len(dev_meta))
            x = torch.from_numpy(np.asarray(dev_hazy[start:stop])).to(device)
            y = torch.from_numpy(np.asarray(dev_clean[start:stop])).to(device)
            x = (x.float() / 255.0).permute(0, 3, 1, 2).contiguous(
                memory_format=torch.channels_last
            )
            y = (y.float() / 255.0).permute(0, 3, 1, 2).contiguous()
            prediction = model(x).float()
            psnr, ssim, mae = metric_rows(prediction, y)
            for index in range(stop - start):
                meta = dev_meta[start + index]
                metric_rows_out.append({
                    "id": meta["id"],
                    "subset": meta["subset"],
                    "group_id": meta["group_id"],
                    "psnr": float(psnr[index]),
                    "ssim": float(ssim[index]),
                    "mae": float(mae[index]),
                })
            hint = torch.from_numpy(
                np.asarray(dev_hints[start:stop])
            ).to(device)
            region_rows_out.extend(
                region_rows_from_batch(
                    prediction, y, hint, dev_meta[start:stop]
                )
            )
    model.train()
    return metric_rows_out, region_rows_out


def evaluate_clear_input(model, dev_clean, dev_meta, device):
    model.eval()
    rows = []
    with torch.inference_mode():
        for start in range(0, len(dev_meta), 4):
            stop = min(start + 4, len(dev_meta))
            y = torch.from_numpy(np.asarray(dev_clean[start:stop])).to(device)
            y = (y.float() / 255.0).permute(0, 3, 1, 2).contiguous(
                memory_format=torch.channels_last
            )
            prediction = model(y).float()
            psnr, ssim, mae = metric_rows(prediction, y)
            for index in range(stop - start):
                meta = dev_meta[start + index]
                rows.append({
                    "id": meta["id"],
                    "subset": meta["subset"],
                    "group_id": meta["group_id"],
                    "psnr": float(psnr[index]),
                    "ssim": float(ssim[index]),
                    "mae": float(mae[index]),
                })
    model.train()
    return rows


def copy_snapshot(out, source_map):
    snapshot = out / "source_snapshot"
    for source, relative in source_map:
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def build_context(cfg, cache_meta, out, weight_info):
    device = torch.device("cuda")
    h_bundle = load_own(cfg["h_estimator_checkpoint"])
    h_estimator = FrozenSharedHEstimator(h_bundle).to(device).eval()
    h_estimator.requires_grad_(False)
    teacher_bundle = load_own(cfg["clean_teacher_checkpoint"])
    teacher = CleanImageAutoencoder(base=cfg["base"]).to(device)
    teacher.load_state_dict(teacher_bundle["model"])
    teacher.eval().requires_grad_(False)
    if state_hash(teacher) != teacher_bundle["frozen_state_sha256"]:
        raise ValueError("Clean teacher state hash does not match frozen bundle")
    probe = torch.zeros(
        cfg["batch_size"], 3, cfg["patch"], cfg["patch"], device=device
    ).contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        student_probe = build_model(
            cfg["base"], False, cfg["seed"] + cfg["model_seed_offset"]
        ).to(device)
        _, student_features = student_probe.forward_with_features(probe)
        _, teacher_features = teacher.forward_with_features(probe)
    layers = tuple(cfg["feature_layers"])
    student_channels = {name: student_features[name].shape[1] for name in layers}
    teacher_channels = {name: teacher_features[name].shape[1] for name in layers}
    with torch.random.fork_rng(devices=[device.index or 0]):
        torch.manual_seed(cfg["seed"] + cfg["projection_seed_offset"])
        projections = HWeightedFeatureImitationLoss(
            student_channels,
            layers,
            alpha=cfg["h_alpha"],
            teacher_channels=teacher_channels,
        ).to(device)
    initial_student = {
        name: value.detach().cpu().clone()
        for name, value in student_probe.state_dict().items()
    }
    initial_projection = {
        name: value.detach().cpu().clone()
        for name, value in projections.state_dict().items()
    }
    context = {
        "h_estimator": h_estimator,
        "teacher": teacher,
        "student_initial": initial_student,
        "projection_initial": initial_projection,
        "student_initial_sha256": state_hash_dict(initial_student),
        "projection_initial_sha256": state_hash_dict(initial_projection),
        "student_channels": student_channels,
        "teacher_channels": teacher_channels,
        "weight_info": weight_info,
    }
    initial_dir = out / "initialization"
    initial_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(initial_dir / "student_initial.pth", {
        "model": initial_student,
        "sha256": context["student_initial_sha256"],
        "seed": cfg["seed"] + cfg["model_seed_offset"],
    })
    save_checkpoint(initial_dir / "projection_initial.pth", {
        "model": initial_projection,
        "sha256": context["projection_initial_sha256"],
        "seed": cfg["seed"] + cfg["projection_seed_offset"],
        "layers": list(layers),
    })
    return context


def make_student(cfg, context, device):
    student = build_model(
        cfg["base"], False, cfg["seed"] + cfg["model_seed_offset"]
    ).to(device)
    student.load_state_dict(context["student_initial"])
    return student.to(memory_format=torch.channels_last)


def make_projection(cfg, context, device):
    projection = HWeightedFeatureImitationLoss(
        context["student_channels"],
        tuple(cfg["feature_layers"]),
        alpha=cfg["h_alpha"],
        teacher_channels=context["teacher_channels"],
    ).to(device)
    projection.load_state_dict(context["projection_initial"])
    return projection


def prompt_for(method, hazy, clean, h_estimator):
    if method == "B":
        return torch.zeros(
            hazy.shape[0], 1, hazy.shape[-2], hazy.shape[-1],
            device=hazy.device, dtype=hazy.dtype
        )
    if method == "C":
        return gray_difference(hazy, clean)
    if method == "D":
        return h_estimator(hazy)
    return None


def train_group(cfg, method, cache_meta, trace, context, out):
    folder = out / "groups" / method
    folder.mkdir(parents=True, exist_ok=True)
    complete_path = folder / "COMPLETE.json"
    if complete_path.is_file():
        return read(complete_path)
    device = torch.device("cuda")
    train_hazy, train_clean = make_memmaps(cache_meta, "train")
    dev_hazy, dev_clean, dev_meta = fixed_development_arrays(cache_meta)
    dev_hints = np.load(out / "evaluation" / "development_H.npy", mmap_mode="r")
    student = make_student(cfg, context, device)
    projection = make_projection(cfg, context, device) if method in ("B", "C", "D") else None
    parameters = list(student.parameters())
    if projection is not None:
        parameters += list(projection.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=cfg["student_lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, cfg["steps"], eta_min=cfg["min_lr"]
    )
    if scheduler.T_max != cfg["steps"]:
        raise AssertionError("Scheduler total steps do not match the frozen protocol")
    history = []
    first_step = 0
    best_score = -float("inf")
    elapsed_base = 0.0
    if (folder / "latest.pth").is_file():
        checkpoint = load_own(folder / "latest.pth")
        if checkpoint["method"] != method:
            raise ValueError("Latest checkpoint method mismatch")
        if checkpoint["trace_sha256"] != trace["stream_sha256"]:
            raise ValueError("Latest checkpoint trace mismatch")
        student.load_state_dict(checkpoint["student"])
        if projection is not None:
            projection.load_state_dict(checkpoint["projection"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        restore_rng(checkpoint["rng"])
        first_step = checkpoint["step"]
        best_score = checkpoint["best_score"]
        elapsed_base = checkpoint["elapsed_seconds"]
        history = read(folder / "history.json")
    start_time = time.monotonic()
    interval_losses = []
    interval_pixels = []
    interval_features = []
    latest_weight_stats = {}
    first_diag = None
    peak_before = torch.cuda.max_memory_allocated(device)
    for step in range(first_step + 1, cfg["steps"] + 1):
        hazy, clean, clear_flags = materialize_batch(
            trace["batches"][step - 1], train_hazy, train_clean, cfg["patch"]
        )
        hazy = hazy.to(device).contiguous(memory_format=torch.channels_last)
        clean = clean.to(device).contiguous(memory_format=torch.channels_last)
        clear_flags = clear_flags.to(device)
        hint = prompt_for(method, hazy, clean, context["h_estimator"])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"]):
            prediction, student_features = student.forward_with_features(hazy)
            pixel_loss = charbonnier(prediction.float(), clean.float())
            pixel_loss = pixel_loss + cfg["edge_weight"] * edge_loss(
                prediction.float(), clean.float()
            )
            if projection is None:
                feature_loss = torch.zeros((), device=device)
                per_layer_losses = {}
                weight_stats = {}
            else:
                with torch.no_grad():
                    _, teacher_features = context["teacher"].forward_with_features(clean)
                feature_loss, per_layer_losses, weight_stats = projection(
                    student_features, teacher_features, hint, clear_mask=clear_flags
                )
        total_loss = pixel_loss + cfg["lambda_feature"] * feature_loss
        if not torch.isfinite(total_loss):
            raise FloatingPointError(f"Non-finite total loss at step {step}")
        total_loss.backward()
        if step == 1 and first_step == 0:
            student_grad = math.sqrt(sum(
                float(parameter.grad.detach().float().square().sum())
                for parameter in student.parameters() if parameter.grad is not None
            ))
            projection_grad = 0.0 if projection is None else math.sqrt(sum(
                float(parameter.grad.detach().float().square().sum())
                for parameter in projection.parameters() if parameter.grad is not None
            ))
            if student_grad <= 0 or (projection is not None and projection_grad <= 0):
                raise AssertionError("Expected nonzero student/projection gradients")
            if any(parameter.grad is not None for parameter in context["teacher"].parameters()):
                raise AssertionError("Frozen teacher received gradients")
            if any(parameter.grad is not None for parameter in context["h_estimator"].parameters()):
                raise AssertionError("Frozen H estimator received gradients")
            first_diag = {
                "step": step,
                "pixel_loss": float(pixel_loss.detach()),
                "feature_loss": float(feature_loss.detach()),
                "total_loss": float(total_loss.detach()),
                "student_gradient_l2": student_grad,
                "projection_gradient_l2": projection_grad,
            }
            write(folder / "first_step_diagnostics.json", first_diag)
        torch.nn.utils.clip_grad_norm_(parameters, cfg["grad_clip_norm"])
        optimizer.step()
        scheduler.step()
        interval_losses.append(float(total_loss.detach()))
        interval_pixels.append(float(pixel_loss.detach()))
        interval_features.append(float(feature_loss.detach()))
        if projection is not None:
            latest_weight_stats = {
                name: {
                    key: float(value.detach())
                    for key, value in stats.items()
                }
                for name, stats in weight_stats.items()
            }
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            dev_rows, region_rows = evaluate_model(
                student, dev_hazy, dev_clean, dev_meta, dev_hints, device
            )
            clear_rows = evaluate_clear_input(student, dev_clean, dev_meta, device)
            dev_summary = aggregate_rows(dev_rows)
            clear_summary = aggregate_rows(clear_rows)
            region_summary = aggregate_region_rows(region_rows)
            elapsed = elapsed_base + time.monotonic() - start_time
            row = {
                "step": step,
                "method": method,
                "training_loss_mean": float(np.mean(interval_losses)),
                "pixel_loss_mean": float(np.mean(interval_pixels)),
                "feature_loss_mean": float(np.mean(interval_features)),
                "learning_rate": float(scheduler.get_last_lr()[0]),
                "development": dev_summary,
                "development_clear_input": clear_summary,
                "development_region": region_summary,
                "last_batch_weight_stats": latest_weight_stats,
                "elapsed_seconds": elapsed,
            }
            history.append(row)
            write(folder / "history.json", history)
            write_csv(folder / f"development_step_{step:05d}.csv", dev_rows)
            write_csv(folder / f"clear_input_step_{step:05d}.csv", clear_rows)
            write_csv(folder / f"region_step_{step:05d}.csv", region_rows)
            checkpoint = {
                "format": "haze_distill_abcd_seed42_v1",
                "method": method,
                "method_name": METHOD_NAMES[method],
                "student": student.state_dict(),
                "projection": None if projection is None else projection.state_dict(),
                "step": step,
                "development": dev_summary,
                "development_clear_input": clear_summary,
                "development_region": region_summary,
                "config": cfg,
                "source_sha256": source_fingerprints(),
                "trace_sha256": trace["stream_sha256"],
                "student_initial_sha256": context["student_initial_sha256"],
                "projection_initial_sha256": context["projection_initial_sha256"],
            }
            if dev_summary["subset_macro"]["group_psnr"] > best_score:
                best_score = dev_summary["subset_macro"]["group_psnr"]
                save_checkpoint(folder / "best.pth", checkpoint)
                write(folder / "best_development_summary.json", {
                    "step": step,
                    "development": dev_summary,
                    "development_clear_input": clear_summary,
                    "development_region": region_summary,
                })
                write_csv(folder / "best_development.csv", dev_rows)
                write_csv(folder / "best_clear_input.csv", clear_rows)
                write_csv(folder / "best_region.csv", region_rows)
            if step == cfg["steps"]:
                save_checkpoint(folder / "last.pth", checkpoint)
            save_checkpoint(folder / "latest.pth", {
                **checkpoint,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": rng_state(),
                "best_score": best_score,
                "elapsed_seconds": elapsed,
            })
            print("ABCD_TRAIN", json.dumps(row, ensure_ascii=False), flush=True)
            interval_losses.clear()
            interval_pixels.clear()
            interval_features.clear()
    elapsed = elapsed_base + time.monotonic() - start_time
    peak_memory = max(peak_before, torch.cuda.max_memory_allocated(device))
    result = {
        "method": method,
        "method_name": METHOD_NAMES[method],
        "steps": cfg["steps"],
        "best_step": load_own(folder / "best.pth")["step"],
        "best_score": best_score,
        "seconds": elapsed,
        "peak_memory_bytes": int(peak_memory),
        "trace_sha256": trace["stream_sha256"],
        "student_initial_sha256": context["student_initial_sha256"],
        "projection_initial_sha256": context["projection_initial_sha256"],
        "scheduler_T_max": scheduler.T_max,
        "last_learning_rate": scheduler.get_last_lr()[0],
        "source_sha256": source_fingerprints(),
        "best_sha256": digest(folder / "best.pth"),
        "last_sha256": digest(folder / "last.pth"),
        "first_step_diagnostics": read(folder / "first_step_diagnostics.json"),
    }
    write(complete_path, result)
    return result


def precompute_development_h(cfg, cache_meta, out, context):
    evaluation = out / "evaluation"
    evaluation.mkdir(parents=True, exist_ok=True)
    path = evaluation / "development_H.npy"
    marker = evaluation / "development_H.json"
    dev_hazy, _, dev_meta = fixed_development_arrays(cache_meta)
    if path.is_file() and marker.is_file():
        saved = read(marker)
        if saved["count"] == len(dev_meta):
            return saved
    device = torch.device("cuda")
    shape = tuple(cache_meta["arrays"]["development"]["shape"])
    hint_shape = (shape[0], 1, shape[1], shape[2])
    output = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=hint_shape
    )
    context["h_estimator"].eval()
    with torch.inference_mode():
        for start in range(0, len(dev_meta), 4):
            stop = min(start + 4, len(dev_meta))
            x = torch.from_numpy(np.asarray(dev_hazy[start:stop])).to(device)
            x = (x.float() / 255.0).permute(0, 3, 1, 2).contiguous(
                memory_format=torch.channels_last
            )
            hint = context["h_estimator"](x).float().clamp(0.0, 1.0)
            output[start:stop] = hint.cpu().numpy()
    output.flush()
    del output
    result = {
        "count": len(dev_meta),
        "shape": list(hint_shape),
        "sha256": digest(path),
        "source": "frozen H estimator from hazy RGB only, offline evaluation mask",
        "historical_test_data_read": False,
    }
    write(marker, result)
    return result


def export_rgb_student(cfg, method, context, out, checkpoint_name):
    folder = out / "groups" / method
    checkpoint = load_own(folder / f"{checkpoint_name}.pth")
    device = torch.device("cuda")
    model = make_student(cfg, context, device)
    model.load_state_dict(checkpoint["student"])
    model.eval()
    export_dir = folder / "exports" / checkpoint_name
    export_dir.mkdir(parents=True, exist_ok=True)
    state_path = export_dir / "rgb_student.pth"
    save_checkpoint(state_path, {
        "format": "rgb_student_only_v1",
        "model": model.state_dict(),
        "base": cfg["base"],
        "guided": False,
        "input_channels": 3,
        "output_channels": 3,
        "source_checkpoint": f"{checkpoint_name}.pth",
        "step": checkpoint["step"],
        "model_sha256": state_hash(model),
        "source_sha256": source_fingerprints(),
    })
    dummy = torch.zeros(1, 3, cfg["patch"], cfg["patch"], device=device).contiguous(
        memory_format=torch.channels_last
    )
    with torch.inference_mode():
        reference = model(dummy).float()
        traced = torch.jit.trace(model, dummy, strict=False)
        traced_output = traced(dummy).float()
    max_error = float((reference - traced_output).abs().max())
    traced.save(str(export_dir / "rgb_student.ts"))
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(10):
        model(dummy)
    torch.cuda.synchronize()
    start = time.perf_counter()
    repeats = 100
    for _ in range(repeats):
        model(dummy)
    torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) * 1000.0 / repeats
    benchmark = {
        "input_shape": [1, 3, cfg["patch"], cfg["patch"]],
        "max_export_error_fp32": max_error,
        "latency_ms_mean": latency_ms,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "input_channels": model.stem.in_channels,
        "guided": model.guided,
        "teacher_present": False,
        "h_estimator_present": False,
        "projection_present": False,
        "checkpoint_step": checkpoint["step"],
    }
    write(export_dir / "benchmark.json", benchmark)
    return benchmark


def make_report(cfg, out, results, export_results, weight_info, cache_meta, trace, h_eval):
    lines = [
        "# Haze-distill A–D seed42 匹配训练报告",
        "",
        "本轮是 RSHaze+ 开发集上的单种子筛查结果。历史已曝光的 989 个测试配对未读取、未用于选模，也未作为新的确认集。",
        "",
        "## 固定协议",
        "",
        f"- seed {cfg['seed']}，8000 次优化器更新，batch {cfg['batch_size']}，裁块 {cfg['patch']}×{cfg['patch']}。",
        f"- AdamW，初始学习率 {cfg['student_lr']}，CosineAnnealingLR T_max={cfg['steps']}，eta_min={cfg['min_lr']}，梯度裁剪 {cfg['grad_clip_norm']}。",
        f"- 像素损失为全图均匀 Charbonnier + {cfg['edge_weight']} × edge loss。",
        f"- B/C/D 的蒸馏系数为 {cfg['lambda_feature']}，层顺序与 {cfg['feature_layer_weights']}。",
        "- A 为纯 RGB 全图重建，B 为均匀清晰教师特征模仿，C 为归一化匹配的灰度差对照，D 为冻结 H 的归一化空间加权特征模仿。",
        "",
        "## A–D 结果",
        "",
        "|方法|best步数|best宏PSNR|best宏SSIM|best清晰输入MAE|best高H区域MSE|best低H区域MSE|8000步宏PSNR|8000步宏SSIM|单组耗时(min)|峰值显存(GB)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        best = results[method]["best"]
        last = results[method]["last"]
        train = results[method]["training"]
        region = best["development_region"]["subset_macro"]
        clear = best["development_clear_input"]["subset_macro"]["group_mae"]
        lines.append(
            f"|{method} {METHOD_NAMES[method]}|{train['best_step']}|"
            f"{best['development']['subset_macro']['group_psnr']:.6f}|"
            f"{best['development']['subset_macro']['group_ssim']:.6f}|"
            f"{clear:.6f}|{region['high_h_mse']:.8f}|{region['low_h_mse']:.8f}|"
            f"{last['development']['subset_macro']['group_psnr']:.6f}|"
            f"{last['development']['subset_macro']['group_ssim']:.6f}|"
            f"{train['seconds']/60.0:.2f}|{train['peak_memory_bytes']/2**30:.3f}|"
        )
    lines += [
        "",
        "## 子集宏 PSNR",
        "",
        "|方法|best G|best L|best S|8000步 G|8000步 L|8000步 S|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        best = results[method]["best"]["development"]
        last = results[method]["last"]["development"]
        lines.append(
            f"|{method}|{best['RSHaze_G']['group_psnr']:.6f}|"
            f"{best['RSHaze_L']['group_psnr']:.6f}|"
            f"{best['RSHaze_S']['group_psnr']:.6f}|"
            f"{last['RSHaze_G']['group_psnr']:.6f}|"
            f"{last['RSHaze_L']['group_psnr']:.6f}|"
            f"{last['RSHaze_S']['group_psnr']:.6f}|"
        )
    lines += ["", "## 成对差值", "", "|口径|B−A|D−B|D−C|", "|---|---:|---:|---:|"]
    for label, key in (("best", "best"), ("8000步", "last")):
        scores = {
            method: results[method][key]["development"]["subset_macro"]["group_psnr"]
            for method in METHODS
        }
        lines.append(
            f"|{label}|{scores['B']-scores['A']:.6f}|"
            f"{scores['D']-scores['B']:.6f}|{scores['D']-scores['C']:.6f}|"
        )
    lines += [
        "",
        "## 方法与成本说明",
        "",
        'All four students use the same initialization and pre-generated training trace. B/C/D share teacher, projection initialization, layers, and coefficients.',
        "- D 的 H 只由冻结估计器从有雾 RGB 生成，训练时停止梯度。清晰目标只参与配对像素损失和教师特征提取。部署导出模型只含 RGB 学生主体。",
        "- 高 H/低 H 区域 MSE 在离线开发评价阶段使用同一份冻结 H 和图内 16×16 平均池化后的四分位掩膜。",
        f"- 训练样本轨迹 SHA256 为 {trace['stream_sha256']}。开发 H 离线缓存 SHA256 为 {h_eval['sha256']}。",
        f"- H 估计器 SHA256 {weight_info['h_estimator_sha256']}，清晰教师 SHA256 {weight_info['clean_teacher_sha256']}。",
        "",
        "## 多种子复验判断",
        "",
        'If D-B and D-C are positive at best and step 8000, with consistent G/L/S direction and no clear-input damage, continue to multi-seed replication.',
        "",
        "## 复现",
        "",
        "cd /root/gpufree-share/worktrees/CrossModal-Defog-OVOD-haze-distill",
        "python -u scripts/haze_distill/run_abcd_seed42.py --config scripts/haze_distill/config_abcd_seed42.json --prepare",
        "python -u scripts/haze_distill/run_abcd_seed42.py --config scripts/haze_distill/config_abcd_seed42.json --run",
    ]
    (out / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(out / "comparison_report.json", {
        "scope": "seed42 development screening",
        "results": results,
        "exports": export_results,
        "weight_info": weight_info,
        "cache": cache_meta,
        "trace": {"sha256": trace["stream_sha256"], "spec": trace["spec"]},
        "development_H": h_eval,
    })


def prepare(cfg):
    out = ensure_inside(cfg["experiment_root"], cfg["persistent_root"])
    out.mkdir(parents=True, exist_ok=True)
    config_path = ROOT / "scripts/haze_distill/config_abcd_seed42.json"
    manifest_path = Path(cfg["train_dev_manifest"]).resolve()
    manifest = read_train_dev_manifest(manifest_path)
    counts = audit_train_dev_paths(manifest, Path(cfg["dataset_root"]))
    if counts != {"train": 6088, "development": 983}:
        raise ValueError(f"Unexpected data counts {counts}")
    weight_info = verify_frozen_weights(cfg)
    cache_meta = prepare_array_cache(cfg, manifest)
    trace = prepare_training_trace(cfg, manifest, cache_meta, out)
    protocol = {
        "format": "haze_distill_abcd_seed42_protocol_v1",
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "branch": subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True
        ).strip(),
        "config_sha256": digest(config_path),
        "manifest_sha256": digest(manifest_path),
        "counts": counts,
        "historical_test_data_read": False,
        "test_policy": "Exposed historical 989 test pairs sealed",
        "weight_info": weight_info,
        "source_sha256": source_fingerprints(),
        "training_trace_sha256": trace["stream_sha256"],
        "training_protocol": cfg,
        "model_initialization": {
            "student_seed": cfg["seed"] + cfg["model_seed_offset"],
            "projection_seed": cfg["seed"] + cfg["projection_seed_offset"],
            "same_student_initialization": True,
            "same_projection_initialization_BCD": True,
        },
        "evaluation": {
            "every_steps": cfg["eval_every"],
            "selection": "development subset/content-group macro PSNR",
            "best_and_step_8000": True,
            "metrics": ["PSNR", "SSIM", "MAE", "high_H_MSE", "low_H_MSE"],
            "region_definition": "16x16 pooled H and residual cells, per-image quartiles, content-group macro",
        },
    }
    protocol_path = out / "protocol.json"
    if protocol_path.is_file() and read(protocol_path) != protocol:
        raise ValueError("Existing protocol differs. Preserve output and use a new root")
    write(protocol_path, protocol)
    source_map = [(path, path.relative_to(ROOT)) for path in source_paths()]
    copy_snapshot(out, source_map)
    context = build_context(cfg, cache_meta, out, weight_info)
    h_eval = precompute_development_h(cfg, cache_meta, out, context)
    write(out / "prepare_summary.json", {
        "protocol": protocol,
        "cache": cache_meta,
        "trace_sha256": trace["stream_sha256"],
        "student_initial_sha256": context["student_initial_sha256"],
        "projection_initial_sha256": context["projection_initial_sha256"],
        "development_H": h_eval,
        "h_state_sha256": state_hash(context["h_estimator"]),
        "teacher_state_sha256": state_hash(context["teacher"]),
    })
    return out, manifest, cache_meta, trace, context, weight_info, h_eval


def preflight(cfg, prepared):
    out, manifest, cache_meta, trace, context, weight_info, h_eval = prepared
    device = torch.device("cuda")
    train_hazy, train_clean = make_memmaps(cache_meta, "train")
    batch = materialize_batch(
        trace["batches"][0], train_hazy, train_clean, cfg["patch"]
    )
    hazy, clean, clear_flags = [value.to(device) for value in batch]
    hazy = hazy.contiguous(memory_format=torch.channels_last)
    clean = clean.contiguous(memory_format=torch.channels_last)
    probe_results = {}
    for method in METHODS:
        student = make_student(cfg, context, device)
        projection = make_projection(cfg, context, device) if method != "A" else None
        hint = prompt_for(method, hazy, clean, context["h_estimator"])
        prediction, student_features = student.forward_with_features(hazy)
        teacher_features = None
        if projection is not None:
            with torch.no_grad():
                _, teacher_features = context["teacher"].forward_with_features(clean)
        pixel = charbonnier(prediction.float(), clean.float()) + cfg["edge_weight"] * edge_loss(
            prediction.float(), clean.float()
        )
        if projection is None:
            feature = torch.zeros((), device=device)
            stats = {}
        else:
            feature, _, stats = projection(
                student_features, teacher_features, hint, clear_mask=clear_flags
            )
        total = pixel + cfg["lambda_feature"] * feature
        total.backward()
        optimizer = torch.optim.AdamW(
            list(student.parameters()) + ([] if projection is None else list(projection.parameters())),
            lr=cfg["student_lr"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, cfg["steps"], eta_min=cfg["min_lr"]
        )
        probe_results[method] = {
            "method_name": METHOD_NAMES[method],
            "pixel_loss": float(pixel.detach()),
            "feature_loss": float(feature.detach()),
            "total_loss": float(total.detach()),
            "finite": bool(torch.isfinite(total)),
            "scheduler_T_max": scheduler.T_max,
            "weight_stats": {
                name: {key: float(value.detach()) for key, value in values.items()}
                for name, values in stats.items()
            },
            "clear_count": int(clear_flags.sum()),
            "h_min": None if hint is None else float(hint.min()),
            "h_max": None if hint is None else float(hint.max()),
        }
        if not probe_results[method]["finite"]:
            raise FloatingPointError(f"Preflight failed for {method}")
    write(out / "preflight.json", {
        "status": "passed",
        "protocol": "No optimizer updates. One matched batch per method.",
        "results": probe_results,
        "student_initial_sha256": context["student_initial_sha256"],
        "projection_initial_sha256": context["projection_initial_sha256"],
        "trace_sha256": trace["stream_sha256"],
        "h_eval_sha256": h_eval["sha256"],
    })
    return prepared


def run_all(cfg, prepared):
    out, manifest, cache_meta, trace, context, weight_info, h_eval = prepared
    results = {}
    export_results = {}
    for method in METHODS:
        print(f"START_METHOD {method} {METHOD_NAMES[method]}", flush=True)
        training = train_group(cfg, method, cache_meta, trace, context, out)
        best_ck = load_own(out / "groups" / method / "best.pth")
        last_ck = load_own(out / "groups" / method / "last.pth")
        best = {
            "development": best_ck["development"],
            "development_clear_input": best_ck["development_clear_input"],
            "development_region": best_ck["development_region"],
            "step": best_ck["step"],
        }
        last = {
            "development": last_ck["development"],
            "development_clear_input": last_ck["development_clear_input"],
            "development_region": last_ck["development_region"],
            "step": last_ck["step"],
        }
        results[method] = {"training": training, "best": best, "last": last}
        export_results[method] = {
            "best": export_rgb_student(cfg, method, context, out, "best"),
            "last": export_rgb_student(cfg, method, context, out, "last"),
        }
        write(out / "results.json", {"results": results, "exports": export_results})
    make_report(cfg, out, results, export_results, weight_info, cache_meta, trace, h_eval)
    write(out / "COMPLETE.json", {
        "status": "complete",
        "methods": list(METHODS),
        "steps": cfg["steps"],
        "historical_test_data_read": False,
        "report": str(out / "comparison_report.md"),
    })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    cfg = read(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/RTX 4090 is required")
    prepared = prepare(cfg)
    if args.preflight:
        preflight(cfg, prepared)
    if args.run:
        run_all(cfg, prepared)
    if not any((args.prepare, args.preflight, args.run)):
        print(json.dumps(read(Path(cfg["experiment_root"]) / "prepare_summary.json"), indent=2))
if __name__ == "__main__":
    main()
