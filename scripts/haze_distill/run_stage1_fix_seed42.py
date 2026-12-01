"""Seed42 mechanism-repair screening for clean-teacher feature imitation."""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.dehazing.common import charbonnier, digest, load_own, restore_rng, rng_state, save_checkpoint, write
from scripts.dehazing.train import edge_loss
from scripts.haze_distill import run_abcd_seed42 as prev
from scripts.haze_distill.data import audit_train_dev_paths, read_train_dev_manifest
from src.models.dehazing.clean_teacher import CleanImageAutoencoder
from src.models.dehazing.compact import build_model
from src.models.dehazing.haze_distill_fixed import FixedFeatureImitationLoss

METHODS = ("B_fixed", "C_fixed", "D_fixed")
NAMES = {
    "B_fixed": "uniform normalized two-level imitation",
    "C_fixed": "normalized grayscale-difference weighting",
    "D_fixed": "normalized frozen-H weighting",
}
PROBES = (1, 100, 1000, 3000, 7000, 8000)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, value)


def hash_state(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode("utf-8"))
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def grad_norm(loss, params):
    grads = torch.autograd.grad(loss, tuple(params), retain_graph=True, allow_unused=True)
    return math.sqrt(sum(float(g.detach().float().square().sum()) for g in grads if g is not None))


def stored_grad_norm(params):
    return math.sqrt(sum(float(p.grad.detach().float().square().sum()) for p in params if p.grad is not None))


def sources(config_path):
    found = prev.source_paths() + [
        Path(__file__).resolve(),
        Path(config_path).resolve(),
        ROOT / "src/models/dehazing/haze_distill_fixed.py",
    ]
    return list({str(p.resolve()): p.resolve() for p in found if p.is_file()}.values())


def source_hashes(config_path):
    return {str(p.relative_to(ROOT)): digest(p) for p in sources(config_path)}


def archive_preflight_file(out, path):
    path = Path(path)
    stem, suffix = path.stem, path.suffix
    attempt = 1
    archive = out / f"{stem}_preflight_attempt_{attempt:02d}{suffix}"
    while archive.exists() and digest(archive) != digest(path):
        attempt += 1
        archive = out / f"{stem}_preflight_attempt_{attempt:02d}{suffix}"
    if not archive.exists():
        shutil.copy2(path, archive)
    return archive


def snapshot_sources(out, config_path):
    hashes = {}
    for source in sources(config_path):
        relative = source.relative_to(ROOT)
        target = out / "source_snapshot" / relative
        value = digest(source)
        if target.exists() and digest(target) != value:
            attempt = 1
            archive = out / f"source_snapshot_preflight_attempt_{attempt:02d}" / relative
            while archive.exists() and digest(archive) != digest(target):
                attempt += 1
                archive = out / f"source_snapshot_preflight_attempt_{attempt:02d}" / relative
            if not archive.exists():
                archive.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, archive)
            shutil.copy2(source, target)
        elif not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        hashes[str(relative)] = value
    hash_path = out / "source_sha256.json"
    if hash_path.exists() and prev.read(hash_path) != hashes:
        archive_preflight_file(out, hash_path)
    save_json(hash_path, hashes)


def prompt(method, hazy, clean, h_estimator):
    if method == "B_fixed":
        return None
    if method == "C_fixed":
        gray_i = 0.299 * hazy[:, 0:1] + 0.587 * hazy[:, 1:2] + 0.114 * hazy[:, 2:3]
        gray_j = 0.299 * clean[:, 0:1] + 0.587 * clean[:, 1:2] + 0.114 * clean[:, 2:3]
        return (gray_i - gray_j).abs().clamp(0.0, 1.0).detach()
    if method == "D_fixed":
        return h_estimator(hazy).detach()
    raise ValueError(method)


def student_model(cfg, context, device):
    model = build_model(cfg["base"], False, cfg["seed"] + cfg["model_seed_offset"]).to(device)
    model.load_state_dict(context["student_initial"])
    return model.to(memory_format=torch.channels_last)


def adapter_model(context, device):
    model = FixedFeatureImitationLoss(context["student_channels"], context["teacher_channels"]).to(device)
    model.load_state_dict(context["adapter_initial"])
    return model


def build_context(cfg, out, config_path):
    device = torch.device("cuda")
    h_bundle = load_own(cfg["h_estimator_checkpoint"])
    h_model = prev.FrozenSharedHEstimator(h_bundle).to(device).eval().requires_grad_(False)
    teacher_bundle = load_own(cfg["clean_teacher_checkpoint"])
    teacher = CleanImageAutoencoder(base=cfg["base"]).to(device)
    teacher.load_state_dict(teacher_bundle["model"])
    teacher.eval().requires_grad_(False)
    if prev.state_hash(teacher) != teacher_bundle["frozen_state_sha256"]:
        raise ValueError("Teacher checkpoint state hash mismatch")
    dummy = torch.zeros(cfg["batch_size"], 3, cfg["patch"], cfg["patch"], device=device)
    dummy = dummy.contiguous(memory_format=torch.channels_last)
    student_probe = build_model(cfg["base"], False, cfg["seed"] + cfg["model_seed_offset"]).to(device)
    with torch.no_grad():
        _, sf = student_probe.forward_with_features(dummy)
        _, tf = teacher.forward_with_features(dummy)
    student_channels = {n: sf[n].shape[1] for n in cfg["feature_layers"]}
    teacher_channels = {n: tf[n].shape[1] for n in cfg["feature_layers"]}
    with torch.random.fork_rng(devices=[device.index or 0]):
        torch.manual_seed(cfg["seed"] + cfg["projection_seed_offset"])
        adapter_probe = FixedFeatureImitationLoss(student_channels, teacher_channels).to(device)
    student_initial = {k: v.detach().cpu().clone() for k, v in student_probe.state_dict().items()}
    adapter_initial = {k: v.detach().cpu().clone() for k, v in adapter_probe.state_dict().items()}
    student_sha, adapter_sha = hash_state(student_initial), hash_state(adapter_initial)
    if student_sha != cfg["expected_student_initial_sha256"]:
        raise ValueError("Student initialization does not align with old Group A")
    init_dir = out / "initialization"
    init_dir.mkdir(parents=True, exist_ok=True)
    for path, state, value, label, seed in [
        (init_dir / "student_initial.pth", student_initial, student_sha, "student", cfg["seed"] + cfg["model_seed_offset"]),
        (init_dir / "adapter_initial.pth", adapter_initial, adapter_sha, "adapter", cfg["seed"] + cfg["projection_seed_offset"]),
    ]:
        if path.exists():
            saved = load_own(path)
            if saved["sha256"] != value or hash_state(saved["state"]) != value:
                raise ValueError(f"Saved {label} initialization mismatch")
        else:
            save_checkpoint(path, {"state": state, "sha256": value, "label": label, "seed": seed})
    return {
        "h_estimator": h_model,
        "teacher": teacher,
        "student_initial": student_initial,
        "adapter_initial": adapter_initial,
        "student_initial_sha256": student_sha,
        "adapter_initial_sha256": adapter_sha,
        "student_channels": student_channels,
        "teacher_channels": teacher_channels,
        "h_state_sha256": prev.state_hash(h_model),
        "teacher_state_sha256": prev.state_hash(teacher),
        "source_sha256": source_hashes(config_path),
    }


def calibrate_lambda(cfg, context, cache_meta, trace, out):
    path = out / "lambda_calibration.json"
    expected = {
        "trace_sha256": trace["stream_sha256"],
        "student_initial_sha256": context["student_initial_sha256"],
        "adapter_initial_sha256": context["adapter_initial_sha256"],
        "target_gradient_ratio": cfg["target_feature_gradient_ratio"],
    }
    if path.exists():
        saved = prev.read(path)
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError("Saved lambda calibration differs from the fixed protocol")
        return saved
    train_hazy, train_clean = prev.make_memmaps(cache_meta, "train")
    x, y, clear = prev.materialize_batch(trace["batches"][0], train_hazy, train_clean, cfg["patch"])
    device = torch.device("cuda")
    x = x.to(device).contiguous(memory_format=torch.channels_last)
    y = y.to(device).contiguous(memory_format=torch.channels_last)
    clear = clear.to(device)
    student, adapter = student_model(cfg, context, device), adapter_model(context, device)
    uniform = torch.zeros(x.shape[0], 1, *x.shape[-2:], device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"]):
        pred, sf = student.forward_with_features(x)
        pixel = charbonnier(pred.float(), y.float()) + cfg["edge_weight"] * edge_loss(pred.float(), y.float())
        with torch.no_grad():
            _, tf = context["teacher"].forward_with_features(y)
        feature, layers, _ = adapter(sf, tf, uniform, "B_fixed", clear)
    gp, gf = grad_norm(pixel, student.parameters()), grad_norm(feature, student.parameters())
    if gp <= 0 or gf <= 0:
        raise FloatingPointError(f"Cannot calibrate lambda from gradients pixel={gp}, feature={gf}")
    coefficient = cfg["target_feature_gradient_ratio"] * gp / gf
    ratio = coefficient * gf / gp
    if not 0.10 <= ratio <= 0.20:
        raise AssertionError(f"Calibrated gradient ratio outside 10%-20%: {ratio}")
    result = {
        **expected,
        "method": "B_fixed step-1 batch with uniform spatial weights",
        "lambda_feature": coefficient,
        "pixel_loss": float(pixel.detach()),
        "feature_loss_unscaled": float(feature.detach()),
        "feature_loss_by_layer_unscaled": {k: float(v.detach()) for k, v in layers.items()},
        "pixel_gradient_l2_student": gp,
        "feature_gradient_l2_student_unscaled": gf,
        "weighted_feature_gradient_l2_student": coefficient * gf,
        "weighted_feature_to_pixel_gradient_ratio": ratio,
        "clear_sample_count": int(clear.sum()),
    }
    save_json(path, result)
    return result


def diagnose_old_b(cfg, out):
    root = Path(cfg["legacy_experiment_root"])
    old_cfg = prev.read(ROOT / "scripts/haze_distill/config_abcd_seed42.json")
    history = prev.read(root / "groups/B/history.json")
    first = prev.read(root / "groups/B/first_step_diagnostics.json")
    rows = {
        "trace_file_sha256": digest(root / "training_trace.json"),
        "old_lambda_feature": old_cfg["lambda_feature"],
        "exact_step_1": {
            "pixel_loss": first["pixel_loss"],
            "feature_loss_unweighted": first["feature_loss"],
            "weighted_feature_to_pixel_loss_ratio": old_cfg["lambda_feature"] * first["feature_loss"] / first["pixel_loss"],
            "combined_student_gradient_l2": first["student_gradient_l2"],
            "separate_loss_gradient_norms": None,
        },
        "requested_steps": {},
        "limits": [
            "Step 100 was not recorded.",
            "Steps 1000, 3000, and 7000 are interval means, not point values.",
            "No separate pixel and feature backbone gradient norms were saved.",
        ],
    }
    by_step = {row["step"]: row for row in history}
    for step in (100, 1000, 3000, 7000):
        if step == 100:
            rows["requested_steps"][str(step)] = {"status": "not recorded"}
        else:
            row = by_step[step]
            rows["requested_steps"][str(step)] = {
                "status": "interval mean through checkpoint",
                "pixel_loss_interval_mean": row["pixel_loss_mean"],
                "feature_loss_interval_mean_unweighted": row["feature_loss_mean"],
                "weighted_feature_to_pixel_interval_mean_ratio": old_cfg["lambda_feature"] * row["feature_loss_mean"] / row["pixel_loss_mean"],
                "separate_loss_gradient_norms": None,
            }
    save_json(out / "legacy_b_diagnostic.json", rows)
    return rows


def reuse_development_h(cfg, cache, context, manifest_path, out):
    old_root = Path(cfg["legacy_experiment_root"])
    old_protocol = prev.read(old_root / "protocol.json")
    old_marker = prev.read(old_root / "evaluation" / "development_H.json")
    old_path = Path(cfg["development_H_source"]).resolve()
    if old_protocol["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Cached development H map uses a different train/development manifest")
    if old_protocol["weight_info"]["h_estimator_sha256"] != cfg["expected_h_sha256"]:
        raise ValueError("Cached development H map uses another frozen H estimator")
    if old_marker.get("count") != 983 or old_marker.get("historical_test_data_read") is not False:
        raise ValueError("Cached development H marker has unexpected membership")
    if old_marker.get("source") != "frozen H estimator from hazy RGB only, offline evaluation mask":
        raise ValueError("Cached H map provenance does not match the frozen protocol")
    if prev.digest(old_path) != old_marker["sha256"]:
        raise ValueError("Cached development H file hash mismatch")
    hints = np.load(old_path, mmap_mode="r")
    if tuple(hints.shape) != tuple(old_marker["shape"]) or tuple(hints.shape) != (983, 1, 512, 512):
        raise ValueError("Cached development H shape mismatch")
    if hints.dtype != np.float32 or float(hints.min()) < -1e-6 or float(hints.max()) > 1.0 + 1e-6:
        raise ValueError("Cached development H values are outside float32 [0,1]")
    dev_hazy, _ = prev.make_memmaps(cache, "development")
    sample = torch.from_numpy(np.asarray(dev_hazy[0]).copy()).float().div_(255.0)
    sample = sample.permute(2, 0, 1).unsqueeze(0).cuda().contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        live_hint = context["h_estimator"](sample).float().cpu().numpy()[0]
    max_error = float(np.max(np.abs(live_hint - np.asarray(hints[0]))))
    if max_error > 5e-5:
        raise ValueError(f"Cached development H differs from frozen estimator beyond tolerance: max_abs={max_error}")
    marker = {
        **old_marker,
        "source_path": str(old_path),
        "reuse_policy": "read-only reuse from completed seed42 A-D run; no duplicate 1 GB H file written",
        "verified_h_estimator_sha256": cfg["expected_h_sha256"],
        "verified_manifest_sha256": digest(manifest_path),
        "probe_id": cache["metadata"]["development"][0]["id"],
        "probe_max_abs_error": max_error,
    }
    save_json(out / "evaluation" / "development_H.json", marker)
    return marker


def prepare(cfg, config_path):
    out = prev.ensure_inside(cfg["experiment_root"], cfg["persistent_root"])
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "format": "haze_distill_stage1_fix_seed42_v1",
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
        "config_sha256": digest(config_path),
        "source_sha256": source_hashes(config_path),
        "frozen_weights": {"H": cfg["expected_h_sha256"], "teacher": cfg["expected_teacher_sha256"]},
        "seed": cfg["seed"], "steps": cfg["steps"], "batch_size": cfg["batch_size"], "patch": cfg["patch"],
        "clear_fraction": cfg["clear_fraction"], "optimizer": "AdamW", "lr": cfg["student_lr"],
        "weight_decay": cfg["weight_decay"], "scheduler_T_max": cfg["steps"],
        "pixel_loss": "uniform Charbonnier + 0.05 edge loss",
        "feature_layers": cfg["feature_layers"],
        "cache_dir": cfg["cache_dir"],
        "cache_policy": "reuse existing validated cache read-only",
        "development_H_source": cfg["development_H_source"],
        "selection": "development content-group macro PSNR matching Group A",
        "historical_test_data_read": False,
    }
    protocol_path = out / "protocol.json"
    if protocol_path.exists():
        saved_protocol = prev.read(protocol_path)
        if saved_protocol != protocol:
            saved_core = {key: value for key, value in saved_protocol.items() if key != "source_sha256"}
            current_core = {key: value for key, value in protocol.items() if key != "source_sha256"}
            if saved_core != current_core:
                raise ValueError("Output protocol changed beyond source fingerprints")
            group_root = out / "groups"
            trained_files = []
            if group_root.exists():
                trained_files = [item for item in group_root.rglob("*") if item.is_file() and item.name in {
                    "best.pth", "last.pth", "latest.pth", "history.json", "COMPLETE.json"
                }]
            if trained_files or (out / "results.json").exists() or (out / "COMPLETE.json").exists():
                raise ValueError("Cannot revise source fingerprints after training artifacts exist")
            attempt = 1
            archive = out / f"protocol_preflight_attempt_{attempt:02d}.json"
            while archive.exists() and prev.read(archive) != saved_protocol:
                attempt += 1
                archive = out / f"protocol_preflight_attempt_{attempt:02d}.json"
            if not archive.exists():
                shutil.copy2(protocol_path, archive)
            save_json(protocol_path, protocol)
    elif any(item.name != "failures.json" for item in out.iterdir()):
        raise FileExistsError(f"Output directory is nonempty without protocol: {out}")
    else:
        save_json(protocol_path, protocol)
    manifest_path = Path(cfg["train_dev_manifest"]).resolve()
    manifest = read_train_dev_manifest(manifest_path)
    counts = audit_train_dev_paths(manifest, Path(cfg["dataset_root"]))
    if counts != {"train": 6088, "development": 983}:
        raise ValueError(f"Unexpected grouped split counts: {counts}")
    weights = prev.verify_frozen_weights(cfg)
    cache = prev.prepare_array_cache(cfg, manifest)
    trace = prev.prepare_training_trace(cfg, manifest, cache, out)
    old_trace = prev.read(Path(cfg["legacy_experiment_root"]) / "training_trace.json")
    if trace["stream_sha256"] != cfg["expected_trace_stream_sha256"] or old_trace["stream_sha256"] != trace["stream_sha256"]:
        raise ValueError("Seed42 sample/crop/augmentation trace differs from old A-D")
    context = build_context(cfg, out, config_path)
    h_eval = reuse_development_h(cfg, cache, context, manifest_path, out)
    coefficient = calibrate_lambda(cfg, context, cache, trace, out)
    legacy = diagnose_old_b(cfg, out)
    snapshot_sources(out, config_path)
    summary = {
        "protocol": protocol, "counts": counts, "manifest_sha256": digest(manifest_path),
        "weight_info": weights, "cache": cache, "training_trace_sha256": trace["stream_sha256"],
        "training_trace_file_sha256": digest(out / "training_trace.json"),
        "old_trace_file_sha256": digest(Path(cfg["legacy_experiment_root"]) / "training_trace.json"),
        "student_initial_sha256": context["student_initial_sha256"],
        "adapter_initial_sha256": context["adapter_initial_sha256"],
        "h_state_sha256": context["h_state_sha256"], "teacher_state_sha256": context["teacher_state_sha256"],
        "development_H": h_eval, "lambda_calibration": coefficient,
        "legacy_B_diagnostic": legacy, "historical_test_data_read": False,
    }
    summary_path = out / "prepare_summary.json"
    if summary_path.exists() and prev.read(summary_path) != summary:
        archive_preflight_file(out, summary_path)
    save_json(summary_path, summary)
    return out, cache, trace, context, coefficient


def preflight(cfg, prepared):
    out, cache, trace, context, coefficient = prepared
    device = torch.device("cuda")
    th, tc = prev.make_memmaps(cache, "train")
    x, y, clear = prev.materialize_batch(trace["batches"][0], th, tc, cfg["patch"])
    x = x.to(device).contiguous(memory_format=torch.channels_last)
    y = y.to(device).contiguous(memory_format=torch.channels_last)
    clear = clear.to(device)
    frozen = (prev.state_hash(context["teacher"]), prev.state_hash(context["h_estimator"]))
    groups = {}
    for method in METHODS:
        student, adapter = student_model(cfg, context, device), adapter_model(context, device)
        hint = prompt(method, x, y, context["h_estimator"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"]):
            pred, sf = student.forward_with_features(x)
            pixel = charbonnier(pred.float(), y.float()) + cfg["edge_weight"] * edge_loss(pred.float(), y.float())
            with torch.no_grad():
                _, tf = context["teacher"].forward_with_features(y)
            feature, layers, stats = adapter(sf, tf, hint, method, clear, capture_stats=True)
            total = pixel + coefficient["lambda_feature"] * feature
        if not torch.isfinite(total):
            raise FloatingPointError(f"Non-finite preflight loss for {method}")
        total.backward()
        sg, ag = stored_grad_norm(student.parameters()), stored_grad_norm(adapter.parameters())
        if sg <= 0 or ag <= 0:
            raise AssertionError(f"Student or adapter gradient missing for {method}")
        if any(p.grad is not None for p in context["teacher"].parameters()) or any(p.grad is not None for p in context["h_estimator"].parameters()):
            raise AssertionError("A frozen model received gradients")
        test_clear = clear.clone()
        if not bool(test_clear.any()):
            test_clear[0] = True
        checks = {}
        for name in cfg["feature_layers"]:
            w, _ = adapter.spatial_weight(hint, sf[name].shape[-2:], method, test_clear, len(clear), device)
            if not torch.equal(w[test_clear], torch.zeros_like(w[test_clear])):
                raise AssertionError("Clear identity feature weight is not zero")
            active = ~test_clear
            if active.any():
                means = w[active].mean(dim=(2, 3))
                if not torch.allclose(means, torch.ones_like(means), atol=1e-6, rtol=1e-6):
                    raise AssertionError("Spatial weight mean is not one")
            checks[name] = {"clear_exact_zero": True, "active_mean_one": True}
        groups[method] = {
            "pixel_loss": float(pixel.detach()), "feature_loss_unscaled": float(feature.detach()),
            "weighted_feature_loss": float((coefficient["lambda_feature"] * feature).detach()),
            "layer_losses": {k: float(v.detach()) for k, v in layers.items()},
            "student_gradient_l2": sg, "adapter_gradient_l2": ag, "clear_count": int(clear.sum()),
            "prompt_range": None if hint is None else [float(hint.min()), float(hint.max())],
            "weight_checks": checks,
            "weight_stats": {k: {a: float(b.detach()) for a, b in v.items()} for k, v in stats.items()},
        }
    frozen_after = (prev.state_hash(context["teacher"]), prev.state_hash(context["h_estimator"]))
    if frozen != frozen_after:
        raise AssertionError("Teacher/H state changed in preflight")
    result = {"status": "passed", "optimizer_updates": 0, "groups": groups,
              "frozen_before": list(frozen), "frozen_after": list(frozen_after),
              "lambda_feature": coefficient["lambda_feature"], "trace_sha256": trace["stream_sha256"]}
    save_json(out / "preflight_fixed.json", result)
    return result


def train_group(cfg, method, cache, trace, context, coefficient, out, protocol_sha):
    folder = out / "groups" / method
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "COMPLETE.json"
    if complete.exists():
        saved = prev.read(complete)
        if saved.get("protocol_sha256") != protocol_sha:
            raise ValueError(f"Completed {method} protocol mismatch")
        return saved
    device = torch.device("cuda")
    th, tc = prev.make_memmaps(cache, "train")
    dh, dc, dm = prev.fixed_development_arrays(cache)
    hints = np.load(cfg["development_H_source"], mmap_mode="r")
    student, adapter = student_model(cfg, context, device), adapter_model(context, device)
    params = list(student.parameters()) + list(adapter.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg["student_lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["steps"], eta_min=cfg["min_lr"])
    if scheduler.T_max != 8000:
        raise AssertionError("Scheduler T_max must equal 8000")

    history_path, grad_path = folder / "history.json", folder / "gradient_trace.json"
    history, grads, first, best, elapsed_base = [], {}, 0, -float("inf"), 0.0
    latest = folder / "latest.pth"
    if latest.exists():
        ck = load_own(latest)
        expected = {"method": method, "protocol_sha256": protocol_sha, "trace_sha256": trace["stream_sha256"],
                    "student_initial_sha256": context["student_initial_sha256"],
                    "adapter_initial_sha256": context["adapter_initial_sha256"],
                    "lambda_feature": coefficient["lambda_feature"]}
        if any(ck.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Latest checkpoint mismatch for {method}")
        student.load_state_dict(ck["student"])
        adapter.load_state_dict(ck["adapter"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        restore_rng(ck["rng"])
        first, best, elapsed_base = int(ck["step"]), float(ck["best_score"]), float(ck["elapsed_seconds"])
        history = prev.read(history_path) if history_path.exists() else []
        if grad_path.exists():
            grads = {str(r["step"]): r for r in prev.read(grad_path) if int(r["step"]) <= first}
    elif history_path.exists():
        raise ValueError(f"History without latest checkpoint for {method}")

    start, total_hist, pixel_hist, feat_hist = time.monotonic(), [], [], []
    layer_hist = {name: [] for name in cfg["feature_layers"]}
    torch.cuda.reset_peak_memory_stats(device)
    student.train()
    adapter.train()
    teacher_hash, h_hash = context["teacher_state_sha256"], context["h_state_sha256"]
    for step in range(first + 1, cfg["steps"] + 1):
        x, y, clear = prev.materialize_batch(trace["batches"][step - 1], th, tc, cfg["patch"])
        x = x.to(device).contiguous(memory_format=torch.channels_last)
        y = y.to(device).contiguous(memory_format=torch.channels_last)
        clear = clear.to(device)
        hint = prompt(method, x, y, context["h_estimator"])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["amp"]):
            pred, sf = student.forward_with_features(x)
            pixel = charbonnier(pred.float(), y.float()) + cfg["edge_weight"] * edge_loss(pred.float(), y.float())
            with torch.no_grad():
                _, tf = context["teacher"].forward_with_features(y)
            capture = step in PROBES or step % cfg["eval_every"] == 0
            feature, layer_losses, stats = adapter(sf, tf, hint, method, clear, capture_stats=capture)
            weighted = coefficient["lambda_feature"] * feature
            total = pixel + weighted
        if not torch.isfinite(total):
            raise FloatingPointError(f"Non-finite {method} loss at {step}")
        if step in PROBES:
            pg, fg = grad_norm(pixel, student.parameters()), grad_norm(feature, student.parameters())
            if pg <= 0:
                raise FloatingPointError(f"Pixel gradient vanished for {method} at {step}")
            grads[str(step)] = {
                "step": step, "pixel_loss": float(pixel.detach()),
                "feature_loss_unscaled": float(feature.detach()), "weighted_feature_loss": float(weighted.detach()),
                "weighted_feature_to_pixel_loss_ratio": float(weighted.detach() / pixel.detach()),
                "pixel_gradient_l2_student": pg, "feature_gradient_l2_student_unscaled": fg,
                "weighted_feature_gradient_l2_student": coefficient["lambda_feature"] * fg,
                "weighted_feature_to_pixel_gradient_l2_ratio": coefficient["lambda_feature"] * fg / pg,
                "layer_losses_unscaled": {k: float(v.detach()) for k, v in layer_losses.items()},
                "weight_stats": {k: {a: float(b.detach()) for a, b in v.items()} for k, v in stats.items()},
                "clear_count": int(clear.sum()),
            }
            save_json(grad_path, list(grads.values()))
        total.backward()
        if stored_grad_norm(student.parameters()) <= 0 or stored_grad_norm(adapter.parameters()) <= 0:
            raise FloatingPointError(f"Missing gradients for {method} at step {step}")
        if any(p.grad is not None for p in context["teacher"].parameters()) or any(p.grad is not None for p in context["h_estimator"].parameters()):
            raise AssertionError("Frozen model received gradients")
        torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip_norm"])
        optimizer.step()
        scheduler.step()
        total_hist.append(float(total.detach()))
        pixel_hist.append(float(pixel.detach()))
        feat_hist.append(float(feature.detach()))
        for name, value in layer_losses.items():
            layer_hist[name].append(float(value.detach()))

        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            dr, rr = prev.evaluate_model(student, dh, dc, dm, hints, device)
            cr = prev.evaluate_clear_input(student, dc, dm, device)
            ds, cs, rs = prev.aggregate_rows(dr), prev.aggregate_rows(cr), prev.aggregate_region_rows(rr)
            elapsed = elapsed_base + time.monotonic() - start
            row = {
                "step": step, "method": method,
                "training_loss_mean": float(np.mean(total_hist)),
                "pixel_loss_mean": float(np.mean(pixel_hist)),
                "feature_loss_mean_unscaled": float(np.mean(feat_hist)),
                "weighted_feature_loss_mean": float(np.mean(feat_hist) * coefficient["lambda_feature"]),
                "layer_loss_means_unscaled": {k: float(np.mean(v)) for k, v in layer_hist.items()},
                "lambda_feature": coefficient["lambda_feature"],
                "learning_rate": float(scheduler.get_last_lr()[0]),
                "development": ds, "development_clear_input": cs, "development_region": rs,
                "last_batch_weight_stats": {k: {a: float(b.detach()) for a, b in v.items()} for k, v in stats.items()},
                "gradient_probes": [grads[str(p)] for p in PROBES if str(p) in grads and step - cfg["eval_every"] < p <= step],
                "elapsed_seconds": elapsed,
            }
            history.append(row)
            save_json(history_path, history)
            prev.write_csv(folder / f"development_step_{step:05d}.csv", dr)
            prev.write_csv(folder / f"clear_input_step_{step:05d}.csv", cr)
            prev.write_csv(folder / f"region_step_{step:05d}.csv", rr)
            ck = {
                "format": "stage1_fixed_seed42_v1", "method": method, "method_name": NAMES[method],
                "student": student.state_dict(), "adapter": adapter.state_dict(), "step": step,
                "development": ds, "development_clear_input": cs, "development_region": rs,
                "lambda_feature": coefficient["lambda_feature"], "config": cfg,
                "source_sha256": context["source_sha256"], "protocol_sha256": protocol_sha,
                "trace_sha256": trace["stream_sha256"],
                "student_initial_sha256": context["student_initial_sha256"],
                "adapter_initial_sha256": context["adapter_initial_sha256"],
            }
            if ds["subset_macro"]["group_psnr"] > best:
                best = ds["subset_macro"]["group_psnr"]
                save_checkpoint(folder / "best.pth", ck)
                save_json(folder / "best_development_summary.json", {
                    "step": step, "development": ds, "development_clear_input": cs, "development_region": rs,
                })
                prev.write_csv(folder / "best_development.csv", dr)
                prev.write_csv(folder / "best_clear_input.csv", cr)
                prev.write_csv(folder / "best_region.csv", rr)
            if step == cfg["steps"]:
                save_checkpoint(folder / "last.pth", ck)
            save_checkpoint(latest, {
                **ck, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": rng_state(), "best_score": best, "elapsed_seconds": elapsed,
            })
            print("FIXED_TRAIN", json.dumps(row, ensure_ascii=False), flush=True)
            total_hist.clear()
            pixel_hist.clear()
            feat_hist.clear()
            for values in layer_hist.values():
                values.clear()

    elapsed = elapsed_base + time.monotonic() - start
    if prev.state_hash(context["teacher"]) != teacher_hash or prev.state_hash(context["h_estimator"]) != h_hash:
        raise AssertionError("Frozen teacher/H parameters changed")
    if not (folder / "last.pth").exists():
        if first == cfg["steps"] and latest.exists():
            saved = load_own(latest)
            keys = ("format", "method", "method_name", "student", "adapter", "step", "development",
                    "development_clear_input", "development_region", "lambda_feature", "config", "source_sha256",
                    "protocol_sha256", "trace_sha256", "student_initial_sha256", "adapter_initial_sha256")
            save_checkpoint(folder / "last.pth", {k: saved[k] for k in keys})
        else:
            raise FileNotFoundError(f"Step 8000 checkpoint missing for {method}")
    result = {
        "method": method, "steps": cfg["steps"], "best_step": int(load_own(folder / "best.pth")["step"]),
        "best_score": best, "seconds": elapsed, "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "trace_sha256": trace["stream_sha256"], "student_initial_sha256": context["student_initial_sha256"],
        "adapter_initial_sha256": context["adapter_initial_sha256"], "lambda_feature": coefficient["lambda_feature"],
        "scheduler_T_max": scheduler.T_max, "last_learning_rate": scheduler.get_last_lr()[0],
        "source_sha256": context["source_sha256"], "best_sha256": digest(folder / "best.pth"),
        "last_sha256": digest(folder / "last.pth"), "gradient_trace_sha256": digest(grad_path),
        "protocol_sha256": protocol_sha,
    }
    save_json(complete, result)
    return result


def export_student(cfg, method, context, out, name):
    folder = out / "groups" / method
    ck = load_own(folder / f"{name}.pth")
    device = torch.device("cuda")
    model = student_model(cfg, context, device)
    model.load_state_dict(ck["student"])
    model.eval()
    dest = folder / "exports" / name
    dest.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros(1, 3, cfg["patch"], cfg["patch"], device=device)
    sample = sample.contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        direct = model(sample).float()
        traced = torch.jit.trace(model, sample, strict=False)
        exported = traced(sample).float()
    traced.save(str(dest / "rgb_student.ts"))
    save_checkpoint(dest / "rgb_student.pth", {
        "format": "rgb_student_only_stage1_fix_v1", "model": model.state_dict(),
        "base": cfg["base"], "guided": False, "input_channels": 3, "output_channels": 3,
        "step": ck["step"], "model_sha256": prev.state_hash(model),
        "source_sha256": context["source_sha256"],
        "contains_teacher": False, "contains_h_estimator": False, "contains_adapter": False,
    })
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(10):
        model(sample)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(cfg["inference_benchmark_repeats"]):
        model(sample)
    torch.cuda.synchronize()
    benchmark = {
        "input_shape": [1, 3, cfg["patch"], cfg["patch"]],
        "input_channels": model.stem.in_channels, "guided": model.guided,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "max_export_error_fp32": float((direct - exported).abs().max()),
        "latency_ms_mean": (time.perf_counter() - started) * 1000 / cfg["inference_benchmark_repeats"],
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "checkpoint_step": ck["step"], "contains_teacher": False,
        "contains_h_estimator": False, "contains_adapter": False, "forward_signature_inputs": 1,
    }
    save_json(dest / "benchmark.json", benchmark)
    return benchmark


def metric_pack(row):
    macro, clear, region = row["development"]["subset_macro"], row["development_clear_input"]["subset_macro"], row["development_region"]["subset_macro"]
    return {
        "group_macro_psnr": macro["group_psnr"], "group_macro_ssim": macro["group_ssim"],
        "clear_input_group_macro_mae": clear["group_mae"],
        "high_h_mse": region["high_h_mse"], "low_h_mse": region["low_h_mse"],
        "subsets": {s: {
            "group_psnr": row["development"][s]["group_psnr"],
            "group_ssim": row["development"][s]["group_ssim"],
            "clear_group_mae": row["development_clear_input"][s]["group_mae"],
            "high_h_mse": row["development_region"][s]["high_h_mse"],
            "low_h_mse": row["development_region"][s]["low_h_mse"],
        } for s in prev.SUBSETS},
    }


def read_group_a(cfg):
    root = Path(cfg["legacy_experiment_root"]) / "groups/A"
    best = prev.read(root / "best_development_summary.json")
    last = next(r for r in prev.read(root / "history.json") if r["step"] == cfg["steps"])
    complete = prev.read(root / "COMPLETE.json")
    return {
        "best": {"step": best["step"], **{k: best[k] for k in ("development", "development_clear_input", "development_region")}},
        "last": {"step": last["step"], **{k: last[k] for k in ("development", "development_clear_input", "development_region")}},
        "seconds": complete["seconds"], "peak_memory_bytes": complete["peak_memory_bytes"],
        "student_initial_sha256": complete["student_initial_sha256"],
    }


def make_report(cfg, out, results, exports, coefficient, group_a):
    groups = {}
    for method in METHODS:
        folder = out / "groups" / method
        groups[method] = {
            "training": results[method]["training"],
            "best": {"step": results[method]["best"]["step"], **metric_pack(results[method]["best"])},
            "last": {"step": results[method]["last"]["step"], **metric_pack(results[method]["last"])},
            "exports": exports[method], "history": prev.read(folder / "history.json"),
            "gradient_trace": prev.read(folder / "gradient_trace.json"),
        }
    a = {p: {"step": group_a[p]["step"], **metric_pack(group_a[p])} for p in ("best", "last")}
    differences = {}
    for point in ("best", "last"):
        values = {"A": a[point], **{m: groups[m][point] for m in METHODS}}
        differences[point] = {}
        for left, right, label in (
            ("B_fixed", "A", "B_fixed_minus_A"),
            ("D_fixed", "B_fixed", "D_fixed_minus_B_fixed"),
            ("D_fixed", "C_fixed", "D_fixed_minus_C_fixed"),
        ):
            x, y = values[left], values[right]
            differences[point][label] = {
                "macro_psnr_db": x["group_macro_psnr"] - y["group_macro_psnr"],
                "macro_ssim": x["group_macro_ssim"] - y["group_macro_ssim"],
                "clear_mae": x["clear_input_group_macro_mae"] - y["clear_input_group_macro_mae"],
                "high_h_mse": x["high_h_mse"] - y["high_h_mse"],
                "low_h_mse": x["low_h_mse"] - y["low_h_mse"],
                "subset_psnr_db": {s: x["subsets"][s]["group_psnr"] - y["subsets"][s]["group_psnr"] for s in prev.SUBSETS},
            }
    report = {
        "status": "complete", "scope": "single-seed seed42 development screening",
        "historical_test_data_read": False, "historical_test_policy": "exposed 989 pairs remain sealed",
        "lambda_calibration": coefficient,
        "baseline_A": {
            "best": a["best"], "last": a["last"], "seconds": group_a["seconds"],
            "peak_memory_bytes": group_a["peak_memory_bytes"],
            "student_initial_sha256": group_a["student_initial_sha256"],
        },
        "groups": groups, "paired_differences": differences,
    }
    save_json(out / "comparison_report.json", report)
    lines = [
        "# Seed42 mechanism-repair validation", "",
        "Single-seed development screening. The previously exposed 989-pair test split was not read.", "",
        "## Protocol", "",
        f"All groups use the same seed42 data/crop/augmentation trace {cfg['expected_trace_stream_sha256']} and student initialization {group_a['student_initial_sha256']}. Group A was reused without retraining.",
        f"One coefficient {coefficient['lambda_feature']:.8g} was calibrated from B_fixed's first batch to a weighted feature-to-pixel student-gradient norm ratio of {coefficient['weighted_feature_to_pixel_gradient_ratio']:.4f}, then frozen across B_fixed/C_fixed/D_fixed.",
        "Pixel loss remains uniform Charbonnier + 0.05 edge loss. Feature imitation uses encoder_half and bottleneck_quarter, Conv-GELU-Conv adapters, channelwise L2-normalized features, and zero feature weight for clear identity samples.", "",
        "## Best and step-8000 metrics", "",
        "| Group | Best step | Best macro PSNR | Best macro SSIM | Best clear MAE | Last macro PSNR | Last clear MAE | GPU sec | Peak VRAM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [("A", group_a["best"], group_a["last"], group_a["seconds"], group_a["peak_memory_bytes"])]
    for method in METHODS:
        rows.append((method, results[method]["best"], results[method]["last"],
                     results[method]["training"]["seconds"], results[method]["training"]["peak_memory_bytes"]))
    for name, best, last, seconds, peak in rows:
        b, l = metric_pack(best), metric_pack(last)
        lines.append(
            f"| {name} | {best['step']} | {b['group_macro_psnr']:.4f} dB | {b['group_macro_ssim']:.5f} | "
            f"{b['clear_input_group_macro_mae']:.5f} | {l['group_macro_psnr']:.4f} dB | "
            f"{l['clear_input_group_macro_mae']:.5f} | {seconds:.1f} | {peak / 1024**3:.2f} GiB |"
        )
    lines.extend(["", "## Paired differences", ""])
    for point, title in (("best", "Best checkpoint"), ("last", "Step 8000")):
        lines.extend([
            f"### {title}", "",
            "| Difference | Macro PSNR | Macro SSIM | Clear MAE | G PSNR | L PSNR | S PSNR |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for label in ("B_fixed_minus_A", "D_fixed_minus_B_fixed", "D_fixed_minus_C_fixed"):
            d = differences[point][label]
            s = d["subset_psnr_db"]
            lines.append(
                f"| {label.replace('_', ' ')} | {d['macro_psnr_db']:+.4f} dB | {d['macro_ssim']:+.5f} | "
                f"{d['clear_mae']:+.5f} | {s['RSHaze_G']:+.4f} | {s['RSHaze_L']:+.4f} | {s['RSHaze_S']:+.4f} |"
            )
        lines.append("")
    lines.extend([
        "## Traces and deployment", "",
        "Each group records exact losses and separate student-backbone gradient norms at steps 1, 100, 1000, 3000, 7000, and 8000, plus per-layer losses, prompt-weight statistics, development curves, clear-input metrics, and high/low-H region metrics.",
        "The old B run has no step-100 record and no separate pixel/feature backbone gradients. Recoverable interval means and limitations are saved in legacy_b_diagnostic.json.",
        "The offline development H mask is reused read-only after checking its manifest, frozen-estimator hash, file hash, range, and one live hazy-RGB probe.",
        "Each fixed group exports best and step-8000 RGB-only students. Exports contain no teacher, H estimator, or training adapter. Benchmark files report parameter count, latency, peak memory, and TorchScript parity.",
        "This seed42 development screen does not establish multi-seed stability or external-domain generalization.", "",
        "Per-image and per-subset details are in the group CSV files and comparison_report.json.", "",
    ])
    (out / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def run_all(cfg, prepared):
    out, cache, trace, context, coefficient = prepared
    protocol_sha = digest(out / "protocol.json")
    results, exports = {}, {}
    for method in METHODS:
        print(f"START_FIXED {method} {NAMES[method]}", flush=True)
        training = train_group(cfg, method, cache, trace, context, coefficient, out, protocol_sha)
        best = load_own(out / "groups" / method / "best.pth")
        last = load_own(out / "groups" / method / "last.pth")
        results[method] = {
            "training": training,
            "best": {k: best[k] for k in ("step", "development", "development_clear_input", "development_region")},
            "last": {k: last[k] for k in ("step", "development", "development_clear_input", "development_region")},
        }
        exports[method] = {
            "best": export_student(cfg, method, context, out, "best"),
            "last": export_student(cfg, method, context, out, "last"),
        }
        save_json(out / "results.json", {"results": results, "exports": exports})
    group_a = read_group_a(cfg)
    make_report(cfg, out, results, exports, coefficient, group_a)
    save_json(out / "COMPLETE.json", {
        "status": "complete", "methods": METHODS, "steps_per_method": cfg["steps"],
        "historical_test_data_read": False, "protocol_sha256": protocol_sha,
        "report": str(out / "comparison_report.md"),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = prev.read(config_path)
    if not torch.cuda.is_available():
        raise RuntimeError("RTX 4090 is required")
    out = Path(cfg["experiment_root"])
    try:
        prepared = prepare(cfg, config_path)
        if args.preflight:
            preflight(cfg, prepared)
        if args.run:
            run_all(cfg, prepared)
        if not any((args.prepare, args.preflight, args.run)):
            print(json.dumps(prev.read(out / "prepare_summary.json"), indent=2))
    except Exception as error:
        if out.exists():
            path = out / "failures.json"
            failures = prev.read(path) if path.exists() else []
            failures.append({
                "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                "exception_type": type(error).__name__, "message": str(error),
                "arguments": sys.argv[1:],
            })
            save_json(path, failures)
        raise


if __name__ == "__main__":
    main()
