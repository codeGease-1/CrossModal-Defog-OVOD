import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.dehazing.common import (
    charbonnier,
    digest,
    load_own,
    read,
    save_checkpoint,
    seed_all,
    write,
)
from scripts.dehazing.train import edge_loss
from scripts.haze_distill.data import (
    apply_spatial_transform,
    audit_train_dev_paths,
    grouped_pair_batch,
    group_records,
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
                (features, observed_context(hazy_rgb.float())),
                dim=1,
            )
            haze_hint, _ = self.corrector(features)
        return haze_hint.detach()


def state_hash(module):
    hasher = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        hasher.update(name.encode("utf-8"))
        hasher.update(value.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def gradient_norm(parameters):
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().square().sum())
    return math.sqrt(total)


def count_parameters(module):
    return sum(parameter.numel() for parameter in module.parameters())


def verify_spatial_transform():
    height, width = 19, 23
    y, x = np.mgrid[:height, :width]
    rgb = np.stack((x, y, x + y), axis=-1).astype(np.int32)
    clean = rgb + 100
    hint = (x + width * y)[..., None].astype(np.int32)
    gray = (x + 2 * y)[..., None].astype(np.int32)
    rgb_t, clean_t, hint_t, gray_t = apply_spatial_transform(
        (rgb, clean, hint, gray),
        top=2,
        left=3,
        patch=12,
        rotation=1,
        horizontal_flip=True,
    )
    if not np.array_equal(clean_t, rgb_t + 100):
        raise AssertionError("RGB and clear target lost spatial alignment")
    if not np.array_equal(hint_t[..., 0], rgb_t[..., 0] + width * rgb_t[..., 1]):
        raise AssertionError("H map did not receive the RGB spatial transform")
    if not np.array_equal(gray_t[..., 0], rgb_t[..., 0] + 2 * rgb_t[..., 1]):
        raise AssertionError("Grayscale control did not receive the RGB transform")
    return {
        "status": "passed",
        "patch_shape": list(rgb_t.shape),
        "rotation": 1,
        "horizontal_flip": True,
        "maps_checked": ["hazy_rgb", "clean_rgb", "H", "grayscale_control"],
    }


def verify_weight_contract(haze_hint, feature_size):
    weight_zero = compute_normalized_spatial_weight(
        haze_hint, feature_size, alpha=0.0
    )
    if not torch.equal(weight_zero, torch.ones_like(weight_zero)):
        raise AssertionError("alpha=0 did not return exact ones")
    constant_hint = torch.full_like(haze_hint, 0.37)
    weight_constant = compute_normalized_spatial_weight(
        constant_hint, feature_size, alpha=1.0
    )
    if not torch.allclose(weight_constant, torch.ones_like(weight_constant), atol=0, rtol=0):
        raise AssertionError("Constant H did not normalize to uniform weights")
    clear_flags = torch.ones(haze_hint.shape[0], dtype=torch.bool, device=haze_hint.device)
    weight_clear = compute_normalized_spatial_weight(
        haze_hint, feature_size, alpha=1.0, clear_mask=clear_flags
    )
    if not torch.equal(weight_clear, torch.ones_like(weight_clear)):
        raise AssertionError("Clear identity samples did not receive uniform weights")
    normalized = compute_normalized_spatial_weight(
        haze_hint, feature_size, alpha=1.0
    )
    means = normalized.mean(dim=(2, 3))
    if not torch.allclose(means, torch.ones_like(means), atol=1e-6, rtol=1e-6):
        raise AssertionError("Per-image spatial weights do not have mean one")
    return {
        "alpha_zero_exact_ones": True,
        "constant_H_exact_ones": True,
        "clear_identity_exact_ones": True,
        "normalized_weight_mean_min": float(means.min()),
        "normalized_weight_mean_max": float(means.max()),
        "normalized_weight_min": float(normalized.min()),
        "normalized_weight_max": float(normalized.max()),
        "haze_hint_min": float(haze_hint.min()),
        "haze_hint_max": float(haze_hint.max()),
        "haze_hint_requires_grad": haze_hint.requires_grad,
    }


def main(config_path):
    config = read(config_path)
    output = Path(config["smoke_output"]).resolve()
    share = Path("/root/gpufree-share").resolve()
    if not output.is_relative_to(share):
        raise ValueError(f"Smoke output must stay on the persistent volume: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("Stage-one smoke test requires the RTX 4090")
    if (output / "COMPLETE.json").exists():
        raise FileExistsError(f"Completed smoke output is preserved at {output}")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Smoke output is not empty: {output}")

    manifest_path = Path(config["train_dev_manifest"]).resolve()
    manifest = read_train_dev_manifest(manifest_path)
    counts = audit_train_dev_paths(manifest, Path(config["dataset_root"]))
    if counts != {"train": 6088, "development": 983}:
        raise ValueError(f"Unexpected grouped data counts: {counts}")
    train_groups = group_records(manifest["train"])
    seed_all(config["seed"] + config["student_seed_offset"])
    rng = np.random.default_rng(config["seed"] + config["student_seed_offset"] + 1)
    device = torch.device("cuda")

    h_output = Path(config["h_estimator_output"])
    h_complete = read(h_output / "COMPLETE.json")
    h_bundle = load_own(h_output / "portable.pth")
    h_estimator = FrozenSharedHEstimator(h_bundle).to(device).eval()
    h_estimator.requires_grad_(False)
    h_hash_before = state_hash(h_estimator)
    h_checkpoint_sha256 = digest(h_output / "portable.pth")

    teacher_output = Path(config["clean_teacher_output"])
    teacher_complete = read(teacher_output / "COMPLETE.json")
    teacher_bundle = load_own(teacher_output / "frozen.pth")
    teacher = CleanImageAutoencoder(base=config["base"]).to(device)
    teacher.load_state_dict(teacher_bundle["model"])
    teacher.eval().requires_grad_(False)
    teacher_hash_before = state_hash(teacher)

    student = build_model(config["base"], False, config["seed"]).to(device)
    student = student.to(memory_format=torch.channels_last)
    if student.guided or student.stem.in_channels != 3:
        raise AssertionError("Student entry point must consume RGB only")
    layer_names = tuple(config["feature_layers"])
    probe = torch.zeros(
        config["batch_size"], 3, config["patch"], config["patch"],
        device=device,
    )
    with torch.no_grad():
        _, student_probe = student.forward_with_features(probe)
        _, teacher_probe = teacher.forward_with_features(probe)
    student_channels = {name: student_probe[name].shape[1] for name in layer_names}
    teacher_channels = {name: teacher_probe[name].shape[1] for name in layer_names}
    projections = HWeightedFeatureImitationLoss(
        student_channels,
        layer_names,
        alpha=config["h_alpha"],
        teacher_channels=teacher_channels,
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(projections.parameters()),
        lr=config["student_lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        config["student_smoke_steps"],
        eta_min=config["min_lr"],
    )
    spatial_check = verify_spatial_transform()
    hazy, clean, clear_flags, batch_metadata = grouped_pair_batch(
        train_groups,
        rng,
        step=0,
        batch_size=config["batch_size"],
        patch=config["patch"],
        clear_fraction=config["clear_fraction"],
    )
    hazy = hazy.to(device).contiguous(memory_format=torch.channels_last)
    clean = clean.to(device).contiguous(memory_format=torch.channels_last)
    clear_flags = clear_flags.to(device)
    with torch.no_grad():
        haze_hint = h_estimator(hazy)
        _, student_features = student.forward_with_features(hazy)
        _, teacher_features = teacher.forward_with_features(clean)
    if haze_hint.requires_grad:
        raise AssertionError("H must be detached from the H estimator")
    if not torch.isfinite(haze_hint).all() or haze_hint.min() < -1e-6 or haze_hint.max() > 1.0 + 1e-6:
        raise AssertionError("Frozen H estimator returned values outside [0,1]")
    weight_checks = verify_weight_contract(
        haze_hint,
        student_features[layer_names[0]].shape[-2:],
    )

    initial_prediction = student(hazy)
    initial_pixel_loss = charbonnier(initial_prediction.float(), clean.float())
    initial_pixel_loss = initial_pixel_loss + config["edge_weight"] * edge_loss(
        initial_prediction.float(), clean.float()
    )
    if float(initial_pixel_loss) <= 0:
        raise AssertionError("Student smoke initialization loss must be nonzero")

    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.monotonic()
    rows = []
    first_step_diagnostics = None
    clear_samples = 0
    train_stream = hashlib.sha256()
    for step in range(1, config["student_smoke_steps"] + 1):
        hazy, clean, clear_flags, batch_metadata = grouped_pair_batch(
            train_groups,
            rng,
            step=step,
            batch_size=config["batch_size"],
            patch=config["patch"],
            clear_fraction=config["clear_fraction"],
        )
        hazy = hazy.to(device).contiguous(memory_format=torch.channels_last)
        clean = clean.to(device).contiguous(memory_format=torch.channels_last)
        clear_flags = clear_flags.to(device)
        clear_samples += int(clear_flags.sum())
        train_stream.update(json.dumps(batch_metadata, sort_keys=True).encode("utf-8"))
        with torch.no_grad():
            haze_hint = h_estimator(hazy)
            teacher_prediction, teacher_features = teacher.forward_with_features(clean)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction, student_features = student.forward_with_features(hazy)
            pixel_loss = charbonnier(prediction.float(), clean.float())
            pixel_loss = pixel_loss + config["edge_weight"] * edge_loss(
                prediction.float(), clean.float()
            )
            feature_loss, per_layer_losses, weight_stats = projections(
                student_features,
                teacher_features,
                haze_hint,
                clear_mask=clear_flags,
            )
            total_loss = pixel_loss + config["lambda_feature"] * feature_loss
        if not torch.isfinite(total_loss):
            raise FloatingPointError(f"Non-finite student loss at step {step}")
        total_loss.backward()
        if step == 1:
            student_norm = gradient_norm(student.parameters())
            projection_norm = gradient_norm(projections.parameters())
            if student_norm <= 0 or projection_norm <= 0:
                raise AssertionError("Student and projection heads must receive gradients")
            if any(parameter.grad is not None for parameter in teacher.parameters()):
                raise AssertionError("Frozen clear teacher received a gradient")
            if any(parameter.grad is not None for parameter in h_estimator.parameters()):
                raise AssertionError("Frozen H estimator received a gradient")
            first_step_diagnostics = {
                "step": step,
                "uniform_pixel_loss": float(pixel_loss.detach()),
                "H_weighted_feature_loss": float(feature_loss.detach()),
                "total_loss": float(total_loss.detach()),
                "student_gradient_l2": student_norm,
                "projection_gradient_l2": projection_norm,
                "teacher_has_gradients": False,
                "H_estimator_has_gradients": False,
                "per_layer_losses": {
                    name: float(value.detach()) for name, value in per_layer_losses.items()
                },
                "per_layer_weight_stats": {
                    name: {key: float(value) for key, value in stats.items()}
                    for name, stats in weight_stats.items()
                },
            }
        torch.nn.utils.clip_grad_norm_(
            list(student.parameters()) + list(projections.parameters()),
            max_norm=1.0,
        )
        optimizer.step()
        scheduler.step()
        if step % config["student_log_every"] == 0 or step == config["student_smoke_steps"]:
            row = {
                "step": step,
                "pixel_loss": float(pixel_loss.detach()),
                "feature_loss": float(feature_loss.detach()),
                "total_loss": float(total_loss.detach()),
                "learning_rate": scheduler.get_last_lr()[0],
                "clear_identity_samples_seen": clear_samples,
                "elapsed_seconds": time.monotonic() - start_time,
            }
            rows.append(row)
            print("STAGE1_SMOKE", json.dumps(row), flush=True)

    elapsed = time.monotonic() - start_time
    if first_step_diagnostics is None:
        raise AssertionError("No student backward pass was completed")
    student_hash_before_export = state_hash(student)
    projection_hash = state_hash(projections)
    teacher_hash_after = state_hash(teacher)
    h_hash_after = state_hash(h_estimator)
    if teacher_hash_before != teacher_hash_after:
        raise AssertionError("Frozen teacher changed during student training")
    if h_hash_before != h_hash_after:
        raise AssertionError("Frozen H estimator changed during student training")
    if not any(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in student.parameters()):
        raise AssertionError("Student gradients were not retained after training")
    if not any(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in projections.parameters()):
        raise AssertionError("Projection gradients were not retained after training")

    checkpoint_path = output / "student_latest.pth"
    checkpoint = {
        "student": student.state_dict(),
        "projections": projections.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": config["student_smoke_steps"],
        "config": config,
        "config_sha256": digest(config_path),
        "training_manifest_sha256": digest(manifest_path),
        "train_stream_sha256": train_stream.hexdigest(),
        "shared_h_estimator_sha256": h_checkpoint_sha256,
        "clean_teacher_sha256": digest(teacher_output / "frozen.pth"),
        "source_sha256": {
            str(path.relative_to(ROOT)): digest(path)
            for path in [
                Path(__file__).resolve(),
                ROOT / "scripts/haze_distill/data.py",
                ROOT / "scripts/dehazing/common.py",
                ROOT / "scripts/dehazing/train.py",
                ROOT / "src/models/dehazing/compact.py",
                ROOT / "src/models/dehazing/clean_teacher.py",
                ROOT / "src/models/dehazing/haze_distill.py",
            ]
        },
    }
    save_checkpoint(checkpoint_path, checkpoint)
    restored_student = build_model(config["base"], False, config["seed"]).to(device)
    restored_student.load_state_dict(load_own(checkpoint_path)["student"])
    restored_projection = HWeightedFeatureImitationLoss(
        student_channels,
        layer_names,
        alpha=config["h_alpha"],
        teacher_channels=teacher_channels,
    ).to(device)
    restored_checkpoint = load_own(checkpoint_path)
    restored_projection.load_state_dict(restored_checkpoint["projections"])
    restored_optimizer = torch.optim.AdamW(
        list(restored_student.parameters()) + list(restored_projection.parameters()),
        lr=config["student_lr"],
        weight_decay=config["weight_decay"],
    )
    restored_optimizer.load_state_dict(restored_checkpoint["optimizer"])
    restored_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        restored_optimizer,
        config["student_smoke_steps"],
        eta_min=config["min_lr"],
    )
    restored_scheduler.load_state_dict(restored_checkpoint["scheduler"])
    restore_exact = all(
        torch.equal(value, restored_student.state_dict()[name])
        for name, value in student.state_dict().items()
    ) and all(
        torch.equal(value, restored_projection.state_dict()[name])
        for name, value in projections.state_dict().items()
    )
    if not restore_exact:
        raise AssertionError("Checkpoint save/restore changed student or projection weights")
    write(output / "checkpoint_restore.json", {
        "student_and_projection_state_exact": restore_exact,
        "optimizer_restored": bool(restored_optimizer.state),
        "scheduler_last_epoch": restored_scheduler.last_epoch,
        "checkpoint_sha256": digest(checkpoint_path),
    })

    rgb_export = {
        "model": restored_student.state_dict(),
        "architecture": "CompactDehazer(base=24, guided=False)",
        "input": "B,3,H,W RGB in [0,1]",
        "output": "B,3,H,W RGB in [0,1] after caller-side clamp",
        "student_state_sha256": state_hash(restored_student),
    }
    save_checkpoint(output / "student_rgb_inference.pth", rgb_export)
    export_model = restored_student.eval()
    example = torch.rand(1, 3, config["patch"], config["patch"], device=device)
    training_mode_student = student.train()
    with torch.no_grad():
        expected = training_mode_student(example).float()
        traced = torch.jit.trace(export_model, example, check_trace=True).eval()
        exported = traced(example).float()
    export_max_abs = float((expected - exported).abs().max())
    if export_max_abs > 1e-6:
        raise AssertionError(f"RGB-only export differs from student body by {export_max_abs}")
    torch.jit.save(traced, str(output / "student_rgb_only.ts"))
    loaded_export = torch.jit.load(str(output / "student_rgb_only.ts"), map_location=device).eval()
    with torch.no_grad():
        restored_output = loaded_export(example).float()
    reload_max_abs = float((expected - restored_output).abs().max())
    if reload_max_abs > 1e-6:
        raise AssertionError(f"Saved RGB-only model differs after reload by {reload_max_abs}")
    export_modules = [name for name, _ in loaded_export.named_modules()]
    export_state_keys = list(loaded_export.state_dict())
    if any(token in " ".join(export_modules + export_state_keys).lower() for token in ("teacher", "h_estimator", "corrector", "projection")):
        raise AssertionError("Deployment export contains a training-only component")

    inference_rgb = torch.rand(1, 3, config["patch"], config["patch"], device=device)
    for _ in range(10):
        loaded_export(inference_rgb)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    timings_ms = []
    for _ in range(config["inference_benchmark_repeats"]):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        loaded_export(inference_rgb)
        end_event.record()
        torch.cuda.synchronize(device)
        timings_ms.append(start_event.elapsed_time(end_event))
    inference_cost = {
        "input_shape": list(inference_rgb.shape),
        "model_parameters": count_parameters(restored_student),
        "latency_ms_mean": float(np.mean(timings_ms)),
        "latency_ms_p50": float(np.percentile(timings_ms, 50)),
        "latency_ms_p95": float(np.percentile(timings_ms, 95)),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device),
        "includes_H_teacher_projection": False,
        "torchscript_sha256": digest(output / "student_rgb_only.ts"),
    }
    total_parameters = count_parameters(student) + count_parameters(teacher) + count_parameters(h_estimator) + count_parameters(projections)
    throughput = config["student_smoke_steps"] / max(elapsed, 1e-9)
    report = {
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "config": config,
        "config_sha256": digest(config_path),
        "training_manifest_sha256": digest(manifest_path),
        "training_counts": counts,
        "historical_test_data_read": False,
        "student_training": {
            "steps": config["student_smoke_steps"],
            "batch_size": config["batch_size"],
            "patch": config["patch"],
            "clear_fraction_target": config["clear_fraction"],
            "clear_identity_samples_seen": clear_samples,
            "clear_identity_fraction_observed": clear_samples / (config["student_smoke_steps"] * config["batch_size"]),
            "uniform_pixel_loss": "Charbonnier + configured edge loss, full image, unweighted",
            "H_weighted_feature_loss": "sum over configured feature layers of mean(w(H) * abs(P(F_student)-F_teacher))",
            "lambda_feature": config["lambda_feature"],
            "alpha": config["h_alpha"],
            "feature_layers": list(layer_names),
            "steps_per_second": throughput,
            "estimated_8000_step_seconds_at_smoke_throughput": 8000 / max(throughput, 1e-9),
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device),
            "training_stream_sha256": train_stream.hexdigest(),
            "first_step_diagnostics": first_step_diagnostics,
            "logged_steps": rows,
        },
        "weight_contract": weight_checks,
        "spatial_transform_check": spatial_check,
        "teacher_frozen": {
            "checkpoint_sha256": digest(teacher_output / "frozen.pth"),
            "state_sha256_unchanged": teacher_hash_before == teacher_hash_after,
            "requires_grad": False,
            "selected_development_step": teacher_complete["best_step"],
        },
        "H_estimator_frozen": {
            "checkpoint_sha256": h_checkpoint_sha256,
            "state_sha256_unchanged": h_hash_before == h_hash_after,
            "requires_grad": False,
            "selected_development_H_mae": h_complete["best_development_H_mae"],
            "input_at_student_training": "hazy RGB only",
        },
        "checkpoint_restore": read(output / "checkpoint_restore.json"),
        "rgb_only_export": {
            "state_dict_keys": export_state_keys,
            "module_names": export_modules,
            "student_state_sha256_before_export": student_hash_before_export,
            "projection_state_sha256_train_only": projection_hash,
            "train_mode_vs_export_max_abs_fp32": export_max_abs,
            "saved_export_vs_reload_max_abs_fp32": reload_max_abs,
            "inference_cost": inference_cost,
            "training_only_modules_present": False,
        },
        "total_training_graph_parameters": total_parameters,
        "seconds": elapsed,
    }
    write(output / "smoke_report.json", report)
    write(output / "COMPLETE.json", {
        "status": "passed",
        "steps": config["student_smoke_steps"],
        "report_sha256": digest(output / "smoke_report.json"),
        "checkpoint_sha256": digest(checkpoint_path),
        "rgb_only_export_sha256": digest(output / "student_rgb_only.ts"),
    })
    print("STAGE1_SMOKE_COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    main(arguments.config)
