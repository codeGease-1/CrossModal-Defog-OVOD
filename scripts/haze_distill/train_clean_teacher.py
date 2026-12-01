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
    restore_rng,
    rng_state,
    save_checkpoint,
    seed_all,
    write,
)
from scripts.dehazing.train import edge_loss
from scripts.haze_distill.data import (
    audit_train_dev_paths,
    fixed_development_clean,
    grouped_clean_batch,
    read_train_dev_manifest,
    unique_clean_records,
)
from src.models.dehazing.clean_teacher import CleanImageAutoencoder


def model_hash(model):
    digest_state = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest_state.update(name.encode("utf-8"))
        digest_state.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest_state.hexdigest()


def parameter_delta(model, initial):
    square_sum = 0.0
    max_abs = 0.0
    with torch.no_grad():
        for name, value in model.state_dict().items():
            difference = value.detach().cpu().float() - initial[name].float()
            square_sum += float(difference.square().sum())
            max_abs = max(max_abs, float(difference.abs().max()))
    return {"l2": math.sqrt(square_sum), "max_abs": max_abs}


def encoder_gradient_norm(model):
    total = 0.0
    for name, parameter in model.named_parameters():
        if name.startswith("head.") or parameter.grad is None:
            continue
        total += float(parameter.grad.detach().float().square().sum())
    return math.sqrt(total)


def train_loss(model, clean, edge_weight):
    prediction = model(clean)
    return charbonnier(prediction.float(), clean) + edge_weight * edge_loss(
        prediction.float(), clean
    )


def evaluate(model, clean, edge_weight):
    model.eval()
    rows = []
    with torch.inference_mode():
        for start in range(0, len(clean), 8):
            target = clean[start:start + 8].cuda().contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(target)
            prediction = prediction.float().clamp(0.0, 1.0)
            error = prediction - target.float()
            mse = error.square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
            rows.append({
                "loss": (
                    charbonnier(prediction, target.float())
                    + edge_weight * edge_loss(prediction, target.float())
                ).item(),
                "psnr": (-10.0 * torch.log10(mse)).cpu().tolist(),
                "mae": error.abs().mean(dim=(1, 2, 3)).cpu().tolist(),
            })
    model.train()
    psnr = [value for row in rows for value in row["psnr"]]
    mae = [value for row in rows for value in row["mae"]]
    return {
        "loss": float(np.mean([row["loss"] for row in rows])),
        "psnr": float(np.mean(psnr)),
        "mae": float(np.mean(mae)),
        "images": len(clean),
    }


def train(config_path):
    config = read(config_path)
    output = Path(config["clean_teacher_output"]).resolve()
    share = Path("/root/gpufree-share").resolve()
    if not output.is_relative_to(share):
        raise ValueError(f"Teacher output must stay on the persistent volume: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("The clean teacher run requires the RTX 4090")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "COMPLETE.json").exists():
        raise FileExistsError(f"Completed teacher output is preserved at {output}")

    manifest_path = Path(config["train_dev_manifest"]).resolve()
    dataset_root = Path(config["dataset_root"]).resolve()
    manifest = read_train_dev_manifest(manifest_path)
    counts = audit_train_dev_paths(manifest, dataset_root)
    if counts != {"train": 6088, "development": 983}:
        raise ValueError(f"Unexpected grouped data counts: {counts}")
    train_groups = unique_clean_records(manifest["train"])
    dev_groups = unique_clean_records(manifest["development"])
    dev_clean, dev_metadata = fixed_development_clean(
        dev_groups,
        per_subset=config["teacher_dev_groups_per_subset"],
        patch=config["patch"],
    )
    dev_clean = dev_clean.to("cuda")
    protocol_path = output / "protocol.json"
    initial_path = output / "initial.pth"
    latest_path = output / "latest.pth"
    best_path = output / "best.pth"

    seed_all(config["seed"] + config["teacher_seed_offset"])
    model = CleanImageAutoencoder(base=config["base"]).cuda().to(
        memory_format=torch.channels_last
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["teacher_lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        config["teacher_steps"],
        eta_min=config["min_lr"],
    )
    rng = np.random.default_rng(config["seed"] + config["teacher_seed_offset"] + 1)
    protocol = {
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "config_sha256": digest(config_path),
        "training_manifest_sha256": digest(manifest_path),
        "training_counts": counts,
        "training_input": "clear J from the top-level train split only",
        "validation_input": "clear J from fixed development content groups",
        "historical_test_data_read": False,
        "model": "CleanImageAutoencoder(CompactDehazer base=24), direct sigmoid RGB head",
        "loss": "uniform Charbonnier + configured edge loss",
        "source_sha256": {
            str(path.relative_to(ROOT)): digest(path)
            for path in [
                Path(__file__).resolve(),
                ROOT / "scripts/haze_distill/data.py",
                ROOT / "scripts/dehazing/common.py",
                ROOT / "scripts/dehazing/train.py",
                ROOT / "src/models/dehazing/compact.py",
                ROOT / "src/models/dehazing/clean_teacher.py",
            ]
        },
    }
    if protocol_path.exists():
        if read(protocol_path) != protocol:
            raise ValueError("Existing teacher protocol differs. Preserve it and use a new output path.")
    else:
        if any(output.iterdir()):
            raise FileExistsError(f"Nonempty teacher output has no matching protocol: {output}")
        write(protocol_path, protocol)

    if initial_path.exists():
        initial_checkpoint = load_own(initial_path)
        if initial_checkpoint["config_sha256"] != protocol["config_sha256"]:
            raise ValueError("Existing teacher initialization uses another config")
        model.load_state_dict(initial_checkpoint["model"])
    else:
        initial_checkpoint = {
            "model": model.state_dict(),
            "config_sha256": protocol["config_sha256"],
            "seed": config["seed"] + config["teacher_seed_offset"],
        }
        save_checkpoint(initial_path, initial_checkpoint)
    initial_parameters = {
        name: value.detach().cpu().clone()
        for name, value in initial_checkpoint["model"].items()
    }
    initialization_hash = hashlib.sha256(
        b"".join(
            name.encode("utf-8") + value.contiguous().numpy().tobytes()
            for name, value in sorted(initial_parameters.items())
        )
    ).hexdigest()

    if (output / "initial_metrics.json").exists():
        initial_metrics = read(output / "initial_metrics.json")
    else:
        probe_rng = np.random.default_rng(config["seed"] + config["teacher_seed_offset"] + 2)
        probe, probe_metadata = grouped_clean_batch(
            train_groups, probe_rng, 0, config["batch_size"], config["patch"]
        )
        probe = probe.cuda().contiguous(memory_format=torch.channels_last)
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            initial_loss = train_loss(model, probe, config["edge_weight"])
        initial_metrics = {
            "initial_training_reconstruction_loss": float(initial_loss),
            "initialization_sha256": initialization_hash,
            "probe_group_ids": [row["group_id"] for row in probe_metadata],
        }
        if initial_metrics["initial_training_reconstruction_loss"] <= 0:
            raise AssertionError("Teacher initialization loss must be nonzero")
        write(output / "initial_metrics.json", initial_metrics)

    first_step_path = output / "first_step_diagnostics.json"
    history_path = output / "history.json"
    history = read(history_path) if history_path.exists() else []
    best_loss = float("inf")
    elapsed_base = 0.0
    first_step = 0
    if latest_path.exists():
        latest = load_own(latest_path)
        model.load_state_dict(latest["model"])
        optimizer.load_state_dict(latest["optimizer"])
        scheduler.load_state_dict(latest["scheduler"])
        rng.bit_generator.state = latest["data_rng"]
        restore_rng(latest["rng"])
        first_step = latest["step"]
        best_loss = latest["best_dev_loss"]
        elapsed_base = latest["elapsed_seconds"]
    model.train()
    start_time = time.monotonic()
    for step in range(first_step + 1, config["teacher_steps"] + 1):
        clean, _ = grouped_clean_batch(
            train_groups, rng, step, config["batch_size"], config["patch"]
        )
        clean = clean.cuda().contiguous(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = train_loss(model, clean, config["edge_weight"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite clean teacher loss at step {step}")
        loss.backward()
        if step == 1 and not first_step_path.exists():
            grad_norm = encoder_gradient_norm(model)
            if not math.isfinite(grad_norm) or grad_norm <= 0:
                raise AssertionError(f"Teacher encoder gradient is invalid: {grad_norm}")
            before = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            optimizer.step()
            first_delta = parameter_delta(model, before)
            if first_delta["l2"] <= 0:
                raise AssertionError("Teacher parameters did not update on the first step")
            write(first_step_path, {
                "step": 1,
                "encoder_gradient_l2": grad_norm,
                "first_update_parameter_delta": first_delta,
            })
        else:
            optimizer.step()
        scheduler.step()

        if step % config["teacher_eval_every"] == 0 or step == config["teacher_steps"]:
            metrics = evaluate(model, dev_clean, config["edge_weight"])
            row = {
                "step": step,
                "training_loss": float(loss.detach()),
                "development": metrics,
                "elapsed_seconds": elapsed_base + time.monotonic() - start_time,
                "learning_rate": scheduler.get_last_lr()[0],
            }
            history.append(row)
            print("CLEAN_TEACHER", json.dumps(row), flush=True)
            state = {
                "model": model.state_dict(),
                "step": step,
                "development_loss": metrics["loss"],
                "config_sha256": protocol["config_sha256"],
                "source_sha256": protocol["source_sha256"],
            }
            if metrics["loss"] < best_loss:
                best_loss = metrics["loss"]
                save_checkpoint(best_path, state)
            write(history_path, history)
            save_checkpoint(latest_path, {
                **state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": rng_state(),
                "data_rng": rng.bit_generator.state,
                "best_dev_loss": best_loss,
                "elapsed_seconds": row["elapsed_seconds"],
            })

    best_checkpoint = load_own(best_path)
    model.load_state_dict(best_checkpoint["model"])
    model.eval().requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise AssertionError("Frozen teacher still has trainable parameters")
    change = parameter_delta(model, initial_parameters)
    if change["l2"] <= 0:
        raise AssertionError("Best teacher parameters did not change from initialization")
    frozen_hash = model_hash(model)
    frozen = {
        "model": model.state_dict(),
        "base": config["base"],
        "input_channels": 3,
        "output_channels": 3,
        "checkpoint_step": best_checkpoint["step"],
        "development_loss": best_checkpoint["development_loss"],
        "initialization_sha256": initialization_hash,
        "frozen_state_sha256": frozen_hash,
        "parameter_change_from_initialization": change,
        "config_sha256": protocol["config_sha256"],
        "source_sha256": protocol["source_sha256"],
    }
    save_checkpoint(output / "frozen.pth", frozen)
    best_row = next(row for row in history if row["step"] == best_checkpoint["step"])
    result = {
        "steps": config["teacher_steps"],
        "best_step": best_checkpoint["step"],
        "initial_metrics": initial_metrics,
        "first_step_diagnostics": read(first_step_path),
        "best_development": best_row["development"],
        "parameter_change_from_initialization": change,
        "frozen_state_sha256": frozen_hash,
        "frozen_checkpoint_sha256": digest(output / "frozen.pth"),
        "historical_test_data_read": False,
        "seconds": elapsed_base + time.monotonic() - start_time,
    }
    write(output / "COMPLETE.json", result)
    print("CLEAN_TEACHER_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    train(arguments.config)
