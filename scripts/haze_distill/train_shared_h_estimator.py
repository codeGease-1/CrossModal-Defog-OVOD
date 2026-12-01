import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

from scripts.dehazing.common import (
    digest,
    load_own,
    read,
    save_checkpoint,
    seed_all,
    write,
)
from scripts.dehazing.data import synthesize
from scripts.haze_distill.data import (
    fixed_development_clean,
    group_records,
    grouped_clean_batch,
    read_train_dev_manifest,
    unique_clean_records,
)
from src.models.haze_density.calibrated_prior import fit_monotone, raw_cues
from src.models.haze_density.fast_candidates import FastCandidates
from src.models.haze_density.joint_correction import JointCorrection
from src.models.haze_density.learned_correction import observed_context


def source_fingerprints():
    paths = [
        ROOT / "scripts/dehazing_grouped/fit_guidance.py",
        ROOT / "scripts/dehazing_grouped/data.py",
        ROOT / "scripts/dehazing/common.py",
        ROOT / "scripts/dehazing/data.py",
        ROOT / "src/models/haze_density/calibrated_prior.py",
        ROOT / "src/models/haze_density/fast_candidates.py",
        ROOT / "src/models/haze_density/joint_correction.py",
        ROOT / "src/models/haze_density/learned_correction.py",
    ]
    paths.append(Path(__file__).resolve())
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def training_batches(config, clean_groups, rng, generator, device, count, start_step=0):
    for step in range(start_step, start_step + count):
        clean, _ = grouped_clean_batch(
            clean_groups,
            rng,
            step,
            config["batch_size"],
            config["patch"],
        )
        clean = clean.to(device, non_blocking=True)
        domain = "display_rgb" if rng.random() < 0.25 else "linear_srgb"
        yield synthesize(clean, generator, domain, allow_clear=True)


def calibrate(config, clean_groups, output, device):
    destination = output / "calibration.json"
    if destination.exists():
        return read(destination)

    rng = np.random.default_rng(config["seed"] + 301)
    generator = torch.Generator(device=device).manual_seed(config["seed"] + 302)
    raw_samples = []
    target_samples = []
    with torch.no_grad():
        for hazy, target in training_batches(
            config, clean_groups, rng, generator, device, 32
        ):
            raw_samples.append(
                raw_cues(hazy)[..., ::8, ::8]
                .permute(1, 0, 2, 3)
                .reshape(3, -1)
                .cpu()
                .numpy()
            )
            target_samples.append(target[..., ::8, ::8].reshape(-1).cpu().numpy())

    raw_values = np.concatenate(raw_samples, axis=1)
    limits = np.quantile(raw_values, [0.01, 0.99], axis=1).T.tolist()
    identity = {"x": [0.0, 1.0], "y": [0.0, 1.0]}
    calibration = {
        "prior": {
            "window_size": 15,
            "guided_radius": 15,
            "guided_eps": 0.01,
        },
        "limits": limits,
        "candidate_tables": [identity, identity, identity],
        "fit": (
            "32 deterministic training-only batches; synthetic target H=1-t; "
            "no measured transmission or airlight labels"
        ),
    }

    extractor = FastCandidates(calibration).to(device)
    candidate_samples = []
    with torch.no_grad():
        rng = np.random.default_rng(config["seed"] + 301)
        generator = torch.Generator(device=device).manual_seed(config["seed"] + 302)
        for hazy, _ in training_batches(
            config, clean_groups, rng, generator, device, 32
        ):
            _, candidates = extractor(hazy)
            candidate_samples.append(
                candidates[..., ::8, ::8]
                .permute(1, 0, 2, 3)
                .reshape(3, -1)
                .cpu()
                .numpy()
            )

    scores = np.concatenate(candidate_samples, axis=1)
    targets = np.concatenate(target_samples)
    calibration["candidate_tables"] = [
        fit_monotone(scores[index], targets, bins=64)
        for index in range(3)
    ]
    calibration["training_source_pairs"] = {
        subset: sum(len(rows) for rows in groups)
        for subset, groups in clean_groups.items()
    }
    write(destination, calibration)
    return calibration


def make_development_cases(config, unique_dev_groups, cache_path, device):
    clear, metadata = fixed_development_clean(
        unique_dev_groups,
        per_subset=8,
        patch=config["patch"],
    )
    hazy_cases = []
    target_cases = []
    case_metadata = []
    conditions = ("linear_srgb", "display_rgb", "clear")

    for index, row in enumerate(metadata):
        clean = clear[index:index + 1].to(device)
        generator = torch.Generator(device=device).manual_seed(
            int(row["group_id"][:8], 16)
        )
        for condition in conditions:
            if condition == "clear":
                hazy = clean
                target = torch.zeros_like(clean[:, :1])
            else:
                hazy, target = synthesize(
                    clean,
                    generator,
                    condition,
                    allow_clear=False,
                )
            hazy_cases.append(hazy.cpu().numpy()[0])
            target_cases.append(target.cpu().numpy()[0])
            case_metadata.append({
                **row,
                "condition": condition,
            })

    np.savez(
        cache_path,
        hazy=np.stack(hazy_cases).astype(np.float32),
        H=np.stack(target_cases).astype(np.float32),
    )
    return case_metadata


def evaluate(model, extractor, data, device):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(data["hazy"]), 4):
            rgb = torch.from_numpy(data["hazy"][start:start + 4]).to(device)
            target = torch.from_numpy(data["H"][start:start + 4]).to(device)
            features, _ = extractor(rgb)
            features = torch.cat(
                (features, observed_context(rgb)),
                dim=1,
            )
            prediction, _ = model(features)
            values.extend(
                (prediction - target).abs().mean(dim=(1, 2, 3)).cpu().tolist()
            )
    model.train()
    return float(np.mean(values))


def train(config_path):
    config = read(config_path)
    output = Path(config["h_estimator_output"])
    share = Path("/root/gpufree-share").resolve()
    if not output.resolve().is_relative_to(share):
        raise ValueError(f"H-estimator output must stay on the persistent volume: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "COMPLETE.json").exists():
        raise FileExistsError(f"Completed H-estimator output is preserved at {output}")
    cache = Path(config["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)

    manifest = read_train_dev_manifest(config["train_dev_manifest"])
    unique_train = unique_clean_records(manifest["train"])
    unique_dev = unique_clean_records(manifest["development"])
    train_groups = group_records(manifest["train"])
    development_cases_path = cache / "h_estimator_development.npz"
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("The H estimator run requires the authorized RTX 4090")

    seed_all(config["seed"])
    provenance = {
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip(),
        "source_sha256": source_fingerprints(),
        "config_sha256": digest(config_path),
        "training_manifest_sha256": digest(config["train_dev_manifest"]),
        "training_manifest_splits": ["train", "development"],
        "estimator_train_split": "train",
        "checkpoint_selection_split": "development synthetic clear-group cases",
        "historical_test_data_read": False,
        "input_at_estimator_training": "synthetic hazy RGB only",
        "synthetic_target": "H=1-t generated by the frozen project synthesis protocol",
        "steps": config["guidance_steps"],
        "seed": config["seed"],
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        if read(protocol_path) != provenance:
            raise ValueError("Existing H-estimator protocol differs. Use a new output path.")
    else:
        if any(output.iterdir()):
            raise FileExistsError(f"Nonempty H-estimator output lacks its protocol: {output}")
        write(protocol_path, provenance)

    calibration = calibrate(config, unique_train, output, device)
    case_metadata = make_development_cases(
        config,
        unique_dev,
        development_cases_path,
        device,
    )
    write(output / "development_cases.json", {
        "case_count": len(case_metadata),
        "unique_clear_groups": len(case_metadata) // 3,
        "conditions": ["linear_srgb", "display_rgb", "clear"],
        "members": case_metadata,
    })

    extractor = FastCandidates(calibration).to(device)
    model = JointCorrection([0.9, 0.05, 0.05], dynamic=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["h_estimator_lr"],
        weight_decay=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        config["guidance_steps"],
        eta_min=1e-5,
    )
    rng = np.random.default_rng(config["seed"] + 301)
    generator = torch.Generator(device=device).manual_seed(config["seed"] + 302)
    development = np.load(development_cases_path)
    history_path = output / "history.json"
    history = read(history_path) if history_path.exists() else []
    latest_path = output / "latest.pth"
    first_step = 0
    best = float("inf")
    elapsed_base = 0.0
    if latest_path.exists():
        latest = load_own(latest_path)
        if latest["source_sha256"] != source_fingerprints():
            raise ValueError("H-estimator checkpoint source hashes do not match")
        model.load_state_dict(latest["network"])
        optimizer.load_state_dict(latest["optimizer"])
        scheduler.load_state_dict(latest["scheduler"])
        rng.bit_generator.state = latest["rng"]["numpy"]
        generator.set_state(latest["rng"]["torch_generator"])
        torch.set_rng_state(latest["rng"]["torch"])
        torch.cuda.set_rng_state_all(latest["rng"]["cuda"])
        first_step = latest["step"]
        best = latest["best_development_H_mae"]
        elapsed_base = latest["elapsed_seconds"]
    start_time = time.monotonic()
    candidate_weights = torch.tensor(
        [1.0, 0.25, 0.25],
        device=device,
    )

    for step, (rgb, target) in enumerate(
        training_batches(
            config,
            unique_train,
            rng,
            generator,
            device,
            config["guidance_steps"] - first_step,
            start_step=first_step,
        ),
        start=first_step + 1,
    ):
        with torch.no_grad():
            features, _ = extractor(rgb)
            features = torch.cat((features, observed_context(rgb)), dim=1)
        prediction, extra = model(features)
        loss = (prediction - target).abs().mean()
        loss = loss + 0.25 * (prediction - target).square().mean()
        candidate_losses = (
            extra["candidates"] - target
        ).abs().mean(dim=(0, 2, 3))
        loss = loss + 0.25 * (candidate_losses * candidate_weights).sum() / 1.5

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite H-estimator loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % config["h_estimator_eval_every"] == 0 or step == config["guidance_steps"]:
            development_mae = evaluate(model, extractor, development, device)
            row = {
                "step": step,
                "training_loss": float(loss.detach()),
                "candidate_mae": candidate_losses.detach().cpu().tolist(),
                "development_H_mae": development_mae,
                "elapsed_seconds": elapsed_base + time.monotonic() - start_time,
                "learning_rate": scheduler.get_last_lr()[0],
            }
            history.append(row)
            print("SHARED_H_ESTIMATOR", json.dumps(row), flush=True)

            state = {
                "network": model.state_dict(),
                "calibration": calibration,
                "kind": "dynamic",
                "step": step,
                "development_H_mae": development_mae,
                "fixed_weights": [0.9, 0.05, 0.05],
            }
            if development_mae < best:
                best = development_mae
                save_checkpoint(output / "best.pth", state)
                save_checkpoint(output / "portable.pth", state)

            write(history_path, history)
            save_checkpoint(latest_path, {
                **state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": {
                    "numpy": rng.bit_generator.state,
                    "torch_generator": generator.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all(),
                },
                "best_development_H_mae": best,
                "elapsed_seconds": row["elapsed_seconds"],
            })

    best_checkpoint = load_own(output / "best.pth")
    save_checkpoint(output / "portable.pth", best_checkpoint)
    result = {
        "steps": config["guidance_steps"],
        "best_development_H_mae": best,
        "best_sha256": digest(output / "best.pth"),
        "portable_sha256": digest(output / "portable.pth"),
        "calibration_sha256": digest(output / "calibration.json"),
        "seconds": elapsed_base + time.monotonic() - start_time,
        "training_sources": {
            subset: len(rows)
            for subset, rows in unique_train.items()
        },
        "development_cases": len(case_metadata),
        "historical_test_data_read": False,
        "frozen_for_student_training": True,
    }
    write(output / "COMPLETE.json", result)
    print("SHARED_H_ESTIMATOR_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    train(arguments.config)
