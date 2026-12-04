import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from pphd.data import RICE, SateHaze1k
from pphd.engine.trainer import _calibrate_training_prior_scales, _seed_everything
from pphd.models import JointThreePriorFusion
from pphd.models.blocks import parameter_count


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_config = config["data"]
    training = config["training"]
    root = os.path.expandvars(data_config["root"])
    manifest = data_config.get("split_manifest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _seed_everything(training.get("seed", 42))

    model = JointThreePriorFusion(**config.get("teachers", {}).get("fusion", {})).to(device)
    calibration = _calibrate_training_prior_scales(config, model, device)
    initial_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    initial_hash = state_hash(initial_state)

    dataset_cls = RICE if data_config.get("dataset", "satehaze1k").lower() == "rice" else SateHaze1k
    dataset_kwargs = {
        "root": root,
        "split": "train",
        "crop_size": data_config.get("crop_size", 256),
        "augment": True,
        "clear_fraction": 0.0,
        "seed": training.get("seed", 42),
        "split_manifest": manifest,
    }
    if dataset_cls is SateHaze1k:
        dataset_kwargs["subsets"] = "all"
    dataset = dataset_cls(**dataset_kwargs)
    loader = DataLoader(
        dataset,
        batch_size=training.get("batch_size", 8),
        shuffle=True,
        drop_last=False,
        num_workers=training.get("num_workers", 4),
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training.get("learning_rate", 1e-3),
        weight_decay=training.get("weight_decay", 1e-5),
    )
    epochs = training.get("epochs", 15)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "calibration_metrics.jsonl"
    log_path.write_text("", encoding="utf-8")
    torch.save({"fusion": initial_state}, output / "fusion_initial.pt")
    records = []
    started = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in loader:
            rgb = batch["input"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            input_low = F.avg_pool2d(rgb, 15, stride=1, padding=7, count_include_pad=False)
            target_low = F.avg_pool2d(target, 15, stride=1, padding=7, count_include_pad=False)
            residual = (input_low - target_low).abs().mean(dim=1, keepdim=True).clamp(0.0, 1.0)
            guidance = model(rgb)
            loss = F.smooth_l1_loss(guidance, residual)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        record = {
            "epoch": epoch,
            "train_smooth_l1": sum(losses) / max(1, len(losses)),
            "steps": len(losses),
            "elapsed_seconds": time.perf_counter() - started,
        }
        records.append(record)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        print(json.dumps(record, sort_keys=True), flush=True)

    final_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    final_hash = state_hash(final_state)
    checkpoint = {
        "fusion": final_state,
        "epochs": epochs,
        "train_manifest": manifest,
        "scale_calibration": calibration,
        "parameter_sha256_before": initial_hash,
        "parameter_sha256_after": final_hash,
    }
    torch.save(checkpoint, output / "fusion_calibrated.pt")
    report = {
        "checkpoint": str(output / "fusion_calibrated.pt"),
        "training_images": len(dataset),
        "epochs": epochs,
        "steps": sum(item["steps"] for item in records),
        "seconds": time.perf_counter() - started,
        "parameters": parameter_count(model),
        "scale_calibration": calibration,
        "initial_state_sha256": initial_hash,
        "final_state_sha256": final_hash,
        "parameter_delta_l2": float(torch.sqrt(sum((final_state[key] - initial_state[key]).float().square().sum() for key in final_state if final_state[key].is_floating_point()))),
        "first_epoch_loss": records[0]["train_smooth_l1"],
        "last_epoch_loss": records[-1]["train_smooth_l1"],
    }
    save_json(output / "calibration_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
