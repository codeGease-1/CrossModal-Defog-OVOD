import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from pphd.data import SateHaze1k
from pphd.engine.trainer import (
    _log_record,
    _metric_batch,
    _restore_rng,
    _rng_checkpoint,
    _seed_everything,
    _to_device,
    build_training_scheduler,
    load_checkpoint,
    restore_training_scheduler,
    save_checkpoint,
)
from pphd.losses.distill import CharbonnierLoss, edge_loss
from pphd.models import JointThreePriorFusion, PrivilegedTeacher
from pphd.models.blocks import parameter_count
from pphd.paired_veil import PairedVeil, drop_privileged, prior_guidance


def state_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate(model, fusion, loader, device):
    model.eval()
    totals = {}
    with torch.inference_mode():
        for batch in loader:
            rgb, target, _ = _to_device(batch, device)
            pred = model(rgb, prior_guidance(fusion, rgb, target))
            psnr, ssim = _metric_batch(pred, target)
            for index, subset in enumerate(batch["subset"]):
                row = totals.setdefault(subset, [0.0, 0.0, 0])
                row[0] += float(psnr[index])
                row[1] += float(ssim[index])
                row[2] += 1
    return {k: {"count": v[2], "psnr": v[0] / v[2], "ssim": v[1] / v[2]} for k, v in sorted(totals.items())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    train_cfg, data_cfg = config["training"], config["data"]
    _seed_everything(train_cfg["seed"])
    device = torch.device("cuda")
    root = os.path.expandvars(data_cfg["root"])
    manifest = data_cfg["split_manifest"]
    train_set = SateHaze1k(root, split="train", subsets="all", crop_size=data_cfg["crop_size"], augment=True, clear_fraction=data_cfg["clear_fraction"], seed=train_cfg["seed"], split_manifest=manifest)
    val_set = SateHaze1k(root, split="val", subsets="all", crop_size=None, augment=False, clear_fraction=0.0, split_manifest=manifest)
    train_loader = DataLoader(train_set, batch_size=train_cfg["batch_size"], shuffle=True, num_workers=train_cfg["num_workers"], pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=train_cfg["num_workers"], pin_memory=True)

    fusion = JointThreePriorFusion(**config["teachers"]["fusion"])
    paired_scale = config.get("paired_veil_scale")
    dropout = float(train_cfg.get("priv_dropout_prob", 0.0))
    if not 0 <= dropout <= 1 or (dropout and paired_scale is None):
        raise ValueError("priv_dropout_prob requires paired guidance and a probability between 0 and 1")
    cal_path = None
    if paired_scale is None:
        cal_path = Path(config["fusion_checkpoint"])
        cal = torch.load(cal_path, map_location=device, weights_only=False)
        fusion.to(device).load_state_dict(cal["fusion"])
    else:
        if config.get("fusion_checkpoint"):
            raise ValueError("paired guidance does not use a fusion checkpoint")
        fusion = PairedVeil(paired_scale).to(device)
    for p in fusion.parameters():
        p.requires_grad_(False)
        p.grad = None
    fusion.eval()
    frozen_hash = state_hash(fusion.state_dict())

    model = PrivilegedTeacher(config["teachers"]["base_dim"], tuple(config["teachers"]["depths"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])
    scheduler = build_training_scheduler(optimizer, train_cfg)
    pixel_loss = CharbonnierLoss()
    out = Path(train_cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "metrics.jsonl"
    start_epoch = 0
    best_psnr = float("-inf")
    if train_cfg.get("resume"):
        state = load_checkpoint(os.path.expandvars(train_cfg["resume"]), device)
        if "optimizer" not in state:
            raise ValueError("resume requires a training checkpoint with optimizer state")
        if state_hash(state["fusion"]) != frozen_hash:
            raise ValueError("resume checkpoint has a different frozen fusion state")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_training_scheduler(scheduler, state)
        _restore_rng(state["rng"])
        start_epoch = state["epoch"] + 1
        best_psnr = state["best_validation_psnr"]
    else:
        log_path.write_text("")
    torch.cuda.reset_peak_memory_stats(device)
    run_started = time.perf_counter()

    for epoch in range(start_epoch, train_cfg["epochs"]):
        model.train()
        epoch_start = time.perf_counter()
        loss_sum, steps = 0.0, 0
        for batch in train_loader:
            rgb, target, _ = _to_device(batch, device)
            with torch.no_grad():
                guidance = drop_privileged(prior_guidance(fusion, rgb, target), dropout)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(rgb, guidance)
            loss = pixel_loss(prediction, target) + 0.05 * edge_loss(prediction, target)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            steps += 1

        val = evaluate(model, fusion, val_loader, device)
        overall = sum(v["psnr"] for v in val.values()) / len(val)
        elapsed = time.perf_counter() - run_started
        record = {
            "epoch": epoch, "step": (epoch + 1) * steps, "device": str(device),
            "train_loss": loss_sum / max(steps, 1), "validation_by_subset": val,
            "validation_overall_psnr": overall, "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - epoch_start, "training_elapsed_seconds": elapsed,
            "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
            "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
        }
        if scheduler is not None:
            scheduler.step()
            record["next_learning_rate"] = scheduler.get_last_lr()[0]
        print(json.dumps(record, sort_keys=True), flush=True)
        _log_record(log_path, record)
        artifact = {"teacher_name": "T_priv_v3", "epoch": epoch, "step": (epoch + 1) * steps,
                    "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "fusion": {k: v.detach().cpu().clone() for k, v in fusion.state_dict().items()},
                    "validation_by_subset": val, "validation_overall_psnr": overall}
        if scheduler is not None:
            artifact.update(
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                rng=_rng_checkpoint(),
                best_validation_psnr=max(best_psnr, overall),
            )
        save_checkpoint(out / "checkpoints" / "last.pt", artifact)
        if overall > best_psnr:
            best_psnr = overall
            artifact["best_validation_psnr"] = best_psnr
            save_checkpoint(out / "checkpoints" / "best.pt", artifact)

    final_hash = state_hash(fusion.state_dict())
    report = {"epochs": train_cfg["epochs"], "training_seconds": time.perf_counter() - run_started,
              "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
              "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
              "fusion_checkpoint": str(cal_path) if cal_path is not None else None, "fusion_sha256_before": frozen_hash,
              "fusion_sha256_after": final_hash, "fusion_hash_unchanged": frozen_hash == final_hash,
              "teacher_parameters": parameter_count(model), "fusion_parameters": parameter_count(fusion)}
    (out / "training_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if frozen_hash != final_hash:
        raise RuntimeError("frozen fusion state changed")


if __name__ == "__main__":
    main()
