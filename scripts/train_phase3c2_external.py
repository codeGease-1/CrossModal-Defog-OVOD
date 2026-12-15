"""Train the Phase 3C-2 external models with their pinned recipes."""
import json
from argparse import Namespace
from pathlib import Path
import time

import torch

from pphd.baselines.mixdehazenet_loss import MixDehazeNetLoss
from pphd.baselines.models import build_baseline
from pphd.data import RRSHID, SateHaze1k
from pphd.engine.trainer import (
    _charbonnier_edge, _restore_rng, _rng_checkpoint, save_checkpoint,
)
from scripts.prepare_phase3c2_closure import CONTROL, MIX, read, sha256
from scripts.train_sota_baselines import evaluate, make_loader, seed_all


def dataset(data, split, root=None):
    cls = SateHaze1k if data["dataset"] == "satehaze1k" else RRSHID
    options = {}
    if cls is SateHaze1k:
        options["subsets"] = ("Thin", "Moderate", "Thick") if split == "test" else "all"
    return cls(
        root or data["root"], split=split, crop_size=data["crop_size"] if split == "train" else None,
        augment=split == "train", clear_fraction=data["clear_fraction"] if split == "train" else 0.0,
        seed=42, split_manifest=data["split_manifest"], **options,
    )


def contrast_loss():
    from torchvision.models import ResNet152_Weights

    url = ResNet152_Weights.IMAGENET1K_V1.url
    weights = Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]
    expected = read(CONTROL / "mix_smoke.json")["resnet152_v1_sha256"]
    assert sha256(weights) == expected
    return MixDehazeNetLoss().cuda().train()


def run_external(cfg, history_path, checkpoints, resume, sync):
    training = cfg["training"]
    seed_all(training["seed"])
    device = torch.device("cuda")
    mix = cfg["name"] == MIX
    model = build_baseline(cfg["name"]).to(device)
    criterion = contrast_loss() if mix else None
    args = Namespace(batch_size=training["batch_size"], workers=training["num_workers"])
    train_loader = make_loader(dataset(cfg["data"], "train"), args, True)
    val_loader = make_loader(dataset(cfg["data"], "val"), args, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                                  weight_decay=training["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=training["epochs"], eta_min=training["min_lr"]
    ) if mix else None
    amp = training["amp"] == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best_psnr, start_epoch = -float("inf"), 0
    step = 0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
            for name, value in criterion.named_buffers():
                value.copy_(state["contrast_buffers"][name])
        train_loader.generator.set_state(state["sampler_rng"].cpu())
        _restore_rng(state["rng"])
        best_psnr, start_epoch, step = state["best_psnr"], state["epoch"] + 1, state["step"]
    started = time.monotonic()
    for epoch in range(start_epoch, training["epochs"]):
        begin = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        running = 0.0
        for batch in train_loader:
            x = batch["input"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            micro = training["micro_batch_size"]
            for offset in range(0, len(x), micro):
                inputs, targets = x[offset:offset+micro], y[offset:offset+micro]
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    pred = model(inputs)
                    loss = criterion(pred.float(), targets, inputs) if mix else _charbonnier_edge(pred.float(), targets)[0]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite loss at epoch {epoch + 1}, step {step + 1}")
                weight = len(inputs) / len(x)
                scaler.scale(loss * weight).backward()
                running += float(loss.detach()) * weight
            scaler.step(optimizer)
            scaler.update()
            step += 1

        val = evaluate(model, val_loader, device)
        count = sum(item["count"] for item in val.values())
        assert count == len(val_loader.dataset)
        overall = {"count": count, **{
            key: sum(item[key]*item["count"] for item in val.values())/count for key in ("psnr", "ssim")
        }}
        score = overall["psnr"]
        improved = score > best_psnr
        best_psnr = max(best_psnr, score)
        if scheduler:
            scheduler.step()
        record = {
            "epoch": epoch, "step": step, "train_loss": running/len(train_loader),
            "val": val, "val_overall": overall, "learning_rate": lr,
            "next_learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.monotonic()-begin,
            "training_elapsed_seconds": time.monotonic()-started,
        }
        with history_path.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "sampler_rng": train_loader.generator.get_state(), "rng": _rng_checkpoint(),
            "epoch": epoch, "step": step, "best_psnr": best_psnr, "metrics": record,
        }
        if scheduler:
            state["scheduler"] = scheduler.state_dict()
            state["contrast_buffers"] = {name: value.detach().cpu() for name, value in criterion.named_buffers()}
        save_checkpoint(checkpoints / "last.pt", state)
        if improved:
            save_checkpoint(checkpoints / "best.pt", state)
        sync(epoch + 1)
        print(json.dumps(record, allow_nan=False), flush=True)
