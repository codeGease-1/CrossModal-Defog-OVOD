"""Train and immediately evaluate the nine Phase 2B student recipes on one GPU."""
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from pphd.data import SateHaze1k
from pphd.engine.trainer import evaluate_student
from pphd.models import PureRGBStudent
from scripts.evaluate_phase2a_clean624_cos import verify_dataset
from scripts.prepare_phase2b_from_last import (
    ARMS, CONFIG, MANIFEST, ROOT, RUN, read_manifest, sha256, verify_assets, verify_configs,
)
from scripts.report_phase2b_from_last import write_report

TIERS = ("Thin", "Moderate", "Thick")
STEPS_PER_EPOCH = 78
EVIDENCE = ROOT / "evidence"


def atomic_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def event(arm, stage, **data):
    record = {"utc": datetime.now(timezone.utc).isoformat(), "arm": arm, "stage": stage, **data}
    line = json.dumps(record, ensure_ascii=False)
    with (EVIDENCE / "stages.jsonl").open("a", encoding="utf-8") as out:
        out.write(line + "\n")
    print(line, flush=True)


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def read_epochs(log, committed):
    if not log.exists() and committed == 0:
        return []
    lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
    assert len(lines) >= committed, (log, len(lines), committed)
    rows = [json.loads(line) for line in lines[:committed]]
    assert [row["epoch"] for row in rows] == list(range(committed))
    for epoch, row in enumerate(rows):
        assert row["step"] == (epoch + 1) * STEPS_PER_EPOCH
        assert row["evaluation_by_subset"]["Mixed"]["count"] == 158
        for key, step in (("learning_rate", epoch), ("next_learning_rate", epoch + 1)):
            lr = 1e-6 + (2e-4 - 1e-6) * (1 + math.cos(math.pi * step / 100)) / 2
            assert math.isclose(row[key], lr, rel_tol=1e-12), (log, epoch, key, row[key])
    if len(lines) > committed:
        stamp = time.time_ns()
        shutil.copy2(log, log.with_name(f"metrics_interrupted_{stamp}.jsonl"))
        repaired = log.with_suffix(".recovering")
        repaired.write_text("".join(lines[:committed]), encoding="utf-8")
        repaired.replace(log)
    return rows


def val_score(row):
    return row["evaluation_by_subset"]["Mixed"]["psnr"]


def elapsed_epochs(rows):
    total = 0.0
    previous = 0.0
    for row in rows:
        elapsed = row["training_elapsed_seconds"]
        if elapsed < previous:
            total += previous
        previous = elapsed
    return total + previous


def reconcile_best(directory, state, rows):
    best_epoch = max(range(len(rows)), key=lambda e: val_score(rows[e]))
    best_path = directory / "checkpoints/best.pt"
    if best_path.exists() and checkpoint(best_path)["epoch"] == best_epoch:
        return best_epoch
    if best_epoch != state["epoch"] or state["best_psnr"] != val_score(rows[best_epoch]):
        raise RuntimeError(f"Cannot recover expected Best checkpoint for epoch {best_epoch + 1}: {directory}")
    if best_path.exists():
        shutil.copy2(best_path, best_path.with_name(f"best_before_recovery_{time.time_ns()}.pt"))
    temp = best_path.with_suffix(".recovering")
    shutil.copy2(directory / "checkpoints/last.pt", temp)
    temp.replace(best_path)
    return best_epoch


def train(arm, config, config_path, directory):
    last_path = directory / "checkpoints/last.pt"
    log = directory / "metrics.jsonl"
    completed = 0
    rows = []
    if last_path.exists():
        last = checkpoint(last_path)
        completed = last["epoch"] + 1
        assert 1 <= completed <= 100
        assert last["step"] == completed * STEPS_PER_EPOCH
        assert last["scheduler"]["last_epoch"] == completed
        rows = read_epochs(log, completed)
        reconcile_best(directory, last, rows)
        del last
    elif directory.exists():
        recovery = EVIDENCE / f"{arm}_interrupted_no_checkpoint_{time.time_ns()}"
        directory.rename(recovery)
        event(arm, "preserved_incomplete_output", path=str(recovery))
    duration_file = directory / "training_wall.json"
    if completed == 100:
        if not duration_file.exists():
            atomic_json(duration_file, {"seconds": elapsed_epochs(rows), "basis": "committed epoch-loop times"})
        return

    if completed:
        config["training"]["resume"] = str(last_path)
        config_path = EVIDENCE / f"{arm}_resume_at_{completed}_{time.time_ns()}.yaml"
        with config_path.open("x") as out:
            yaml.safe_dump(config, out, sort_keys=False)
    console = EVIDENCE / f"{arm}_from_{completed}_{time.time_ns()}.log"
    event(arm, "train_start", completed_epochs=completed, console=str(console))
    started = time.perf_counter()
    with console.open("x") as out:
        subprocess.run(
            [sys.executable, "-u", "-m", "pphd.engine.trainer", "--config", str(config_path)],
            cwd=ROOT, check=True, stdout=out, stderr=subprocess.STDOUT,
        )
    seconds = elapsed_epochs(rows) + time.perf_counter() - started
    atomic_json(duration_file, {
        "seconds": seconds, "resumed_from_epoch": completed,
        "basis": "training command wall" if not completed else "earlier committed epoch-loop time plus final command wall",
    })
    event(arm, "train_done", seconds=seconds)


def evaluate(arm, config, directory, assets):
    log = directory / "metrics.jsonl"
    rows = read_epochs(log, 100)
    states = {kind: checkpoint(directory / "checkpoints" / f"{kind}.pt") for kind in ("last", "best")}
    best = reconcile_best(directory, states["last"], rows)
    if states["best"]["epoch"] != best:
        states["best"] = checkpoint(directory / "checkpoints/best.pt")
    assert states["last"]["epoch"] == 99
    assert states["last"]["scheduler"]["last_epoch"] == 100
    assert states["last"]["optimizer"]["param_groups"][0]["lr"] == 1e-6
    assert states["best"]["epoch"] == best
    assert states["best"]["scheduler"]["last_epoch"] == best + 1
    start = time.perf_counter()
    event(arm, "test_start", best_epoch=best + 1)
    root = Path(config["data"]["root"]).resolve()
    samples = SateHaze1k(root, split="test", crop_size=None, augment=False, clear_fraction=0,
                        split_manifest=MANIFEST)
    verify_dataset(samples, read_manifest(MANIFEST), "test", root)
    loader = DataLoader(samples, batch_size=1, num_workers=4, shuffle=False, pin_memory=True)
    device = torch.device("cuda")
    results = {}
    for kind, state in states.items():
        model = PureRGBStudent(**config["student"]).to(device)
        model.load_state_dict(state["student"])
        metrics = evaluate_student(model, loader, device)
        assert set(metrics) == set(TIERS) and all(metrics[t]["count"] == 45 for t in TIERS)
        metrics["Overall"] = {"count": 135, **{
            key: sum(metrics[t][key] * metrics[t]["count"] for t in TIERS) / 135
            for key in ("psnr", "ssim")
        }}
        results[kind] = {
            "epoch": state["epoch"] + 1,
            "checkpoint_sha256": sha256(directory / "checkpoints" / f"{kind}.pt"),
            "metrics": metrics,
        }
        del model
    tail = [val_score(row) for row in rows[-5:]]
    payload = {
        "arm": arm, "device": torch.cuda.get_device_name(), "frozen_asset_sha256": assets,
        "config_sha256": sha256(CONFIG / f"{arm}.yaml"),
        "training_wall": json.loads((directory / "training_wall.json").read_text()),
        "best_epoch": best + 1, "best_val_psnr": val_score(rows[best]),
        "last_five_val_psnr": tail, "last_five_val_range": max(tail) - min(tail),
        "evaluation_wall_seconds": time.perf_counter() - start,
        "test": results, "train_val_epochs": rows,
    }
    atomic_json(directory / "test_metrics.json", payload)
    event(arm, "test_done", last=results["last"]["metrics"]["Overall"]["psnr"],
          best=results["best"]["metrics"]["Overall"]["psnr"])
    return payload


def main():
    with (EVIDENCE / "phase2b.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assets = verify_assets()
        verify_configs()
        assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
        results = {}
        for arm in ARMS:
            directory = RUN / arm
            config_path = CONFIG / f"{arm}.yaml"
            result_path = directory / "test_metrics.json"
            if result_path.exists():
                record = json.loads(result_path.read_text())
                assert record["config_sha256"] == sha256(config_path) and record["frozen_asset_sha256"] == assets
                results[arm] = record
                continue
            try:
                config = yaml.safe_load(config_path.read_text())
                train(arm, config, config_path, directory)
                results[arm] = evaluate(arm, config, directory, assets)
            except Exception as error:
                event(arm, "failed", error=repr(error))
                raise
        write_report(ROOT, results, assets, atomic_json)
        event("Phase2B", "done", evaluated_arms=len(results))


if __name__ == "__main__":
    main()
