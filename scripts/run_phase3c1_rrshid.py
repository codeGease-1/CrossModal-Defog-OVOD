"""Continue the locked RRSHID ladder after train-only fusion calibration."""
import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from pphd.data import RRSHID
from pphd.data.rrshid import RRSHID_TIERS
from pphd.engine import trainer
from pphd.models import JointThreePriorFusion, PrivilegedTeacher, PureRGBStudent, RGBTeacher
from scripts.calibrate_gate2_fusion import state_hash
from scripts.prepare_phase3c1_rrshid import (
    ARMS, CACHE, CONFIG, DEPENDENCIES, FUSION, H, MANIFEST, PREFIX, PRIV,
    RGB, ROOT, RUN, SOURCE, TEACHERS, artifact, atomic_json, locked_manifest, read, sha256,
)
from scripts.run_phase3b_final_unified_hold80 import publish_checkpoint_directory

KINDS = ("last", "best")
TIERS = tuple(RRSHID_TIERS.values())
TEST_COUNTS = dict(Thin=63, Moderate=292, Thick=85)
RECOVERY_INTERVAL = 20


def log(arm, stage, **details):
    row = dict(arm=arm, stage=stage, unix_time=time.time(), **details)
    line = json.dumps(row, allow_nan=False)
    with (RUN / "stages.jsonl").open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def verify_preflight():
    manifest = locked_manifest()
    preflight = read(RUN / "preflight.json")
    assert preflight["manifest_sha256"] == manifest["manifest_sha256"]
    for arm in ARMS:
        path = CONFIG / f"{arm}.yaml"
        assert sha256(path) == preflight["configs_sha256"][str(path.relative_to(ROOT))]
    index_path = RUN / "cache_index.json"
    assert sha256(index_path) == preflight["cache_index_sha256"]
    index = read(index_path)
    assert len(index) == 5226 == preflight["cache_files"]
    for path, row in index.items():
        cached = CACHE / path
        assert cached.stat().st_size == row["bytes"] and sha256(cached) == row["sha256"], cached
    return preflight


def wait_for_calibration():
    status = RUN / "H_stage.json"
    while not status.is_file():
        pid = int((RUN / "H_supervisor.pid").read_text())
        proc = Path(f"/proc/{pid}/stat")
        if not proc.is_file() or proc.read_text().split(") ", 1)[1].startswith("Z"):
            raise RuntimeError("H calibration stopped without a completion record")
        time.sleep(15)
    record = read(status)
    assert record["exit_code"] == 0
    report = read(RUN / H / "calibration_report.json")
    assert report["epochs"] == 15 and report["training_images"] == 2173 and report["steps"] == 15 * 272
    checkpoint = load_checkpoint(FUSION)
    assert checkpoint["epochs"] == 15 and state_hash(checkpoint["fusion"]) == report["final_state_sha256"]
    return report, record


def split_loader(split):
    root = SOURCE if split == "test" else CACHE
    data = RRSHID(root, split=split, crop_size=None, augment=False, clear_fraction=0,
                  split_manifest=MANIFEST)
    return DataLoader(data, batch_size=1, num_workers=4, shuffle=False, pin_memory=True)


@torch.inference_mode()
def diagnose_fusion(report, clock):
    result = RUN / H / "test_metrics.json"
    if result.is_file():
        assert read(result)["frozen_checkpoint_sha256"] == sha256(FUSION)
        return
    now = time.monotonic()
    cfg = yaml.safe_load((CONFIG / f"{H}.yaml").read_text())
    fusion = JointThreePriorFusion(**cfg["teachers"]["fusion"]).cuda()
    fusion.load_state_dict(load_checkpoint(FUSION)["fusion"])
    trainer.freeze_module(fusion)
    metrics = {}
    for split, expected in (("train", 2173), ("val", 440), ("test", 440)):
        log(H, "fusion_diagnostics_start", split=split)
        stats = defaultdict(list)
        simplex_error = 0.0
        for batch in split_loader(split):
            rgb = batch["input"].cuda(non_blocking=True)
            values, weights = fusion(rgb, return_weights=True)
            simplex_error = max(simplex_error, float((weights.sum(1) - 1).abs().amax()))
            flattened = weights[0].reshape(3, -1)
            winner = torch.bincount(flattened.argmax(0), minlength=3).float() / flattened.shape[1]
            vector = torch.cat((values.mean().view(1), flattened.mean(1), winner,
                                (flattened < 0.01).float().mean(1), (flattened > 0.99).float().mean(1)))
            row = vector.cpu().numpy()
            tier = RRSHID_TIERS[batch["name"][0].split("/", 1)[0]]
            stats[tier].append(row)
            stats["Overall"].append(row)
        assert set(stats) == {*TIERS, "Overall"} and len(stats["Overall"]) == expected
        split_rows = {}
        for tier in (*TIERS, "Overall"):
            raw = np.stack(stats[tier])
            mean = raw.mean(0, dtype=np.float64)
            routes = ("DCP", "local_contrast", "rgb_color_difference")
            split_rows[tier] = {
                "count": len(raw), "mean_h": float(mean[0]),
                "mean_route": dict(zip(routes, mean[1:4].tolist())),
                "winner_fraction": dict(zip(routes, mean[4:7].tolist())),
                "weight_below_0_01": dict(zip(routes, mean[7:10].tolist())),
                "weight_above_0_99": dict(zip(routes, mean[10:13].tolist())),
                "route_image_mean_p05": dict(zip(routes, np.quantile(raw[:, 1:4], 0.05, axis=0).tolist())),
                "route_image_mean_p95": dict(zip(routes, np.quantile(raw[:, 1:4], 0.95, axis=0).tolist())),
            }
        if split == "test":
            assert {tier: split_rows[tier]["count"] for tier in TIERS} == TEST_COUNTS
        means = [split_rows[t]["mean_h"] for t in TIERS]
        metrics[split] = {
            "tiers": split_rows, "maximum_simplex_error": simplex_error,
            "strictly_increasing_h": all(a < b for a, b in zip(means, means[1:])),
        }
        log(H, "fusion_diagnostics_done", split=split, overall_h=split_rows["Overall"]["mean_h"])
    atomic_json(result, {
        "calibration": report, "time": clock,
        "frozen_checkpoint_sha256": sha256(FUSION),
        "initial_checkpoint_sha256": sha256(RUN / H / "fusion_initial.pt"),
        "splits": metrics, "diagnostics_seconds": time.monotonic() - now,
    })
    log(H, "test_done", confirmed_train_only_fit=True)


def publish_history(local_log, target, completed=None):
    lines = local_log.read_text().splitlines(keepends=True)
    if completed is not None:
        assert len(lines) >= completed
        lines = lines[:completed]
    temporary = target.with_suffix(".jsonl.stage")
    temporary.write_text("".join(lines))
    temporary.replace(target)


def train_worker(arm, config, scratch):
    cfg = yaml.safe_load(config.read_text())
    training = cfg["training"]
    directory = RUN / arm
    assert Path(training["output_dir"]) == directory
    assert cfg["data"]["root"] == str(CACHE)
    assert (cfg["data"]["train_split"], cfg["data"]["eval_split"]) == ("train", "val")
    target = directory / "checkpoints"
    history = directory / "metrics.jsonl"
    local_log = scratch / "metrics.jsonl"
    local = scratch / "checkpoints"
    original_save = trainer.save_checkpoint
    original_log = trainer._log_record
    previous_epoch = None
    if training["resume"]:
        resume_path = Path(training["resume"])
        shutil.copytree(resume_path.parent, local)
        shutil.copy2(history, local_log)
        previous_epoch = load_checkpoint(local / "last.pt")["epoch"]

    def save_local(path, state):
        nonlocal previous_epoch
        path = Path(path)
        if not path.is_relative_to(target):
            original_save(path, state)
            return
        epoch = state["epoch"]
        if previous_epoch is not None and epoch == previous_epoch + 1 and epoch % RECOVERY_INTERVAL == 0:
            snapshot = directory / "recovery" / f"epoch_{epoch:03d}"
            if not snapshot.exists():
                # Publish the matching history first. If copying weights fails,
                # the supervisor truncates any extra rows to the last valid checkpoint.
                publish_history(local_log, history, epoch)
                publish_checkpoint_directory(local, snapshot)
        original_save(local / path.relative_to(target), state)
        previous_epoch = epoch

    def log_local(path, record):
        assert Path(path) == history
        original_log(local_log, record)

    trainer.save_checkpoint = save_local
    trainer._log_record = log_local
    trainer.run_training(config)
    publish_history(local_log, history)
    publish_checkpoint_directory(local, target)


def train(arm, config):
    directory = RUN / arm
    directory.mkdir(parents=True, exist_ok=True)
    wall = directory / "wall.json"
    if wall.is_file():
        return read(wall)
    checkpoint = directory / "checkpoints/last.pt"
    if not checkpoint.exists():
        snapshots = sorted((directory / "recovery").glob("epoch_*/last.pt"))
        if snapshots:
            checkpoint = snapshots[-1]
    history = directory / "metrics.jsonl"
    lines = history.read_text().splitlines(keepends=True) if history.exists() else []
    completed = 0
    if checkpoint.is_file():
        state = load_checkpoint(checkpoint)
        completed = state["epoch"] + 1
        assert state["scheduler"]["last_epoch"] == completed
    assert [json.loads(line)["epoch"] for line in lines[:completed]] == list(range(completed))
    if len(lines) > completed:
        shutil.copy2(history, directory / f"metrics_interrupted_{time.time_ns()}.jsonl")
        history.write_text("".join(lines[:completed]))
    logged = [json.loads(line)["training_elapsed_seconds"] for line in lines[:completed]]
    recovered = (logged[-1] + sum(a for a, b in zip(logged, logged[1:]) if b < a)) if logged else 0.0
    if completed == 100:
        value = {"seconds": recovered, "recovered_epochs": 100}
        atomic_json(wall, value)
        return value
    if completed:
        cfg = yaml.safe_load(config.read_text())
        cfg["training"]["resume"] = str(checkpoint)
        config = directory / f"resume_{completed}_{time.time_ns()}.yaml"
        with config.open("x") as stream:
            yaml.safe_dump(cfg, stream, sort_keys=False)
    log(arm, "train_start", completed_epochs=completed)
    started = time.monotonic()
    scratch = Path(mkdtemp(dir="/tmp", prefix=f"{PREFIX}_{arm}_"))
    console = scratch / "training.log"
    atomic_json(directory / "local_attempt.json", {"path": str(scratch), "completed_at_start": completed})
    with console.open("x") as stream:
        subprocess.run([sys.executable, "-u", "-m", "scripts.run_phase3c1_rrshid",
                        "--worker", arm, str(config), str(scratch)], check=True, cwd=ROOT,
                       stdout=stream, stderr=subprocess.STDOUT)
    shutil.copy2(console, directory / f"training_from_{completed}_{time.time_ns()}.log")
    seconds = time.monotonic() - started + recovered
    value = {"seconds": seconds, "recovered_epochs": completed}
    atomic_json(wall, value)
    log(arm, "train_done", seconds=seconds)
    return value


def validation_history(arm, cfg):
    rows = [json.loads(line) for line in (RUN / arm / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == list(range(100))
    vals = []
    for epoch, row in enumerate(rows):
        lr = 2e-4 if epoch < 80 else 1e-6 + (2e-4 - 1e-6) * (1 + math.cos(math.pi * (epoch - 80) / 20)) / 2
        assert math.isclose(row["learning_rate"], lr, abs_tol=1e-15, rel_tol=1e-12)
        values = row["evaluation_by_subset"]
        if arm in TEACHERS:
            values = values[TEACHERS[arm][1]]
        assert list(values) == ["RRSHID"] and values["RRSHID"]["count"] == 440
        vals.append(values["RRSHID"]["psnr"])
    assert rows[-1]["next_learning_rate"] == 1e-6
    assert rows[-1]["step"] == 100 * math.ceil(2173 / cfg["training"]["batch_size"])
    return vals


@torch.inference_mode()
def evaluate(arm, cfg, wall):
    folder = RUN / arm
    output = folder / "test_metrics.json"
    if output.exists():
        return
    validation = validation_history(arm, cfg)
    best = max(range(100), key=validation.__getitem__)
    models, hashes, result = {}, {}, {}
    fusion = None
    if arm == PRIV:
        fusion_state = load_checkpoint(FUSION)["fusion"]
        fusion = JointThreePriorFusion(**cfg["teachers"]["fusion"]).cuda()
        fusion.load_state_dict(fusion_state)
        trainer.freeze_module(fusion)
    for kind, epoch in (("last", 99), ("best", best)):
        path = artifact(arm, kind)
        state = load_checkpoint(path)
        assert state["epoch"] == epoch
        hashes[str(path.relative_to(RUN))] = sha256(path)
        if arm in TEACHERS:
            constructor = RGBTeacher if arm == RGB else PrivilegedTeacher
            model = constructor(cfg["teachers"]["base_dim"], cfg["teachers"]["depths"])
            model.load_state_dict(state["model"])
            if arm == PRIV:
                assert state_hash(state["fusion"]) == state_hash(fusion_state)
            full_path = folder / "checkpoints" / f"{kind}.pt"
            full_state = load_checkpoint(full_path)
            assert full_state["epoch"] == epoch and full_state["scheduler"]["last_epoch"] == epoch+1
            assert state_hash(full_state["teachers"][TEACHERS[arm][0]]) == state_hash(state["model"])
            hashes[str(full_path.relative_to(RUN))] = sha256(full_path)
        else:
            model = PureRGBStudent(**cfg["student"])
            model.load_state_dict(state["student"])
            assert state["scheduler"]["last_epoch"] == epoch + 1
        models[kind] = model.cuda().eval()
        result[kind] = {"epoch": epoch + 1, "checkpoint_sha256": hashes[str(path.relative_to(RUN))]}

    log(arm, "test_start", best_epoch=best + 1, checkpoints=hashes)
    started = time.monotonic()
    totals = {k: {t: [0, 0.0, 0.0] for t in (*TIERS, "Overall")} for k in KINDS}
    for batch in split_loader("test"):
        rgb, target, _ = trainer._to_device(batch, torch.device("cuda"))
        tier = batch["subset"][0]
        guidance = fusion(rgb) if fusion is not None else None
        for kind, model in models.items():
            prediction = model(rgb, guidance) if guidance is not None else model(rgb)
            psnr, ssim = trainer._metric_batch(prediction, target)
            p, s = float(psnr[0]), float(ssim[0])
            for group in (tier, "Overall"):
                stats = totals[kind][group]
                stats[0] += 1
                stats[1] += p
                stats[2] += s
    for kind in KINDS:
        assert {t: totals[kind][t][0] for t in TIERS} == TEST_COUNTS
        assert totals[kind]["Overall"][0] == 440
        result[kind]["metrics"] = {g: {"count": n, "psnr": p/n, "ssim": s/n}
                                    for g, (n, p, s) in totals[kind].items()}
    tail = validation[-5:]
    output_data = {
        "arm": arm, "test": result, "best_epoch": best + 1,
        "validation_psnr_96_to_100": tail, "validation_psnr_range": max(tail)-min(tail),
        "training_wall": wall, "test_seconds": time.monotonic()-started,
        "final_checkpoint_sha256": hashes,
    }
    teacher = DEPENDENCIES.get(arm)
    if teacher:
        output_data["distillation_teacher_sha256"] = sha256(artifact(teacher, "last"))
    if arm == PRIV or teacher == PRIV:
        output_data["frozen_fusion_sha256"] = sha256(FUSION)
    atomic_json(output, output_data)
    log(arm, "test_done", last=result["last"]["metrics"]["Overall"], best=result["best"]["metrics"]["Overall"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3, metavar=("ARM", "CONFIG", "SCRATCH"))
    args = parser.parse_args()
    if args.worker:
        arm, config, scratch = args.worker
        train_worker(arm, Path(config), Path(scratch))
        return
    with (RUN / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
        preflight = verify_preflight()
        log("all", "preflight_verified", cache_files=preflight["cache_files"])
        report, clock = wait_for_calibration()
        diagnose_fusion(report, clock)
        frozen_hash = read(RUN / H / "test_metrics.json")["frozen_checkpoint_sha256"]
        for arm in ARMS[1:]:
            if arm == PRIV or DEPENDENCIES.get(arm) == PRIV:
                assert sha256(FUSION) == frozen_hash
            dependency = DEPENDENCIES.get(arm)
            if dependency:
                teacher = read(RUN / dependency / "test_metrics.json")
                assert sha256(artifact(dependency, "last")) == teacher["test"]["last"]["checkpoint_sha256"]
            config = CONFIG / f"{arm}.yaml"
            cfg = yaml.safe_load(config.read_text())
            evaluate(arm, cfg, train(arm, config))
        log("all", "done")


if __name__ == "__main__":
    main()
