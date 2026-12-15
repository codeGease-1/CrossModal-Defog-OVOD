"""Run the six preflight-locked Phase 3C-2 jobs with local writeback."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
import time

import torch
from torch.utils.data import DataLoader
import yaml

from pphd.baselines.models import build_baseline
from pphd.engine import trainer
from pphd.models import PureRGBStudent, RGBTeacher
from scripts.evaluate_phase2a_clean624_cos import verify_dataset
from scripts.prepare_phase3c2_closure import (
    CONTROL, COUNTS, E0, JOBS, LOCAL, MIX, OUT, RGB, ROOT, SOURCE, TEST_COUNTS,
    atomic_json, cache_dir, manifest, read, sha256,
)
from scripts.run_phase3b_final_unified_hold80 import publish_checkpoint_directory
from scripts.run_phase3c1_rrshid import load_checkpoint, publish_history
from scripts.train_phase3c2_external import dataset, run_external

RECOVERY_INTERVAL = 25
KINDS = ("last", "best")


def log(domain, arm, stage, **kwargs):
    row = dict(domain=domain, arm=arm, stage=stage, unix_time=time.time(), **kwargs)
    line = json.dumps(row, allow_nan=False)
    with (CONTROL / "stages.jsonl").open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def rows_at(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def snapshot(scratch, destination, completed):
    checkpoint_dir = scratch / "checkpoints"
    target = destination / "recovery" / f"epoch_{completed:03d}"
    publish_history(scratch / "metrics.jsonl", destination / "metrics.jsonl", completed)
    if not target.exists():
        publish_checkpoint_directory(checkpoint_dir, target)


def checkpoint_for(directory, arm, kind):
    folder = directory / "checkpoints"
    if arm == RGB:
        folder /= "T_rgb"
    return folder / f"{kind}.pt"


def score(row, arm):
    if arm not in (RGB, E0):
        return row["val_overall"]["psnr"]
    measures = row["evaluation_by_subset"]
    if arm == RGB:
        measures = measures["T_rgb"]
    return sum(x["psnr"]*x["count"] for x in measures.values())/sum(x["count"] for x in measures.values())


def use_local_recovery(destination, arm, old):
    pointer = destination / "local_attempt.json"
    if not pointer.is_file():
        return old
    scratch = Path(read(pointer)["path"])
    assert scratch.resolve().is_relative_to(LOCAL.resolve())
    last, best = [scratch / "checkpoints" / f"{k}.pt" for k in KINDS]
    if not last.exists() or not best.exists():
        return old
    state = load_checkpoint(last)
    epoch = state["epoch"] + 1
    current = load_checkpoint(old)["epoch"] + 1 if old.is_file() else 0
    if epoch <= current:
        return old
    rows = rows_at(scratch / "metrics.jsonl")[:epoch]
    assert [row["epoch"] for row in rows] == list(range(epoch))
    expected = max(range(epoch), key=lambda i: score(rows[i], arm))
    if load_checkpoint(best)["epoch"] != expected:
        if expected != epoch - 1:
            return old
        # An interruption can occur after writing Last but before writing the identical new Best.
        restore = scratch / "checkpoints" / f"best_recovered_epoch_{epoch}.pt"
        shutil.copy2(last, restore)
        original = best.with_name(f"best_before_reconcile_{time.time_ns()}.pt")
        best.rename(original)
        restore.rename(best)
    if arm == RGB:
        teacher = scratch / "checkpoints/T_rgb"
        if not all((teacher / f"{k}.pt").is_file() for k in KINDS):
            return old
        if (load_checkpoint(teacher/"last.pt")["epoch"], load_checkpoint(teacher/"best.pt")["epoch"]) != (epoch-1, expected):
            return old
    snapshot(scratch, destination, epoch)
    if epoch == 100:
        folder = destination / "checkpoints"
        publish_checkpoint_directory(scratch / "checkpoints", folder)
        return folder / "last.pt"
    return destination / "recovery" / f"epoch_{epoch:03d}/last.pt"


def train_worker(domain, arm, config, scratch):
    cfg = yaml.safe_load(config.read_text())
    training = cfg["training"]
    destination = OUT[domain] / arm
    assert training["output_dir"] == str(destination)
    assert cfg["data"]["root"] == str(cache_dir(domain))
    assert (cfg["data"]["train_split"], cfg["data"]["eval_split"]) == ("train", "val")
    local = scratch / "checkpoints"
    history = scratch / "metrics.jsonl"
    previous = None
    resume = Path(training["resume"]) if training.get("resume") else None
    if resume:
        shutil.copytree(resume.parent, local)
        shutil.copy2(destination / "metrics.jsonl", history)
        previous = load_checkpoint(resume)["epoch"]
    if cfg["mode"] == "external":
        def sync(epoch):
            if epoch < training["epochs"] and epoch % RECOVERY_INTERVAL == 0:
                snapshot(scratch, destination, epoch)
        run_external(cfg, history, local, resume, sync)
    else:
        original_save, original_log = trainer.save_checkpoint, trainer._log_record
        target = destination / "checkpoints"

        def save_local(path, state):
            nonlocal previous
            path = Path(path)
            if not path.is_relative_to(target):
                original_save(path, state)
                return
            epoch = state["epoch"]
            if previous is not None and epoch == previous + 1 and epoch % RECOVERY_INTERVAL == 0:
                snapshot(scratch, destination, epoch)
            original_save(local / path.relative_to(target), state)
            previous = epoch

        def log_local(path, record):
            assert Path(path) == destination / "metrics.jsonl"
            original_log(history, record)

        trainer.save_checkpoint = save_local
        trainer._log_record = log_local
        trainer.run_training(config)
    publish_history(history, destination / "metrics.jsonl")
    publish_checkpoint_directory(local, destination / "checkpoints")


def train(domain, arm, config):
    destination = OUT[domain] / arm
    destination.mkdir(parents=True, exist_ok=True)
    clock = destination / "wall.json"
    if clock.exists():
        return read(clock)
    checkpoint = destination / "checkpoints/last.pt"
    if not checkpoint.exists():
        generations = sorted((destination / "recovery").glob("epoch_*/last.pt"))
        if generations:
            checkpoint = generations[-1]
        checkpoint = use_local_recovery(destination, arm, checkpoint)
    completed = load_checkpoint(checkpoint)["epoch"] + 1 if checkpoint.exists() else 0
    history = destination / "metrics.jsonl"
    rows = rows_at(history)
    assert [row["epoch"] for row in rows[:completed]] == list(range(completed))
    if len(rows) > completed:
        shutil.copy2(history, history.with_name(f"interrupted_metrics_{time.time_ns()}.jsonl"))
        publish_history(history, history, completed)
    clocks = [r["training_elapsed_seconds"] for r in rows[:completed]]
    elapsed = (clocks[-1] + sum(a for a, b in zip(clocks, clocks[1:]) if b < a)) if clocks else 0.0
    if completed < 100:
        if completed:
            cfg = yaml.safe_load(config.read_text())
            cfg["training"]["resume"] = str(checkpoint)
            config = destination / f"resume_{completed}_{time.time_ns()}.yaml"
            with config.open("x") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
        scratch = Path(mkdtemp(dir=LOCAL, prefix=f"{domain}_{arm}_"))
        atomic_json(destination / "local_attempt.json", {"path": str(scratch), "resume_epoch": completed})
        log(domain, arm, "train_start", completed_epochs=completed)
        started = time.monotonic()
        console = scratch / "training.log"
        with console.open("x") as stream:
            subprocess.run([sys.executable, "-u", "-m", "scripts.run_phase3c2_closure",
                            "--worker", domain, arm, str(config), str(scratch)], check=True,
                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        shutil.copy2(console, destination / f"training_from_{completed}_{time.time_ns()}.log")
        elapsed += time.monotonic() - started
    wall = {"seconds": elapsed, "resumed_from_epoch": completed}
    atomic_json(clock, wall)
    log(domain, arm, "train_done", **wall)
    return wall


def validate_history(domain, arm, training, rows):
    assert [row["epoch"] for row in rows] == list(range(100))
    batch = training["batch_size"]
    assert rows[-1]["step"] == 100*math.ceil(COUNTS[domain][0]/batch)
    for i, row in enumerate(rows):
        if arm in (RGB, E0):
            lr = 2e-4 if i < 80 else 1e-6 + (2e-4 - 1e-6)*(1+math.cos(math.pi*(i-80)/20))/2
            expected_after = 1e-6
        elif arm == MIX:
            lr = 2e-6 + (2e-4 - 2e-6)*(1+math.cos(math.pi*i/100))/2
            expected_after = 2e-6
        else:
            lr = expected_after = 2e-4
        assert math.isclose(row["learning_rate"], lr, rel_tol=1e-12, abs_tol=1e-15)
        if arm in (RGB, E0):
            measures = row["evaluation_by_subset"]
            if arm == RGB:
                measures = measures["T_rgb"]
            assert sum(x["count"] for x in measures.values()) == COUNTS[domain][1]
        else:
            assert row["val_overall"]["count"] == COUNTS[domain][1]
    assert rows[-1]["next_learning_rate"] == expected_after


@torch.inference_mode()
def evaluate(domain, arm, cfg, time_record):
    destination = OUT[domain] / arm
    output = destination / "test_metrics.json"
    if output.exists():
        return
    rows = rows_at(destination / "metrics.jsonl")
    validate_history(domain, arm, cfg["training"], rows)
    best = max(range(len(rows)), key=lambda i: score(rows[i], arm))
    models, result, hashes = {}, {}, {}
    for kind, epoch in (("last", 99), ("best", best)):
        path = checkpoint_for(destination, arm, kind)
        state = load_checkpoint(path)
        assert state["epoch"] == epoch
        if arm == RGB:
            model = RGBTeacher(cfg["teachers"]["base_dim"], cfg["teachers"]["depths"])
            full_path = destination / "checkpoints" / f"{kind}.pt"
            full_state = load_checkpoint(full_path)
            assert full_state["epoch"] == epoch and full_state["scheduler"]["last_epoch"] == epoch+1
            assert all(torch.equal(tensor, state["model"][name]) for name, tensor in full_state["teachers"]["rgb"].items())
            hashes[str(full_path.relative_to(ROOT))] = sha256(full_path)
        elif arm == E0:
            model = PureRGBStudent(**cfg["student"])
            assert state["scheduler"]["last_epoch"] == epoch+1
        else:
            model = build_baseline(arm)
            if arm == MIX:
                assert state["scheduler"]["last_epoch"] == epoch+1
        model.load_state_dict(state["student" if arm == E0 else "model"])
        models[kind] = model.cuda().eval()
        digest = sha256(path)
        hashes[str(path.relative_to(ROOT))] = digest
        result[kind] = {"epoch": epoch+1, "checkpoint_sha256": digest}

    log(domain, arm, "test_start", best_epoch=best + 1)
    started = time.monotonic()
    test = dataset(cfg["data"], "test", SOURCE[domain])
    if domain == "sate":
        verify_dataset(test, manifest(domain), "test", SOURCE[domain])
    counts = TEST_COUNTS[domain]
    loader = DataLoader(test, batch_size=1, num_workers=4, shuffle=False, pin_memory=True)
    totals = {k: {t: [0, 0.0, 0.0] for t in (*counts, "Overall")} for k in KINDS}
    for batch in loader:
        x, y = [batch[n].cuda(non_blocking=True) for n in ("input", "target")]
        tier = batch["subset"][0]
        for kind, model in models.items():
            pred = model(x)
            if cfg["mode"] == "external":
                pred = pred.float().clamp(0, 1)
            psnr, ssim = trainer._metric_batch(pred, y)
            p, s = float(psnr[0]), float(ssim[0])
            for name in (tier, "Overall"):
                bucket = totals[kind][name]
                bucket[0] += 1
                bucket[1] += p
                bucket[2] += s
    for kind, bins in totals.items():
        assert {t: bins[t][0] for t in counts} == counts and bins["Overall"][0] == sum(counts.values())
        result[kind]["metrics"] = {t: dict(count=n, psnr=p/n, ssim=s/n) for t, (n,p,s) in bins.items()}
    tail = [score(row, arm) for row in rows[-5:]]
    record = dict(test=result, best_epoch=best+1, checkpoint_hashes=hashes, training_wall=time_record,
                  test_seconds=time.monotonic()-started, validation_psnr_96_to_100=tail,
                  validation_psnr_range=max(tail)-min(tail), config=cfg)
    if arm == E0:
        record["distillation_teacher_sha256"] = sha256(checkpoint_for(OUT[domain]/RGB, RGB, "last"))
    atomic_json(output, record)
    log(domain, arm, "test_done", last=result["last"]["metrics"]["Overall"],
        best=result["best"]["metrics"]["Overall"])


def verify_job(preflight, domain, arm, config):
    assert sha256(config) == preflight["configs_sha256"][str(config.relative_to(ROOT))]
    cache = CONTROL / f"{domain}_cache.json"
    assert sha256(cache) == preflight["cache"][domain]["index_sha256"]
    index = read(cache)
    assert len(index) == 2*sum(COUNTS[domain])
    for path, info in index.items():
        cached = cache_dir(domain) / path
        assert cached.stat().st_size == info["bytes"] and sha256(cached) == info["sha256"], cached
    manifest(domain)
    if arm == E0:
        td = OUT[domain] / RGB
        assert sha256(checkpoint_for(td, RGB, "last")) == read(td / "test_metrics.json")["test"]["last"]["checkpoint_sha256"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=4, metavar=("DOMAIN", "ARM", "CONFIG", "SCRATCH"))
    args = parser.parse_args()
    if args.worker:
        domain, arm, config, scratch = args.worker
        train_worker(domain, arm, Path(config), Path(scratch))
        return
    with (CONTROL / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
        preflight = read(CONTROL / "preflight.json")
        assert [(j["domain"], j["arm"]) for j in preflight["jobs"]] == list(JOBS)
        assert read(CONTROL / "mix_smoke.json")["batch"] == 8
        for job in preflight["jobs"]:
            domain, arm, config = job["domain"], job["arm"], ROOT/job["config"]
            if (OUT[domain] / arm / "test_metrics.json").is_file():
                continue
            verify_job(preflight, domain, arm, config)
            evaluate(domain, arm, yaml.safe_load(config.read_text()), train(domain, arm, config))
        log("all", "all", "training_done")


if __name__ == "__main__":
    main()
