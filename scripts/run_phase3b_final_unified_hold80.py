"""Train the matched-schedule teachers and their frozen-teacher students."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import torch
import yaml

from pphd.data import SateHaze1k
from pphd.engine import trainer
from pphd.models import JointThreePriorFusion, PrivilegedTeacher, PureRGBStudent
from scripts.evaluate_phase2a_clean624_cos import verify_dataset
from scripts.phase3b_cached_entry import activate_cache, time_validation
from scripts.prepare_phase2b_from_last import EXPECTED_HASH, FUSION as SATE_FUSION
from scripts.prepare_phase3b_locked import (
    CONTROL, ROOT, RICE_RUN, SATE_MANIFEST, SATE_ROOT, locked_manifests, sha256,
)
from scripts.run_phase2b_from_last import atomic_json
from scripts.run_phase3b_fix_hold80 import SOURCES, aggregate
from scripts.run_phase3b_locked import loader, rice_loader, timings

PREFIX = "unified_hold80"
RUN = ROOT / "runs" / PREFIX
CONFIG = ROOT / "configs" / PREFIX
DOMAINS = ("rice", "sate")
TEACHER = "T_priv_hold80"
RECOVERY_INTERVAL = 20
STUDENTS = {"rice": ("E1_u80", "E2_u80", "E2_LL_J_u80"), "sate": ("E1_u80", "E2_LL_J_u80")}
TEACHER_CONFIGS = {
    "rice": ROOT / "configs/rice1_cos_locked/teachers/T_priv.yaml",
    "sate": ROOT / "configs/satehaze1k_clean624_cos/T_priv.yaml",
}
FUSIONS = {"rice": RICE_RUN / "H/fusion_calibrated.pt", "sate": SATE_FUSION}


def read(path):
    return json.loads(path.read_text())


def log(domain, arm, stage, **details):
    row = dict(domain=domain, arm=arm, stage=stage, unix_time=time.time(), **details)
    line = json.dumps(row, allow_nan=False)
    with (RUN / "stages.jsonl").open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def checkpoint_path(domain, arm, label):
    root = RUN / domain / arm / "checkpoints"
    if domain == "rice" and arm == TEACHER:
        root /= "T_priv"
    return root / f"{label}.pt"


def preflight(arms):
    manifests = dict(zip(DOMAINS, locked_manifests()))
    phase3b = read(ROOT / "reports/phase3b_rice1_and_clean624_baselines.json")
    hashes = {"rice": phase3b["rice1_H"]["fusion_sha256"], "sate": EXPECTED_HASH[SATE_FUSION]}
    assert all(sha256(FUSIONS[d]) == hashes[d] for d in DOMAINS)
    config_hashes = {}
    for domain in DOMAINS:
        folder = CONFIG / domain
        folder.mkdir(parents=True, exist_ok=True)
        cache = read(CONTROL / f"{domain}_cache.json")
        for arm in (TEACHER, *arms[domain]):
            teacher = arm == TEACHER
            source = TEACHER_CONFIGS[domain] if teacher else SOURCES[domain] / f"{arm.removesuffix('_u80')}.yaml"
            cfg = yaml.safe_load(source.read_text())
            tr = cfg["training"]
            required = dict(seed=42, epochs=100, batch_size=4 if teacher else 8, num_workers=8,
                            learning_rate=2e-4, weight_decay=1e-4, scheduler="cosine", min_lr=1e-6,
                            resume=None)
            assert all(tr.get(k) == v for k, v in required.items()), source
            assert cfg["mode"] == ("teachers" if teacher else "student")
            assert cfg["data"]["crop_size"] == 256 and cfg["data"]["clear_fraction"] == 0.05
            assert read(Path(cfg["data"]["split_manifest"])) == manifests[domain]
            root = Path(cfg["data"]["root"])
            expected = {str(root / row[key]) for name in ("train", "val")
                        for row in manifests[domain][name] for key in ("input", "target")}
            assert expected == set(cache)
            if teacher:
                assert tr["teacher_selection"] == ["privileged"]
                fusion = tr["fusion_checkpoint"] if domain == "rice" else cfg["fusion_checkpoint"]
                assert Path(fusion) == FUSIONS[domain]
                if domain == "rice":
                    assert tr["freeze_fusion"] is True
            else:
                assert cfg["active_teachers"] == ["privileged"] and Path(cfg["fusion_checkpoint"]) == FUSIONS[domain]
                cfg["teacher_checkpoints"] = {"privileged": str(checkpoint_path(domain, TEACHER, "last"))}
                cfg["name"] = arm
            tr.update(output_dir=str(RUN / domain / arm), hold_epochs=80)
            path = folder / f"{arm}.yaml"
            payload = yaml.safe_dump(cfg, sort_keys=False)
            if path.exists():
                assert path.read_text() == payload, path
            else:
                with path.open("x") as stream:
                    stream.write(payload)
            config_hashes[str(path.relative_to(ROOT))] = sha256(path)
        with ThreadPoolExecutor(12) as workers:
            assert all(workers.map(lambda row: sha256(Path(row["cache"])) == row["sha256"], cache.values()))
        log(domain, "preflight", "cache_verified", files=len(cache))
    atomic_json(RUN / "preflight.json", {
        "fusion_sha256": hashes, "configs_sha256": config_hashes,
        "manifest_sha256": {name: row["manifest_sha256"] for name, row in manifests.items()},
        "arms": arms,
    })


def publish_checkpoint_directory(staged, destination):
    """Publish a complete checkpoint generation on the persistent filesystem."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}_copy_{time.time_ns()}")
    shutil.copytree(staged, partial)
    partial.rename(destination)


def train_worker(domain, arm, config):
    activate_cache(CONTROL / f"{domain}_cache.json")
    cfg = yaml.safe_load(config.read_text())
    tr = cfg["training"]
    directory = RUN / domain / arm
    assert Path(tr["output_dir"]) == directory
    persistent = directory / "checkpoints"
    original_save = trainer.save_checkpoint
    with TemporaryDirectory(prefix=f"{PREFIX}_{domain}_{arm}_", dir="/tmp") as work:
        local = Path(work) / "checkpoints"
        previous_epoch = None
        if tr["resume"]:
            resume_dir = Path(tr["resume"]).parent
            shutil.copytree(resume_dir, local)
            previous_epoch = torch.load(local / "last.pt", map_location="cpu", weights_only=False)["epoch"]

        def cache_checkpoint(path, state):
            nonlocal previous_epoch
            path = Path(path)
            if not path.is_relative_to(persistent):
                original_save(path, state)
                return
            epoch = state["epoch"]
            if previous_epoch is not None and epoch == previous_epoch + 1 and epoch % RECOVERY_INTERVAL == 0:
                snapshot = directory / "recovery" / f"epoch_{epoch:03d}"
                if not snapshot.exists():
                    publish_checkpoint_directory(local, snapshot)
            original_save(local / path.relative_to(persistent), state)
            previous_epoch = epoch

        trainer.save_checkpoint = cache_checkpoint
        if domain == "sate" and arm == TEACHER:
            from scripts import train_tpriv_v3
            train_tpriv_v3.save_checkpoint = cache_checkpoint
            time_validation(train_tpriv_v3, ("evaluate",))
            sys.argv = [sys.argv[0], "--config", str(config)]
            train_tpriv_v3.main()
        else:
            time_validation(trainer, ("evaluate_student", "evaluate_teachers"))
            trainer.run_training(config)
        publish_checkpoint_directory(local, persistent)


def train(domain, arm, config):
    cfg = yaml.safe_load(config.read_text())
    directory = RUN / domain / arm
    assert Path(cfg["training"]["output_dir"]) == directory
    directory.mkdir(parents=True, exist_ok=True)
    wall = directory / "wall.json"
    if wall.exists():
        return directory
    checkpoint = directory / "checkpoints/last.pt"
    if not checkpoint.is_file():
        snapshots = sorted((directory / "recovery").glob("epoch_*/last.pt"))
        if snapshots:
            checkpoint = snapshots[-1]
    history = directory / "metrics.jsonl"
    records = history.read_text().splitlines(keepends=True) if history.exists() else []
    completed = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        completed = state["epoch"] + 1
        assert state["scheduler"]["last_epoch"] == completed
    assert [json.loads(x)["epoch"] for x in records[:completed]] == list(range(completed))
    if len(records) > completed:
        shutil.copy2(history, directory / f"metrics_interrupted_{time.time_ns()}.jsonl")
        history.write_text("".join(records[:completed]))
    elapsed = [json.loads(x)["training_elapsed_seconds"] for x in records[:completed]]
    recovered = (elapsed[-1] + sum(a for a, b in zip(elapsed, elapsed[1:]) if b < a)) if elapsed else 0.0
    consoles = sorted(directory.glob("train_from_*.log"))
    if completed == 100:
        atomic_json(wall, dict(seconds=recovered, logs=list(map(str, consoles)), basis="recovered epoch clock"))
        return directory
    if completed:
        cfg["training"]["resume"] = str(checkpoint)
        config = directory / f"resume_{completed}_{time.time_ns()}.yaml"
        with config.open("x") as stream:
            yaml.safe_dump(cfg, stream, sort_keys=False)
    console = directory / f"train_from_{completed}_{time.time_ns()}.log"
    log(domain, arm, "train_start", completed_epochs=completed)
    started = time.monotonic()
    with console.open("x") as stream:
        subprocess.run([sys.executable, "-u", "-m", "scripts.run_phase3b_final_unified_hold80",
                        "--worker", domain, arm, str(config)], cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    assert '"verified_train_val_cache"' in console.read_text()
    seconds = time.monotonic() - started + recovered
    atomic_json(wall, dict(seconds=seconds, logs=list(map(str, [*consoles, console])),
                           basis="command wall plus any recovered epoch clock"))
    log(domain, arm, "train_done", seconds=seconds)
    return directory


def check_frozen_fusion(domain, state):
    frozen = torch.load(FUSIONS[domain], map_location="cpu", weights_only=False)["fusion"]
    assert set(frozen) == set(state["fusion"])
    assert all(torch.equal(param, state["fusion"][name]) for name, param in frozen.items())


def evaluate(domain, arm, directory, config):
    cfg = yaml.safe_load(config.read_text())
    teacher = arm == TEACHER
    rows = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows] == list(range(100))
    val = []
    for i, row in enumerate(rows):
        expected = 2e-4 if i < 80 else 1e-6 + (2e-4 - 1e-6) * (1 + math.cos(math.pi * (i - 80) / 20)) / 2
        assert math.isclose(row["learning_rate"], expected, rel_tol=1e-12, abs_tol=1e-15)
        if teacher:
            values = row["evaluation_by_subset"]["T_priv"] if domain == "rice" else row["validation_by_subset"]
        else:
            values = row["evaluation_by_subset"]
        val.append(aggregate(values))
    assert rows[-1]["next_learning_rate"] == 1e-6
    assert rows[-1]["step"] == 100 * math.ceil((360 if domain == "rice" else 624) / cfg["training"]["batch_size"])
    assert all(v["count"] == (40 if domain == "rice" else 158) for v in val)
    best = max(range(100), key=lambda i: val[i]["psnr"])
    if domain == "rice":
        test, expected_count = rice_loader("test"), 100
    else:
        dataset = SateHaze1k(SATE_ROOT, split="test", crop_size=None, augment=False,
                             clear_fraction=0, split_manifest=SATE_MANIFEST)
        verify_dataset(dataset, read(SATE_MANIFEST), "test", SATE_ROOT)
        test, expected_count = loader(dataset), 135
    device = torch.device("cuda")
    result = {}
    log(domain, arm, "test_start", best_epoch=best + 1)
    for label, epoch in (("last", 99), ("best", best)):
        path = checkpoint_path(domain, arm, label)
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert state["epoch"] == epoch
        if teacher:
            check_frozen_fusion(domain, state)
            fusion = JointThreePriorFusion(**cfg["teachers"]["fusion"]).to(device)
            fusion.load_state_dict(state["fusion"])
            trainer.freeze_module(fusion)
            model = PrivilegedTeacher(cfg["teachers"]["base_dim"], cfg["teachers"]["depths"]).to(device)
            model.load_state_dict(state["model"])
            metrics = trainer.evaluate_teachers(fusion, {"privileged": model}, test, device)["T_priv"]
        else:
            model = PureRGBStudent(**cfg["student"]).to(device)
            model.load_state_dict(state["student"])
            metrics = trainer.evaluate_student(model, test, device)
        overall = aggregate(metrics)
        assert overall["count"] == expected_count
        if domain == "sate":
            assert set(metrics) == {"Thin", "Moderate", "Thick"} and all(v["count"] == 45 for v in metrics.values())
        result[label] = dict(epoch=epoch + 1, checkpoint_sha256=sha256(path), metrics={**metrics, "Overall": overall})
    tail = [row["psnr"] for row in val[-5:]]
    payload = dict(domain=domain, arm=arm, config_sha256=sha256(config), best_epoch=best + 1,
                   fusion_sha256=sha256(FUSIONS[domain]), test=result,
                   validation_psnr_96_to_100=tail, validation_psnr_range=max(tail)-min(tail),
                   validation_at_epochs={str(i): val[i-1] for i in (50, 80, 95, 100)},
                   accumulated_lr_fraction=sum(row["learning_rate"] for row in rows) / (100*2e-4),
                   time=timings(directory, rows))
    if not teacher:
        payload["distillation_teacher_sha256"] = sha256(checkpoint_path(domain, TEACHER, "last"))
    atomic_json(directory / "test_metrics.json", payload)
    log(domain, arm, "test_done", last=result["last"]["metrics"]["Overall"],
        best=result["best"]["metrics"]["Overall"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3, metavar=("DOMAIN", "ARM", "CONFIG"))
    parser.add_argument("--include-sate-e2", action="store_true")
    args = parser.parse_args()
    if args.worker:
        domain, arm, config = args.worker
        train_worker(domain, arm, Path(config))
        return
    arms = dict(STUDENTS)
    if args.include_sate_e2:
        arms["sate"] = (*arms["sate"], "E2_u80")
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
        preflight(arms)
        for domain in DOMAINS:
            teacher_metrics = RUN / domain / TEACHER / "test_metrics.json"
            for arm in (TEACHER, *arms[domain]):
                if arm != TEACHER:
                    assert sha256(checkpoint_path(domain, TEACHER, "last")) == read(teacher_metrics)["test"]["last"]["checkpoint_sha256"]
                path = CONFIG / domain / f"{arm}.yaml"
                directory = train(domain, arm, path)
                if not (directory / "test_metrics.json").exists():
                    evaluate(domain, arm, directory, path)
        log("all", "all", "done")


if __name__ == "__main__":
    main()
