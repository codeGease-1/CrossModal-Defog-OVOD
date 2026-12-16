"""Run the locked clean624 True-LUPI teacher/student experiment on the GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from pphd.engine import trainer
from pphd.paired_veil import pooled_residual
from scripts import train_tpriv_v3
from scripts.evaluate_phase2a_clean624_cos import verify_dataset
from scripts.prepare_phase3c2_closure import (
    CONTROL, IDS, MANIFEST, ROOT, SOURCE, atomic_json, cache_dir, manifest, read, sha256,
)
from scripts.run_phase3b_final_unified_hold80 import publish_checkpoint_directory
from scripts.run_phase3c1_rrshid import publish_history
from scripts.train_phase3c2_external import dataset

SLUG = "satehaze1k_clean624_truelupi_v2"
RUN = ROOT / "runs" / SLUG
CONFIG = ROOT / "configs" / SLUG
LOCAL = Path("/tmp") / SLUG
TEACHER = "T_priv_lupi"
ARMS = (TEACHER, "E_lupi", "E_lupi_aux")
REF = ROOT / "configs/unified_hold80/sate"


def log(stage, **details):
    row = dict(stage=stage, unix_time=time.time(), **details)
    print(json.dumps(row, allow_nan=False), flush=True)
    with (RUN / "stages.jsonl").open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def locked_cache():
    locked = manifest("sate")
    source_index = CONTROL / "sate_cache.json"
    expected = read(CONTROL / "preflight.json")["cache"]["sate"]
    assert sha256(source_index) == expected["index_sha256"]
    index = read(source_index)
    paths = {row[k] for part in ("train", "val") for row in locked[part] for k in ("input", "target")}
    assert set(index) == paths and len(paths) == 1564
    root = cache_dir("sate")
    if not root.is_dir() or any(not (root / rel).is_file() for rel in paths):
        root = LOCAL / "data"

    def check(rel):
        stamp = index[rel]
        path = root / rel
        if not path.is_file() and root != cache_dir("sate"):
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE["sate"] / rel, path)
        assert path.stat().st_size == stamp["bytes"] and sha256(path) == stamp["sha256"], path

    with ThreadPoolExecutor(max_workers=12) as pool:
        for _ in pool.map(check, sorted(paths)):
            pass
    return root, expected["index_sha256"], len(paths)


def make_dataset(split, root):
    return dataset(dict(dataset="satehaze1k", split_manifest=MANIFEST["sate"]), split, root)


def calibrate(root):
    # The calibration uses full unaugmented Train pairs and excludes synthetic identity samples.
    from pphd.data import SateHaze1k

    data = SateHaze1k(root, split="train", subsets="all", crop_size=None, augment=False,
                      clear_fraction=0, split_manifest=MANIFEST["sate"])
    assert len(data) == 624
    values = []
    for batch in DataLoader(data, batch_size=1, num_workers=6, pin_memory=True):
        rgb, clear = (batch[key].cuda(non_blocking=True) for key in ("input", "target"))
        values.append(pooled_residual(rgb, clear).flatten().cpu().numpy())
    pooled = np.concatenate(values)
    median = float(np.median(pooled))
    assert math.isfinite(median) and median > 0
    return dict(m_train=median, s_train=0.5 / median, pairs=len(data),
                pooled_cells=int(pooled.size), mean=float(pooled.mean()))


def prepare():
    RUN.mkdir(parents=True, exist_ok=True)
    frozen = RUN / "preflight.json"
    cache, index_sha256, count = locked_cache()
    if frozen.exists():
        protocol = read(frozen)
        assert str(cache) == protocol["local_cache"]
        for arm, digest in protocol["configs_sha256"].items():
            assert sha256(CONFIG / f"{arm}.yaml") == digest
        return protocol
    stat = calibrate(cache)
    CONFIG.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for arm in ARMS:
        name = "T_priv_hold80" if arm == TEACHER else "E1_u80"
        base = yaml.safe_load((REF / f"{name}.yaml").read_text())
        base["data"].update(root=str(cache), split_manifest=str(MANIFEST["sate"]))
        base["training"]["output_dir"] = str(RUN / arm)
        base["paired_veil_scale"] = stat["s_train"]
        base.pop("fusion_checkpoint")
        if arm == TEACHER:
            base["training"]["priv_dropout_prob"] = 0.5
        else:
            base["name"] = arm
            base["distillation"]["aux_veil_weight"] = 0.25 if arm == "E_lupi_aux" else 0.0
            base["teacher_checkpoints"]["privileged"] = str(RUN / TEACHER / "checkpoints/last.pt")
        path = CONFIG / f"{arm}.yaml"
        content = yaml.safe_dump(base, sort_keys=False)
        if path.is_file():
            assert path.read_text() == content, path
        else:
            path.write_text(content)
        hashes[arm] = sha256(path)
    protocol = dict(calibration=stat, local_cache=str(cache), cache_index_sha256=index_sha256,
                    verified_cache_files=count, manifest_sha256=IDS["sate"], configs_sha256=hashes)
    atomic_json(frozen, protocol)
    log("preflight", **protocol)
    return protocol


def history_at(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def val_score(arm, row):
    if arm == TEACHER:
        return row["validation_overall_psnr"]
    subsets = row["evaluation_by_subset"].values()
    return sum(s["psnr"] * s["count"] for s in subsets) / sum(s["count"] for s in subsets)


def train(arm, protocol):
    run = RUN / arm
    source = CONFIG / f"{arm}.yaml"
    assert sha256(source) == protocol["configs_sha256"][arm]
    cfg = yaml.safe_load(source.read_text())
    staged = LOCAL / arm
    local, remote = staged / "checkpoints", run / "checkpoints"
    log_local, log_remote = staged / "metrics.jsonl", run / "metrics.jsonl"
    if remote.exists():
        assert (run / "wall.json").is_file() or (local / "last.pt").is_file()
        if not (run / "wall.json").is_file():
            state = trainer.load_checkpoint(remote / "last.pt", torch.device("cpu"))
            assert state["epoch"] == 99
            atomic_json(run / "wall.json", {"seconds": history_at(log_remote)[-1]["training_elapsed_seconds"]})
        return
    staged.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    if not (local / "last.pt").is_file():
        recovery = sorted((run / "recovery").glob("epoch_*/last.pt"))
        if recovery:
            shutil.copytree(recovery[-1].parent, local, dirs_exist_ok=True)
            shutil.copy2(log_remote, log_local)
    completed = 0
    if (local / "last.pt").is_file():
        state = trainer.load_checkpoint(local / "last.pt", torch.device("cpu"))
        completed = state["epoch"] + 1
        rows = history_at(log_local)[:completed]
        assert [row["epoch"] for row in rows] == list(range(completed))
        best = max(range(completed), key=lambda i: val_score(arm, rows[i]))
        best_path = local / "best.pt"
        if not best_path.is_file() or trainer.load_checkpoint(best_path, torch.device("cpu"))["epoch"] != best:
            if best != completed - 1:
                raise RuntimeError("local checkpoint generation is incomplete")
            shutil.copy2(local / "last.pt", best_path)
        publish_history(log_local, log_local, completed)
        cfg["training"]["resume"] = str(local / "last.pt")
    cfg["training"]["output_dir"] = str(staged)
    runtime = staged / "runtime.yaml"
    runtime.write_text(yaml.safe_dump(cfg, sort_keys=False))

    def durable_save(path, state):
        epoch = state["epoch"]
        snapshot = run / "recovery" / f"epoch_{epoch:03d}"
        if epoch in (25, 50, 75) and epoch > completed and not snapshot.exists():
            publish_history(log_local, log_remote, epoch)
            publish_checkpoint_directory(local, snapshot)
        save(path, state)

    log("train_started", arm=arm, completed_epochs=completed, local=str(staged))
    started = time.monotonic()
    save, priv_save = trainer.save_checkpoint, train_tpriv_v3.save_checkpoint
    try:
        trainer.save_checkpoint = train_tpriv_v3.save_checkpoint = durable_save
        if completed < 100 and arm == TEACHER:
            sys.argv = [sys.argv[0], "--config", str(runtime)]
            train_tpriv_v3.main()
        elif completed < 100:
            trainer.run_training(runtime)
    finally:
        trainer.save_checkpoint, train_tpriv_v3.save_checkpoint = save, priv_save
    rows = history_at(log_local)
    assert [row["epoch"] for row in rows] == list(range(100))
    assert rows[-1]["step"] == 100*math.ceil(624 / cfg["training"]["batch_size"])
    assert math.isclose(rows[-1]["next_learning_rate"], 1e-6)
    assert trainer.load_checkpoint(local / "last.pt", torch.device("cpu"))["epoch"] == 99
    expected_best = max(range(100), key=lambda i: val_score(arm, rows[i]))
    assert trainer.load_checkpoint(local / "best.pt", torch.device("cpu"))["epoch"] == expected_best
    publish_history(log_local, log_remote)
    publish_checkpoint_directory(local, remote)
    seconds = time.monotonic()-started + (rows[completed-1]["training_elapsed_seconds"] if completed else 0)
    atomic_json(run / "wall.json", {"seconds": seconds})
    log("train_finished", arm=arm, seconds=seconds, best_epoch=expected_best+1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
    protocol = prepare()
    if args.prepare_only:
        return
    for arm in ARMS:
        if arm != TEACHER:
            teacher_path = RUN / TEACHER / "checkpoints/last.pt"
            locked = read(RUN / "teacher_frozen.json")
            assert sha256(teacher_path) == locked["last_sha256"]
        train(arm, protocol)
        if arm == TEACHER:
            checkpoint = RUN / TEACHER / "checkpoints/last.pt"
            frozen = RUN / "teacher_frozen.json"
            identity = {"last_sha256": sha256(checkpoint), "s_train": protocol["calibration"]["s_train"]}
            if frozen.is_file():
                assert read(frozen) == identity
            else:
                atomic_json(frozen, identity)
    log("training_complete")


if __name__ == "__main__":
    main()
