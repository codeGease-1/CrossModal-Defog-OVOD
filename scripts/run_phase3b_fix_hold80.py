"""Run the six fixed-budget Phase 3B-Fix students with frozen teachers."""
import fcntl
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
import yaml

from pphd.data import SateHaze1k
from pphd.engine.trainer import evaluate_student
from pphd.models import PureRGBStudent
from scripts.prepare_phase2b_from_last import verify_assets
from scripts.prepare_phase3b_locked import CONTROL, ROOT, SATE_ROOT, SATE_MANIFEST, locked_manifests, sha256
from scripts.evaluate_phase2a_clean624_cos import verify_dataset
from scripts.run_phase2b_from_last import atomic_json
from scripts.run_phase3b_locked import loader, rice_loader, timings

PREFIX = "hold80_cos20"
CONFIG = ROOT / "configs" / PREFIX
RUN = ROOT / "runs" / PREFIX
ARMS = {
    "rice": {"S0": "S0", "E1": "E1", "E2_LL_J": "E2_LL_J"},
    "sate": {"S0_const": "S0", "S0_hold80": "S0", "E2_LL_J_hold80": "E2_LL_J"},
}
SOURCES = {
    "rice": ROOT / "configs/rice1_cos_locked/students",
    "sate": ROOT / "configs/satehaze1k_clean624_cos_from_last/students",
}


def log(domain, arm, stage, **values):
    row = dict(domain=domain, arm=arm, stage=stage, unix_time=time.time(), **values)
    line = json.dumps(row, allow_nan=False)
    with (RUN / "stages.jsonl").open("a") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def preflight():
    assets = verify_assets()
    history = json.loads((ROOT / "reports/phase3b_rice1_and_clean624_baselines.json").read_text())
    rice_run = ROOT / "runs/rice1_cos_locked"
    assets[str(rice_run / "H/fusion_calibrated.pt")] = history["rice1_H"]["fusion_sha256"]
    assets[str(rice_run / "teachers/T_priv/checkpoints/T_priv/last.pt")] = history["rice1_locked"]["T_priv"]["test"]["last"]["sha256"]
    assert all(sha256(Path(path)) == digest for path, digest in assets.items())
    manifests = dict(zip(ARMS, locked_manifests()))
    hashes = {}
    for domain, arms in ARMS.items():
        cache = json.loads((CONTROL / f"{domain}_cache.json").read_text())
        configs = CONFIG / domain
        configs.mkdir(parents=True, exist_ok=True)
        for arm, name in arms.items():
            cfg = yaml.safe_load((SOURCES[domain] / f"{name}.yaml").read_text())
            train = cfg["training"]
            assert [train[k] for k in ("seed", "epochs", "batch_size", "learning_rate", "weight_decay", "resume")] == [42, 100, 8, 2e-4, 1e-4, None]
            assert train["scheduler"] == "cosine" and train["min_lr"] == 1e-6
            assert cfg["data"]["crop_size"] == 256 and cfg["data"]["clear_fraction"] == 0.05
            assert cfg["active_teachers"] == ([] if name == "S0" else ["privileged"])
            if name != "S0":
                assert cfg["teacher_checkpoints"]["privileged"] in assets and cfg["fusion_checkpoint"] in assets
            if arm == "S0_const":
                train["scheduler"] = "none"
                train.pop("min_lr")
            else:
                train["hold_epochs"] = 80
            train["output_dir"] = str(RUN / domain / arm)
            cfg["name"] = arm
            root = Path(cfg["data"]["root"])
            assert json.loads(Path(cfg["data"]["split_manifest"]).read_text()) == manifests[domain]
            expected = {str(root / row[key]) for name in ("train", "val")
                        for row in manifests[domain][name] for key in ("input", "target")}
            assert expected == set(cache)
            path = configs / f"{arm}.yaml"
            payload = yaml.safe_dump(cfg, sort_keys=False)
            if path.exists():
                assert path.read_text() == payload, path
            else:
                with path.open("x") as stream:
                    stream.write(payload)
            hashes[str(path.relative_to(ROOT))] = sha256(path)
        with ThreadPoolExecutor(12) as workers:
            ok = workers.map(lambda row: sha256(Path(row["cache"])) == row["sha256"], cache.values())
            assert all(ok), domain
        log(domain, "preflight", "cache_verified", files=len(cache))
    atomic_json(RUN / "preflight.json", {
        "assets_sha256": assets, "configs_sha256": hashes,
        "manifest_sha256": {name: row["manifest_sha256"] for name, row in manifests.items()},
    })


def train(domain, arm, path):
    cfg = yaml.safe_load(path.read_text())
    directory = Path(cfg["training"]["output_dir"])
    assert directory == RUN / domain / arm
    directory.mkdir(parents=True, exist_ok=True)
    wall = directory / "wall.json"
    if wall.is_file():
        return directory
    ckpt = directory / "checkpoints/last.pt"
    metrics = directory / "metrics.jsonl"
    lines = metrics.read_text().splitlines(keepends=True) if metrics.exists() else []
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        completed = state["epoch"] + 1
        assert (state.get("scheduler") is None) == (arm == "S0_const")
        if arm != "S0_const":
            assert state["scheduler"]["last_epoch"] == completed
    else:
        completed = 0
    assert len(lines) >= completed
    if len(lines) > completed:
        shutil.copy2(metrics, directory / f"metrics_interrupted_{time.time_ns()}.jsonl")
        metrics.write_text("".join(lines[:completed]))
    elapsed = [json.loads(line)["training_elapsed_seconds"] for line in lines[:completed]]
    recovered = (elapsed[-1] + sum(a for a, b in zip(elapsed, elapsed[1:]) if b < a)) if elapsed else 0
    previous_logs = sorted(directory.glob("train_from_*.log"))
    if completed == 100:
        atomic_json(wall, {"seconds": recovered, "logs": list(map(str, previous_logs)), "basis": "recovered epoch time"})
        return directory
    if completed:
        cfg["training"]["resume"] = str(ckpt)
        path = directory / f"resume_{completed}_{time.time_ns()}.yaml"
        with path.open("x") as stream:
            yaml.safe_dump(cfg, stream, sort_keys=False)
    console = directory / f"train_from_{completed}_{time.time_ns()}.log"
    log(domain, arm, "train_start", completed_epochs=completed)
    start = time.monotonic()
    with console.open("x") as stream:
        subprocess.run([sys.executable, "-u", "-m", "scripts.phase3b_cached_entry",
                        "--cache", str(CONTROL / f"{domain}_cache.json"), "pphd", "--config", str(path)],
                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    assert '"verified_train_val_cache"' in console.read_text()
    seconds = time.monotonic() - start + recovered
    atomic_json(wall, {"seconds": seconds, "logs": list(map(str, [*previous_logs, console])),
                       "basis": "subprocess wall with recovered epoch time"})
    log(domain, arm, "train_done", seconds=seconds)
    return directory


def aggregate(by_subset):
    count = sum(row["count"] for row in by_subset.values())
    return {"count": count, **{key: sum(v[key] * v["count"] for v in by_subset.values()) / count
                              for key in ("psnr", "ssim")}}


def evaluate(domain, arm, directory, path):
    cfg = yaml.safe_load(path.read_text())
    history = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in history] == list(range(100))
    oracle = []
    for i, row in enumerate(history):
        expected = 2e-4 if arm == "S0_const" or i < 80 else 1e-6 + (2e-4 - 1e-6) * (1 + math.cos(math.pi * (i - 80) / 20)) / 2
        assert math.isclose(row["learning_rate"], expected, abs_tol=1e-15, rel_tol=1e-12)
        oracle.append(aggregate(row["evaluation_by_subset"]))
    assert all(v["count"] == (40 if domain == "rice" else 158) for v in oracle)
    assert history[-1]["step"] == (4500 if domain == "rice" else 7800)
    if arm == "S0_const":
        assert "next_learning_rate" not in history[-1]
    else:
        assert history[-1]["next_learning_rate"] == 1e-6
    best = max(range(100), key=lambda i: oracle[i]["psnr"])
    if domain == "rice":
        test = rice_loader("test")
        count = 100
    else:
        dataset = SateHaze1k(SATE_ROOT, split="test", crop_size=None, augment=False, clear_fraction=0,
                             split_manifest=SATE_MANIFEST)
        verify_dataset(dataset, json.loads(SATE_MANIFEST.read_text()), "test", SATE_ROOT)
        test, count = loader(dataset), 135
    device = torch.device("cuda")
    result = {}
    log(domain, arm, "test_start", best_epoch=best + 1)
    for kind, expected in (("last", 99), ("best", best)):
        ckpt = directory / "checkpoints" / f"{kind}.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert state["epoch"] == expected
        model = PureRGBStudent(**cfg["student"]).to(device)
        model.load_state_dict(state["student"])
        by_subset = evaluate_student(model, test, device)
        overall = aggregate(by_subset)
        assert overall["count"] == count
        if domain == "sate":
            assert set(by_subset) == {"Thin", "Moderate", "Thick"}
            assert all(row["count"] == 45 for row in by_subset.values())
        result[kind] = dict(epoch=expected + 1, checkpoint_sha256=sha256(ckpt),
                            metrics={**by_subset, "Overall": overall})
    tail = [x["psnr"] for x in oracle[-5:]]
    atomic_json(directory / "test_metrics.json", {
        "arm": arm, "domain": domain, "config_sha256": sha256(path),
        "test": result, "best_epoch": best + 1,
        "validation_psnr_96_to_100": tail, "validation_psnr_range": max(tail) - min(tail),
        "epochs_50_80_100": {str(i): dict(pixel=history[i-1]["train"]["pixel"], **oracle[i-1])
                             for i in (50, 80, 100)},
        "time": timings(directory, history),
        "learning_rate_fraction": sum(row["learning_rate"] for row in history) / (100 * 2e-4),
    })
    log(domain, arm, "test_done", last=result["last"]["metrics"]["Overall"], best=result["best"]["metrics"]["Overall"])


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
        preflight()
        for domain, arms in ARMS.items():
            for arm in arms:
                path = CONFIG / domain / f"{arm}.yaml"
                directory = train(domain, arm, path)
                if not (directory / "test_metrics.json").exists():
                    evaluate(domain, arm, directory, path)
        log("all", "all", "done")


if __name__ == "__main__":
    main()
