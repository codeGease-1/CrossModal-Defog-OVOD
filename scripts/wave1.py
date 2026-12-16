"""Run the single-seed interventions in independent local scratch directories."""
import argparse
import json
import math
from pathlib import Path
import shutil
import time

import torch
import yaml

from pphd.engine import trainer
from pphd.models import PureRGBStudent
from pphd.baselines.models import build_baseline
from scripts.run_phase4_pivot_truelupi import locked_cache, history_at
from scripts.run_phase3b_final_unified_hold80 import publish_checkpoint_directory
from scripts.run_phase3c1_rrshid import publish_history
from scripts.prepare_phase3c2_closure import ROOT, atomic_json, read, sha256
from scripts.train_phase3c2_external import run_external
from scripts.evaluate_phase4_pivot_truelupi import data_of, split_loader, Metrics

RUN = ROOT / "runs/wave1"
LOCAL = Path("/tmp/wave1")
CFG = ROOT / "configs/wave1"
PIVOT = read(ROOT / "reports/phase4_pivot_truelupi_v2_gate.json")
CLOSURE = read(ROOT / "reports/phase3c2_external_sota_closure.json")
REFERENCE = CLOSURE["complete_tables"]["sate"]
ZERO = "E_lupi_zero"
WIDE = ["E0_w48", "E_lupi_w48"]
EXPOSED = ["S0_hold80_ov118", "GridDehazeNet_ov118", "DehazeFormer-S_ov118"]
OVERLAP = ROOT / "configs/satehaze1k_overlap118_exp_seed42.json"


def configuration(arm, cache):
    configs = ROOT / "configs"
    if arm in EXPOSED:
        if arm.startswith("S0"):
            template = configs / "hold80_cos20/sate/S0_hold80.yaml"
        else:
            template = configs / "phase3c2_external_sota_closure/rrshid" / (arm.removesuffix("_ov118") + ".yaml")
    elif arm == "E0_w48":
        template = configs / "phase3c2_external_sota_closure/sate/E0_u80.yaml"
    else:
        template = configs / "satehaze1k_clean624_truelupi_v2/E_lupi.yaml"
    cfg = yaml.safe_load(template.read_text())
    cfg["data"]["root"] = str(cache)
    cfg["training"]["output_dir"] = str(RUN / arm)
    if cfg["mode"] == "student":
        cfg["name"] = arm
    if arm in EXPOSED:
        cfg["data"].update(dataset="satehaze1k", split_manifest=str(OVERLAP))
    else:
        if "zero" in arm:
            cfg["distillation"]["zero_teacher_veil"] = True
        if arm.endswith("w48"):
            cfg["student"]["base_dim"] = 48
        expected = (CLOSURE["new_runs"]["sate"]["T_rgb_hold80"]["test"]["last"]["checkpoint_sha256"]
                    if arm == "E0_w48" else PIVOT["check"]["T_priv_lupi"]["last_sha256"])
        assert sha256(Path(next(iter(cfg["teacher_checkpoints"].values())))) == expected
    tr = cfg["training"]
    assert (tr["seed"], tr["epochs"], tr["batch_size"], tr["learning_rate"]) == (42, 100, 8, 2e-4)
    path = CFG / f"{arm}.yaml"
    if path.exists():
        assert yaml.safe_load(path.read_text()) == cfg
    else:
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg


def train(arm, cfg):
    folder, scratch = RUN / arm, LOCAL / arm
    folder.mkdir(exist_ok=True)
    scratch.mkdir(exist_ok=True)
    published = folder / "checkpoints"
    if published.exists():
        return
    local = scratch / "checkpoints"
    log = scratch / "metrics.jsonl"
    if not (local / "last.pt").exists():
        snapshots = sorted((folder / "recovery").glob("epoch_*"))
        if snapshots:
            shutil.copytree(snapshots[-1], local, dirs_exist_ok=True)
            shutil.copy2(folder / "metrics.jsonl", log)
    resume = local / "last.pt" if (local / "last.pt").exists() else None
    completed = 0
    if resume:
        last = trainer.load_checkpoint(resume, torch.device("cpu"))
        completed = last["epoch"] + 1
        publish_history(log, log, completed)
        best = local / "best.pt"
        if not best.exists() or trainer.load_checkpoint(best, torch.device("cpu"))["best_psnr"] != last["best_psnr"]:
            rows = history_at(log)
            assert val(rows[-1]) == max(map(val, rows))
            shutil.copy2(resume, best)
    cfg["training"].update(output_dir=str(scratch), resume=str(resume) if resume else None)
    runtime = scratch / "runtime.yaml"
    runtime.write_text(yaml.safe_dump(cfg, sort_keys=False))

    def snapshot(epoch):
        dest = folder / "recovery" / f"epoch_{epoch:03d}"
        if epoch in (25, 50, 75) and not dest.exists():
            publish_history(log, folder / "metrics.jsonl", epoch)
            publish_checkpoint_directory(local, dest)

    save = trainer.save_checkpoint

    def checkpoint(path, state):
        if Path(path).name == "last.pt":
            snapshot(state["epoch"])
        save(path, state)

    if completed < 100:
        if cfg["mode"] == "external":
            run_external(cfg, log, local, resume, snapshot)
        else:
            try:
                trainer.save_checkpoint = checkpoint
                trainer.run_training(runtime)
            finally:
                trainer.save_checkpoint = save
    publish_history(log, folder / "metrics.jsonl")
    publish_checkpoint_directory(local, published)


def val(row):
    if "val_overall" in row:
        return row["val_overall"]["psnr"]
    return row["evaluation_by_subset"]["Mixed"]["psnr"]


@torch.inference_mode()
def evaluate(arm, cfg):
    folder = RUN / arm
    rows = history_at(folder / "metrics.jsonl")
    assert [r["epoch"] for r in rows] == list(range(100))
    scores = list(map(val, rows))
    assert all(map(math.isfinite, scores))
    best = scores.index(max(scores))
    result = dict(best_epoch=best+1, tail_range=max(scores[-5:])-min(scores[-5:]),
                  config_sha256=sha256(CFG / f"{arm}.yaml"), checkpoints={}, metrics={})
    models = {}
    for kind, expected in (("last", 99), ("best", best)):
        path = folder / "checkpoints" / f"{kind}.pt"
        state = trainer.load_checkpoint(path, torch.device("cpu"))
        assert state["epoch"] == expected
        digest = sha256(path)
        if (LOCAL / arm / "checkpoints" / path.name).exists():
            assert digest == sha256(LOCAL / arm / "checkpoints" / path.name)
        result["checkpoints"][kind] = digest
        if cfg["mode"] == "student":
            model = PureRGBStudent(**cfg["student"])
            model.load_state_dict(state["student"])
        else:
            model = build_baseline(cfg["name"])
            model.load_state_dict(state["model"])
        models[kind] = model.cuda().eval()
    for domain in (("sate", "rrshid", "rice") if arm == ZERO else ("sate",)):
        data, counts = data_of(domain)
        # Only Last transfers across domains.
        acc = {k: Metrics() for k in models if domain == "sate" or k == "last"}
        for batch in split_loader(data):
            x, y = (batch[k].cuda(non_blocking=True) for k in ("input", "target"))
            tier = "Overall" if domain == "rice" else batch["subset"][0]
            for k, metric in acc.items():
                pred = models[k](x).clamp(0, 1)
                metric.add(tier, torch.cat(trainer._metric_batch(pred, y)).cpu().numpy())
        result["metrics"][domain] = {k: v.summarize(counts) for k, v in acc.items()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=[ZERO, *WIDE, ZERO+"_w48", *EXPOSED])
    arm = parser.parse_args().arm
    assert "4090" in torch.cuda.get_device_name()
    output = RUN / arm / "evaluation.json"
    if output.exists():
        return
    started = time.time()
    if arm in EXPOSED:
        from scripts.wave1_overlap import prepare
        cache = prepare()
    else:
        cache, _, n = locked_cache()
        assert n == 1564
    cfg = configuration(arm, cache)
    print("Verified", arm, cache, flush=True)
    train(arm, cfg)
    result = evaluate(arm, cfg)
    result["seconds"] = time.time()-started
    atomic_json(output, result)
    print(arm, result["metrics"]["sate"]["last"]["Overall"], sha256(output), flush=True)


if __name__ == "__main__":
    main()
