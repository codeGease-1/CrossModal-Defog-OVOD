"""Lock Phase 3C-2 training configs and reverify local Train/Val cache bytes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import yaml

from scripts.prepare_phase3c1_rrshid import CACHE as CORE_CACHE, RUN as CORE_RUN, atomic_json, read, sha256

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "runs/phase3c2_external_sota_closure"
CONFIG = ROOT / "configs/phase3c2_external_sota_closure"
LOCAL = Path("/tmp/phase3c2_external_sota_closure")
OUT = {"sate": ROOT / "runs/satehaze1k_clean624_u80_closure", "rrshid": ROOT / "runs/rrshid_cluster_baselines"}
SOURCE = {"sate": ROOT.parent / "datasets/SateHaze1k", "rrshid": ROOT.parent / "datasets/RRSHID"}
MANIFEST = {
    "sate": ROOT / "configs/satehaze1k_clean_split_manifest_seed42.json",
    "rrshid": ROOT / "configs/rrshid_clean_cluster_split_seed42.json",
}
IDS = {
    "sate": "3c860f51fddfb144fc43ac4755cc3a19d1a12ff8700445cb32961ef506580fce",
    "rrshid": "dee72b199ff2b33d9c7739543beda6a49d429a894140714c76ddd73ac3b4119a",
}
COUNTS = {"sate": (624, 158), "rrshid": (2173, 440)}
TEST_COUNTS = {"sate": dict(Thin=45, Moderate=45, Thick=45),
               "rrshid": dict(Thin=63, Moderate=292, Thick=85)}
RGB, E0, MIX = "T_rgb_hold80", "E0_u80", "MixDehazeNet-S"
JOBS = (("sate", RGB), ("sate", E0), ("sate", MIX), ("rrshid", "GridDehazeNet"),
        ("rrshid", MIX), ("rrshid", "DehazeFormer-S"))
UPSTREAM_MIX = "90a04740bf9d4443a0ac8f78d8bca3c5f81650cc"


def cache_dir(domain):
    return LOCAL / domain / "data"


def manifest(domain):
    d = read(MANIFEST[domain])
    body = {k: v for k, v in d.items() if k != "manifest_sha256"}
    actual = hashlib.sha256(json.dumps(body, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    assert actual == d["manifest_sha256"] == IDS[domain]
    assert tuple(len(d[p]) for p in ("train", "val")) == COUNTS[domain]
    if domain == "sate":
        assert {t: len(rows) for t, rows in d["test"].items()} == TEST_COUNTS[domain]
    else:
        assert Counter(row["tier"] for row in d["test"]) == {"thin_fog": 63, "moderate_fog": 292, "thick_fog": 85}
        assert all(v["confirmed_overlap"] == 0 for v in d["verification"]["cross_split"].values())
    return d


def cache_inputs(domain):
    started = time.monotonic()
    selected = [row[key] for split in ("train", "val") for row in manifest(domain)[split] for key in ("input", "target")]
    assert len(selected) == len(set(selected)) == 2 * sum(COUNTS[domain])
    if domain == "sate":
        old = read(ROOT / "runs/phase3b_control/sate_cache.json")
        index = {rel: old[str(SOURCE[domain] / rel)] for rel in selected}
        sources = {rel: Path(index[rel]["cache"]) for rel in index}
    else:
        p = CORE_RUN / "cache_index.json"
        assert sha256(p) == read(CORE_RUN / "preflight.json")["cache_index_sha256"]
        index = read(p)
        assert set(index) == set(selected)
        sources = {rel: CORE_CACHE / rel for rel in index}

    def stage(rel):
        registered = index[rel]
        wanted = registered["sha256"]
        target = cache_dir(domain) / rel
        assert target.is_relative_to(cache_dir(domain)) and ".." not in Path(rel).parts
        if not target.is_file() or sha256(target) != wanted:
            reference = sources[rel]
            if not reference.is_file() or sha256(reference) != wanted:
                reference = SOURCE[domain] / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            pending = target.with_suffix(".phase3c2-stage")
            if pending.exists():
                pending.rename(pending.with_name(f"{pending.name}.{time.time_ns()}"))
            try:
                os.link(reference, pending)
            except OSError:
                shutil.copyfile(reference, pending)
            assert sha256(pending) == wanted, rel
            pending.replace(target)
        assert target.stat().st_size == registered["bytes"] and sha256(target) == wanted, rel
        return rel, {k: registered[k] for k in ("sha256", "bytes")}

    with ThreadPoolExecutor(12) as workers:
        verified = dict(workers.map(stage, selected))
    assert len(verified) == len(selected)
    dest = CONTROL / f"{domain}_cache.json"
    atomic_json(dest, verified)
    result = dict(files=len(verified), index_sha256=sha256(dest), manifest_sha256=IDS[domain],
                  source="file digests from the byte-verified Phase 3B/3C-1 source indices",
                  local_root=str(cache_dir(domain)), seconds=time.monotonic()-started)
    print(domain, result, flush=True)
    return result


def config(domain, arm):
    outputs = OUT[domain] / arm
    data = dict(dataset="satehaze1k" if domain == "sate" else "rrshid",
                root=str(cache_dir(domain)), train_split="train", eval_split="val",
                split_manifest=str(MANIFEST[domain]), crop_size=256, clear_fraction=0.05)
    if arm in (RGB, E0):
        template = ("satehaze1k_clean624_cos/T_rgb.yaml" if arm == RGB
                    else "satehaze1k_clean624_cos_from_last/students/E0.yaml")
        cfg = yaml.safe_load((ROOT / "configs" / template).read_text())
        cfg["data"] = {**data, "subsets": "all"}
        cfg["training"].update(hold_epochs=80, output_dir=str(outputs))
        if arm == E0:
            cfg["name"] = arm
            cfg["teacher_checkpoints"] = {"rgb": str(OUT[domain] / RGB / "checkpoints/T_rgb/last.pt")}
        assert cfg["training"]["batch_size"] == (4 if arm == RGB else 8)
    else:
        mix = arm == MIX
        cfg = {
            "mode": "external", "name": arm, "data": data,
            "training": {
                "output_dir": str(outputs), "seed": 42, "epochs": 100, "batch_size": 8,
                "micro_batch_size": 8, "num_workers": 8, "optimizer": "AdamW",
                "learning_rate": 2e-4, "weight_decay": 0.01 if mix else 1e-4,
                "scheduler": "cosine" if mix else "constant",
                **({"min_lr": 2e-6} if mix else {}),
                "amp": "fp16" if mix else "none",
                "loss": "upstream_l1_plus_0.1_resnet152_contrast" if mix else "archived_charbonnier_plus_0.05_edge",
                "best_selection": "validation_per_image_psnr",
            },
            "recipe_source": UPSTREAM_MIX if mix else "configs/satehaze1k_clean624_baselines/models.yaml",
        }
    assert cfg["training"]["epochs"] == 100 and cfg["training"]["seed"] == 42
    return cfg


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    result = {"jobs": [], "cache": {}, "configs_sha256": {}}
    for domain, arm in JOBS:
        path = CONFIG / domain / f"{arm}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = yaml.safe_dump(config(domain, arm), sort_keys=False)
        if path.exists():
            assert path.read_text() == cfg, path
        else:
            with path.open("x") as stream:
                stream.write(cfg)
        rel = str(path.relative_to(ROOT))
        result["configs_sha256"][rel] = sha256(path)
        result["jobs"].append({"domain": domain, "arm": arm, "config": rel})
    for domain in SOURCE:
        result["cache"][domain] = cache_inputs(domain)
    atomic_json(CONTROL / "preflight.json", result)
    print("Six frozen configs and both Train/Val caches verified", flush=True)


if __name__ == "__main__":
    main()
