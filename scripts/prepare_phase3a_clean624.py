"""Verify frozen assets and the reused cache, then prepare the ten new recipes."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import yaml

from scripts.prepare_phase2b_from_last import FIXED, MANIFEST, ROOT, read_manifest, sha256, verify_assets

PREVIOUS = ROOT.parent / "CrossModal-Defog-OVOD-satehaze1k_clean624_cos_from_last"
SEEDS = (123, 2026)
ARMS = ("S0", "E0", "E1", "E2", "E2_LL_J")
PREFIX = "phase3a_clean624"
REPORT42 = PREVIOUS / "reports/phase2b_clean624_cos_students.json"
OLD_CONFIGS = PREVIOUS / "configs/satehaze1k_clean624_cos_from_last/students"


def config_dir(seed):
    return ROOT / f"configs/{PREFIX}/seed{seed}/students"


def run_dir(seed):
    return ROOT / f"runs/{PREFIX}/seed{seed}/students"


def prepare_cache():
    prior = json.loads((PREVIOUS / "evidence/train_val_cache.json").read_text())
    manifest = read_manifest(MANIFEST)
    data = ROOT.parent / "datasets/SateHaze1k"
    expected = {str(data / row[key]) for split in ("train", "val")
                for row in manifest[split] for key in ("input", "target")}
    assert expected == set(prior) and len(prior) == 1564
    if all(Path(row["cache"]).is_file() for row in prior.values()):
        provenance = "verified the existing Phase 2B cache"
    else:
        # A machine migration can clear /tmp. Restore the same bytes against Phase 2B digests.
        cache_root = Path(tempfile.mkdtemp(prefix="pphd-clean624-phase3a-", dir="/tmp"))
        for source, record in prior.items():
            cache = cache_root / Path(source).relative_to(data)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(Path(source).read_bytes())
            record["cache"] = str(cache)
        provenance = "rebuilt the Phase 2B cache from the verified original bytes"
    with ThreadPoolExecutor(max_workers=12) as workers:
        def verify(row):
            file = Path(row["cache"])
            assert file.is_file() and file.stat().st_size == row["bytes"]
            assert sha256(file) == row["sha256"], file
        list(workers.map(verify, prior.values()))
    index = ROOT / "evidence/train_val_cache.json"
    with index.open("x", encoding="utf-8") as handle:
        json.dump(prior, handle)
    return {"files": len(prior), "bytes": sum(row["bytes"] for row in prior.values()), "provenance": provenance}


def verify_cache():
    index = ROOT / "evidence/train_val_cache.json"
    cache = json.loads(index.read_text())
    assert len(cache) == 1564 and all(Path(row["cache"]).is_file() for row in cache.values())


def verify_or_write_configs(write=False):
    previous = json.loads(REPORT42.read_text())
    assert previous["frozen_asset_sha256"] == verify_assets()
    configs = {}
    for seed in SEEDS:
        directory = config_dir(seed)
        if write:
            directory.mkdir(parents=True, exist_ok=False)
        for name in ARMS:
            source = OLD_CONFIGS / f"{name}.yaml"
            assert sha256(source) == previous["arms"][name]["config_sha256"]
            old = yaml.safe_load(source.read_text())
            assert old["training"]["seed"] == 42 and old["training"]["resume"] is None
            assert old["training"]["scheduler"] == "cosine" and old["training"]["epochs"] == 100
            assert old["data"]["train_split"] == "train" and old["data"]["eval_split"] == "val"
            new = deepcopy(old)
            new["training"].update(seed=seed, output_dir=str(run_dir(seed) / name))
            path = directory / f"{name}.yaml"
            if write:
                with path.open("x") as out:
                    yaml.safe_dump(new, out, sort_keys=False)
            actual = yaml.safe_load(path.read_text())
            assert actual == new
            configs[seed, name] = path
    return configs


def main():
    config_paths = verify_or_write_configs(write=True)
    assert len(config_paths) == 10
    inventory = prepare_cache()
    record = {"cache": inventory, "configs": {str(path.relative_to(ROOT)): sha256(path) for path in config_paths.values()}}
    (ROOT / "evidence/preflight.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
