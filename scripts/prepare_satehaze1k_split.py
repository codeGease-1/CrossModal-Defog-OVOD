#!/usr/bin/env python3
"""Validate the community archive and create the shared seed-42 train/val manifest."""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from pathlib import Path


ROOT = Path(os.environ.get("SATEHAZE1K_ROOT", "~/gpufree-share/datasets/SateHaze1k")).expanduser()
RAW = ROOT / "Distributed_haze1k"
ARCHIVE = Path(os.environ.get("SATEHAZE1K_ARCHIVE", "~/gpufree-data/SateHaze1k.zip")).expanduser()
MANIFEST = ROOT / "split_manifest_seed42.json"
SUBSETS = ("Thin", "Moderate", "Thick")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SEED = 42


def image_map(directory: Path) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            if path.stem in images:
                raise ValueError(f"duplicate image stem in {directory}: {path.stem}")
            images[path.stem] = path
    return images


def paired_records(input_dir: Path, target_dir: Path) -> list[dict[str, str]]:
    inputs = image_map(input_dir)
    targets = image_map(target_dir)
    if inputs.keys() != targets.keys():
        missing_targets = sorted(inputs.keys() - targets.keys())
        missing_inputs = sorted(targets.keys() - inputs.keys())
        raise ValueError(
            f"unpaired files under {input_dir.parent}: "
            f"missing_targets={missing_targets[:5]}, missing_inputs={missing_inputs[:5]}"
        )
    return [
        {
            "name": name,
            "input": inputs[name].relative_to(ROOT).as_posix(),
            "target": targets[name].relative_to(ROOT).as_posix(),
        }
        for name in sorted(inputs)
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    if not RAW.is_dir() or not ARCHIVE.is_file():
        raise FileNotFoundError(f"expected extracted data at {RAW} and archive at {ARCHIVE}")

    all_train = paired_records(RAW / "train" / "input", RAW / "train" / "target")
    if len(all_train) != 900:
        raise ValueError(f"expected 900 mixed training pairs, found {len(all_train)}")

    test = {}
    for subset in SUBSETS:
        test_root = RAW / f"test_{subset.lower()}"
        records = paired_records(test_root / "input", test_root / "target")
        if len(records) != 45:
            raise ValueError(f"expected 45 {subset} test pairs, found {len(records)}")
        test[subset] = records

    random.Random(SEED).shuffle(all_train)
    payload = {
        "format_version": 1,
        "seed": SEED,
        "split_method": "sorted paired training stems shuffled with random.Random(seed), first 810 train and remaining 90 val",
        "training_pool": "mixed severity, source archive has no per-image severity labels",
        "source_archive": {
            "path": str(ARCHIVE),
            "sha256": sha256_file(ARCHIVE),
        },
        "counts": {
            "mixed_train_pool": 900,
            "train": 810,
            "val": 90,
            "test_by_subset": {subset: len(records) for subset, records in test.items()},
        },
        "train": all_train[:810],
        "val": all_train[810:],
        "test": test,
    }
    manifest_sha = canonical_sha256(payload)
    payload["manifest_sha256"] = manifest_sha

    if MANIFEST.exists():
        existing = json.loads(MANIFEST.read_text(encoding="utf-8"))
        recorded_sha = existing.pop("manifest_sha256", None)
        if recorded_sha != canonical_sha256(existing):
            raise ValueError(f"existing manifest checksum mismatch: {MANIFEST}")
        if recorded_sha != manifest_sha:
            raise ValueError(f"existing manifest differs from current seed-42 split: {MANIFEST}")
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=ROOT, delete=False) as temp:
            json.dump(payload, temp, ensure_ascii=False, indent=2)
            temp.write("\n")
            temporary_path = Path(temp.name)
        temporary_path.replace(MANIFEST)

    print(json.dumps({
        "train_pool_pairs": len(all_train),
        "train_pairs": len(payload["train"]),
        "val_pairs": len(payload["val"]),
        "test_pairs_by_subset": payload["counts"]["test_by_subset"],
        "archive_sha256": payload["source_archive"]["sha256"],
        "manifest_path": str(MANIFEST),
        "manifest_sha256": manifest_sha,
        "sar_read": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
