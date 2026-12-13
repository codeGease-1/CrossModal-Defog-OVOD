from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, get_worker_info


SUBSETS = ("Thin", "Moderate", "Thick")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _image_paths(directory: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            if path.stem in paths:
                raise ValueError(f"duplicate image stem in {directory}: {path.stem}")
            paths[path.stem] = path
    return paths


def _find_pair_directories(root: Path, subset: str, split: str | None):
    raw_root = root / "Distributed_haze1k"
    bases = (raw_root, root) if raw_root.is_dir() else (root,)
    candidates = []
    if split:
        if split.lower() == "test":
            candidates.extend(
                (base / f"test_{subset.lower()}" / "input", base / f"test_{subset.lower()}" / "target")
                for base in bases
            )
        for base in bases:
            candidates.extend(
                [
                    (base / subset / split / "input", base / subset / split / "target"),
                    (base / split / subset / "input", base / split / subset / "target"),
                ]
            )
    for base in bases:
        candidates.extend(
            [
                (base / subset / "input", base / subset / "target"),
                (base / "input" / subset, base / "target" / subset),
            ]
        )
        if not split:
            candidates.append((base / "input", base / "target"))
    for input_dir, target_dir in candidates:
        if input_dir.is_dir() and target_dir.is_dir():
            return input_dir, target_dir
    raise FileNotFoundError(
        f"Could not find aligned input/target directories for {subset}/{split} under {root}"
    )


def _manifest_samples(
    root: Path, split: str | None, manifest_path: str | Path | None
) -> list[tuple[Path, Path, str, str]] | None:
    if split not in {"train", "val"}:
        return None
    if manifest_path is None:
        path = root / "split_manifest_seed42.json"
    else:
        path = Path(manifest_path)
        if not path.is_absolute():
            path = root / path
    if not path.is_file():
        return None

    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded_sha = payload.pop("manifest_sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    calculated_sha = hashlib.sha256(canonical).hexdigest()
    if recorded_sha != calculated_sha:
        raise ValueError(f"split manifest SHA256 mismatch: {path}")

    records = payload.get(split)
    expected_count = payload.get("counts", {}).get(split)
    if not isinstance(records, list) or expected_count != len(records):
        raise ValueError(f"invalid {split} records in split manifest: {path}")
    resolved_root = root.resolve()
    samples = []
    for record in records:
        input_relative = Path(record["input"])
        target_relative = Path(record["target"])
        if (
            input_relative.is_absolute()
            or target_relative.is_absolute()
            or ".." in input_relative.parts
            or ".." in target_relative.parts
        ):
            raise ValueError(f"split manifest paths must stay inside {root}")
        input_path = (root / input_relative).resolve()
        target_path = (root / target_relative).resolve()
        if (
            not input_path.is_relative_to(resolved_root)
            or not target_path.is_relative_to(resolved_root)
            or input_path.parent.name != "input"
            or target_path.parent.name != "target"
            or not input_path.is_file()
            or not target_path.is_file()
        ):
            raise ValueError(f"invalid input/target paths in split manifest: {record}")
        if input_path.stem != target_path.stem or input_path.stem != record["name"]:
            raise ValueError(f"mismatched pair in split manifest: {record}")
        samples.append((input_path, target_path, "Mixed", record["name"]))
    return samples


def _load_train_val_cache() -> dict[str, Path]:
    index = Path(__file__).resolve().parents[2] / "evidence/train_val_cache.json"
    if not index.is_file():
        return {}
    recorded = json.loads(index.read_text(encoding="utf-8"))
    cached = {source: Path(row["cache"]) for source, row in recorded.items()}
    if not all(path.is_file() for path in cached.values()):
        return {}
    print(f"Phase 2B image cache ready for {len(cached)} verified Train/Val files", flush=True)
    return cached


_TRAIN_VAL_CACHE = _load_train_val_cache()


class SateHaze1k(Dataset):
    """Aligned optical RGB pairs. Reads only the paired input and target paths."""

    def __init__(
        self,
        root: str | Path,
        split: str | None = "train",
        subsets: str | list[str] | tuple[str, ...] = "all",
        crop_size: int | tuple[int, int] | None = 256,
        augment: bool = False,
        clear_fraction: float = 0.05,
        seed: int | None = None,
        split_manifest: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        if isinstance(subsets, str):
            selected = SUBSETS if subsets.lower() == "all" else (subsets,)
        else:
            selected = tuple(subsets)
        invalid = set(selected) - set(SUBSETS)
        if not selected or invalid:
            raise ValueError(f"subsets must be drawn from {SUBSETS}, got {selected}")
        if not 0.0 <= clear_fraction <= 1.0:
            raise ValueError("clear_fraction must be between 0 and 1")
        self.crop_size = (crop_size, crop_size) if isinstance(crop_size, int) else crop_size
        if self.crop_size is not None and min(self.crop_size) <= 0:
            raise ValueError("crop_size dimensions must be positive")
        self.augment = augment
        self.clear_fraction = clear_fraction if split == "train" else 0.0
        self._base_seed = seed
        self._rng = random.Random(seed)
        self._worker_seed = None

        manifest_pairs = _manifest_samples(self.root, split, split_manifest)
        if manifest_pairs is not None:
            if selected != SUBSETS:
                raise ValueError("the mixed-severity manifest cannot be filtered by haze subset")
            self.samples = manifest_pairs
        else:
            self.samples = []
            for subset in selected:
                input_dir, target_dir = _find_pair_directories(self.root, subset, split)
                input_paths = _image_paths(input_dir)
                target_paths = _image_paths(target_dir)
                for name in sorted(input_paths.keys() & target_paths.keys()):
                    self.samples.append((input_paths[name], target_paths[name], subset, name))

        if not self.samples:
            raise FileNotFoundError(f"No matching RGB pairs found under {self.root} for {selected}/{split}")

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _read_rgb(path: Path) -> torch.Tensor:
        with Image.open(_TRAIN_VAL_CACHE.get(str(path), path)) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)

    def _aligned_crop(
        self, input_rgb: torch.Tensor, target_rgb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.crop_size is None:
            return input_rgb, target_rgb
        crop_h, crop_w = self.crop_size
        height, width = input_rgb.shape[-2:]
        pad_h, pad_w = max(0, crop_h - height), max(0, crop_w - width)
        if pad_h or pad_w:
            pad = (0, pad_w, 0, pad_h)
            input_rgb = F.pad(input_rgb, pad, mode="replicate")
            target_rgb = F.pad(target_rgb, pad, mode="replicate")
            height, width = input_rgb.shape[-2:]
        top = self._rng.randint(0, height - crop_h)
        left = self._rng.randint(0, width - crop_w)
        return (
            input_rgb[:, top : top + crop_h, left : left + crop_w],
            target_rgb[:, top : top + crop_h, left : left + crop_w],
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | bool]:
        worker = get_worker_info()
        worker_seed = worker.seed if worker is not None else self._base_seed
        if worker_seed != self._worker_seed:
            self._rng = random.Random(worker_seed)
            self._worker_seed = worker_seed
        input_path, target_path, subset, name = self.samples[index]
        target = self._read_rgb(target_path)
        clear_identity = self.clear_fraction > 0 and self._rng.random() < self.clear_fraction
        input_rgb = target.clone() if clear_identity else self._read_rgb(input_path)
        if input_rgb.shape != target.shape:
            raise ValueError(f"Unaligned input and target dimensions for {name}")
        input_rgb, target = self._aligned_crop(input_rgb, target)
        if self.augment:
            if self._rng.random() < 0.5:
                input_rgb = input_rgb.flip(-1)
                target = target.flip(-1)
            if self._rng.random() < 0.5:
                input_rgb = input_rgb.flip(-2)
                target = target.flip(-2)
            turns = self._rng.randrange(4)
            input_rgb = torch.rot90(input_rgb, turns, (-2, -1))
            target = torch.rot90(target, turns, (-2, -1))
        return {
            "input": input_rgb.contiguous(),
            "target": target.contiguous(),
            "subset": subset,
            "name": name,
            "clear_identity": clear_identity,
        }
