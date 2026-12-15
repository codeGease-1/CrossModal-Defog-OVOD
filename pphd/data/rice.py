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


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _image_paths(directory: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            if path.stem in paths:
                raise ValueError(f"duplicate image stem in {directory}: {path.stem}")
            paths[path.stem] = path
    return paths


def _canonical_manifest_sha(payload: dict) -> str:
    body = dict(payload)
    body.pop("manifest_sha256", None)
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _manifest_samples(
    root: Path, split: str, manifest_path: str | Path | None
) -> list[tuple[Path, Path, str, str]]:
    path = Path(manifest_path) if manifest_path is not None else root / "rice1_split_manifest_seed42.json"
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise FileNotFoundError(f"RICE split manifest not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded = payload.get("manifest_sha256")
    if recorded != _canonical_manifest_sha(payload):
        raise ValueError(f"RICE split manifest SHA256 mismatch: {path}")
    records = payload.get(split)
    expected = payload.get("counts", {}).get(split)
    if not isinstance(records, list) or expected != len(records):
        raise ValueError(f"invalid RICE {split} records in {path}")
    resolved_root = root.resolve()
    samples = []
    for record in records:
        input_relative = Path(record["input"])
        target_relative = Path(record["target"])
        if input_relative.is_absolute() or target_relative.is_absolute():
            raise ValueError("RICE manifest paths must be relative")
        input_path = (root / input_relative).resolve()
        target_path = (root / target_relative).resolve()
        if (
            not input_path.is_relative_to(resolved_root)
            or not target_path.is_relative_to(resolved_root)
            or input_path.parent.name != "cloud"
            or target_path.parent.name != "label"
            or not input_path.is_file()
            or not target_path.is_file()
            or input_path.stem != target_path.stem
            or input_path.stem != record["name"]
        ):
            raise ValueError(f"invalid RICE pair in manifest: {record}")
        samples.append((input_path, target_path, "RICE1", record["name"]))
    return samples


class RICE(Dataset):
    """Paired optical RICE1 loader. It reads only cloud and label directories."""

    dataset_name = "RICE"
    _load_samples = staticmethod(_manifest_samples)

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        crop_size: int | tuple[int, int] | None = 256,
        augment: bool = False,
        clear_fraction: float = 0.05,
        seed: int | None = None,
        split_manifest: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        if split not in {"train", "val", "test"}:
            raise ValueError(f"{self.dataset_name} split must be train, val, or test")
        if not 0.0 <= clear_fraction <= 1.0:
            raise ValueError("clear_fraction must be between 0 and 1")
        self.crop_size = (crop_size, crop_size) if isinstance(crop_size, int) else crop_size
        if self.crop_size is not None and min(self.crop_size) <= 0:
            raise ValueError("crop_size dimensions must be positive")
        self.augment = bool(augment)
        self.clear_fraction = clear_fraction if split == "train" else 0.0
        self._base_seed = seed
        self._worker_seed = None
        self._rng = random.Random(seed)
        self.samples = self._load_samples(self.root, split, split_manifest)
        if not self.samples:
            raise FileNotFoundError(f"no {self.dataset_name} pairs found for split {split}")

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _read_rgb(path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)

    def _aligned_crop(self, input_rgb: torch.Tensor, target_rgb: torch.Tensor):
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

    def __getitem__(self, index: int):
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
            raise ValueError(f"unaligned {self.dataset_name} pair dimensions for {name}")
        input_rgb, target = self._aligned_crop(input_rgb, target)
        if self.augment:
            if self._rng.random() < 0.5:
                input_rgb, target = input_rgb.flip(-1), target.flip(-1)
            if self._rng.random() < 0.5:
                input_rgb, target = input_rgb.flip(-2), target.flip(-2)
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
