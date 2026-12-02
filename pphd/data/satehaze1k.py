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
    return {
        path.stem: path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def _find_pair_directories(root: Path, subset: str, split: str | None):
    candidates = []
    if split:
        candidates.extend(
            [
                (root / subset / split / "input", root / subset / split / "target"),
                (root / split / subset / "input", root / split / subset / "target"),
            ]
        )
    candidates.extend(
        [
            (root / subset / "input", root / subset / "target"),
            (root / "input" / subset, root / "target" / subset),
        ]
    )
    if len(SUBSETS) == 1 or not split:
        candidates.append((root / "input", root / "target"))
    for input_dir, target_dir in candidates:
        if input_dir.is_dir() and target_dir.is_dir():
            return input_dir, target_dir
    raise FileNotFoundError(
        f"Could not find aligned input/target directories for {subset}/{split} under {root}"
    )


class SateHaze1k(Dataset):
    """Aligned optical RGB pairs. Only the paired input and target directories are read."""

    def __init__(
        self,
        root: str | Path,
        split: str | None = "train",
        subsets: str | list[str] | tuple[str, ...] = "all",
        crop_size: int | tuple[int, int] | None = 256,
        augment: bool = False,
        clear_fraction: float = 0.05,
        seed: int | None = None,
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
        self.crop_size = (
            (crop_size, crop_size)
            if isinstance(crop_size, int)
            else crop_size
        )
        if self.crop_size is not None and min(self.crop_size) <= 0:
            raise ValueError("crop_size dimensions must be positive")
        self.augment = augment
        self.clear_fraction = clear_fraction if split == "train" else 0.0
        self._base_seed = seed
        self._rng = random.Random(seed)
        self._worker_seed = None
        self.samples = []
        for subset in selected:
            input_dir, target_dir = _find_pair_directories(
                self.root, subset, split
            )
            input_paths = _image_paths(input_dir)
            target_paths = _image_paths(target_dir)
            for name in sorted(input_paths.keys() & target_paths.keys()):
                self.samples.append(
                    (input_paths[name], target_paths[name], subset, name)
                )
        if not self.samples:
            raise FileNotFoundError(
                f"No matching RGB pairs found under {self.root} for {selected}/{split}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _read_rgb(path: Path) -> torch.Tensor:
        with Image.open(path) as image:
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
        clear_identity = (
            self.clear_fraction > 0
            and self._rng.random() < self.clear_fraction
        )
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
