import collections
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SUBSETS = ("RSHaze_G", "RSHaze_L", "RSHaze_S")


def read_train_dev_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(manifest) != {"train", "development"}:
        raise ValueError("Training code accepts only train and development splits")
    for split, rows in manifest.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{split} must contain a nonempty list of records")
        for row in rows:
            if row.get("subset") not in SUBSETS:
                raise ValueError(f"Unexpected RSHaze+ subset in {split} record")
            if not row.get("group_id") or not row.get("id"):
                raise ValueError(f"Missing record identity in {split} record")
    return manifest


def group_records(rows):
    groups = {subset: collections.defaultdict(list) for subset in SUBSETS}
    for row in rows:
        groups[row["subset"]][row["group_id"]].append(row)
    if any(not groups[subset] for subset in SUBSETS):
        raise ValueError("Every RSHaze+ subset must be represented")
    return groups


def unique_clean_records(rows):
    groups = group_records(rows)
    unique = {}
    for subset in SUBSETS:
        unique[subset] = []
        for group_id in sorted(groups[subset]):
            unique[subset].append(groups[subset][group_id][0])
    return unique


def audit_train_dev_paths(manifest, dataset_root=None):
    missing = []
    counts = {}
    root = Path(dataset_root).resolve() if dataset_root is not None else None
    for split in ("train", "development"):
        rows = manifest[split]
        counts[split] = len(rows)
        for row in rows:
            for field in ("clean", "hazy"):
                path = Path(row[field]).resolve()
                if root is not None and not path.is_relative_to(root):
                    raise ValueError(f"{field} path escapes the selected dataset root: {path}")
                if not path.is_file() or path.stat().st_size == 0:
                    missing.append(str(path))
                    if len(missing) >= 20:
                        break
            if len(missing) >= 20:
                break
    if missing:
        raise FileNotFoundError("Missing train/development members: " + ", ".join(missing))
    return counts


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def apply_spatial_transform(arrays, top, left, patch, rotation, horizontal_flip):
    if not arrays:
        return ()
    height, width = arrays[0].shape[:2]
    if any(array.shape[:2] != (height, width) for array in arrays):
        raise ValueError("All maps must share the same source height and width")
    if top < 0 or left < 0 or top + patch > height or left + patch > width:
        raise ValueError("Crop coordinates fall outside the source image")

    transformed = []
    for array in arrays:
        crop = array[top:top + patch, left:left + patch]
        crop = np.rot90(crop, k=rotation, axes=(0, 1))
        if horizontal_flip:
            crop = np.flip(crop, axis=1)
        transformed.append(np.ascontiguousarray(crop))
    return tuple(transformed)


def sample_patch(record, rng, patch=256, clear_input=False):
    hazy = read_rgb(record["hazy"])
    clean = read_rgb(record["clean"])
    if hazy.shape != clean.shape:
        raise ValueError(f"Pair shape mismatch for id={record['id']}")
    height, width = clean.shape[:2]
    if min(height, width) < patch:
        raise ValueError(f"Image smaller than requested patch for id={record['id']}")

    top = int(rng.integers(0, height - patch + 1))
    left = int(rng.integers(0, width - patch + 1))
    rotation = int(rng.integers(0, 4))
    horizontal_flip = bool(rng.random() < 0.5)
    hazy, clean = apply_spatial_transform(
        (hazy, clean), top, left, patch, rotation, horizontal_flip
    )
    if clear_input:
        hazy = clean.copy()
    return hazy, clean, {
        "id": record["id"],
        "group_id": record["group_id"],
        "subset": record["subset"],
        "top": top,
        "left": left,
        "rotation": rotation,
        "horizontal_flip": horizontal_flip,
        "clear_input": clear_input,
    }


def sample_clean_patch(record, rng, patch=256):
    clean = read_rgb(record["clean"])
    height, width = clean.shape[:2]
    if min(height, width) < patch:
        raise ValueError(f"Image smaller than requested patch for id={record['id']}")
    top = int(rng.integers(0, height - patch + 1))
    left = int(rng.integers(0, width - patch + 1))
    rotation = int(rng.integers(0, 4))
    horizontal_flip = bool(rng.random() < 0.5)
    (clean,) = apply_spatial_transform(
        (clean,), top, left, patch, rotation, horizontal_flip
    )
    return clean


def grouped_pair_batch(groups, rng, step, batch_size, patch=256, clear_fraction=0.1):
    hazy_batch = []
    clean_batch = []
    clear_flags = []
    metadata = []
    for slot in range(batch_size):
        subset = SUBSETS[(step * batch_size + slot) % len(SUBSETS)]
        group_ids = tuple(groups[subset])
        group_id = group_ids[int(rng.integers(0, len(group_ids)))]
        candidates = groups[subset][group_id]
        record = candidates[int(rng.integers(0, len(candidates)))]
        is_clear = bool(rng.random() < clear_fraction)
        hazy, clean, info = sample_patch(record, rng, patch, is_clear)
        hazy_batch.append(hazy)
        clean_batch.append(clean)
        clear_flags.append(is_clear)
        metadata.append(info)

    hazy = np.stack(hazy_batch).astype(np.float32) / 255.0
    clean = np.stack(clean_batch).astype(np.float32) / 255.0
    hazy = torch.from_numpy(hazy).permute(0, 3, 1, 2).contiguous()
    clean = torch.from_numpy(clean).permute(0, 3, 1, 2).contiguous()
    clear_flags = torch.tensor(clear_flags, dtype=torch.bool)
    return hazy, clean, clear_flags, metadata


def grouped_clean_batch(unique_groups, rng, step, batch_size, patch=256):
    batch = []
    metadata = []
    for slot in range(batch_size):
        subset = SUBSETS[(step * batch_size + slot) % len(SUBSETS)]
        records = unique_groups[subset]
        record = records[int(rng.integers(0, len(records)))]
        batch.append(sample_clean_patch(record, rng, patch))
        metadata.append({
            "id": record["id"],
            "group_id": record["group_id"],
            "subset": subset,
        })
    array = np.stack(batch).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous()
    return tensor, metadata


def fixed_development_clean(unique_groups, per_subset=8, patch=256):
    clean = []
    metadata = []
    for subset in SUBSETS:
        records = sorted(unique_groups[subset], key=lambda row: row["group_id"])
        if len(records) < per_subset:
            raise ValueError(f"Insufficient development groups for {subset}")
        for record in records[:per_subset]:
            image = read_rgb(record["clean"])
            height, width = image.shape[:2]
            top = max(0, (height - patch) // 2)
            left = max(0, (width - patch) // 2)
            (image,) = apply_spatial_transform(
                (image,), top, left, patch, rotation=0, horizontal_flip=False
            )
            clean.append(image)
            metadata.append({
                "id": record["id"],
                "group_id": record["group_id"],
                "subset": subset,
            })
    array = np.stack(clean).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous()
    return tensor, metadata
