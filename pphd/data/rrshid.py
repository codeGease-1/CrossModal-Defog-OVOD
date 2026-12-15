"""Paired RGB access to a checksummed RRSHID whole-scene manifest."""
import json
from pathlib import Path

from .rice import RICE, _canonical_manifest_sha

RRSHID_TIERS = {"thin_fog": "Thin", "moderate_fog": "Moderate", "thick_fog": "Thick"}


class RRSHID(RICE):
    """Use the same aligned crop, augmentation, and RGB decoding as RICE1."""

    dataset_name = "RRSHID"

    @staticmethod
    def _load_samples(root, split, manifest_path):
        if manifest_path is None:
            raise ValueError("RRSHID requires an explicit scene-disjoint manifest")
        path = Path(manifest_path)
        if not path.is_absolute():
            path = root / path
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("dataset") != "RRSHID"
            or payload.get("protocol") != "whole_scene_overlap_components"
            or payload.get("manifest_sha256") != _canonical_manifest_sha(payload)
        ):
            raise ValueError(f"RRSHID manifest identity or checksum mismatch: {path}")

        rows = payload.get(split)
        clusters = payload.get("clusters", {}).get(split)
        if not isinstance(rows, list) or not clusters:
            raise ValueError(f"Invalid RRSHID {split} records in {path}")
        root = root.resolve()
        samples = []
        seen = set()
        for row in rows:
            image, target = Path(row["input"]), Path(row["target"])
            tier = row["tier"]
            official = row["official_split"]
            if (
                tier not in RRSHID_TIERS
                or official not in {"train", "val", "test"}
                or row["cluster"] not in clusters
                or image.parts[:2] != (tier, official)
                or target.parts[:2] != (tier, official)
                or len(image.parts) != 4
                or len(target.parts) != 4
                or image.parent.name != "hazy"
                or target.parent.name.lower() not in {"clear", "gt"}
                or image.name != target.name
                or image.suffix.lower() != ".png"
                or image in seen
            ):
                raise ValueError(f"Invalid RRSHID manifest pair: {row}")
            image_path, target_path = (root / image).resolve(), (root / target).resolve()
            if not all(p.is_relative_to(root) and p.is_file() for p in (image_path, target_path)):
                raise ValueError(f"RRSHID pair not present under dataset root: {row}")
            seen.add(image)
            # Train/Val expose one subset so the existing Val selector averages per image.
            subset = RRSHID_TIERS[tier] if split == "test" else "RRSHID"
            samples.append((image_path, target_path, subset, image.as_posix()))
        return samples
