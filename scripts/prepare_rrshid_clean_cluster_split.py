"""Freeze the nine RRSHID overlap components as 2173/440/440 pairs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.satehaze1k_scene_scan import (
    MIN_GRADIENT, MIN_LUMA, MIN_OVERLAP, canonical_sha, components,
    load_target, phase_peaks, spectra, verify,
)

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
TIERS = ("thin_fog", "moderate_fog", "thick_fog")
CLUSTERS = {"train": (1, 2, 3, 5, 7), "val": (8, 9), "test": (4, 6)}
EXPECTED = {
    "train": (2173, (592, 984, 597)), "val": (440, (108, 250, 82)),
    "test": (440, (63, 292, 85)),
}
EXPECTED_CLUSTERS = [
    (943, (48, 357, 538)), (440, (154, 231, 55)), (350, (281, 69, 0)),
    (220, (39, 141, 40)), (220, (40, 180, 0)), (220, (24, 151, 45)),
    (220, (69, 147, 4)), (220, (77, 135, 8)), (220, (31, 115, 74)),
]


def enumerate_pairs(root):
    rows = []
    for split in SPLITS:
        for tier in TIERS:
            folder = root / tier / split
            target, = (p for p in folder.iterdir() if p.is_dir() and p.name.lower() in {"gt", "clear"})
            hazy = folder / "hazy"
            clear_names = sorted(p.name for p in target.glob("*.png"))
            assert set(clear_names) == {p.name for p in hazy.glob("*.png")}, folder
            for name in clear_names:
                rows.append({"input": (hazy / name).relative_to(root).as_posix(),
                             "target": (target / name).relative_to(root).as_posix(),
                             "tier": tier, "official_split": split})
    assert Counter(r["official_split"] for r in rows) == dict(train=2441, val=308, test=304)
    return rows


@torch.inference_mode()
def all_pairs(images, digests):
    left, right = np.triu_indices(len(images), 1)
    device = torch.device("cuda")
    ids_left, ids_right = [torch.as_tensor(v, device=device) for v in (left, right)]
    freq = torch.cat([spectra(torch.as_tensor(part, device=device).float())
                      for part in np.array_split(images, 48)])
    exact = digests[left] == digests[right]
    edges = []
    batch = 256
    for i in range(0, len(left), batch):
        window = slice(i, i + batch)
        peaks, locations = phase_peaks(freq, ids_left[window], ids_right[window], (256, 256))
        for a, b, equal, peak, location in zip(
            left[window], right[window], exact[window], peaks.cpu().numpy(), locations.cpu().numpy()
        ):
            if equal:
                edge = {"left": int(a), "right": int(b), "match": "identical_rgb", "shift": [0, 0]}
            else:
                edge = verify(images, a, b, peak, location)
            if edge is not None:
                edges.append(edge)
        if i and i % 1_000_192 == 0:
            print(f"Compared {i:,} / {len(left):,} pairs", flush=True)
    assert len(left) == 4_658_878
    return edges, len(left)


def tier_counts(rows):
    counts = Counter(row["tier"] for row in rows)
    return tuple(counts[tier] for tier in TIERS)


def new_splits(rows, edges):
    groups = sorted(components(len(rows), edges), key=lambda g: (-len(g), g[0]))
    assert [(len(g), tier_counts(rows[i] for i in g)) for g in groups] == EXPECTED_CLUSTERS
    assigned = {}
    manifest = {}
    for split, ids in CLUSTERS.items():
        selected = []
        for c in ids:
            for i in groups[c - 1]:
                assert i not in assigned
                assigned[i] = split
                selected.append(dict(rows[i], cluster=c))
        assert (len(selected), tier_counts(selected)) == EXPECTED[split]
        manifest[split] = selected
    assert len(assigned) == len(rows)
    cross = Counter(tuple(sorted((assigned[e["left"]], assigned[e["right"]]))) for e in edges
                    if assigned[e["left"]] != assigned[e["right"]])
    checked = {f"{a}--{b}": {"pairs_checked": len(manifest[a]) * len(manifest[b]),
                             "confirmed_overlap": cross[tuple(sorted((a, b)))]}
               for a, b in combinations(SPLITS, 2)}
    assert not cross
    return manifest, checked


def write_or_verify(path, payload):
    data = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists():
        assert path.read_text(encoding="utf-8") == data, path
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT.parent / "datasets/RRSHID")
    ap.add_argument("--manifest", type=Path, default=ROOT / "configs/rrshid_clean_cluster_split_seed42.json")
    ap.add_argument("--audit", type=Path, required=True)
    args = ap.parse_args()
    start = time.monotonic()
    rows = enumerate_pairs(args.root)
    with ThreadPoolExecutor(12) as executor:
        loaded = list(executor.map(load_target, (args.root / row["target"] for row in rows)))
    images = np.stack([image for image, _ in loaded])
    hashes = [digest for _, digest in loaded]
    assert images.shape == (3053, 256, 256)
    edges, pair_count = all_pairs(images, np.asarray(hashes, dtype="V32"))
    assert len(edges) == 6645
    split, cross = new_splits(rows, edges)
    payload = {
        "dataset": "RRSHID", "seed": 42, "protocol": "whole_scene_overlap_components",
        "official_split_reassigned": True, "clusters": CLUSTERS, "fog_tiers": TIERS,
        "source_gt_rgb_sha256": hashlib.sha256(b"".join(hashes)).hexdigest(),
        "exhaustive_pairs_checked": pair_count, "matched_edges": len(edges),
        "verification": {"min_overlap": MIN_OVERLAP, "min_luma_cosine": MIN_LUMA,
                         "min_axis_gradient_cosine": MIN_GRADIENT, "cross_split": cross},
        **split,
    }
    payload["manifest_sha256"] = canonical_sha(payload)
    write_or_verify(args.manifest, payload)
    write_or_verify(args.audit, {
        "manifest_sha256": payload["manifest_sha256"], "pairs": pair_count, "cross_split": cross,
        "matched_edges": len(edges), "elapsed_seconds": time.monotonic() - start,
        "device": torch.cuda.get_device_name(), "edge_records": edges,
    })
    print(payload["manifest_sha256"], cross, flush=True)


if __name__ == "__main__":
    main()
