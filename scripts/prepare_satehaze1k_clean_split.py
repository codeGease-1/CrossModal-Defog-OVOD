"""Create a scene-grouped SateHaze1k manifest from an exhaustive scene audit."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

from scripts.satehaze1k_scene_scan import canonical_sha, read_manifest, records_for

TIERS = ("Thin", "Moderate", "Thick")
SEED = 42


def read_rgb(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.float64) / 255


def low_pass(x, width=15):
    r = width // 2
    pref = np.pad(x, ((r, r), (r, r), (0, 0)))
    pref = np.pad(pref, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
    count = np.minimum(np.arange(x.shape[0]) + r, x.shape[0] - 1) - np.maximum(np.arange(x.shape[0]) - r, 0) + 1
    count_w = np.minimum(np.arange(x.shape[1]) + r, x.shape[1] - 1) - np.maximum(np.arange(x.shape[1]) - r, 0) + 1
    return (pref[width:, width:] - pref[:-width, width:] - pref[width:, :-width] + pref[:-width, :-width]) / (
        count[:, None, None] * count_w[None, :, None]
    )


def proxy_tiers(records, root):
    def score(row):
        residual = read_rgb(root / row["input"]) - read_rgb(root / row["target"])
        return float(np.abs(low_pass(residual)).mean())

    with ThreadPoolExecutor(max_workers=6) as pool:
        values = list(pool.map(score, records))
    cutoffs = np.percentile(values, [100 / 3, 200 / 3])
    labels = {}
    for row, value in zip(records, values):
        index = int(np.searchsorted(cutoffs, value, side="right"))
        labels[row["target"]] = dict(tier=TIERS[index], tier_source="pool_low_pass_residual_proxy", tier_score=value)
    return labels, {
        "source": "pool_low_pass_residual_proxy",
        "score": "Mean absolute RGB difference after 15x15 box smoothing, excluding padding from the divisor",
        "cutoffs": cutoffs.tolist(),
        "scope": "Eligible archive train pool only. No archive test image is used for tier assignment.",
        "semantics": "Stratification proxy, not an official SateHaze1k train label or a measured haze concentration.",
    }


def select_val(scene_counts, per_tier):
    order = sorted(scene_counts)
    random.Random(SEED).shuffle(order)
    # The audited package has only four eligible components. Enumerate the
    # feasible whole-scene choices and resolve equal scores in seed order.
    if not 2 <= len(order) <= 20:
        raise ValueError(f"Expected 2–20 eligible scene groups for exact balancing, got {len(order)}")
    choices = []
    for mask in range(1, (1 << len(order)) - 1):
        scenes = {scene for i, scene in enumerate(order) if mask & (1 << i)}
        total = tuple(sum(scene_counts[scene][i] for scene in scenes) for i in range(len(TIERS)))
        if min(total) == 0:
            continue
        rank = (sum(abs(v - per_tier) for v in total), abs(sum(total) - len(TIERS) * per_tier),
                max(abs(v - per_tier) for v in total), mask)
        choices.append((rank, total, scenes))
    if not choices:
        raise ValueError("No whole-scene validation split contains all three tiers")
    _, total, chosen = min(choices, key=lambda choice: choice[0])
    return chosen, total


def build(old, audit, root, per_tier, tier_map=None, val_scene=None):
    rows = records_for(old)
    count = len(rows)
    expected = count * (count - 1) // 2
    if audit["records"] != rows or audit["manifest_sha256"] != old["manifest_sha256"]:
        raise ValueError("The scene audit does not match the source manifest")
    if audit["cross_only"] or audit["native_pairs_verified"] != expected:
        raise ValueError("The original scene audit must exhaust all pairs")
    if sorted(i for group in audit["clusters"] for i in group) != list(range(count)):
        raise ValueError("Invalid scene partition")

    scene_for = {}
    test_scenes = set()
    for group in audit["clusters"]:
        targets = sorted(rows[i]["target"] for i in group)
        scene = "scene-" + hashlib.sha256("\n".join(targets).encode()).hexdigest()[:16]
        scene_for.update((target, scene) for target in targets)
        if any(rows[i]["split"] == "test" for i in group):
            test_scenes.add(scene)
    candidates = old["train"] + old["val"]
    excluded = [dict(row, scene_id=scene_for[row["target"]]) for row in candidates if scene_for[row["target"]] in test_scenes]
    retained = [row for row in candidates if scene_for[row["target"]] not in test_scenes]
    if tier_map:
        supplied = json.loads(tier_map.read_text(encoding="utf-8"))
        labels = {}
        for row in retained:
            label = supplied["labels"][row["target"]]
            if label not in TIERS:
                raise ValueError(f"Unknown verified tier for {row['target']}: {label}")
            labels[row["target"]] = dict(tier=label, tier_source="verified_reference")
        provenance = {"source": "verified_reference", "reference": supplied["reference"],
                      "mapping_sha256": hashlib.sha256(tier_map.read_bytes()).hexdigest()}
    else:
        labels, provenance = proxy_tiers(retained, root)

    pool = [dict(row, scene_id=scene_for[row["target"]], **labels[row["target"]]) for row in retained]
    by_scene = {}
    for row in pool:
        by_scene.setdefault(row["scene_id"], Counter())[row["tier"]] += 1
    scene_counts = {scene: tuple(counts[k] for k in TIERS) for scene, counts in by_scene.items()}
    if val_scene is None:
        val_scenes, balance = select_val(scene_counts, per_tier)
    else:
        if val_scene not in scene_counts or len(scene_counts) < 2:
            raise ValueError(f"Validation scene is not in the clean pool: {val_scene}")
        val_scenes, balance = {val_scene}, scene_counts[val_scene]
    val = sorted((row for row in pool if row["scene_id"] in val_scenes), key=lambda row: row["target"])
    train = sorted((row for row in pool if row["scene_id"] not in val_scenes), key=lambda row: row["target"])
    assert train and val
    assert len(train) + len(val) + len(excluded) == len(candidates)
    assert tuple(sum(row["tier"] == k for row in val) for k in TIERS) == balance
    result = dict(format_version=1, seed=SEED, split_method="fixed archive test, remove every test-connected scene from the mixed pool, and scene-atomic tier balancing",
                  training_pool="scene-audited retained archive train pool", source_archive=old["source_archive"],
                  parent_manifest_sha256=old["manifest_sha256"], severity_labels=provenance,
                  counts=dict(mixed_train_pool=len(candidates), test_scene_excluded=len(excluded), clean_pool=len(pool),
                              train=len(train), val=len(val), test_by_subset=old["counts"]["test_by_subset"],
                              train_by_tier=dict(Counter(row["tier"] for row in train)), val_by_tier=dict(Counter(row["tier"] for row in val)),
                              train_scenes=len({row["scene_id"] for row in train}), val_scenes=len(val_scenes), test_scenes=len(test_scenes)),
                  train=train, val=val, test=old["test"], excluded_test_scenes=excluded,
                  eligible_scene_tier_counts=scene_counts,
                  scene_membership=dict(sorted(scene_for.items())),
                  verified_overlap={"scope": "Full-resolution translational overlap of the supplied archive images",
                                    "pairs": audit["native_pairs_verified"], "verification": audit["verification"]})
    if val_scene is not None:
        result["split_method"] = "fixed archive test, remove test-connected scenes, and hold out the user-locked validation scene"
        result["locked_validation_scene"] = val_scene
    result["manifest_sha256"] = canonical_sha(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source-manifest", "scene-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--per-tier", type=int, default=30)
    parser.add_argument("--tier-map", type=Path, help="Optional independently verified per-file tier mapping")
    parser.add_argument("--val-scene", help="Hold out one verified clean scene by its full manifest ID")
    args = parser.parse_args()
    if args.per_tier < 1:
        parser.error("--per-tier must be positive")
    old = read_manifest(args.source_manifest)
    audit = json.loads(args.scene_audit.read_text(encoding="utf-8"))
    result = build(old, audit, args.root, args.per_tier, args.tier_map, args.val_scene)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
