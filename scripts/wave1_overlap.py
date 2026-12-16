"""Controlled exposure only. Never use the resulting manifest as a clean benchmark."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import random
import shutil

import numpy as np

from scripts.prepare_phase3c2_closure import ROOT, SOURCE, manifest, sha256, atomic_json, read
from scripts.prepare_satehaze1k_clean_split import TIERS, low_pass, read_rgb, canonical_sha
from scripts.prepare_rrshid_clean_cluster_split import enumerate_pairs
from scripts.run_phase4_pivot_truelupi import locked_cache
from scripts.wave1 import RUN, LOCAL, OVERLAP


def locked(path, obj):
    if path.exists():
        assert read(path) == obj, path
    else:
        atomic_json(path, obj)


def prepare():
    clean = manifest("sate")
    cache = LOCAL / "overlap_data"
    original, _, _ = locked_cache()
    added = clean["excluded_test_scenes"]
    paths = sorted(r[k] for r in added for k in ("input", "target"))
    index = RUN / "extra_cache.json"
    hashes = read(index) if index.exists() else {}

    def stage(rel):
        dst = cache / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel in paths:
            src = SOURCE["sate"] / rel
            if not dst.exists():
                shutil.copyfile(src, dst)
            digest = sha256(dst)
            assert digest == (hashes[rel] if hashes else sha256(src))
            return digest
        if not dst.exists():
            dst.hardlink_to(original / rel)
        assert sha256(dst) == sha256(original / rel)

    def classify(r):
        res = read_rgb(cache / r["input"]) - read_rgb(cache / r["target"])
        score = float(np.abs(low_pass(res)).mean())
        tier = TIERS[np.searchsorted(clean["severity_labels"]["cutoffs"], score, side="right")]
        return dict(r, tier=tier, tier_source="pool_low_pass_residual_proxy", tier_score=score)

    with ThreadPoolExecutor(8) as pool:
        locked(index, dict(zip(paths, pool.map(stage, paths))))
        incoming = list(pool.map(classify, added))
        train = clean["train"].copy()
        removed = []
        rng = random.Random(42)
        rng.shuffle(incoming)
        # Replace at the same indices to preserve the other 506 samples' shuffle positions.
        for row in incoming:
            i = min((i for i, old in enumerate(train) if old["tier"] == row["tier"]
                     and old["scene_id"] != row["scene_id"] and old in clean["train"]),
                    key=lambda i: abs(train[i]["tier_score"] - row["tier_score"]))
            removed.append(train[i])
            train[i] = row
        assert Counter(r["tier"] for r in train) == clean["counts"]["train_by_tier"]
        assert len({r["target"] for r in train+clean["val"]}) == 782
        assert len(removed) == len(incoming) == 118
        list(pool.map(stage, [r[k] for r in train+clean["val"] for k in ("input", "target")]))
    doc = dict(seed=42, parent_manifest_sha256=clean["manifest_sha256"],
               protocol="Controlled contamination sensitivity only. Same-tier nearest proxy residual replacement.",
               counts=dict(train=624, val=158, test=135, exposed=118,
                           train_by_tier=clean["counts"]["train_by_tier"],
                           exposed_by_tier=dict(Counter(r["tier"] for r in incoming))),
               removed=removed, inserted=incoming, train=train, val=clean["val"], test=clean["test"])
    doc["manifest_sha256"] = canonical_sha(doc)
    locked(OVERLAP, doc)
    print(doc["counts"], flush=True)
    return cache


def audit():
    results = {}
    for key, path in [
        ("sate", next(ROOT.parent.glob("pphd-phase1-5-*/evidence/full_scene_scan_zero_floor.json"))),
        ("rrshid", ROOT / "runs/hold80_cos20/rrshid_cluster_audit.json"),
    ]:
        source = read(path)
        if key == "sate":
            assert sha256(path) == "802d8da37b00d356b3f471d6ee8bb6e74788e98ff143dde458c294cec3575ae4"
            rows, edges = source["records"], source["edges"]
            labels = [r["split"] for r in rows]
            clusters = manifest(key)["scene_membership"]
        else:
            rows, edges = enumerate_pairs(SOURCE[key]), source["edge_records"]
            labels = [r["official_split"] for r in rows]
            m = manifest(key)
            clusters = {r["target"]: r["cluster"] for s in ("train", "val", "test") for r in m[s]}
        ids = [clusters[r["target"]] for r in rows]
        parent = list(range(len(ids)))

        def root(i):
            while parent[i] != i:
                i = parent[i]
            return i

        pairs = [(e["left"], e["right"]) for e in edges]
        for a, b in pairs:
            parent[root(a)] = root(b)
            assert ids[a] == ids[b]
        assert len(set(map(root, range(len(ids))))) == len(set(ids))
        out = dict(sha256=sha256(path), total_edges=len(edges), clusters=len(set(ids)))
        assert set(labels) == {"train", "val", "test"}, set(labels)
        for split in ("train", "val", "train+val"):
            left = {i for i, s in enumerate(labels) if s in split.split("+")}
            right = {i for i, s in enumerate(labels) if s == "test"}
            links = [(a, b) for i, j in pairs for a, b in ((i, j), (j, i)) if a in left and b in right]
            common = {ids[i] for i in left} & {ids[i] for i in right}
            out[split] = dict(edges=len(links), sizes=[len(left), len(right)],
                              direct=[len(set(col)) for col in zip(*links)] or [0, 0],
                              closure=[sum(ids[i] in common for i in side) for side in (left, right)])
        results[key] = out
        print(key, out, flush=True)
    locked(RUN / "audit.json", results)


if __name__ == "__main__":
    audit()
    prepare()
