"""Compare clear targets from the two already evaluated seed-42 splits."""
import argparse
import hashlib
import itertools
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 32
N = np.arange(SIZE) + 0.5
DCT = np.cos(np.pi / SIZE * np.arange(8)[:, None] * N[None, :])
DCT[0] /= math.sqrt(2)


def describe(root, records):
    features, bits, hashes = [], [], []
    for record in records:
        with Image.open(root / record["target"]) as image:
            rgb = image.convert("RGB")
            hashes.append(hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest())
            thumb = np.asarray(rgb.convert("L").resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.float32)
        low = (DCT @ thumb @ DCT.T).ravel()[1:]
        bits.append(low > np.median(low))
        flat = (thumb - thumb.mean()).ravel()
        features.append(flat / max(np.linalg.norm(flat), 1e-12))
    return np.stack(features), np.stack(bits), np.asarray(hashes)


@lru_cache(maxsize=96)
def phase_input(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float64) / 255
    window = np.outer(np.hanning(gray.shape[0]), np.hanning(gray.shape[1]))
    return gray, np.fft.rfft2((gray - gray.mean()) * window)


def verify_translation(left, right):
    a, fa = phase_input(left)
    b, fb = phase_input(right)
    if a.shape != b.shape:
        return None
    cross = fa * fb.conj()
    corr = np.fft.irfft2(cross / np.maximum(abs(cross), 1e-12), s=a.shape, axes=(0, 1))
    y, x = (int(v) for v in np.unravel_index(corr.argmax(), corr.shape))
    peak = float(corr[y, x])
    h, w = a.shape
    dy = y if y <= h // 2 else y - h
    dx = x if x <= w // 2 else x - w
    a_cut = a[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]
    b_cut = b[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    overlap = a_cut.size / a.size
    if overlap < 0.80 or peak < 0.30:
        return None
    score = float(np.corrcoef(a_cut.ravel(), b_cut.ravel())[0, 1])
    if score >= 0.95:
        return dy, dx, overlap, peak, score
    return None


def groups(payload, dataset):
    rows = {}
    for split in ("train", "val", "test"):
        records = payload[split]
        if isinstance(records, dict):
            rows[split] = [dict(row, tier=tier) for tier, items in records.items() for row in items]
        else:
            rows[split] = [dict(row, tier=row.get("tier", "Mixed (unlabelled)" if dataset == "SateHaze1k" else "RICE1")) for row in records]
    return rows


def audit(root, manifest, dataset):
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    recorded = payload.pop("manifest_sha256")
    calculated = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if recorded != calculated:
        raise ValueError(f"manifest checksum mismatch: {manifest}")
    rows = groups(payload, dataset)
    data = {key: describe(root, records) for key, records in rows.items()}
    result = [f"## {dataset}", "", f"Manifest: {recorded}. Counts: " + ", ".join(f"{k}={len(v)}" for k, v in rows.items()) + ".", ""]
    exact_members = set()
    registered_members = set()
    for left, right in itertools.combinations(rows, 2):
        features_l, bits_l, hashes_l = data[left]
        features_r, bits_r, hashes_r = data[right]
        cosine = np.clip(features_l @ features_r.T, -1, 1)
        hamming = (bits_l[:, None] != bits_r[None, :]).sum(-1)
        exact = hashes_l[:, None] == hashes_r[None, :]
        same_name = np.asarray([r["name"] for r in rows[left]])[:, None] == np.asarray([r["name"] for r in rows[right]])[None, :]
        candidates = (cosine >= 0.95) & (hamming <= 8) & ~exact
        pairs = sorted(zip(*np.where(exact)), key=lambda pair: (rows[left][pair[0]]["target"], rows[right][pair[1]]["target"]))
        for i, j in pairs:
            exact_members.update(((left, i), (right, j)))
        result.extend([
            f"### {left} vs {right}", "",
            f"{cosine.size} pairs. Exact RGB duplicates: **{len(pairs)}** involving **{exact.any(1).sum()} {left}** and **{exact.any(0).sum()} {right}** entries. Same stem: **{same_name.sum()}** pairs ({(same_name & exact).sum()} exact). Non-identical candidates with cosine ≥ 0.95 and Hamming ≤ 8: **{candidates.sum()}**.",
            "",
        ])
        if pairs:
            result.extend(["<details><summary>All exact duplicate target pairs</summary>", ""])
            result.extend(f"- {rows[left][i]['target']} ↔ {rows[right][j]['target']}" for i, j in pairs)
            result.extend(["", "</details>", ""])
        result.extend(["| Left GT (haze tier) | Right GT (haze tier) | Cosine | pHash Hamming / 63 | Exact RGB |", "|---|---|---:|---:|---|"])
        order = np.lexsort((hamming.ravel(), -cosine.ravel(), -exact.ravel().astype(np.int8)))
        registered = []
        for index in order[:20]:
            i, j = np.unravel_index(index, cosine.shape)
            a, b = rows[left][i], rows[right][j]
            result.append(f"| {a['target']} ({a['tier']}) | {b['target']} ({b['tier']}) | {cosine[i,j]:.6f} | {hamming[i,j]} | {'yes' if exact[i,j] else ''} |")
            alignment = verify_translation(root / a["target"], root / b["target"])
            if alignment is not None:
                dy, dx, overlap, peak, score = alignment
                registered_members.update(((left, i), (right, j)))
                registered.append((i, j, f"| {a['target']} | {b['target']} | ({dy}, {dx}) | {overlap:.3f} | {peak:.3f} | {score:.6f} |"))
        result.append("")
        result.append(f"Registered matches in the top-20 shortlist: **{len(registered)} pairs** involving **{len({i for i, _, _ in registered})} {left}** and **{len({j for _, j, _ in registered})} {right}** entries.")
        result.append("")
        if registered:
            result.extend(["| Left GT | Right GT | Shift (y, x) in pixels | Overlap | Phase peak | Aligned cosine |", "|---|---|---:|---:|---:|---:|"])
            result.extend(line for _, _, line in registered)
            result.append("")
    result.extend([
        f"Unique split entries with an exact duplicate across a split: **{len(exact_members)}**.",
        f"Unique split entries across registered top-20 pairs: **{len(registered_members)}**. Counts are lower bounds for the full collection.", "",
    ])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sate", type=Path, required=True)
    parser.add_argument("--rice", type=Path)
    parser.add_argument("--scene-manifest", type=Path, help="Run the exhaustive 4090 SateHaze1k scene audit")
    parser.add_argument("--cross-only", action="store_true", help="With --scene-manifest, check only cross-split pairs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.scene_manifest is not None:
        from scripts.satehaze1k_scene_scan import scene_main

        scene_main(args)
        return
    if args.rice is None or args.cross_only:
        parser.error("provide --rice for the original audit, or --scene-manifest for SateHaze1k only")
    report = [
        "# Phase 1 scene-overlap audit", "",
        "Both original split scripts shuffle image pairs. No source-scene or geographic grouping key is present. SateHaze1k train and validation have mixed and unlabelled haze severity. The tracked RICE1 manifest records filenames, paired paths and split membership.", "",
        "Read only clear targets from the existing train, validation and historically evaluated test splits. Used SHA-256 of decoded RGB with dimensions, 32×32 mean-centred grayscale cosine and 63 AC-coefficient DCT pHash bits. Top 20 per split pair, sorted by exact match, cosine and Hamming distance.", "",
        "Exact matches confirm shared clear targets. A second pass registers each top-20 pair with full-resolution grayscale phase correlation and requires at least 80% overlap, phase peak ≥ 0.30 and aligned mean-centred cosine ≥ 0.95. This verifies shared image content past simple file duplication. Whole-tile retrieval and top-20 registration cannot rule out additional overlap, especially displaced, adjacent or disjoint crops.", "",
    ]
    report += audit(args.sate, args.sate / "split_manifest_seed42.json", "SateHaze1k")
    report += audit(args.rice, args.rice / "rice1_split_manifest_seed42.json", "RICE1")
    with args.output.open("x", encoding="utf-8") as output:
        output.write("\n".join(report))


if __name__ == "__main__":
    main()
