"""All-pairs registration for the fixed SateHaze1k RGB package."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


# Four retrieval expansions and an exhaustive fall-through. All phases use the
# same native-resolution verification rule, including the fall-through pairs.
RETRIEVAL = ((0.90, 8, 0.22), (0.70, 13, 0.16), (0.45, 19, 0.12), (0.25, 24, 0.08))
PEAK_FLOOR = 0.0
PEAK_SWEEP = (0.16, 0.10, 0.075, 0.05, 0.035, 0.020, 0.015, 0.010, 0.005, PEAK_FLOOR)
MIN_OVERLAP = 0.20
MIN_LUMA = 0.94
MIN_GRADIENT = 0.65
BATCH = 96


def canonical_sha(data):
    payload = {k: v for k, v in data.items() if k != "manifest_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_manifest(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("manifest_sha256") != canonical_sha(payload):
        raise ValueError(f"Manifest checksum mismatch: {path}")
    return payload


def records_for(payload):
    rows = []
    for split in ("train", "val"):
        rows.extend(dict(row, split=split, archive_partition="official_train") for row in payload[split])
    for tier, records in payload["test"].items():
        rows.extend(dict(row, split="test", tier=tier, archive_partition="official_test") for row in records)
    if len({r["target"] for r in rows}) != len(rows):
        raise ValueError("Repeated GT path in manifest")
    return rows


def load_target(path):
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        gray = np.asarray(rgb.convert("L"), dtype=np.uint8)
        digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).digest()
    return gray, digest


def taper(n, device):
    # Flat centre preserves overlap with shifted crops. Only 10% at each edge
    # is tapered to suppress the discontinuity of the periodic FFT boundary.
    x = torch.linspace(0, 1, n, device=device)
    ramp = torch.minimum(x, 1 - x).div(0.10).clamp(0, 1)
    return 0.5 - 0.5 * torch.cos(math.pi * ramp)


def spectra(images):
    h, w = images.shape[-2:]
    wh, ww = taper(h, images.device), taper(w, images.device)
    return torch.fft.rfft2((images - images.mean((-2, -1), keepdim=True)) * wh[:, None] * ww)


def phase_peaks(freq, left, right, size):
    cross = freq[left] * freq[right].conj()
    cross.div_(cross.abs().clamp_min_(1e-9))
    return torch.fft.irfft2(cross, s=size).flatten(1).max(1)


def feature_scores(low):
    size = 32
    small = F.avg_pool2d(low[:, None], 2).squeeze(1)
    vec = small.flatten(1)
    vec = F.normalize(vec - vec.mean(1, keepdim=True), dim=1)
    n = torch.arange(size, device=low.device) + 0.5
    dct = torch.cos(math.pi / size * torch.arange(8, device=low.device)[:, None] * n)
    dct[0] /= math.sqrt(2)
    ac = (dct @ small @ dct.T).flatten(1)[:, 1:]
    bits = (ac > ac.median(1, keepdim=True).values).to(torch.float32)
    signed = bits * 2 - 1
    return vec @ vec.T, ((63 - signed @ signed.T) * 0.5).round().byte()


def norm_corr(a, b):
    count = a.size
    aa = np.einsum("ij,ij->", a, a, dtype=np.float64) - a.sum(dtype=np.float64)**2 / count
    bb = np.einsum("ij,ij->", b, b, dtype=np.float64) - b.sum(dtype=np.float64)**2 / count
    ab = np.einsum("ij,ij->", a, b, dtype=np.float64) - a.sum(dtype=np.float64) * b.sum(dtype=np.float64) / count
    return float(ab / math.sqrt(aa * bb)) if min(aa, bb) > 1e-8 else 0.0


def verify(images, left, right, phase_peak, location):
    a, b = images[left], images[right]
    h, w = a.shape
    dy, dx = divmod(int(location), w)
    # The periodic peak represents up to four possible integer translations.
    # Verify all aliases over the actual non-wrapping overlap.
    matches = []
    for sy in (dy, dy - h):
        for sx in (dx, dx - w):
            overlap = (h - abs(sy)) * (w - abs(sx)) / (h * w)
            if overlap < MIN_OVERLAP:
                continue
            ca = a[max(sy, 0):h + min(sy, 0), max(sx, 0):w + min(sx, 0)]
            cb = b[max(-sy, 0):h + min(-sy, 0), max(-sx, 0):w + min(-sx, 0)]
            # Cheap luma check at the native displacement. Every surviving
            # pair is then checked over the full native overlap.
            if norm_corr(ca[::8, ::8], cb[::8, ::8]) < 0.80:
                continue
            ca, cb = ca.astype(np.float32), cb.astype(np.float32)
            luma = norm_corr(ca, cb)
            if luma < MIN_LUMA:
                continue
            gradient = min(norm_corr(np.diff(ca, axis=k), np.diff(cb, axis=k)) for k in (0, 1))
            if gradient >= MIN_GRADIENT:
                matches.append((gradient, luma, overlap, sy, sx))
    if matches:
        grad, luma, overlap, sy, sx = max(matches)
        return dict(left=int(left), right=int(right), match="translation", shift=[sy, sx],
                    phase_peak=float(phase_peak), overlap=overlap, luma_cosine=luma, gradient_cosine=grad)
    return None


def components(n, edges):
    parent = list(range(n))

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for edge in edges:
        a, b = root(edge["left"]), root(edge["right"])
        parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for i in range(n):
        groups[root(i)].append(i)
    return list(groups.values())


@torch.inference_mode()
def scan(root, path, cross_only=False):
    started = time.monotonic()
    manifest = read_manifest(path)
    records = records_for(manifest)
    device = torch.device("cuda")
    with ThreadPoolExecutor(8) as pool:
        data = list(pool.map(load_target, (root / row["target"] for row in records)))
    images = np.stack([im for im, _ in data])
    hashes = np.asarray([dg for _, dg in data], dtype="V32")
    size = images.shape[-2:]
    if size != (512, 512):
        raise ValueError(f"Expected 512×512 archived RGB: {size}")
    li, ri = np.triu_indices(len(records), 1)
    if cross_only:
        splits = np.asarray([r["split"] for r in records])
        differs = splits[li] != splits[ri]
        li, ri = li[differs], ri[differs]
    left, right = (torch.as_tensor(x, device=device) for x in (li, ri))
    loaded = torch.as_tensor(images, device=device)
    low = F.adaptive_avg_pool2d(loaded[:, None].float(), (64, 64)).squeeze(1)
    low_freq = spectra(low)
    cosine, hamming = feature_scores(low)
    low_peak = torch.empty(left.shape, dtype=torch.float32, device=device)
    for i in range(0, len(left), 512):
        sl = slice(i, i + 512)
        low_peak[sl] = phase_peaks(low_freq, left[sl], right[sl], (64, 64)).values
    scores = cosine[left, right].cpu().numpy()
    hashes_dist = hamming[left, right].cpu().numpy()
    peaks = low_peak.cpu().numpy()
    exact = hashes[li] == hashes[ri]
    stages = np.full(len(li), len(RETRIEVAL), dtype=np.int8)
    for j, (sim, distance, peak) in reversed(list(enumerate(RETRIEVAL))):
        stages[(scores >= sim) | (hashes_dist <= distance) | (peaks >= peak) | exact] = j
    full_freq = torch.cat([spectra(chunk.float()) for chunk in loaded.split(64)])
    del loaded
    edges, rounds = [], []
    print(f"{len(records)} images, {len(li)} low-resolution pairs on {torch.cuda.get_device_name()}", flush=True)
    for j in range(len(RETRIEVAL) + 1):
        selected = np.flatnonzero(stages == j)
        before = len(edges)
        for block in range(0, len(selected), BATCH):
            idx = selected[block:block + BATCH]
            peak, location = phase_peaks(full_freq, left[idx], right[idx], size)
            peak, location = peak.cpu().numpy(), location.cpu().numpy()
            for v in np.flatnonzero((peak >= PEAK_FLOOR) | exact[idx]):
                p = idx[v]
                a, b = li[p], ri[p]
                if exact[p]:
                    edge = dict(left=int(a), right=int(b), match="identical_rgb", shift=[0, 0],
                                phase_peak=float(peak[v]), overlap=1.0, luma_cosine=1.0, gradient_cosine=1.0)
                else:
                    edge = verify(images, a, b, peak[v], location[v])
                if edge:
                    edge["retrieval_round"] = j + 1
                    edges.append(edge)
        row = dict(round=j + 1, pairs=len(selected), confirmed=len(edges)-before,
                   min_cosine=RETRIEVAL[j][0] if j < len(RETRIEVAL) else None,
                   max_hamming=RETRIEVAL[j][1] if j < len(RETRIEVAL) else None,
                   min_coarse_peak=RETRIEVAL[j][2] if j < len(RETRIEVAL) else None)
        rounds.append(row)
        print(row, flush=True)
    pair_counts = Counter("-".join(sorted((records[e["left"]]["split"], records[e["right"]]["split"]))) for e in edges)
    peak_sensitivity = []
    previous = 0
    for floor in PEAK_SWEEP:
        n = sum(e["match"] == "identical_rgb" or e["phase_peak"] >= floor for e in edges)
        peak_sensitivity.append({"floor": floor, "confirmed_total": n, "new": n - previous})
        previous = n
    return dict(
        device=torch.cuda.get_device_name(), manifest_sha256=manifest["manifest_sha256"], cross_only=cross_only,
        seconds=time.monotonic() - started, image_shape=list(size), records=records, edges=edges,
        clusters=components(len(records), edges), pairs_screened=len(li), native_pairs_verified=sum(r["pairs"] for r in rounds),
        pair_counts=dict(pair_counts), rounds=rounds, peak_sensitivity=peak_sensitivity,
        verification=dict(peak_floor=PEAK_FLOOR, overlap=MIN_OVERLAP, sparse_luma_cosine=0.80, sparse_stride=8, luma_cosine=MIN_LUMA, gradient_cosine=MIN_GRADIENT),
    )


def scene_main(args):
    result = scan(args.sate, args.scene_manifest, cross_only=args.cross_only)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(f"{len(result['edges'])} confirmed in {result['seconds']:.1f} sec. {args.output}", flush=True)
