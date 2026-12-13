"""Audit frozen teacher subband errors on the original train and validation splits."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pphd.data import RICE, SateHaze1k
from pphd.losses.distill import _dwt_bands
from pphd.models import JointThreePriorFusion, PrivilegedTeacher, RGBTeacher
from scripts.evaluate_rice1_zero_tuning import load_teacher, sha256_file

BUCKETS = ("0–20%", "20–40%", "40–60%", "60–80%", "80–100%")
METRICS = tuple(f"{teacher}_{band}_{loss}" for teacher in ("priv", "rgb") for band in ("LL", "HF") for loss in ("L1", "MSE"))


def sources(project, dataset):
    runs = project / "runs"
    if dataset == "SateHaze1k":
        return (
            runs / "gate2_students_v2/calibration/fusion_calibrated.pt",
            runs / "gate1_tpriv_v3/checkpoints/best.pt",
            runs / "gate1_teachers/checkpoints/T_rgb/best.pt",
        )
    rice = runs / "rice1_zero_tuning"
    return (
        rice / "calibration/fusion_calibrated.pt",
        rice / "teachers/T_priv_v3/checkpoints/T_priv/best.pt",
        rice / "teachers/T_rgb/checkpoints/T_rgb/best.pt",
    )


def distributions(residual):
    median, p75, p90 = map(float, np.percentile(np.concatenate(residual), [50, 75, 90], overwrite_input=True))
    return {"pixels": sum(x.size for x in residual), "median": median, "p75": p75, "p90": p90, "gamma_ln2_over_median": math.log(2) / median if median else None}


def errors(predicted, reference):
    ll = predicted[0] - reference[0]
    hf = torch.cat([a - b for a, b in zip(predicted[1:], reference[1:])], dim=1)
    return torch.stack([part.mean(dim=1) for part in (ll.abs(), ll.square(), hf.abs(), hf.square())], dim=1)


@torch.inference_mode()
def evaluate(dataset, root, project, batch_size, manifest=None, checkpoints=None):
    device = torch.device("cuda")
    fusion_file, priv_file, rgb_file = checkpoints or sources(project, dataset)
    fusion = JointThreePriorFusion(window_size=15, guided_radius=15, guided_eps=0.01, use_rgb_context=True).to(device)
    weights = torch.load(fusion_file, map_location=device, weights_only=False)
    fusion.load_state_dict(weights.get("fusion", weights))
    fusion.eval()
    priv = load_teacher(PrivilegedTeacher, priv_file, device)
    rgb_teacher = load_teacher(RGBTeacher, rgb_file, device)
    rice = dataset == "RICE1"
    manifest = manifest or root / ("rice1_split_manifest_seed42.json" if rice else "split_manifest_seed42.json")
    dataset_class = RICE if rice else SateHaze1k
    result = {"assets_sha256": {str(path): sha256_file(path) for path in (manifest, fusion_file, priv_file, rgb_file)}, "splits": {}}
    train_severity = []
    for split in ("train", "val"):
        started = time.perf_counter()
        data = dataset_class(root, split=split, crop_size=None, augment=False, clear_fraction=0, split_manifest=manifest)
        loader = DataLoader(data, batch_size=batch_size, num_workers=4, pin_memory=True)
        summary = {}
        residual = []
        for batch in loader:
            x, y = [batch[key].to(device, non_blocking=True) for key in ("input", "target")]
            reference = _dwt_bands(y)
            h = fusion(x)
            priv_bands = _dwt_bands(priv(x, h))
            residual.append((priv_bands[0] - reference[0]).abs().mean(dim=1).cpu().numpy().ravel())
            if not rice:
                # Same low-pass residual family as the repository's training-only proxy.
                delta = F.avg_pool2d(x - y, 15, stride=1, padding=7, count_include_pad=False)
                severity = delta.abs().mean(dim=(1, 2, 3)).cpu().numpy()
            if split == "train":
                if not rice:
                    train_severity.extend(severity)
                continue
            rgb_bands = _dwt_bands(rgb_teacher(x))
            vals = torch.cat((errors(priv_bands, reference), errors(rgb_bands, reference)), dim=1).flatten(2)
            h_ll = F.interpolate(h, size=reference[0].shape[-2:], mode="bilinear", align_corners=False)
            indices = torch.argsort(h_ll.flatten(1), dim=1, stable=True)
            ranked = vals.gather(2, indices[:, None].expand(-1, vals.shape[1], -1))
            bins = torch.tensor_split(ranked, 5, dim=2)
            sums = torch.stack([part.sum(dim=2, dtype=torch.float64) for part in bins], dim=1).cpu().numpy()
            counts = np.array([part.shape[2] for part in bins])
            for index in range(x.shape[0]):
                labels = ["Overall"]
                if not rice:
                    labels.append(("Low proxy", "Middle proxy", "High proxy")[int(np.searchsorted(cutoffs, severity[index], side="right"))])
                for label in labels:
                    row = summary.setdefault(label, {"total": np.zeros((5, len(METRICS))), "pixels": np.zeros(5, dtype=np.int64), "images": 0})
                    row["images"] += 1
                    row["pixels"] += counts
                    row["total"] += sums[index]
        result["splits"][split] = {"images": len(data), "e_LL": distributions(residual), "wall_seconds": time.perf_counter() - started}
        if split == "train" and not rice:
            cutoffs = np.percentile(train_severity, [100 / 3, 200 / 3])
            result["sate_val_severity_proxy_cutoffs"] = cutoffs.tolist()
        if split == "val":
            result["val_H_buckets"] = {
                label: {"images": row["images"], "buckets": {
                    bucket: {"pixels": int(count), **dict(zip(METRICS, values / count))}
                    for bucket, values, count in zip(BUCKETS, row["total"], row["pixels"])
                }} for label, row in summary.items()
            }
        print(dataset, split, result["splits"][split], flush=True)
    result["recommended_gamma"] = result["splits"]["train"]["e_LL"]["gamma_ln2_over_median"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("sate", "project", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--rice", type=Path, help="Also diagnose the historical RICE1 training and validation splits")
    parser.add_argument("--sate-manifest", type=Path, help="Explicit SateHaze1k manifest")
    parser.add_argument("--sate-checkpoints", type=Path, nargs=3, metavar=("H", "T_PRIV", "T_RGB"),
                        help="Explicit SateHaze1k frozen H, privileged and RGB checkpoints")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.sate_manifest is not None:
        args.sate_manifest = args.sate_manifest.resolve(strict=True)
    result = {
        "device": torch.cuda.get_device_name(),
        "protocol": "Frozen eval-mode teachers and fusion, FP32, full frames, no augmentation or clean identity sampling. Rank H within each image on the Haar LL grid, split into equal-count quintiles with stable raster-order ties, and pool per-position errors across validation images. HF MSE averages squared coefficients across all three detail bands and channels. Calibration e_LL is RGB mean absolute error at one LL position. Gamma is calibrated on train only.",
        "datasets": {
            "SateHaze1k": evaluate("SateHaze1k", args.sate, args.project, args.batch_size,
                                 manifest=args.sate_manifest, checkpoints=args.sate_checkpoints),
        },
    }
    if args.rice is not None:
        result["datasets"]["RICE1"] = evaluate("RICE1", args.rice, args.project, args.batch_size)
    if args.sate_manifest is not None:
        split = json.loads(args.sate_manifest.read_text(encoding="utf-8"))
        for key in ("train", "val"):
            if result["datasets"]["SateHaze1k"]["splits"][key]["images"] != split["counts"][key]:
                raise ValueError(f"SateHaze1k {key} loader did not match the explicit manifest")
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, ensure_ascii=False)
        out.write("\n")
    lines = ["# Phase 1 frozen teacher diagnosis", "", result["device"] + ". " + result["protocol"], "",
             "SateHaze1k validation carries no official Thin/Moderate/Thick label. Low/Middle/High proxy groups use the aligned-pair low-pass input–GT L1 with train-only tercile cutoffs. No classification or teacher forward used any test image.", "",
             "| Dataset | Split | Images | LL positions | Median | P75 | P90 | γ from train |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for dataset, entry in result["datasets"].items():
        for split, split_row in entry["splits"].items():
            e = split_row["e_LL"]
            gamma = f"{entry['recommended_gamma']:.6f}" if split == "train" else "—"
            lines.append(f"| {dataset} | {split} | {split_row['images']} | {e['pixels']} | {e['median']:.8f} | {e['p75']:.8f} | {e['p90']:.8f} | {gamma} |")
    for dataset, entry in result["datasets"].items():
        for label, row in entry["val_H_buckets"].items():
            lines.extend(["", f"## {dataset} — {label} ({row['images']} images)", "",
                          "| H rank | LL positions | T_priv LL L1 / MSE | T_rgb LL L1 / MSE | T_priv HF L1 / MSE | T_rgb HF L1 / MSE |",
                          "|---|---:|---:|---:|---:|---:|"])
            for bucket, vals in row["buckets"].items():
                cells = [f"{vals[teacher + '_' + band + '_L1']:.7f} / {vals[teacher + '_' + band + '_MSE']:.7f}" for band in ("LL", "HF") for teacher in ("priv", "rgb")]
                lines.append(f"| {bucket} | {vals['pixels']} | " + " | ".join(cells) + " |")
    with args.output.with_suffix(".md").open("x", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
