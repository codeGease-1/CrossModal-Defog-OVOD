import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from pphd.data.satehaze1k import SateHaze1k


def canonical_hash(payload):
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(body).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    source_path = Path(args.manifest)
    if not source_path.is_absolute():
        source_path = root / source_path
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source_hash = source.get("manifest_sha256")
    dataset = SateHaze1k(root, split="train", subsets="all", crop_size=None, augment=False, clear_fraction=0.0, split_manifest=source_path)
    scores = []
    with torch.inference_mode():
        for input_path, target_path, _, name in dataset.samples:
            rgb = dataset._read_rgb(input_path).unsqueeze(0)
            target = dataset._read_rgb(target_path).unsqueeze(0)
            input_low = F.avg_pool2d(rgb, 15, stride=1, padding=7, count_include_pad=False)
            target_low = F.avg_pool2d(target, 15, stride=1, padding=7, count_include_pad=False)
            score = float((input_low - target_low).abs().mean().item())
            scores.append((score, name))
    scores.sort(key=lambda item: (item[0], item[1]))
    selected_count = math.floor(len(scores) * 2 / 3)
    selected_names = {name for _, name in scores[:selected_count]}
    source_train = {record["name"]: record for record in source["train"]}
    train_records = []
    for score, name in scores[:selected_count]:
        record = dict(source_train[name])
        record["train_low_frequency_residual_mean"] = score
        train_records.append(record)
    payload = {key: value for key, value in source.items() if key != "manifest_sha256"}
    payload["training_pool"] = "mixed_severity_lower_two_thirds_proxy"
    payload["split_method"] = "seed42_source_train_sorted_by_pair_low_frequency_residual_mean_then_lower_two_thirds"
    payload["counts"] = dict(source["counts"])
    payload["counts"]["train"] = len(train_records)
    payload["train"] = train_records
    payload["proxy_grouping"] = {
        "source_manifest": str(source_path),
        "source_manifest_sha256": source_hash,
        "score": "mean(abs(AvgPool15(input)-AvgPool15(target))) over each aligned training pair",
        "selected_training_pairs": len(train_records),
        "excluded_training_pairs": len(scores) - len(train_records),
        "selected_score_max": scores[selected_count - 1][0],
        "excluded_score_min": scores[selected_count][0],
        "excluded_names": [name for _, name in scores[selected_count:]],
        "interpretation": "training-only low-residual proxy, not official Thin/Moderate labels",
    }
    payload["manifest_sha256"] = canonical_hash(payload)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "train": len(train_records), "val": len(payload["val"]), "selected_score_max": payload["proxy_grouping"]["selected_score_max"], "excluded_score_min": payload["proxy_grouping"]["excluded_score_min"], "sha256": payload["manifest_sha256"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
