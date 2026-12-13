"""Summarize Last and Best metrics over three matched seeds."""
import json
import statistics
from pathlib import Path

from scripts.prepare_phase3a_clean624 import ARMS, ROOT
from scripts.run_phase2b_from_last import atomic_json

SEEDS = (42, 123, 2026)
SELECTIONS = ("last", "best")
TIERS = ("Thin", "Moderate", "Thick", "Overall")
CONTRASTS = (("E2_LL_J", "E1"), ("E2_LL_J", "E2"), ("E1", "E0"), ("E2_LL_J", "E0"))
PAIR_METRICS = ("overall_psnr", "overall_ssim", "thick_psnr")


def describe(values):
    return {"mean": statistics.mean(values), "std": statistics.stdev(values)}


def assess(differences):
    positives = sum(delta > 0 for delta in differences)
    negatives = sum(delta < 0 for delta in differences)
    zeros = len(differences) - positives - negatives
    return dict(positive=positives, negative=negatives, zero=zeros,
                strict_3of3=positives == 3 or negatives == 3)


def write_summary(results, frozen, preflight):
    assert tuple(results) == SEEDS and all(tuple(results[seed]) == ARMS for seed in SEEDS)
    stats, pairs = {}, {}
    lines = [
        "# Phase 3A three paired seeds on the locked clean624 split", "",
        "The five recipes use the same frozen teachers, H, 624/158/135 manifest and 100-epoch Cosine budget. "
        "Seed 42 comes from Phase 2B. Seeds 123 and 2026 are the ten independent new runs. "
        "Mean and sample SD use three seed-level observations with ddof=1. Test metrics average per-image scores. "
        "Paired differences use unrounded scores, evaluated on identical test pairs.", "",
        "The ten new runs used the byte-verified Phase 2B Train/Val read cache.", "",
    ]
    for which in SELECTIONS:
        lines.extend([f"## {which.capitalize()} checkpoint", "",
                      "| Recipe | Thin PSNR / SSIM | Moderate PSNR / SSIM | Thick PSNR / SSIM | Overall PSNR / SSIM |",
                      "|---|---:|---:|---:|---:|"])
        stats[which] = {}
        pairs[which] = {}

        def get(seed, arm, tier, key):
            return results[seed][arm]["test"][which]["metrics"][tier][key]

        for arm in ARMS:
            per_tier = {tier: {key: describe([get(seed, arm, tier, key) for seed in SEEDS])
                               for key in ("psnr", "ssim")} for tier in TIERS}
            stats[which][arm] = per_tier
            cells = []
            for tier in TIERS:
                cells.append(" / ".join(f"{v['mean']:.4f} +/- {v['std']:.4f}" for v in per_tier[tier].values()))
            lines.append("| " + " | ".join([arm, *cells]) + " |")
        lines.extend(["", "| Paired contrast | Seed | Overall delta PSNR | Overall delta SSIM | Thick delta PSNR |",
                      "|---|---:|---:|---:|---:|"])
        for arm, reference in CONTRASTS:
            label = f"{arm} - {reference}"
            diffs = {}
            for seed in SEEDS:
                values = {
                    "overall_psnr": get(seed, arm, "Overall", "psnr") - get(seed, reference, "Overall", "psnr"),
                    "overall_ssim": get(seed, arm, "Overall", "ssim") - get(seed, reference, "Overall", "ssim"),
                    "thick_psnr": get(seed, arm, "Thick", "psnr") - get(seed, reference, "Thick", "psnr"),
                }
                diffs[seed] = values
                cells = " | ".join(f"{values[key]:+.4f}" for key in PAIR_METRICS)
                lines.append(f"| {label} | {seed} | {cells} |")
            pairs[which][label] = {"seeds": diffs, "signs": {
                key: assess([diffs[seed][key] for seed in SEEDS]) for key in PAIR_METRICS
            }}
        lines.extend(["", "| Paired contrast | Overall PSNR + / - / 0 | Overall SSIM + / - / 0 | Thick PSNR + / - / 0 |",
                      "|---|---:|---:|---:|"])
        for label, pair in pairs[which].items():
            signs = [" / ".join(str(pair["signs"][metric][sign]) for sign in ("positive", "negative", "zero"))
                     for metric in PAIR_METRICS]
            lines.append("| " + " | ".join([label, *signs]) + " |")
        lines.append("")

    seconds = sum(results[seed][arm]["training_wall"]["seconds"] for seed in SEEDS[1:] for arm in ARMS)
    lines.extend([f"The ten new runs used {seconds:.3f} seconds of training wall time.", ""])
    base = ROOT / "reports/phase3a_clean624_3seed_summary"
    atomic_json(base.with_suffix(".json"), {
        "seeds": SEEDS, "sample_standard_deviation_ddof": 1, "frozen_asset_sha256": frozen,
        "preflight": preflight, "new_training_wall_seconds": seconds,
        "summaries": stats, "paired": pairs, "runs": results,
    })
    path = base.with_suffix(".md")
    temp = path.with_suffix(".tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(path)
