"""Summarize the fixed Phase 2B sequence and the planned Thick comparisons."""
from pathlib import Path

from scripts.prepare_phase2b_from_last import ARMS, GAMMA, MANIFEST_ID


def duration(seconds):
    hours, rem = divmod(round(seconds), 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def write_report(root, results, assets, atomic_json):
    assert tuple(results) == ARMS
    tiers = ("Thin", "Moderate", "Thick", "Overall")

    def metrics(arm, selection, tier):
        return results[arm]["test"][selection]["metrics"][tier]

    def delta(arm, reference, selection, tier):
        a, b = (metrics(x, selection, tier) for x in (arm, reference))
        return {metric: a[metric] - b[metric] for metric in ("psnr", "ssim")}

    def pair(row, signed=False):
        fmt = "+.4f" if signed else ".4f"
        return f"{row['psnr']:{fmt}} / {row['ssim']:{fmt}}"

    compared = ("E2", "E2_LL_rel", "E2_LL_J", "E0")
    outcome = {
        selection: {
            "Thick_vs_E2": {arm: delta(arm, "E2", selection, "Thick") for arm in ARMS[4:]},
            "dual_gate_comparisons": {
                ref: {tier: delta("E2_LL_H_rel", ref, selection, tier) for tier in tiers}
                for ref in compared
            },
        }
        for selection in ("last", "best")
    }
    lines = [
        "# Phase 2B clean624 Cosine students from epoch-100 teachers", "",
        f"SateHaze1k manifest {MANIFEST_ID} fixes the 624/158/135 split. "
        "The runs use seed 42, 256 crops, 100 epochs and AdamW CosineAnnealingLR "
        "from 2e-4 to 1e-6. RGB-KD and privileged KD use the verified epoch-100 teacher weights. "
        f"The two reliability variants use gamma {GAMMA:.8f} and the privileged variants reuse the frozen H.", "",
    ]
    for selection in ("last", "best"):
        lines += ["## " + ("Last checkpoints at epoch 100" if selection == "last" else "Best checkpoints selected on Val"), ""]
        extra_labels = " | Epoch | Val final-five range" if selection == "best" else ""
        extra_alignment = "|---:|---:" if selection == "best" else ""
        lines += [
            f"| Arm | Thin | Moderate | Thick | Overall | Overall 螖PSNR vs S0 | Overall 螖PSNR vs E2{extra_labels} |",
            f"|---|---:|---:|---:|---:|---:|---:{extra_alignment}|",
        ]
        for arm in ARMS:
            cells = [pair(metrics(arm, selection, tier)) for tier in tiers]
            cells += [f"{delta(arm, ref, selection, 'Overall')['psnr']:+.4f}" for ref in ("S0", "E2")]
            if selection == "best":
                cells += [str(results[arm]["best_epoch"]), f"{results[arm]['last_five_val_range']:.4f}"]
            lines.append("| " + " | ".join([arm, *cells]) + " |")
        lines.append("")

    lines.extend(["## Prespecified comparisons", "",
                  "| Comparison | Last 螖Thick | Last 螖Overall | Best 螖Thick | Best 螖Overall |",
                  "|---|---:|---:|---:|---:|"])
    for arm in ARMS[4:]:
        cells = [pair(delta(arm, "E2", sel, tier), signed=True)
                 for sel in ("last", "best") for tier in ("Thick", "Overall")]
        lines.append("| " + " | ".join([f"{arm} vs E2", *cells]) + " |")
    for ref in compared[1:]:
        cells = [pair(delta("E2_LL_H_rel", ref, sel, tier), signed=True)
                 for sel in ("last", "best") for tier in ("Thick", "Overall")]
        lines.append("| " + " | ".join([f"E2_LL_H_rel vs {ref}", *cells]) + " |")
    for selection, comparison in outcome.items():
        values = comparison["Thick_vs_E2"]
        lowest = min(values, key=lambda arm: values[arm]["psnr"])
        comparison["lowest_thick_psnr_variant_vs_E2"] = lowest
        lines.append("")
        if values[lowest]["psnr"] < 0:
            lines.append(f"For {selection}, {lowest} has the largest observed Thick PSNR loss against E2 "
                         f"({values[lowest]['psnr']:+.4f} dB) among the five tested changes.")
        else:
            lines.append(f"For {selection}, all five variants match or exceed E2 Thick PSNR.")

    total = sum(record["training_wall"]["seconds"] for record in results.values())
    lines += ["", "## Measured training time", "", "| Arm | Training wall |",
              "|---|---:|", *(f"| {arm} | {duration(r['training_wall']['seconds'])} |" for arm, r in results.items()),
              "", f"Serial training time {duration(total)}.", "",
              "Each Test entry averages per-image PSNR and SSIM. The diagnostics describe the measured seed-42 run "
              "on the locked three-tier archive.", ""]
    base = root / "reports/phase2b_clean624_cos_students"
    atomic_json(base.with_suffix(".json"), {
        "manifest_sha256": MANIFEST_ID, "gamma": GAMMA, "frozen_asset_sha256": assets,
        "serial_training_seconds": total, "comparisons": outcome, "arms": results,
    })
    md = base.with_suffix(".md")
    temp = md.with_suffix(".tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(md)
