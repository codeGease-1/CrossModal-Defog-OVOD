"""Write the clean624 Cosine teacher diagnostics and Phase 2B timing estimate."""
import argparse
import json
from pathlib import Path


TEACHERS = ("T_rgb", "T_priv")
TIERS = ("Thin", "Moderate", "Thick", "Overall")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def span(rows):
    values = [row["psnr"] for row in rows]
    return max(values) - min(values)


def clock(seconds):
    hours, remainder = divmod(round(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("evidence", "fixed-report", "configs", "run", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    evidence = args.evidence
    fixed = read_json(args.fixed_report)
    trained = read_json(evidence / "teacher_eval.json")
    diag = read_json(evidence / "subbands.json")
    smoke = read_json(evidence / "student_smoke.json")
    assert smoke["optimizer_steps"] == 1 and smoke["finite_gradients"]
    assert trained["manifest_sha256"] == fixed["manifest_sha256"]
    assert trained["fusion_sha256"] == fixed["teacher_evaluation"]["fusion_sha256"]
    assert not (args.run / "students").exists()
    configs = sorted(args.configs.glob("*.yaml"))
    assert len(configs) == 9
    elapsed = {}
    for stage in ("T_rgb", "T_priv", "teacher_eval", "subband_diag", "student_configs", "student_smoke"):
        prefix, seconds = (evidence / f"{stage}.time").read_text().strip().split("=")
        assert prefix == "wall_seconds"
        elapsed[stage] = float(seconds)

    previous, current = fixed["teacher_evaluation"]["training"], trained["training"]
    old_seconds, new_seconds = (
        {teacher: stats[teacher]["logged_training_wall_seconds"] for teacher in TEACHERS}
        for stats in (previous, current)
    )
    scales = {teacher: new_seconds[teacher] / old_seconds[teacher] for teacher in TEACHERS}
    scales["no_teacher"] = sum(new_seconds.values()) / sum(old_seconds.values())
    arms = fixed["Phase_2B_projection"]["per_arm_seconds"]
    student_seconds = {
        arm: seconds * scales[{"S0": "no_teacher", "E0": "T_rgb"}.get(arm, "T_priv")]
        for arm, seconds in arms.items()
    }

    comparisons = {}
    for teacher in TEACHERS:
        old_test, new_test = (x["test"][teacher] for x in (fixed["teacher_evaluation"], trained))
        comparisons[teacher] = {
            "fixed_val_last_five_span": span(previous[teacher]["last_five_val_psnr"]),
            "cosine_val_last_five_span": span(current[teacher]["last_five_val_psnr"]),
            "fixed_best_minus_last_val": previous[teacher]["best_val_psnr"] - previous[teacher]["last_five_val_psnr"][-1]["psnr"],
            "cosine_best_minus_last_val": current[teacher]["best_minus_last_val_psnr"],
            "fixed_best_minus_last_test": old_test["best"]["Overall"]["psnr"] - old_test["last"]["Overall"]["psnr"],
            "cosine_best_minus_last_test": new_test["best"]["Overall"]["psnr"] - new_test["last"]["Overall"]["psnr"],
            "cosine_best_test_minus_fixed_best_test": new_test["best"]["Overall"]["psnr"] - old_test["best"]["Overall"]["psnr"],
        }

    result = {
        "manifest_sha256": trained["manifest_sha256"], "archive_test_images": 135,
        "teacher_evaluation": trained, "stability_comparisons": comparisons,
        "constant_lr_evaluation": fixed["teacher_evaluation"],
        "stage_wall_seconds": elapsed, "student_smoke": smoke,
        "student_configs": [str(path.resolve()) for path in configs],
        "Phase_2B_projection": {"per_arm_seconds": student_seconds, "serial_seconds": sum(student_seconds.values()),
                                "scales_from_fixed_lr_teacher_clocks": scales, "student_steps_per_epoch": 78},
        **diag,
    }
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, ensure_ascii=False)
        out.write("\n")

    lines = [
        "# Phase 2A-Fix clean624 Cosine teacher diagnostics", "",
        f"Locked SateHaze1k manifest {trained['manifest_sha256']} (624/158/135). "
        f"The frozen 15-epoch H checkpoint was reused byte-for-byte, SHA-256 {trained['fusion_sha256']}. "
        "Each teacher trained for 100 epochs with seed 42 and 256 crops, AdamW with initial LR 2e-4, "
        "and CosineAnnealingLR with T_max=100 and eta_min=1e-6. "
        "Validation used the per-image mean PSNR to select the best checkpoint.", "",
        "## Archived test set", "",
        "| Teacher | Checkpoint | Thin PSNR / SSIM | Moderate PSNR / SSIM | Thick PSNR / SSIM | Overall PSNR / SSIM |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for teacher in TEACHERS:
        for kind in ("best", "last"):
            by_tier = trained["test"][teacher][kind]
            scores = " | ".join(f"{by_tier[tier]['psnr']:.4f} / {by_tier[tier]['ssim']:.5f}" for tier in TIERS)
            lines.append(f"| {teacher} | {kind} | {scores} |")

    lines.extend(["", "## Convergence and checkpoint stability", "",
                  "| Teacher | Best epoch / Val PSNR | Last five Val range, fixed to Cosine (dB) | Best minus Last Val, fixed to Cosine (dB) | Best minus Last Test, fixed to Cosine (dB) | Measured Cosine wall |",
                  "|---|---:|---:|---:|---:|---:|"])
    for teacher, cmp in comparisons.items():
        c = current[teacher]
        lines.append(f"| {teacher} | {c['best_epoch_1_based']} / {c['best_val_psnr']:.4f} | "
                     f"{cmp['fixed_val_last_five_span']:.4f} to {cmp['cosine_val_last_five_span']:.4f} | "
                     f"{cmp['fixed_best_minus_last_val']:+.4f} to {cmp['cosine_best_minus_last_val']:+.4f} | "
                     f"{cmp['fixed_best_minus_last_test']:+.4f} to {cmp['cosine_best_minus_last_test']:+.4f} | {clock(elapsed[teacher])} |")
    lines.extend(["", "| Epoch | Start LR | End LR | T_rgb Val PSNR | T_priv Val PSNR |",
                  "|---:|---:|---:|---:|---:|"])
    for rgb, priv in zip(*(current[t]["last_five_val_psnr"] for t in TEACHERS)):
        assert rgb["learning_rate"] == priv["learning_rate"] and rgb["end_learning_rate"] == priv["end_learning_rate"]
        lines.append(f"| {rgb['epoch']} | {rgb['learning_rate']:.9g} | {rgb['end_learning_rate']:.9g} | "
                     f"{rgb['psnr']:.4f} | {priv['psnr']:.4f} |")
    lines.extend(["", "## LL/HF errors and training-only gamma",
                  (evidence / "subbands.md").read_text(encoding="utf-8").split("\n", 1)[1].replace(
                      "No classification or teacher forward used any test image.",
                      "The subband diagnostic used only the training and validation images."),
                  "## Phase 2B readiness", "",
                  f"The generated E2_LL_H_rel config passed {smoke['optimizer_steps']} real CUDA batch "
                  f"with input shape {smoke['input_shape']} and {smoke['gradients_checked']} finite parameter gradients.",
                  "The smoke created no checkpoints. Nine full student runs are staged.", "",
                  "The estimate scales the Phase 2A fixed-LR per-arm projections by this run's measured "
                  "Cosine-to-fixed teacher loop clocks. S0 uses both teachers, E0 uses T_rgb, and E1/E2 "
                  "and the five controls use T_priv. The estimate covers a single 4090, 100 epochs per arm, "
                  "and 158 per-epoch validation images. It excludes extra seeds and final test evaluation.", "",
                  "| Arm | Estimated wall |", "|---|---:|"])
    for name, seconds in student_seconds.items():
        lines.append(f"| {name} | {clock(seconds)} |")
    lines.extend(["", f"Serial estimate **{clock(sum(student_seconds.values()))}**.", "",
                  "Configurations", "", *(f"- {p.resolve()}" for p in configs), ""])
    lines.extend(["## Acceptance observations", ""])
    for teacher, cmp in comparisons.items():
        lines.extend([
            f"{teacher} finished with a {cmp['cosine_val_last_five_span']:.4f} dB last-five Val PSNR range. "
            f"Its archived Test PSNR at Last minus Best was {-cmp['cosine_best_minus_last_test']:+.4f} dB. "
            f"Cosine Best minus fixed-LR Best on the archived Test was {cmp['cosine_best_test_minus_fixed_best_test']:+.4f} dB.",
            "",
        ])
    if fixed.get("T_rgb_recovery"):
        lines.extend(["The fixed-LR RGB reference resumed after epoch 32.", ""])
    lines.extend(["The nine Cosine configurations retain the specified validation-selected teacher checkpoints.", ""])
    with args.output.with_suffix(".md").open("x", encoding="utf-8") as out:
        out.write("\n".join(lines))


if __name__ == "__main__":
    main()
