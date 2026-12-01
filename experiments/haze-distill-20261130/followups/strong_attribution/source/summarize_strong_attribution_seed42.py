from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
PERSISTENT_ROOT = Path("/root/gpufree-share")
EXPERIMENT_ROOT = PERSISTENT_ROOT / "experiments/haze-distill-strong-attribution-seed42"
ATTEMPT = EXPERIMENT_ROOT / "attempt_02"
REPORT_PATH = ATTEMPT / "comparison_report.json"
CONFIG_PATH = REPO / "scripts/haze_distill/config_strong_attribution_seed42.json"
SOURCE_PATHS = (
    REPO / "scripts/haze_distill/run_strong_attribution_seed42.py",
    CONFIG_PATH,
    Path(__file__).resolve(),
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def subset_value(summary, subset: str, metric: str) -> float:
    values = summary["development"][subset]
    return float(values.get("group_" + metric, values[metric]))


def comparison_row(group: str, checkpoint: str, summary, complete) -> dict:
    macro = summary["development"]["subset_macro"]
    clear = summary["development_clear_input"]["subset_macro"]
    region = summary["development_region"]["subset_macro"]
    selected_step = 8000 if checkpoint == "step_8000" else complete.get("best_step", summary["step"])
    row = {
        "group": group,
        "checkpoint": checkpoint,
        "step": selected_step,
        "macro_psnr_db": float(macro["group_psnr"]),
        "macro_ssim": float(macro["group_ssim"]),
        "macro_restoration_mae": float(macro["group_mae"]),
        "clear_input_mae": float(clear["group_mae"]),
        "high_H_region_mse": float(region["high_h_mse"]),
        "low_H_region_mse": float(region["low_h_mse"]),
        "training_seconds": float(complete.get("seconds", 0.0)),
        "peak_gpu_gib": float(complete.get("peak_memory_bytes", 0)) / 1024**3,
    }
    for label, subset in (("G", "RSHaze_G"), ("L", "RSHaze_L"), ("S", "RSHaze_S")):
        row[f"{label}_psnr_db"] = subset_value(summary, subset, "psnr")
        row[f"{label}_ssim"] = subset_value(summary, subset, "ssim")
    return row


def build_comparison_rows(report: dict, config: dict) -> list[dict]:
    rows = []
    metrics = report["metrics"]
    a_complete = load_json(Path(config["existing_a_complete"]))
    rows.append(comparison_row("A_residual", "step_8000", metrics["A_residual"], a_complete))
    for group in ("T_rgb_strong", "T_priv_strong", "D_priv_strong"):
        item = metrics[group]
        rows.append(comparison_row(group, "best", item["best"], item["complete"]))
    for group in ("D_rgb_strong", "D_rgb_hweight"):
        item = metrics[group]
        rows.append(comparison_row(group, "best", item["best"], item["complete"]))
        rows.append(comparison_row(group, "step_8000", item["last"], item["complete"]))
    return rows


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_weight_statistics() -> dict:
    selected_steps = {1, 100, 1000, 3000, 5000, 7000, 8000}
    output = {
        "feature_weight_formula": "w=(1+H)/mean_xy(1+H), alpha=1",
        "clear_identity_auxiliary_weight": 0,
        "quantile_order": ["q05", "q25", "q50", "q75", "q95"],
        "groups": {},
    }
    for group in ("D_rgb_strong", "D_rgb_hweight"):
        path = ATTEMPT / "groups" / group / "loss_trace.jsonl"
        selected = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                if item["step"] not in selected_steps:
                    continue
                selected[item["step"]] = {
                    "feature_weight_quantiles": item.get("feature_weight_quantiles_q05_q25_q50_q75_q95"),
                    "H_range": item.get("H_range"),
                    "clear_count": item.get("clear_count"),
                    "reliable_pixel_fraction": item.get("reliable_pixel_fraction"),
                }
        output["groups"][group] = selected
    return output


def curve_row(group: str, entry: dict) -> dict:
    return {
        "group": group,
        "step": int(entry["step"]),
        "macro_psnr_db": float(entry["development"]["subset_macro"]["group_psnr"]),
        "macro_ssim": float(entry["development"]["subset_macro"]["group_ssim"]),
        "clear_input_mae": float(entry["development_clear_input"]["subset_macro"]["group_mae"]),
        "high_H_region_mse": float(entry["development_region"]["subset_macro"]["high_h_mse"]),
        "low_H_region_mse": float(entry["development_region"]["subset_macro"]["low_h_mse"]),
    }


def build_development_curves(report: dict) -> list[dict]:
    rows = []
    current_groups = ("D_rgb_strong", "D_rgb_hweight")
    old_root = PERSISTENT_ROOT / "experiments/haze-distill-strong-teacher-seed42"
    for group in ("T_rgb_strong", "T_priv_strong", "D_priv_strong", *current_groups):
        group_root = ATTEMPT / "groups" / group if group in current_groups else old_root / "groups" / group
        history = load_json(group_root / "evaluation_history.json")
        rows.extend(curve_row(group, entry) for entry in history)
    rows.append(curve_row("A_residual", {
        "step": 8000,
        **report["metrics"]["A_residual"],
    }))
    return sorted(rows, key=lambda row: (row["group"], row["step"]))


def build_deltas(report: dict) -> dict:
    metrics = report["metrics"]

    def one_summary(group: str, checkpoint: str):
        value = metrics[group]
        return value if group == "A_residual" else value[checkpoint]

    output = {"D_rgb_hweight_minus_D_rgb_strong": {}}
    for checkpoint in ("best", "last"):
        uniform = one_summary("D_rgb_strong", checkpoint)
        hweighted = one_summary("D_rgb_hweight", checkpoint)
        delta = {
            "macro_psnr_db": hweighted["development"]["subset_macro"]["group_psnr"] - uniform["development"]["subset_macro"]["group_psnr"],
            "macro_ssim": hweighted["development"]["subset_macro"]["group_ssim"] - uniform["development"]["subset_macro"]["group_ssim"],
            "clear_input_mae": hweighted["development_clear_input"]["subset_macro"]["group_mae"] - uniform["development_clear_input"]["subset_macro"]["group_mae"],
            "high_H_region_mse": hweighted["development_region"]["subset_macro"]["high_h_mse"] - uniform["development_region"]["subset_macro"]["high_h_mse"],
            "low_H_region_mse": hweighted["development_region"]["subset_macro"]["low_h_mse"] - uniform["development_region"]["subset_macro"]["low_h_mse"],
            "subsets": {},
        }
        for label, subset in (("G", "RSHaze_G"), ("L", "RSHaze_L"), ("S", "RSHaze_S")):
            delta["subsets"][label] = {
                "psnr_db": subset_value(hweighted, subset, "psnr") - subset_value(uniform, subset, "psnr"),
                "ssim": subset_value(hweighted, subset, "ssim") - subset_value(uniform, subset, "ssim"),
            }
        output["D_rgb_hweight_minus_D_rgb_strong"][checkpoint] = delta

    output["D_priv_strong_minus_D_rgb_strong_best_db"] = (
        metrics["D_priv_strong"]["best"]["development"]["subset_macro"]["group_psnr"]
        - metrics["D_rgb_strong"]["best"]["development"]["subset_macro"]["group_psnr"]
    )
    output["D_priv_strong_minus_D_rgb_hweight_best_db"] = (
        metrics["D_priv_strong"]["best"]["development"]["subset_macro"]["group_psnr"]
        - metrics["D_rgb_hweight"]["best"]["development"]["subset_macro"]["group_psnr"]
    )
    output["D_priv_strong_minus_D_rgb_strong_best_by_subset_db"] = {
        label: subset_value(metrics["D_priv_strong"]["best"], subset, "psnr")
        - subset_value(metrics["D_rgb_strong"]["best"], subset, "psnr")
        for label, subset in (("G", "RSHaze_G"), ("L", "RSHaze_L"), ("S", "RSHaze_S"))
    }
    output["D_priv_strong_minus_D_rgb_strong_high_H_mse"] = (
        metrics["D_priv_strong"]["best"]["development_region"]["subset_macro"]["high_h_mse"]
        - metrics["D_rgb_strong"]["best"]["development_region"]["subset_macro"]["high_h_mse"]
    )
    output["T_priv_strong_minus_T_rgb_strong_best_db"] = (
        metrics["T_priv_strong"]["best"]["development"]["subset_macro"]["group_psnr"]
        - metrics["T_rgb_strong"]["best"]["development"]["subset_macro"]["group_psnr"]
    )
    output["T_priv_strong_minus_T_rgb_strong_best_by_subset_db"] = {
        label: subset_value(metrics["T_priv_strong"]["best"], subset, "psnr")
        - subset_value(metrics["T_rgb_strong"]["best"], subset, "psnr")
        for label, subset in (("G", "RSHaze_G"), ("L", "RSHaze_L"), ("S", "RSHaze_S"))
    }
    output["D_rgb_strong_minus_A_best_db"] = (
        metrics["D_rgb_strong"]["best"]["development"]["subset_macro"]["group_psnr"]
        - metrics["A_residual"]["development"]["subset_macro"]["group_psnr"]
    )
    output["D_rgb_hweight_minus_A_best_db"] = (
        metrics["D_rgb_hweight"]["best"]["development"]["subset_macro"]["group_psnr"]
        - metrics["A_residual"]["development"]["subset_macro"]["group_psnr"]
    )
    return output


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def write_summary(report: dict, rows: list[dict], deltas: dict) -> None:
    main_rows = []
    subset_rows = []
    for row in rows:
        if row["checkpoint"] not in ("best", "step_8000") and row["group"] in ("D_rgb_strong", "D_rgb_hweight"):
            continue
        main_rows.append([
            row["group"],
            row["checkpoint"],
            f'{row["macro_psnr_db"]:.4f}',
            f'{row["macro_ssim"]:.5f}',
            f'{row["clear_input_mae"]:.5f}',
            f'{row["high_H_region_mse"]:.6f}',
            f'{row["low_H_region_mse"]:.6f}',
            f'{row["training_seconds"] / 60:.1f}',
            f'{row["peak_gpu_gib"]:.2f}',
        ])
        subset_rows.append([
            row["group"],
            row["checkpoint"],
            f'{row["G_psnr_db"]:.4f} / {row["G_ssim"]:.5f}',
            f'{row["L_psnr_db"]:.4f} / {row["L_ssim"]:.5f}',
            f'{row["S_psnr_db"]:.4f} / {row["S_ssim"]:.5f}',
        ])

    best = deltas["D_rgb_hweight_minus_D_rgb_strong"]["best"]
    last = deltas["D_rgb_hweight_minus_D_rgb_strong"]["last"]
    config = load_json(CONFIG_PATH)
    lines = [
        "# Strong-teacher H attribution, seed 42",
        "",
        "The experiment used the 6088-pair training and 983-pair development groups. The previously exposed 989-pair test group was not read.",
        "",
        "## Best-checkpoint comparison",
        "",
        *markdown_table(
            ["Group", "Checkpoint", "Macro PSNR", "Macro SSIM", "Clear MAE", "High-H MSE", "Low-H MSE", "Train min", "Peak GiB"],
            main_rows,
        ),
        "",
        "## G/L/S development results",
        "",
        *markdown_table(["Group", "Checkpoint", "G PSNR / SSIM", "L PSNR / SSIM", "S PSNR / SSIM"], subset_rows),
        "",
        "## H-weighting attribution",
        "",
        f"- Best checkpoint H-weighted minus uniform macro PSNR was {best['macro_psnr_db']:+.4f} dB and macro SSIM was {best['macro_ssim']:+.6f}.",
        f"- Step 8000 H-weighted minus uniform macro PSNR was {last['macro_psnr_db']:+.4f} dB and macro SSIM was {last['macro_ssim']:+.6f}.",
        f"- Best-checkpoint G/L/S PSNR changes were {best['subsets']['G']['psnr_db']:+.4f} / {best['subsets']['L']['psnr_db']:+.4f} / {best['subsets']['S']['psnr_db']:+.4f} dB.",
        f"- Clear-input MAE changed by {best['clear_input_mae']:+.6f}. High-H region MSE changed by {best['high_H_region_mse']:+.6f} and low-H region MSE changed by {best['low_H_region_mse']:+.6f}.",
        f"- D_priv_strong minus D_rgb_strong was {deltas['D_priv_strong_minus_D_rgb_strong_best_db']:+.4f} dB, with G/L/S changes of {deltas['D_priv_strong_minus_D_rgb_strong_best_by_subset_db']['G']:+.4f} / {deltas['D_priv_strong_minus_D_rgb_strong_best_by_subset_db']['L']:+.4f} / {deltas['D_priv_strong_minus_D_rgb_strong_best_by_subset_db']['S']:+.4f} dB and high-H MSE change {deltas['D_priv_strong_minus_D_rgb_strong_high_H_mse']:+.6f}.",
        f"- T_priv_strong minus T_rgb_strong was {deltas['T_priv_strong_minus_T_rgb_strong_best_db']:+.4f} dB, with G/L/S changes of {deltas['T_priv_strong_minus_T_rgb_strong_best_by_subset_db']['G']:+.4f} / {deltas['T_priv_strong_minus_T_rgb_strong_best_by_subset_db']['L']:+.4f} / {deltas['T_priv_strong_minus_T_rgb_strong_best_by_subset_db']['S']:+.4f} dB.",
        "",
        "Both attribution groups used the same frozen RGB-only T_rgb_strong teacher, base-24 student initialization, projection-head initialization, fixed sample and augmentation trace, optimizer, 8000 updates, loss coefficients, reliability mask, and zero auxiliary weight for clear identity samples. The spatial weighting of bottleneck features and output soft labels was the only difference.",
        "",
        f"The shared feature-loss coefficient was {config['lambda_feature']:.6f}, reused from the frozen strong-teacher calibration. Lambda-out was {config['lambda_out']:.3f}.",
        "",
        report["recommendation_for_three_seed_confirmation"],
        "",
        f"Training protocol SHA256 {report['protocol_sha256']}",
        f"RGB teacher checkpoint SHA256 {report['teacher_checkpoint_sha256']}",
        f"H estimator SHA256 {report['H_checkpoint_sha256']}",
        "",
    ]
    (ATTEMPT / "attribution_summary.md").write_text("\n".join(lines), encoding="utf-8")


def build_manifest() -> None:
    config = load_json(CONFIG_PATH)
    protocol = load_json(ATTEMPT / "protocol.json")
    files = {}
    for path in sorted(EXPERIMENT_ROOT.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.json":
            files[str(path.relative_to(EXPERIMENT_ROOT))] = {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
    code = {
        str(path.relative_to(REPO)): sha256(path)
        for path in SOURCE_PATHS
    }
    assets = {
        "rgb_teacher_checkpoint": {
            "path": config["rgb_teacher_checkpoint"],
            "sha256": sha256(Path(config["rgb_teacher_checkpoint"])),
        },
        "H_estimator_checkpoint": {
            "path": config["h_checkpoint"],
            "sha256": sha256(Path(config["h_checkpoint"])),
        },
        "development_H_array": {
            "path": config["development_h"],
            "sha256": sha256(Path(config["development_h"])),
        },
        "A_residual_checkpoint": {
            "path": config["existing_a_checkpoint"],
            "sha256": sha256(Path(config["existing_a_checkpoint"])),
        },
        "cache_arrays": protocol["cache_sha256"],
        "training_trace": {
            "path": str(ATTEMPT / "training_trace.json"),
            "sha256": sha256(ATTEMPT / "training_trace.json"),
        },
    }
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "persistent_mount": "JuiceFS:/root/gpufree-share",
        "experiment_root": str(EXPERIMENT_ROOT),
        "active_attempt": str(ATTEMPT),
        "git_head": protocol["git_head"],
        "git_branch": protocol["git_branch"],
        "protocol_sha256": protocol["protocol_sha256"],
        "code_sha256": code,
        "frozen_inputs": assets,
        "experiment_files": files,
        "historical_test_pairs": 989,
        "historical_test_data_read": False,
    }
    save_json(EXPERIMENT_ROOT / "artifact_manifest.json", manifest)


def write_readme(report: dict) -> None:
    lines = [
        "# Strong-teacher H attribution seed42",
        "",
        "The experiment outputs are on the JuiceFS persistent volume at this directory.",
        "",
        "## Main results",
        "",
        f"- Uniform strong RGB teacher distillation reached {report['metrics']['D_rgb_strong']['best']['development']['subset_macro']['group_psnr']:.4f} dB macro PSNR.",
        f"- H-weighted strong RGB teacher distillation reached {report['metrics']['D_rgb_hweight']['best']['development']['subset_macro']['group_psnr']:.4f} dB macro PSNR.",
        f"- H weighting versus its same-teacher uniform control changed macro PSNR by {report['comparisons_db']['D_rgb_hweight_minus_D_rgb_strong_best']:+.4f} dB.",
        "",
        "## Important files",
        "",
        "- attempt_02/attribution_summary.md contains the detailed macro and G/L/S comparison.",
        "- attempt_02/comparison_report.json contains best and step-8000 metrics for A_residual, T_rgb_strong, T_priv_strong, D_priv_strong, D_rgb_strong, and D_rgb_hweight.",
        "- attempt_02/training_curves.csv contains the development trajectory at each 1000-step evaluation.",
        "- attempt_02/detailed_comparison.csv contains the macro, G/L/S, clear-input, H-region, time, and memory metrics.",
        "- attempt_02/weight_statistics.json records the feature-weight quantiles for uniform and H-weighted groups.",
        "- attempt_02/groups contains best, last, latest checkpoints, per-image metrics, per-content-group metrics, and training logs.",
        "- attempt_02/protocol.json records the exact data, initialization, code, teacher, estimator, and trace hashes.",
        "- artifact_manifest.json records hashes for the archived files and frozen inputs.",
        "",
        "The root preflight and source snapshot are retained as attempt 01. A code review found an H-shape access in the uniform training branch before any optimizer update. The corrected runner was preflighted and trained under attempt_02.",
        "",
        "The seed-42 result is a development-set attribution screen. It does not support an independent H-weighting benefit or a claim of generalization.",
        "",
    ]
    (EXPERIMENT_ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    report = load_json(REPORT_PATH)
    config = load_json(CONFIG_PATH)
    rows = build_comparison_rows(report, config)
    save_csv(ATTEMPT / "detailed_comparison.csv", rows)
    save_csv(ATTEMPT / "training_curves.csv", build_development_curves(report))
    save_json(ATTEMPT / "weight_statistics.json", build_weight_statistics())
    deltas = build_deltas(report)
    save_json(ATTEMPT / "attribution_deltas.json", deltas)
    write_summary(report, rows, deltas)
    write_readme(report)
    build_manifest()
    print(json.dumps({
        "summary": str(ATTEMPT / "attribution_summary.md"),
        "detailed_comparison": str(ATTEMPT / "detailed_comparison.csv"),
        "training_curves": str(ATTEMPT / "training_curves.csv"),
        "weight_statistics": str(ATTEMPT / "weight_statistics.json"),
        "manifest": str(EXPERIMENT_ROOT / "artifact_manifest.json"),
        "row_count": len(rows),
    }, indent=2))


if __name__ == "__main__":
    main()
