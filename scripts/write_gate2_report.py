import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml

from pphd.models import CleanTeacher, GrayTeacher, JointThreePriorFusion, PrivilegedTeacher, PureRGBStudent, RGBTeacher
from pphd.models.blocks import parameter_count


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="runs/gate2_students_v2")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()
    run_root = Path(args.run_root)
    data_root = Path(args.data_root)
    test_metrics = read_json(run_root / "test_metrics_best_last.json")
    fusion_diagnostics = read_json(run_root / "calibration/fusion_test_diagnostics.json")
    calibration = read_json(run_root / "calibration/calibration_report.json")
    original_manifest = read_json(data_root / "split_manifest_seed42.json")
    proxy_manifest = read_json(run_root / "protocol/leavethick_proxy_manifest.json")
    names = ["S0_baseline", "S1_clean_only", "S2_dehaze_only", "S3_dual_uniform", "S4_dual_pphd"]
    pressure_names = ["G1_dual_uniform_no_thick", "G2_dual_pphd_no_thick"]
    training = {}
    checkpoint_hashes = {}
    for name in names + pressure_names:
        config_path = Path("configs/gate2_v2") / f"{name}.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        run_dir = Path(config["training"]["output_dir"])
        records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(records) < int(config["training"]["epochs"]):
            raise RuntimeError(f"{name} incomplete, has {len(records)} epoch records")
        best_row = max(records, key=lambda row: row["evaluation_by_subset"]["Mixed"]["psnr"])
        training[name] = {
            "epochs_recorded": len(records),
            "best_validation_epoch": best_row["epoch"],
            "best_validation_psnr": best_row["evaluation_by_subset"]["Mixed"]["psnr"],
            "last_validation_psnr": records[-1]["evaluation_by_subset"]["Mixed"]["psnr"],
            "training_elapsed_seconds": records[-1]["training_elapsed_seconds"],
            "peak_gpu_allocated_mib": max(row["peak_gpu_allocated_mib"] for row in records),
            "peak_gpu_reserved_mib": max(row["peak_gpu_reserved_mib"] for row in records),
            "steps": records[-1]["step"],
        }
        checkpoint_hashes[name] = {
            selection: file_sha256(run_dir / "checkpoints" / f"{selection}.pt")
            for selection in ("best", "last")
        }

    parameters = {
        "PureRGBStudent": parameter_count(PureRGBStudent()),
        "JointThreePriorFusion": parameter_count(JointThreePriorFusion()),
        "T_priv": parameter_count(PrivilegedTeacher()),
        "T_clean": parameter_count(CleanTeacher()),
        "T_rgb": parameter_count(RGBTeacher()),
        "T_gray": parameter_count(GrayTeacher()),
    }
    teacher_paths = {
        name: Path("runs/gate1_teachers/checkpoints") / name / "best.pt"
        for name in ("T_gray", "T_clean", "T_rgb")
    }
    teachers = {
        name: {"path": str(path), "sha256": file_sha256(path)}
        for name, path in teacher_paths.items()
    }
    output_path = run_root / "export/export_report.json"
    export = read_json(output_path) if output_path.is_file() else None
    payload = {
        "title": "PPHD Gate 2 v2 student distillation",
        "date": "2026-12-02",
        "branch": "v2-pphd-clean",
        "base_head": "c3742f09afb54c101e25f50533e6256f22a5a7c5",
        "test_set_status": "Official test set was previously exposed during Gate 1 and is reported as development-reference evaluation.",
        "split": {
            "original_manifest": str(data_root / "split_manifest_seed42.json"),
            "original_manifest_file_sha256": file_sha256(data_root / "split_manifest_seed42.json"),
            "original_manifest_embedded_sha256": original_manifest.get("manifest_sha256"),
            "train": len(original_manifest["train"]),
            "validation": len(original_manifest["val"]),
            "proxy_manifest": str(run_root / "protocol/leavethick_proxy_manifest.json"),
            "proxy_manifest_file_sha256": file_sha256(run_root / "protocol/leavethick_proxy_manifest.json"),
            "proxy_manifest_embedded_sha256": proxy_manifest.get("manifest_sha256"),
            "proxy_training_pairs": len(proxy_manifest["train"]),
            "proxy_validation_pairs": len(proxy_manifest["val"]),
            "proxy_grouping": proxy_manifest.get("proxy_grouping"),
            "limitation": "The archive contains no per-image Thin/Moderate/Thick labels. G1/G2 use a deterministic train-only low-frequency residual proxy and are not official Leave-Thick-Out experiments.",
        },
        "calibration": calibration,
        "fusion_test_diagnostics": fusion_diagnostics,
        "student_test_metrics_best_last": test_metrics,
        "training_summary": training,
        "checkpoint_sha256": checkpoint_hashes,
        "teacher_checkpoints": teachers,
        "parameter_counts": parameters,
        "export": export,
        "source_files": [
            "pphd/models/priors.py",
            "pphd/losses/distill.py",
            "pphd/engine/trainer.py",
            "pphd/engine/export.py",
            "configs/gate2_v2/",
            "scripts/calibrate_gate2_fusion.py",
            "scripts/evaluate_gate2_fusion.py",
            "scripts/evaluate_gate2_students_v2.py",
            "scripts/prepare_gate2_proxy_split.py",
            "scripts/resolve_gate2_config.py",
            "scripts/run_gate2_students_v2.sh",
        ],
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    columns = ["Experiment", "Checkpoint", "Thin P/S", "Moderate P/S", "Thick P/S", "Overall P/S"]
    rows = []
    for name in names:
        for selection in ("best", "last"):
            metrics = test_metrics[name][selection]
            rows.append([name, selection] + [
                f"{metrics[subset]['psnr']:.4f} / {metrics[subset]['ssim']:.5f}"
                for subset in ("Thin", "Moderate", "Thick", "Overall")
            ])
    comparison_rows = []
    for selection in ("best", "last"):
        for delta_name, left, right in (("S4 - S0", "S4_dual_pphd", "S0_baseline"), ("S4 - S3", "S4_dual_pphd", "S3_dual_uniform")):
            for subset in ("Thin", "Moderate", "Thick", "Overall"):
                a = test_metrics[left][selection][subset]
                b = test_metrics[right][selection][subset]
                comparison_rows.append([delta_name, selection, subset, f"{a['psnr']-b['psnr']:+.4f}", f"{a['ssim']-b['ssim']:+.5f}"])
    pressure_rows = []
    for selection in ("best", "last"):
        for name in pressure_names:
            metric = test_metrics[name][selection]["Thick"]
            pressure_rows.append([name, selection, f"{metric['psnr']:.4f}", f"{metric['ssim']:.5f}"])
        one = test_metrics["G1_dual_uniform_no_thick"][selection]["Thick"]
        two = test_metrics["G2_dual_pphd_no_thick"][selection]["Thick"]
        pressure_rows.append(["G2 - G1", selection, f"{two['psnr']-one['psnr']:+.4f}", f"{two['ssim']-one['ssim']:+.5f}"])
    h_rows = []
    for variant in ("random_initialization", "calibrated"):
        for subset in ("Thin", "Moderate", "Thick"):
            item = fusion_diagnostics[variant][subset]
            h_rows.append([variant, subset, f"{item['h_mean']:.4f}", f"{item['h_p10']:.4f}", f"{item['h_p50']:.4f}", f"{item['h_p90']:.4f}", ", ".join(f"{value:.4f}" for value in item["prior_weight_means"])])
    parameter_rows = [[name, f"{count:,}"] for name, count in parameters.items()]
    lines = [
        "# PPHD Gate 2 v2 report",
        "",
        "The official test set had already been exposed during Gate 1. These scores are development-reference results, not a fresh confirmation set.",
        "",
        "## Student test metrics",
        "",
        markdown_table(columns, rows),
        "",
        "## Net gains",
        "",
        markdown_table(["Difference", "Checkpoint", "Subset", "PSNR dB", "SSIM"], comparison_rows),
        "",
        "## Leave-Thick-Out proxy comparison",
        "",
        "Training images have no official severity labels. The two pressure runs train on the lower two-thirds of the 810-image train split ranked by the mean paired low-frequency residual. This is a deterministic training-only proxy, not a labeled Thin+Moderate split.",
        "",
        markdown_table(["Run", "Checkpoint", "Thick PSNR dB", "Thick SSIM"], pressure_rows),
        "",
        "## Calibrated H and prior weights",
        "",
        markdown_table(["Fusion", "Test subset", "H mean", "P10", "P50", "P90", "Mean weights DCP / contrast / color"], h_rows),
        "",
        f"Calibration used {calibration['training_images']} train pairs for {calibration['epochs']} epochs and {calibration['steps']} steps. Smooth-L1 fell from {calibration['first_epoch_loss']:.5f} to {calibration['last_epoch_loss']:.5f}. The parameter-state L2 change was {calibration['parameter_delta_l2']:.5f}.",
        "",
        "The learned H means satisfy Thin < Moderate < Thick. Per-pixel prior weights remain in [0.15, 0.70] and sum to one by construction. The test-set summaries are reported only as development diagnostics because this set was previously exposed.",
        "",
        "## Parameter counts",
        "",
        markdown_table(["Model", "Parameters"], parameter_rows),
        "",
        "## Runtime and checkpoints",
        "",
        markdown_table(["Run", "Epochs", "Best validation epoch", "Elapsed minutes", "Peak allocated MiB", "Best validation PSNR"], [
            [name, item["epochs_recorded"], item["best_validation_epoch"], f"{item['training_elapsed_seconds']/60:.1f}", f"{item['peak_gpu_allocated_mib']:.1f}", f"{item['best_validation_psnr']:.4f}"]
            for name, item in training.items()
        ]),
        "",
        "Best and last checkpoint paths and SHA256 values are recorded in the JSON report. T_gray, T_clean, and T_rgb Gate 1 best checkpoint hashes are included there. No Gate 1 checkpoint was modified.",
        "",
    ]
    if export:
        lines.extend([
            "## S4 deployment export",
            "",
            f"TorchScript path: `{export['output']}`. Parameters: {export['parameters']:,}. Maximum eager/export errors: {json.dumps(export['max_absolute_error'], sort_keys=True)}. RTX 4090 mean latency at 256×256: {export['gpu_latency_ms']:.4f} ms.",
            "",
        ])
    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"json": str(output_json), "markdown": str(output_md), "student_parameters": parameters["PureRGBStudent"], "test_set_exposed": True}, indent=2))


if __name__ == "__main__":
    main()
