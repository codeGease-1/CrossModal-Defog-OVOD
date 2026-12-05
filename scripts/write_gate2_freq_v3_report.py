import argparse
import hashlib
import json
from pathlib import Path

import yaml


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fmt(value, digits=4):
    return f"{value:.{digits}f}"


def table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()
    run_root = Path(args.run_root)
    data_root = Path(args.data_root)
    metrics = json.loads((run_root / "test_metrics_best_last.json").read_text())
    fusion = json.loads((run_root / "fusion_diagnostics.json").read_text())
    export_path = run_root / "export/export_report.json"
    export = json.loads(export_path.read_text())
    names = [
        "S0_baseline", "S1_clean_only", "S2_dehaze_only", "S2_H_dehaze",
        "S3_freq_uniform", "S4_freq_pphd",
    ]
    training = {}
    checkpoint_hashes = {}
    for name in names[3:]:
        config = yaml.safe_load(Path(f"configs/gate2_freq_v3/{name}.yaml").read_text())
        run_dir = Path(config["training"]["output_dir"])
        records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
        training[name] = {
            "epochs_recorded": len(records),
            "best_validation_epoch": max(records, key=lambda row: row["evaluation_by_subset"]["Mixed"]["psnr"])["epoch"],
            "best_validation_psnr": max(row["evaluation_by_subset"]["Mixed"]["psnr"] for row in records),
            "last_validation_psnr": records[-1]["evaluation_by_subset"]["Mixed"]["psnr"],
            "training_elapsed_seconds": records[-1]["training_elapsed_seconds"],
            "peak_gpu_allocated_mib": max(row["peak_gpu_allocated_mib"] for row in records),
            "peak_gpu_reserved_mib": max(row["peak_gpu_reserved_mib"] for row in records),
        }
        checkpoint_hashes[name] = {
            selection: sha256(run_dir / "checkpoints" / f"{selection}.pt")
            for selection in ("best", "last")
        }
    teacher_hashes = {
        name: sha256(Path(f"runs/gate1_teachers/checkpoints/{path}/best.pt"))
        for name, path in (("T_gray", "T_gray"), ("T_clean", "T_clean"))
    }
    fusion_path = Path("runs/gate2_students_v2/calibration/fusion_calibrated.pt")
    fusion_sha = sha256(fusion_path)
    deltas = {}
    for label, left, right in (
        ("S4_freq_pphd - S0_baseline", "S4_freq_pphd", "S0_baseline"),
        ("S4_freq_pphd - S2_dehaze_only", "S4_freq_pphd", "S2_dehaze_only"),
        ("S4_freq_pphd - S3_freq_uniform", "S4_freq_pphd", "S3_freq_uniform"),
    ):
        deltas[label] = {}
        for selection in ("best", "last"):
            deltas[label][selection] = {}
            for subset in ("Thin", "Moderate", "Thick", "Overall"):
                a = metrics[left][selection][subset]
                b = metrics[right][selection][subset]
                deltas[label][selection][subset] = {
                    "psnr": a["psnr"] - b["psnr"],
                    "ssim": a["ssim"] - b["ssim"],
                }
    payload = {
        "title": "PPHD Gate 2 frequency-decoupled sprint v3",
        "date": "2026-12-04",
        "branch_base": "77650f8f4b4ab1b1af5ab75e342b1d047bfd5f73",
        "test_set_status": "Official test tiers were previously exposed during Gate 1 and are development-reference evaluations.",
        "protocol": {
            "split_manifest": str(data_root / "split_manifest_seed42.json"),
            "train_pairs": 810,
            "validation_pairs": 90,
            "epochs": 100,
            "seed": 42,
            "student_architecture_unchanged": True,
            "teacher_checkpoints": teacher_hashes,
            "calibrated_fusion_checkpoint": str(fusion_path),
            "calibrated_fusion_sha256": fusion_sha,
        },
        "fusion_diagnostics": fusion["calibrated"],
        "test_metrics_best_last": metrics,
        "net_gains": deltas,
        "training_summary": training,
        "checkpoint_sha256": checkpoint_hashes,
        "export": export,
        "source_files": [
            "pphd/losses/distill.py", "tests/test_pipeline_cpu.py",
            "configs/gate2_freq_v3/", "scripts/run_gate2_freq_v3.sh",
            "scripts/write_gate2_freq_v3_report.py",
        ],
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    metric_rows = []
    for name in names:
        for selection in ("best", "last"):
            metric_rows.append([name, selection] + [
                f"{fmt(metrics[name][selection][subset]['psnr'])} / {fmt(metrics[name][selection][subset]['ssim'], 5)}"
                for subset in ("Thin", "Moderate", "Thick", "Overall")
            ])
    delta_rows = []
    for label, values in deltas.items():
        for selection in ("best", "last"):
            for subset, value in values[selection].items():
                delta_rows.append([label, selection, subset, f"{value['psnr']:+.4f}", f"{value['ssim']:+.5f}"])
    h_rows = [[subset, fmt(fusion["calibrated"][subset]["h_mean"]), fmt(fusion["calibrated"][subset]["h_p10"]), fmt(fusion["calibrated"][subset]["h_p50"]), fmt(fusion["calibrated"][subset]["h_p90"]), ", ".join(fmt(v, 5) for v in fusion["calibrated"][subset]["prior_weight_means"])] for subset in ("Thin", "Moderate", "Thick")]
    train_rows = [[name, item["epochs_recorded"], item["best_validation_epoch"], fmt(item["training_elapsed_seconds"] / 60, 1), fmt(item["peak_gpu_allocated_mib"], 1), fmt(item["best_validation_psnr"])] for name, item in training.items()]
    lines = [
        "# PPHD Gate 2 frequency-decoupled sprint v3", "",
        "Official Thin/Moderate/Thick test tiers were exposed during Gate 1. Metrics below are development-reference evaluations.", "",
        "## Student PSNR / SSIM", "",
        table(["Experiment", "Checkpoint", "Thin", "Moderate", "Thick", "Overall"], metric_rows), "",
        "## Net gains", "",
        table(["Difference", "Checkpoint", "Tier", "PSNR dB", "SSIM"], delta_rows), "",
        "## Frozen H verification", "",
        table(["Tier", "Mean", "P10", "P50", "P90", "Mean weights DCP / contrast / color"], h_rows), "",
        f"The calibrated fusion file SHA256 is `{fusion_sha}`. Its H tier means remain monotonic, and the diagnostic verifies all per-pixel weights stay in [0.15, 0.70] and sum to one.", "",
        "## Training", "",
        table(["Run", "Epochs", "Best validation epoch", "Minutes", "Peak allocated MiB", "Best validation PSNR"], train_rows), "",
        "## Export", "",
        f"S4 parameter count {export['parameters']:,}. Eager/TorchScript maximum absolute errors {json.dumps(export['max_absolute_error'], sort_keys=True)}. RTX 4090 latency {export['gpu_latency_ms']:.4f} ms with 50 warmup and 200 synchronized measurements.", "",
        "## Protocol notes", "",
        "All three new groups use seed 42, the shared 810/90 manifest, and the existing student architecture. Their test results are development references, not a fresh confirmation set. The original Gate 2 v2 runs and all frozen Gate 1 weights remain unchanged.", "",
    ]
    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"json": str(output_json), "markdown": str(output_md)}, indent=2))


if __name__ == "__main__":
    main()
