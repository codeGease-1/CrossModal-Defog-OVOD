import argparse
import hashlib
import json
from pathlib import Path

import yaml


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()
    run_root = Path(args.run_root)
    metrics = json.loads((run_root / "test_metrics_best_last.json").read_text())
    fusion = json.loads((run_root / "fusion_diagnostics.json").read_text())
    export = json.loads((run_root / "export/export_report.json").read_text())
    names = ["S0_baseline", "S1_clean_only", "S2_dehaze_only", "S2_H_dehaze", "S3_freq_uniform", "S4_freq_pphd"]
    training = {}
    checkpoint_hashes = {}
    for name in names[3:]:
        config = yaml.safe_load(Path(f"configs/gate2_freq_v3/{name}.yaml").read_text())
        run_dir = Path(config["training"]["output_dir"])
        records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
        best = max(records, key=lambda row: row["evaluation_by_subset"]["Mixed"]["psnr"])
        training[name] = {"epochs_recorded": len(records), "best_validation_epoch": best["epoch"], "best_validation_psnr": best["evaluation_by_subset"]["Mixed"]["psnr"], "last_validation_psnr": records[-1]["evaluation_by_subset"]["Mixed"]["psnr"], "training_elapsed_seconds": records[-1]["training_elapsed_seconds"], "peak_gpu_allocated_mib": max(row["peak_gpu_allocated_mib"] for row in records), "peak_gpu_reserved_mib": max(row["peak_gpu_reserved_mib"] for row in records)}
        checkpoint_hashes[name] = {selection: sha256(run_dir / "checkpoints" / f"{selection}.pt") for selection in ("best", "last")}
    deltas = {}
    for label, left, right in (("S4_freq_pphd - S0_baseline", "S4_freq_pphd", "S0_baseline"), ("S4_freq_pphd - S2_dehaze_only", "S4_freq_pphd", "S2_dehaze_only"), ("S4_freq_pphd - S3_freq_uniform", "S4_freq_pphd", "S3_freq_uniform")):
        deltas[label] = {}
        for selection in ("best", "last"):
            deltas[label][selection] = {}
            for subset in ("Thin", "Moderate", "Thick", "Overall"):
                a, b = metrics[left][selection][subset], metrics[right][selection][subset]
                deltas[label][selection][subset] = {"psnr": a["psnr"] - b["psnr"], "ssim": a["ssim"] - b["ssim"]}
    payload = {"title": "PPHD Gate 2 frequency-decoupled sprint v3", "date": "2026-12-04", "branch_base": "77650f8f4b4ab1b1af5ab75e342b1d047bfd5f73", "test_set_status": "Official Thin/Moderate/Thick tiers were previously exposed during Gate 1 and are development-reference evaluations.", "protocol": {"split_manifest": str(Path(args.data_root) / "split_manifest_seed42.json"), "train_pairs": 810, "validation_pairs": 90, "epochs": 100, "seed": 42, "student_architecture_unchanged": True}, "fusion_diagnostics": fusion.get("calibrated", fusion), "test_metrics_best_last": metrics, "net_gains": deltas, "training_summary": training, "checkpoint_sha256": checkpoint_hashes, "export": export, "source_files": ["pphd/losses/distill.py", "configs/gate2_freq_v3/", "scripts/run_gate2_freq_v3.sh", "scripts/write_gate2_freq_v3_report.py"]}
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    metric_rows = [[name, selection] + [f"{metrics[name][selection][subset]['psnr']:.4f} / {metrics[name][selection][subset]['ssim']:.5f}" for subset in ("Thin", "Moderate", "Thick", "Overall")] for name in names for selection in ("best", "last")]
    delta_rows = [[label, selection, subset, f"{value['psnr']:+.4f}", f"{value['ssim']:+.5f}"] for label, values in deltas.items() for selection, subsets in values.items() for subset, value in subsets.items()]
    fusion_data = payload["fusion_diagnostics"]
    h_rows = [[subset, f"{fusion_data[subset]['h_mean']:.4f}", f"{fusion_data[subset]['h_p10']:.4f}", f"{fusion_data[subset]['h_p50']:.4f}", f"{fusion_data[subset]['h_p90']:.4f}", ", ".join(f"{v:.5f}" for v in fusion_data[subset]["prior_weight_means"])] for subset in ("Thin", "Moderate", "Thick")]
    train_rows = [[name, item["epochs_recorded"], item["best_validation_epoch"], f"{item['training_elapsed_seconds'] / 60:.1f}", f"{item['peak_gpu_allocated_mib']:.1f}", f"{item['best_validation_psnr']:.4f}"] for name, item in training.items()]
    markdown = "\n\n".join(["# PPHD Gate 2 frequency-decoupled sprint v3", "Official Thin/Moderate/Thick test tiers were exposed during Gate 1. Metrics below are development-reference evaluations.", "## Student PSNR / SSIM\n" + table(["Experiment", "Checkpoint", "Thin", "Moderate", "Thick", "Overall"], metric_rows), "## Net gains\n" + table(["Difference", "Checkpoint", "Tier", "PSNR dB", "SSIM"], delta_rows), "## Frozen H verification\n" + table(["Tier", "Mean", "P10", "P50", "P90", "Mean weights DCP / contrast / color"], h_rows), "## Training\n" + table(["Run", "Epochs", "Best validation epoch", "Minutes", "Peak allocated MiB", "Best validation PSNR"], train_rows), f"## Export\nS4 parameter count {export['parameters']:,}. Eager/TorchScript maximum absolute errors {json.dumps(export['max_absolute_error'], sort_keys=True)}. RTX 4090 latency {export['gpu_latency_ms']:.4f} ms."]) + "\n"
    Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_md).write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
