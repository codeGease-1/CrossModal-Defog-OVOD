"""Recheck export latency with CUDA-event and synchronized wall measurements."""
from __future__ import annotations
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np
import torch

OUT = Path("/root/gpufree-share/experiments/haze-distill-priv-ablation-seed42")
WORKTREE = Path("/root/gpufree-share/worktrees/CrossModal-Defog-OVOD-haze-distill")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def measure(path, device, warmups=50, repeats=200):
    module = torch.jit.load(str(path), map_location=device).eval()
    sample = torch.zeros(1, 3, 256, 256, device=device).contiguous(
        memory_format=torch.channels_last
    )
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    gpu_times, wall_times = [], []
    with torch.inference_mode():
        for _ in range(warmups):
            module(sample)
        torch.cuda.synchronize(device)
        for _ in range(repeats):
            wall_start = time.perf_counter()
            start_event.record()
            module(sample)
            end_event.record()
            torch.cuda.synchronize(device)
            wall_times.append(1000.0 * (time.perf_counter() - wall_start))
            gpu_times.append(float(start_event.elapsed_time(end_event)))
    gpu_values = np.asarray(gpu_times, dtype=np.float64)
    wall_values = np.asarray(wall_times, dtype=np.float64)
    return {
        "torchscript_path": str(path),
        "input_signature": str(module.forward.schema),
        "input_shape": [1, 3, 256, 256],
        "input_device": str(device),
        "input_memory_format": "channels_last",
        "warmup_calls": warmups,
        "timed_calls": repeats,
        "inference_mode": True,
        "synchronize_after_each_forward": True,
        "cpu_to_gpu_transfer_included": False,
        "gpu_event_mean_ms": float(gpu_values.mean()),
        "gpu_event_median_ms": float(np.median(gpu_values)),
        "gpu_event_p95_ms": float(np.quantile(gpu_values, 0.95)),
        "host_synchronized_mean_ms": float(wall_values.mean()),
        "host_synchronized_median_ms": float(np.median(wall_values)),
        "host_synchronized_p95_ms": float(np.quantile(wall_values, 0.95)),
        "parameter_count": sum(parameter.numel() for parameter in module.parameters()),
        "torchscript_sha256": sha256(path),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for latency verification")
    device = torch.device("cuda")
    original_path = OUT / "deployment_latency.json"
    original_copy = OUT / "deployment_latency_wallclock_initial.json"
    if not original_copy.exists():
        shutil.copy2(original_path, original_copy)
    original = read_json(original_path)
    results = {
        name: measure(Path(item["torchscript_path"]), device)
        for name, item in original.items()
    }
    report = read_json(OUT / "comparison_report.json")
    report["deployment_benchmarks"] = results
    report["latency_measurement"] = {
        "protocol": "50 warmups, 200 per-forward CUDA event intervals, synchronize after every forward, torch.inference_mode",
        "device": torch.cuda.get_device_name(device),
        "cpu_to_gpu_transfer_included": False,
        "distinction": "GPU event time measures the CUDA-stream forward. Host-synchronized time also includes Python/module dispatch and synchronization overhead.",
        "historical_test_data_read": False,
    }
    write_json(OUT / "deployment_latency_cuda_events.json", results)
    write_json(OUT / "deployment_latency.json", results)
    write_json(OUT / "comparison_report.json", report)
    lines = [
        "## RGB-only deployment latency",
        "",
        "The recheck uses a GPU-resident 1x3x256x256 channels-last input, 50 warmups, 200 timed forwards, inference mode, and a CUDA synchronization after every forward. The CUDA-event column reports device forward time. The host-synchronized column includes Python/module dispatch and synchronization overhead. CPU-to-GPU transfer is excluded.",
        "",
        "| Group/checkpoint | Parameters | CUDA event mean ms | CUDA event P95 ms | Host-synchronized mean ms | TorchScript parity max abs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        parity = original[name].get("torchscript_parity_max_abs", 0.0)
        lines.append(
            f"| {name} | {result['parameter_count']:,} | "
            f"{result['gpu_event_mean_ms']:.3f} | {result['gpu_event_p95_ms']:.3f} | "
            f"{result['host_synchronized_mean_ms']:.3f} | {parity:.2e} |"
        )
    lines.extend([
        "",
        f"GPU: {torch.cuda.get_device_name(device)}.",
        "",
        "The attempt_03 value of 34.55 ms used a host wall-clock loop around TorchScript forwards and synchronized once after the loop. The stage1 smoke value near 1.10 ms used CUDA events around each loaded TorchScript forward and synchronized each call. This recheck reports both metrics under the same 50-warmup, 200-call protocol. The CUDA-event value is the comparable pure GPU forward time. No CPU-to-GPU transfer is included.",
        "",
        "This is a seed-42 development screening result. It does not establish multi-seed stability or external-domain generalization.",
        "",
    ])
    report_path = OUT / "comparison_report.md"
    text = report_path.read_text(encoding="utf-8")
    marker = "## RGB-only deployment latency"
    if marker not in text:
        raise ValueError("Expected latency section missing from comparison report")
    report_path.write_text(text[:text.index(marker)] + "\n".join(lines), encoding="utf-8")
    source = WORKTREE / "scripts/haze_distill/recheck_priv_latency_seed42.py"
    write_json(OUT / "latency_audit.json", {
        "status": "complete",
        "device": torch.cuda.get_device_name(device),
        "warmups": 50,
        "timed_forwards": 200,
        "synchronize_after_each_forward": True,
        "inference_mode": True,
        "cpu_to_gpu_transfer_included": False,
        "initial_wallclock_benchmark_sha256": sha256(original_copy),
        "latency_results": results,
        "audit_source": str(source),
        "audit_source_sha256": sha256(source),
        "historical_test_data_read": False,
    })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
