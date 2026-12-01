"""Compare deployment layout timing against the stage1 smoke input layout."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch

OUT = Path("/root/gpufree-share/experiments/haze-distill-priv-ablation-seed42")
WORKTREE = Path("/root/gpufree-share/worktrees/CrossModal-Defog-OVOD-haze-distill")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def benchmark_nchw(path, device, warmups=50, repeats=200):
    model = torch.jit.load(str(path), map_location=device).eval()
    sample = torch.zeros(1, 3, 256, 256, device=device).contiguous()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    event_ms, wall_ms = [], []
    with torch.inference_mode():
        for _ in range(warmups):
            model(sample)
        torch.cuda.synchronize(device)
        for _ in range(repeats):
            start = time.perf_counter()
            start_event.record()
            model(sample)
            end_event.record()
            torch.cuda.synchronize(device)
            wall_ms.append((time.perf_counter() - start) * 1000)
            event_ms.append(float(start_event.elapsed_time(end_event)))
    event_ms = np.asarray(event_ms, dtype=np.float64)
    wall_ms = np.asarray(wall_ms, dtype=np.float64)
    return {
        "input_shape": [1, 3, 256, 256],
        "input_memory_format": "contiguous NCHW",
        "input_device": str(device),
        "warmup_calls": warmups,
        "timed_calls": repeats,
        "inference_mode": True,
        "synchronize_after_each_forward": True,
        "cpu_to_gpu_transfer_included": False,
        "gpu_event_mean_ms": float(event_ms.mean()),
        "gpu_event_p95_ms": float(np.quantile(event_ms, 0.95)),
        "host_synchronized_mean_ms": float(wall_ms.mean()),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "torchscript_path": str(path),
        "torchscript_sha256": digest(path),
    }


def main():
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    old = read_json(OUT / "deployment_latency_wallclock_initial.json")
    channels_last = read_json(OUT / "deployment_latency_cuda_events.json")
    nchw = {
        name: benchmark_nchw(Path(item["torchscript_path"]), device)
        for name, item in old.items()
    }
    results = {
        name: {
            "channels_last": channels_last[name],
            "nchw": nchw[name],
            "torchscript_parity_max_abs": old[name].get("torchscript_parity_max_abs"),
        }
        for name in old
    }
    report = read_json(OUT / "comparison_report.json")
    report["deployment_benchmarks"] = results
    report["latency_measurement"] = {
        "device": torch.cuda.get_device_name(device),
        "protocol": "50 warmups, 200 CUDA-event forward intervals, synchronize after each, inference mode",
        "formats": ["contiguous NCHW", "channels_last"],
        "cpu_to_gpu_transfer_included": False,
        "historical_test_data_read": False,
    }
    write_json(OUT / "deployment_latency_format_comparison.json", results)
    write_json(OUT / "deployment_latency.json", results)
    write_json(OUT / "comparison_report.json", report)

    lines = [
        "## RGB-only deployment latency",
        "",
        "Both layouts use the same TorchScript exports, GPU-resident 1x3x256x256 input, 50 warmups, 200 CUDA-event timed forwards, inference mode, and synchronization after every forward. CPU-to-GPU transfer is excluded. Contiguous NCHW matches the stage1 smoke input layout. Channels-last matches the attempt_03 benchmark input layout.",
        "",
        "| Group/checkpoint | Parameters | NCHW CUDA ms | NCHW P95 ms | Channels-last CUDA ms | Channels-last P95 ms | TorchScript parity max abs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        n = result["nchw"]
        c = result["channels_last"]
        lines.append(
            f"| {name} | {n['parameter_count']:,} | {n['gpu_event_mean_ms']:.3f} | "
            f"{n['gpu_event_p95_ms']:.3f} | {c['gpu_event_mean_ms']:.3f} | "
            f"{c['gpu_event_p95_ms']:.3f} | {result['torchscript_parity_max_abs']:.2e} |"
        )
    lines.extend([
        "",
        f"GPU: {torch.cuda.get_device_name(device)}.",
        "",
        "The earlier attempt_03 benchmark used channels-last input and reported 34.55 ms. Stage1 smoke used contiguous NCHW and reported about 1.10 ms. This layout-matched check measures both formats with the same event timer and synchronization protocol to determine whether layout explains the gap. The host-synchronized values are also retained in deployment_latency_format_comparison.json.",
        "",
        "This is a seed-42 development screening result. It does not establish multi-seed stability or external-domain generalization.",
        "",
    ])
    report_path = OUT / "comparison_report.md"
    text = report_path.read_text(encoding="utf-8")
    marker = "## RGB-only deployment latency"
    report_path.write_text(text[:text.index(marker)] + "\n".join(lines), encoding="utf-8")
    audit_source = WORKTREE / "scripts/haze_distill/recheck_priv_latency_formats_seed42.py"
    write_json(OUT / "latency_layout_audit.json", {
        "status": "complete",
        "device": torch.cuda.get_device_name(device),
        "warmups": 50,
        "timed_forwards": 200,
        "synchronize_after_each_forward": True,
        "inference_mode": True,
        "cpu_to_gpu_transfer_included": False,
        "comparison": results,
        "audit_source": str(audit_source),
        "audit_source_sha256": digest(audit_source),
        "historical_test_data_read": False,
    })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
