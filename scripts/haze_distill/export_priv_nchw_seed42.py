"""Create NCHW-contiguous RGB-only deployment exports and benchmark them."""
from __future__ import annotations
import hashlib
import json
import time
import sys
from pathlib import Path
import numpy as np
import torch

OUT = Path("/root/gpufree-share/experiments/haze-distill-priv-ablation-seed42")
WORKTREE = Path("/root/gpufree-share/worktrees/CrossModal-Defog-OVOD-haze-distill")
ATTEMPT03 = Path("/root/gpufree-share/experiments/haze-distill-topology-fix-seed42/attempt_03")
sys.path.insert(0, str(WORKTREE))
from src.models.dehazing.compact import CompactDehazer


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def measure(module, sample, warmups=50, repeats=200):
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    event_times, wall_times = [], []
    with torch.inference_mode():
        for _ in range(warmups):
            module(sample)
        torch.cuda.synchronize()
        for _ in range(repeats):
            started = time.perf_counter()
            start_event.record()
            module(sample)
            end_event.record()
            torch.cuda.synchronize()
            wall_times.append((time.perf_counter() - started) * 1000)
            event_times.append(float(start_event.elapsed_time(end_event)))
    event_times = np.asarray(event_times, dtype=np.float64)
    wall_times = np.asarray(wall_times, dtype=np.float64)
    return {
        "warmup_calls": warmups,
        "timed_calls": repeats,
        "synchronize_after_each_forward": True,
        "inference_mode": True,
        "input_device": "cuda",
        "input_shape": [1, 3, 256, 256],
        "input_memory_format": "contiguous NCHW",
        "cpu_to_gpu_transfer_included": False,
        "gpu_event_mean_ms": float(event_times.mean()),
        "gpu_event_median_ms": float(np.median(event_times)),
        "gpu_event_p95_ms": float(np.quantile(event_times, 0.95)),
        "host_synchronized_mean_ms": float(wall_times.mean()),
        "host_synchronized_p95_ms": float(np.quantile(wall_times, 0.95)),
    }


def export_one(device, group, checkpoint_name, source_state_path, checkpoint_sha):
    bundle = torch.load(source_state_path, map_location="cpu", weights_only=False)
    state = bundle.get("model_state", bundle.get("model"))
    if state is None:
        raise ValueError(f"Missing student state: {source_state_path}")
    model = CompactDehazer(base=24, guided=False).to(device)
    model.load_state_dict(state)
    model.eval()
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not tensor.is_contiguous():
            raise AssertionError(f"Expected contiguous NCHW parameter: {name}")
    sample = torch.zeros(1, 3, 256, 256, device=device).contiguous()
    with torch.inference_mode():
        eager = model(sample).float()
        traced = torch.jit.trace(model, sample, check_trace=True).eval()
        actual = traced(sample).float()
    parity = float((eager - actual).abs().max())
    if parity > 1e-5:
        raise AssertionError(f"Eager/TorchScript parity failed for {group}/{checkpoint_name}: {parity}")
    reference_path = Path(source_state_path).with_name("rgb_student.ts")
    reference = torch.jit.load(str(reference_path), map_location=device).eval()
    with torch.inference_mode():
        reference_output = reference(sample).float()
    source_layout_parity = float((eager - reference_output).abs().max())
    if source_layout_parity > 1e-4:
        raise AssertionError(f"Source/export layout parity failed for {group}/{checkpoint_name}: {source_layout_parity}")
    schema = str(traced.forward.schema)
    if len(traced.forward.schema.arguments) != 2:
        raise AssertionError(f"Expected a single RGB tensor input, got {schema}")
    graph = str(traced.inlined_graph).lower()
    if any(token in graph for token in ("teacher", "h_estimator", "adapter", "guide")):
        raise AssertionError("NCHW deployment graph contains training-only modules")

    destination = OUT / "deployment_exports" / group / checkpoint_name
    destination.mkdir(parents=True, exist_ok=True)
    state_path = destination / "rgb_student_nchw.pth"
    script_path = destination / "rgb_student_nchw.ts"
    cpu_state = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in model.state_dict().items()
    }
    torch.save({
        "model_state": cpu_state,
        "input_signature": "forward(rgb: Tensor[N,3,H,W]) -> Tensor[N,3,H,W]",
        "input_memory_format": "contiguous NCHW",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "source_checkpoint_sha256": checkpoint_sha,
        "contains_teacher": False,
        "contains_H_estimator": False,
        "contains_training_projection": False,
    }, state_path)
    traced.save(str(script_path))
    benchmark = measure(traced, sample)
    benchmark.update({
        "group": group,
        "checkpoint_name": checkpoint_name,
        "input_signature": schema,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "eager_to_torchscript_max_abs": parity,
        "channels_last_source_export_max_abs": source_layout_parity,
        "source_checkpoint_sha256": checkpoint_sha,
        "state_path": str(state_path),
        "state_sha256": digest(state_path),
        "torchscript_path": str(script_path),
        "torchscript_sha256": digest(script_path),
        "contains_teacher": False,
        "contains_H_estimator": False,
        "contains_training_projection": False,
        "parameter_memory_format": "contiguous NCHW",
    })
    write_json(destination / "benchmark.json", benchmark)
    return benchmark


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    sources = {}
    for group in ("A_residual", "D_priv_unweighted", "D_priv_bottleneck_out"):
        for checkpoint_name in ("best", "last"):
            folder = OUT / "groups" / group
            source = folder / "exports" / checkpoint_name / "rgb_student.pth"
            checkpoint = folder / f"{checkpoint_name}.pth"
            sources[f"{group}/{checkpoint_name}"] = (
                source, digest(checkpoint), group, checkpoint_name
            )
    old_source = ATTEMPT03 / "groups/D_priv/exports/best/rgb_student.pth"
    old_checkpoint = ATTEMPT03 / "groups/D_priv/best.pth"
    sources["D_priv_attempt_03/best"] = (
        old_source, digest(old_checkpoint), "D_priv_attempt_03", "best"
    )

    results = {}
    for key, (source, checkpoint_hash, group, checkpoint_name) in sources.items():
        print(f"EXPORT_AND_BENCHMARK {key}", flush=True)
        results[key] = export_one(device, group, checkpoint_name, source, checkpoint_hash)
        print(
            f"DONE {key} gpu_event_ms={results[key]['gpu_event_mean_ms']:.4f} "
            f"host_sync_ms={results[key]['host_synchronized_mean_ms']:.4f}",
            flush=True,
        )

    comparison = read_json(OUT / "deployment_latency_format_comparison.json")
    report = read_json(OUT / "comparison_report.json")
    report["deployment_benchmarks"] = results
    report["previous_channels_last_benchmarks"] = comparison
    report["latency_measurement"] = {
        "device": torch.cuda.get_device_name(device),
        "protocol": "NCHW-contiguous weights and input, 50 warmups, 200 CUDA-event forward intervals, synchronize after every forward, inference_mode",
        "cpu_to_gpu_transfer_included": False,
        "historical_test_data_read": False,
    }
    write_json(OUT / "deployment_latency_nchw.json", results)
    write_json(OUT / "deployment_latency.json", results)
    write_json(OUT / "comparison_report.json", report)

    lines = [
        "## RGB-only deployment latency",
        "",
        "Final deployment exports use contiguous NCHW parameters and input. Each uses a GPU-resident 1x3x256x256 input, 50 warmups, 200 timed forwards, inference mode, and synchronization after every forward. CUDA-event time measures the forward on the GPU stream. Host-synchronized time also includes Python dispatch and synchronization overhead. CPU-to-GPU transfer is excluded.",
        "",
        "| Group/checkpoint | Parameters | CUDA event mean ms | CUDA event P95 ms | Host-synchronized mean ms | Eager/TorchScript parity max abs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, item in results.items():
        lines.append(
            f"| {key} | {item['parameter_count']:,} | {item['gpu_event_mean_ms']:.3f} | "
            f"{item['gpu_event_p95_ms']:.3f} | {item['host_synchronized_mean_ms']:.3f} | "
            f"{item['eager_to_torchscript_max_abs']:.2e} |"
        )
    lines.extend([
        "",
        f"GPU: {torch.cuda.get_device_name(device)}.",
        "",
        "The earlier attempt_03 exports stored convolution weights in channels-last memory format and timed a channels-last input, giving about 34.6 ms. The stage1 smoke export stored weights contiguously in NCHW and measured about 0.9 ms with the same model size. Re-exporting the trained RGB students with contiguous NCHW weights reproduces the fast path. Input layout alone did not explain the gap: the channels-last-weight exports remained about 34.6 ms with both NCHW and channels-last inputs. The new NCHW exports retain the same learned values, accept only RGB, and exclude H, T_priv, and projection heads.",
        "",
        "The original channels-last exports and all earlier timing artifacts remain preserved alongside the NCHW exports.",
        "",
        "This is a seed-42 development screening result. It does not establish multi-seed stability or external-domain generalization.",
        "",
    ])
    report_path = OUT / "comparison_report.md"
    text = report_path.read_text(encoding="utf-8")
    marker = "## RGB-only deployment latency"
    report_path.write_text(text[:text.index(marker)] + "\n".join(lines), encoding="utf-8")
    source_path = WORKTREE / "scripts/haze_distill/export_priv_nchw_seed42.py"
    write_json(OUT / "latency_deployment_audit.json", {
        "status": "complete",
        "device": torch.cuda.get_device_name(device),
        "parameter_memory_format": "contiguous NCHW",
        "warmups": 50,
        "timed_forwards": 200,
        "synchronize_after_each_forward": True,
        "inference_mode": True,
        "cpu_to_gpu_transfer_included": False,
        "exports": results,
        "previous_channels_last_layout_comparison": comparison,
        "audit_source": str(source_path),
        "audit_source_sha256": digest(source_path),
        "historical_test_data_read": False,
    })
    print(json.dumps({
        "deployment_latency_nchw": results,
        "comparison_report": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
