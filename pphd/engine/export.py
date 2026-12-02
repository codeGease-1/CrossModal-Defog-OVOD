import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from pphd.models import (
    CleanTeacher,
    GrayTeacher,
    JointThreePriorFusion,
    PrivilegedTeacher,
    PureRGBStudent,
    RGBTeacher,
)
from pphd.models.blocks import parameter_count


def parameter_report(base_dim: int = 32, teacher_dim: int = 48) -> dict[str, int]:
    student = PureRGBStudent(base_dim=base_dim)
    teachers = {
        "T_priv": PrivilegedTeacher(base_dim=teacher_dim),
        "T_clean": CleanTeacher(base_dim=teacher_dim),
        "T_rgb": RGBTeacher(base_dim=teacher_dim),
        "T_gray": GrayTeacher(base_dim=teacher_dim),
    }
    report = {
        "PureRGBStudent": parameter_count(student),
        "JointThreePriorFusion": parameter_count(JointThreePriorFusion()),
    }
    report.update({name: parameter_count(model) for name, model in teachers.items()})
    return report


def _verify_signature(scripted: torch.jit.ScriptModule) -> None:
    inputs = list(scripted.graph.inputs())
    if len(inputs) != 2:
        raise AssertionError(f"Expected self plus one RGB tensor, found {len(inputs)} graph inputs")
    graph_text = str(scripted.inlined_graph).lower()
    forbidden = ("teacher", "prior", "miniktm", "fusion", "privileged")
    found = [name for name in forbidden if name in graph_text]
    if found:
        raise AssertionError(f"Deployment graph contains training-only nodes: {found}")


def _gpu_latency(scripted: torch.jit.ScriptModule, size: tuple[int, int]) -> float | None:
    if not torch.cuda.is_available():
        return None
    scripted = scripted.to("cuda").eval()
    example = torch.rand(1, 3, *size, device="cuda")
    with torch.inference_mode():
        for _ in range(50):
            scripted(example)
        torch.cuda.synchronize()
        durations = []
        for _ in range(200):
            started = time.perf_counter()
            scripted(example)
            torch.cuda.synchronize()
            durations.append((time.perf_counter() - started) * 1000.0)
    return sum(durations) / len(durations)


def export_student(
    model: PureRGBStudent,
    output_path: str | Path,
    verify_sizes: tuple[tuple[int, int], ...] = ((256, 256), (128, 192)),
    benchmark_gpu: bool = True,
) -> dict:
    output_path = Path(output_path)
    model.eval().to(memory_format=torch.contiguous_format)
    for parameter in model.parameters():
        if parameter.ndim == 4:
            parameter.data = parameter.data.contiguous(
                memory_format=torch.contiguous_format
            )
    device = next(model.parameters()).device

    # Trace on CPU, then move the traced module to the target device for
    # verification and benchmarking. CUDA eager and traced interpolation paths
    # can otherwise choose numerically different kernels for the same graph.
    trace_model = (
        copy.deepcopy(model).to("cpu").eval()
        if device.type == "cuda"
        else model
    )
    trace_example = torch.rand(2, 3, *verify_sizes[0], device="cpu")
    scripted_cpu = torch.jit.trace(
        trace_model, trace_example, strict=True, check_trace=True
    )
    _verify_signature(scripted_cpu)
    scripted = scripted_cpu.to(device)

    errors = {}
    with torch.inference_mode():
        for height, width in verify_sizes:
            sample = torch.rand(2, 3, height, width, device=device).contiguous()
            eager = model(sample)
            exported = scripted(sample)
            error = float((eager - exported).abs().max().cpu())
            errors[f"{height}x{width}"] = error
            if not math.isfinite(error) or error >= 1e-5:
                raise AssertionError(
                    f"TorchScript mismatch at {height}x{width}: {error}"
                )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(scripted_cpu, output_path)
    return {
        "output": str(output_path),
        "parameters": parameter_count(model),
        "max_absolute_error": errors,
        "gpu_latency_ms": (
            _gpu_latency(scripted, verify_sizes[0]) if benchmark_gpu else None
        ),
    }


def export_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path,
    base_dim: int = 32,
    benchmark_gpu: bool = True,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = PureRGBStudent(base_dim=base_dim).to(device)
    model.load_state_dict(state.get("student", state))
    report = parameter_report(base_dim=base_dim)
    print("Parameter counts")
    for name, count in report.items():
        print(f"{name:20s} {count:,}")
    result = export_student(
        model, output_path, benchmark_gpu=benchmark_gpu
    )
    result["parameter_report"] = report
    print(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-dim", type=int, default=32)
    parser.add_argument("--skip-gpu-benchmark", action="store_true")
    parser.add_argument("--report")
    arguments = parser.parse_args()
    report = export_checkpoint(
        arguments.checkpoint,
        arguments.output,
        base_dim=arguments.base_dim,
        benchmark_gpu=not arguments.skip_gpu_benchmark,
    )
    if arguments.report:
        report_path = Path(arguments.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
