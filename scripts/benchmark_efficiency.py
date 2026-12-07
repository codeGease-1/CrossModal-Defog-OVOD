from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from pphd.baselines.models import build_baseline
from pphd.models import JointThreePriorFusion, PrivilegedTeacher, PureRGBStudent


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def count_macs(model: nn.Module, size: int = 256) -> int:
    macs = 0
    handles = []

    def count_conv(module: nn.Conv2d, inputs, output) -> None:
        nonlocal macs
        macs += output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]

    def count_linear(module: nn.Linear, inputs, output) -> None:
        nonlocal macs
        macs += output.numel() * module.in_features

    def count_window_attention(module: nn.Module, inputs, output) -> None:
        nonlocal macs
        features = inputs[0]
        window = getattr(module, "window", getattr(module, "window_size", 8))
        heads = getattr(module, "heads", getattr(module, "num_heads", 1))
        if features.ndim == 4:
            batch, channels, height, width = features.shape
            windows = batch * ((height + window - 1) // window) * ((width + window - 1) // window)
            tokens = window * window
            dimension = channels
        else:
            windows, tokens, dimension = features.shape
        macs += 2 * windows * heads * tokens * tokens * (dimension // heads)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(count_conv))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(count_linear))
        elif module.__class__.__name__ == "WindowAttention":
            handles.append(module.register_forward_hook(count_window_attention))

    device = next(model.parameters()).device
    sample = torch.zeros(1, 3, size, size, device=device)
    model.eval()
    with torch.inference_mode():
        model(sample)
    for handle in handles:
        handle.remove()
    return macs


def measure(
    models: list[nn.Module], size: int, warmup: int, repeats: int, device: torch.device,
) -> list[list[float]]:
    generator = torch.Generator(device=device).manual_seed(42)
    sample = torch.rand(1, 3, size, size, dtype=torch.float32, device=device, generator=generator)
    timings: list[list[float]] = [[] for _ in models]
    forward_order = list(range(len(models)))
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        for _ in range(warmup):
            for model in models:
                model(sample)
        torch.cuda.synchronize(device)
        for repeat in range(repeats):
            # Alternate S0/E2 order to balance clock drift and order effects.
            order = forward_order if repeat % 2 == 0 else reversed(forward_order)
            for index in order:
                started = time.perf_counter()
                models[index](sample)
                torch.cuda.synchronize(device)
                timings[index].append((time.perf_counter() - started) * 1000)
    return timings


def load_state(model: nn.Module, checkpoint: str, key: str) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload[key])


def build_models(device: torch.device) -> list[tuple[str, nn.Module, str]]:
    models: list[tuple[str, nn.Module, str]] = []

    student = PureRGBStudent()
    load_state(student, "runs/gate2_students_v2/S0_baseline/checkpoints/best.pt", "student")
    models.append(("S0_baseline", student, "runs/gate2_students_v2/S0_baseline/checkpoints/best.pt"))

    e2_path = "runs/gate2_students_v3/E2_priv_freq_H/checkpoints/best.pt"
    e2 = PureRGBStudent()
    load_state(e2, e2_path, "student")
    models.append(("E2_priv_freq_H", e2, e2_path))

    teacher_path = "runs/gate1_tpriv_v3/checkpoints/best.pt"
    teacher_payload = torch.load(teacher_path, map_location="cpu", weights_only=False)

    class PrivilegedPipeline(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fusion = JointThreePriorFusion()
            self.teacher = PrivilegedTeacher(base_dim=48, depths=(1, 1, 1, 2))
            self.fusion.load_state_dict(teacher_payload["fusion"])
            self.teacher.load_state_dict(teacher_payload["model"])

        def forward(self, rgb: torch.Tensor) -> torch.Tensor:
            return self.teacher(rgb, self.fusion(rgb))

    models.append(("T_priv_v3", PrivilegedPipeline(), teacher_path))

    for name in ("AOD-Net", "GridDehazeNet", "FFA-Net", "DehazeFormer-S"):
        checkpoint = Path("runs/sota_and_figs/satehaze1k") / name / "best.pt"
        baseline = build_baseline(name)
        load_state(baseline, str(checkpoint), "model")
        models.append((name, baseline, str(checkpoint)))

    return [(name, model.to(device=device, dtype=torch.float32).eval(), source)
            for name, model, source in models]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/sota_and_figs/efficiency.json")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--e2-script", default="runs/gate2_students_v3/export/E2_priv_freq_H.ts")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the RTX 4090 benchmark")

    device = torch.device("cuda")
    if "RTX 4090" not in torch.cuda.get_device_name(device):
        raise RuntimeError("This benchmark requires an RTX 4090")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    models = build_models(device)
    if any(isinstance(model, torch.jit.ScriptModule) for _, model, _ in models):
        raise TypeError("Eager rows require native nn.Module models")
    rows = []
    for group in [models[:2], *([entry] for entry in models[2:])]:
        modules = [model for _, model, _ in group]
        at_256 = measure(modules, 256, args.warmup, args.repeats, device)
        at_512 = measure(modules, 512, args.warmup, args.repeats, device)
        for (name, model, source), times_256, times_512 in zip(group, at_256, at_512):
            row = {
                "model": name,
                "parameters": parameter_count(model),
                "gmacs_256": count_macs(model, 256) / 1e9,
                "latency_256_ms": statistics.mean(times_256),
                "latency_512_ms": statistics.mean(times_512),
                "latency_256_std_ms": statistics.pstdev(times_256),
                "latency_512_std_ms": statistics.pstdev(times_512),
                "torchscript_256_ms": None,
                "torchscript_512_ms": None,
                "precision": "FP32",
                "execution": "PyTorch Eager",
                "batch_size": 1,
                "inference_mode": True,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "source": source,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    s0, e2 = rows[:2]
    assert s0["parameters"] == e2["parameters"]
    assert s0["gmacs_256"] == e2["gmacs_256"]
    student_agreement = {"relative_tolerance_pct": 5.0}
    for size in (256, 512):
        column = f"latency_{size}_ms"
        shared_mean = statistics.mean((s0[column], e2[column]))
        student_agreement[f"mean_{size}_ms"] = shared_mean
        student_agreement[f"e2_minus_s0_{size}_pct"] = 100 * (e2[column] - s0[column]) / shared_mean
    student_agreement["within_tolerance"] = all(
        abs(student_agreement[f"e2_minus_s0_{size}_pct"]) <= student_agreement["relative_tolerance_pct"]
        for size in (256, 512)
    )
    print(json.dumps({"student_agreement": student_agreement}), flush=True)

    scripted = torch.jit.load(args.e2_script, map_location=device).float().eval()
    for size in (256, 512):
        times, = measure([scripted], size, args.warmup, args.repeats, device)
        e2[f"torchscript_{size}_ms"] = statistics.mean(times)
    e2["torchscript_source"] = args.e2_script
    print(json.dumps({k: v for k, v in e2.items() if k.startswith("torchscript_")}), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "protocol": {
            "execution": "PyTorch Eager FP32 for every model",
            "batch_size": 1,
            "context": "torch.inference_mode()",
            "autocast": False,
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "cudnn_benchmark": False,
            "input": "Contiguous CUDA NCHW float32 RGB in [0, 1), seed 42",
            "sizes": [256, 512],
            "warmup": args.warmup,
            "repeats": args.repeats,
            "synchronization": "torch.cuda.synchronize after each timed forward",
            "summary": "Arithmetic mean of synchronized wall-clock latency",
            "students": "Alternating first model each repetition to balance timing order",
            "torchscript": "E2 only, after all Eager rows, separately recorded at both sizes",
        },
        "student_agreement": student_agreement,
        "rows": rows,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
