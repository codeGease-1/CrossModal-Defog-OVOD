from __future__ import annotations

import argparse
import json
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


def measure(model: nn.Module, size: int, warmup: int, repeats: int, device: torch.device) -> float:
    sample = torch.randn(1, 3, size, size, device=device).contiguous()
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(repeats):
            model(sample)
            torch.cuda.synchronize(device)
    return (time.perf_counter() - started) * 1000.0 / repeats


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

    return [(name, model.to(device).eval(), source) for name, model, source in models]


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
    rows = []
    for name, model, source in build_models(device):
        row = {
            "model": name,
            "parameters": parameter_count(model),
            "gmacs_256": count_macs(model, 256) / 1e9,
            "latency_256_ms": measure(model, 256, args.warmup, args.repeats, device),
            "latency_512_ms": measure(model, 512, args.warmup, args.repeats, device),
            "torchscript_ms": None,
            "precision": "FP32",
            "execution": "PyTorch Eager",
            "batch_size": 1,
            "inference_mode": True,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "source": source,
        }
        if name == "E2_priv_freq_H":
            scripted = torch.jit.load(args.e2_script, map_location=device).eval()
            row["torchscript_ms"] = measure(scripted, 256, args.warmup, args.repeats, device)
            row["torchscript_source"] = args.e2_script
            del scripted
        rows.append(row)
        print(json.dumps(row), flush=True)
        del model
        torch.cuda.empty_cache()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "protocol": {
            "execution": "PyTorch Eager FP32 for every model",
            "batch_size": 1,
            "context": "torch.inference_mode()",
            "warmup": args.warmup,
            "repeats": args.repeats,
            "synchronization": "torch.cuda.synchronize after each timed forward",
            "torchscript": "E2 only, separately recorded at 256x256",
        },
        "rows": rows,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
