"""Run the archived Eager FP32 measurement protocol on the complete model panel."""
import statistics
import time

import torch

from pphd.baselines.models import build_baseline
from pphd.models import PureRGBStudent
from scripts.benchmark_efficiency import build_models, count_macs, load_state, measure, parameter_count
from scripts.prepare_phase3c2_closure import CONTROL, MIX, OUT, ROOT, atomic_json, read, sha256

ARCHIVE = ROOT / "runs/sota_and_figs/efficiency.json"


def main():
    target = CONTROL / "efficiency.json"
    if target.is_file():
        assert read(target)["archive_sha256"] == sha256(ARCHIVE)
        return
    assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
    device = torch.device("cuda")
    prior = read(ARCHIVE)
    protocol = prior["protocol"]
    assert not protocol["tf32_matmul"] and not protocol["tf32_cudnn"] and not protocol["autocast"]
    assert protocol["batch_size"] == 1 and protocol["warmup"] == 50 and protocol["repeats"] == 200
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    archived = build_models(device)
    mix_path = OUT["sate"] / MIX / "checkpoints/best.pt"
    e1_path = ROOT / "runs/unified_hold80/sate/E1_u80/checkpoints/last.pt"
    mix = build_baseline(MIX)
    e1 = PureRGBStudent()
    load_state(mix, mix_path, "model")
    load_state(e1, e1_path, "student")
    additions = [(MIX, mix, mix_path), ("E1_u80", e1, e1_path)]
    groups = [archived[:2], *([x] for x in archived[2:]),
              *([(name, model.float().to(device).eval(), str(path))] for name, model, path in additions)]
    started = time.monotonic()
    rows = []
    for group in groups:
        devices = [model for _, model, _ in group]
        assert all(next(model.parameters()).dtype == torch.float32 for model in devices)
        times256 = measure(devices, 256, protocol["warmup"], protocol["repeats"], device)
        times512 = measure(devices, 512, protocol["warmup"], protocol["repeats"], device)
        for (name, model, path), small, large in zip(group, times256, times512):
            row = {
                "model": name, "parameters": parameter_count(model), "gmacs_256": count_macs(model)/1e9,
                "latency_256_ms": statistics.mean(small), "latency_512_ms": statistics.mean(large),
                "latency_256_std_ms": statistics.pstdev(small), "latency_512_std_ms": statistics.pstdev(large),
                "source": path,
            }
            print(row, flush=True)
            rows.append(row)
    match = {r["model"]: r for r in rows}
    assert match[MIX]["parameters"] == 3164944
    for old in prior["rows"]:
        row = match[old["model"]]
        assert row["parameters"] == old["parameters"] and row["gmacs_256"] == old["gmacs_256"]
    atomic_json(target, {
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "protocol": {**protocol, "torchscript": "archive only; current panel is Eager"},
        "rows": rows, "measurement_seconds": time.monotonic() - started, "finished_unix": time.time(),
        "archive_sha256": sha256(ARCHIVE), "archived_rows": prior["rows"],
        "mix_checkpoint_sha256": sha256(mix_path),
    })


if __name__ == "__main__":
    main()
