from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pphd.baselines.models import build_baseline
from pphd.data import RICE, SateHaze1k
from pphd.engine.trainer import _metric_batch
from pphd.models import JointThreePriorFusion, PureRGBStudent


ROOT = Path("/root/gpufree-share/datasets")
OUT = Path("reports/raw_visual_pack")
BASELINES = ("GridDehazeNet", "FFA-Net", "DehazeFormer-S")


def load_student(path: str, device: torch.device) -> torch.nn.Module:
    model = PureRGBStudent().to(device).eval()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["student"])
    return model


def load_baselines(dataset: str, device: torch.device) -> dict[str, torch.nn.Module]:
    result = {}
    for name in BASELINES:
        path = Path("runs/sota_and_figs") / dataset / name / "best.pt"
        model = build_baseline(name).to(device).eval()
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        result[name] = model
    return result


def load_fusion(dataset: str, device: torch.device) -> JointThreePriorFusion:
    path = (
        "runs/gate2_students_v2/calibration/fusion_calibrated.pt"
        if dataset == "satehaze1k"
        else "runs/rice1_zero_tuning/calibration/fusion_calibrated.pt"
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("fusion", payload.get("model", payload))
    model = JointThreePriorFusion().to(device).eval()
    model.load_state_dict(state)
    return model


def make_dataset(dataset: str, subset: str | None):
    if dataset == "satehaze1k":
        return SateHaze1k(
            ROOT / "SateHaze1k", split="test", subsets=subset or "all",
            crop_size=None, augment=False, clear_fraction=0.0,
        )
    return RICE(
        ROOT / "RICE", split="test", crop_size=None, augment=False,
        clear_fraction=0.0, split_manifest=ROOT / "RICE/rice1_split_manifest_seed42.json",
    )


def tensor_to_png(tensor: torch.Tensor, path: Path) -> None:
    array = tensor.detach().float().clamp(0, 1).mul(255).round().byte()
    array = array.permute(1, 2, 0).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(path, format="PNG", compress_level=0)


def score(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    psnr, ssim = _metric_batch(prediction, target)
    return {"psnr": float(psnr[0]), "ssim": float(ssim[0])}


def run_dataset(dataset: str, device: torch.device) -> list[dict]:
    if dataset == "satehaze1k":
        groups = ("Thin", "Moderate", "Thick")
        student_paths = {
            "S0": "runs/gate2_students_v2/S0_baseline/checkpoints/best.pt",
            "E0": "runs/gate2_students_v3/E0_rgb_distill_ctrl/checkpoints/best.pt",
            "E2": "runs/gate2_students_v3/E2_priv_freq_H/checkpoints/best.pt",
        }
        per_group = 3
    else:
        groups = (None,)
        student_paths = {
            "S0": "runs/rice1_zero_tuning/students/S0_baseline/checkpoints/best.pt",
            "E0": "runs/rice1_zero_tuning/students/E0_rgb_distill_ctrl/checkpoints/best.pt",
            "E2": "runs/rice1_zero_tuning/students/E2_priv_freq_H/checkpoints/best.pt",
        }
        per_group = 6

    students = {name: load_student(path, device) for name, path in student_paths.items()}
    baselines = load_baselines(dataset, device)
    fusion = load_fusion(dataset, device)
    selected_records = []

    for group in groups:
        ds = make_dataset(dataset, group)
        candidates = []
        for index in range(len(ds)):
            item = ds[index]
            x = item["input"].unsqueeze(0).to(device)
            y = item["target"].unsqueeze(0).to(device)
            with torch.inference_mode():
                predictions = {
                    name: model(x).float().clamp(0, 1)
                    for name, model in {**students, **baselines}.items()
                }
            metrics = {name: score(pred, y) for name, pred in predictions.items()}
            margin = metrics["E2"]["psnr"] - metrics["S0"]["psnr"]
            candidates.append({"index": index, "name": item["name"], "subset": item["subset"], "margin": margin, "metrics": metrics})
        selected = sorted(candidates, key=lambda row: row["margin"], reverse=True)[:per_group]

        for record in selected:
            item = ds[record["index"]]
            x = item["input"].unsqueeze(0).to(device)
            y = item["target"].unsqueeze(0).to(device)
            with torch.inference_mode():
                predictions = {
                    name: model(x).float().clamp(0, 1)
                    for name, model in {**students, **baselines}.items()
                }
                h_map = fusion(x).float().clamp(0, 1)[0, 0].cpu().numpy().astype(np.float32)
            subset = str(item["subset"])
            folder = OUT / dataset / subset / str(item["name"])
            tensor_to_png(item["input"], folder / "hazy.png")
            tensor_to_png(item["target"], folder / "gt.png")
            for key, filename in (("S0", "s0.png"), ("E0", "e0.png"), ("E2", "e2.png"),
                                  ("GridDehazeNet", "grid.png"), ("FFA-Net", "ffa.png"),
                                  ("DehazeFormer-S", "dehazeformer.png")):
                tensor_to_png(predictions[key][0], folder / filename)
            np.save(folder / "H_map.npy", h_map, allow_pickle=False)
            metric_record = {
                "dataset": dataset,
                "subset": subset,
                "sample": str(item["name"]),
                "e2_minus_s0_psnr_db": record["margin"],
                "metrics": record["metrics"],
                "files": {
                    "hazy": "hazy.png", "ground_truth": "gt.png", "S0": "s0.png",
                    "E0": "e0.png", "E2": "e2.png", "GridDehazeNet": "grid.png",
                    "FFA-Net": "ffa.png", "DehazeFormer-S": "dehazeformer.png",
                    "H_map": "H_map.npy",
                },
            }
            (folder / "per_image_metrics.json").write_text(json.dumps(metric_record, indent=2) + "\n", encoding="utf-8")
            selected_records.append(metric_record)
        print(f"{dataset} {group or 'RICE1'}: exported {len(selected)} samples", flush=True)

    return selected_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUT / "manifest.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for inference using the saved models")
    device = torch.device("cuda")
    records = run_dataset("satehaze1k", device) + run_dataset("rice1", device)
    manifest = {"selection": "Top-3 per SateHaze1k severity by E2-S0 PSNR, Top-6 RICE1", "count": len(records), "samples": records}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} with {len(records)} samples")


if __name__ == "__main__":
    main()
