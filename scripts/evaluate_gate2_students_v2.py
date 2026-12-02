import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from pphd.data import SateHaze1k
from pphd.engine.trainer import _metric_batch
from pphd.models import PureRGBStudent
from pphd.models.blocks import parameter_count


def evaluate(model, root, split, subset, device):
    dataset = SateHaze1k(root, split=split, subsets=subset, crop_size=None, augment=False, clear_fraction=0.0)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=device.type == "cuda")
    psnr_values = []
    ssim_values = []
    with torch.inference_mode():
        for batch in loader:
            rgb = batch["input"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            psnr, ssim = _metric_batch(model(rgb), target)
            psnr_values.append(float(psnr[0].cpu()))
            ssim_values.append(float(ssim[0].cpu()))
    return {"count": len(dataset), "psnr": sum(psnr_values) / len(psnr_values), "ssim": sum(ssim_values) / len(ssim_values)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-pressure-tests", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reports = {}
    for config_path in args.configs:
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        name = config["name"]
        root = config["data"]["root"]
        root = str(root).replace("$SATEHAZE1K_ROOT", "/root/gpufree-share/datasets/SateHaze1k")
        if name.startswith("G") and not args.include_pressure_tests:
            continue
        subsets = ("Thick",) if name.startswith("G") else ("Thin", "Moderate", "Thick")
        reports[name] = {}
        run_dir = Path(config["training"]["output_dir"])
        for selection in ("best", "last"):
            checkpoint = run_dir / "checkpoints" / f"{selection}.pt"
            state = torch.load(checkpoint, map_location=device, weights_only=False)
            model = PureRGBStudent(**config.get("student", {})).to(device)
            model.load_state_dict(state["student"])
            model.eval()
            by_subset = {subset: evaluate(model, root, "test", subset, device) for subset in subsets}
            if not name.startswith("G"):
                total = sum(by_subset[subset]["count"] for subset in subsets)
                by_subset["Overall"] = {
                    "count": total,
                    "psnr": sum(by_subset[s]["psnr"] * by_subset[s]["count"] for s in subsets) / total,
                    "ssim": sum(by_subset[s]["ssim"] * by_subset[s]["count"] for s in subsets) / total,
                }
            reports[name][selection] = by_subset
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(reports, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
