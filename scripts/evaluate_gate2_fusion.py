import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from pphd.data import SateHaze1k
from pphd.models import JointThreePriorFusion


def summarize(model, root, device):
    result = {}
    for subset in ("Thin", "Moderate", "Thick"):
        dataset = SateHaze1k(root, split="test", subsets=subset, crop_size=None, augment=False, clear_fraction=0.0)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=device.type == "cuda")
        h_values = []
        weight_values = []
        with torch.inference_mode():
            for batch in loader:
                rgb = batch["input"].to(device, non_blocking=True)
                guidance, weights = model(rgb, return_weights=True)
                h_values.append(guidance.flatten().float().cpu())
                weight_values.append(weights[0].flatten(1).float().mean(1).cpu())
        h = torch.cat(h_values)
        weights = torch.stack(weight_values)
        result[subset] = {
            "count": len(dataset),
            "h_mean": float(h.mean()),
            "h_p10": float(torch.quantile(h, 0.10)),
            "h_p50": float(torch.quantile(h, 0.50)),
            "h_p90": float(torch.quantile(h, 0.90)),
            "h_min": float(h.min()),
            "h_max": float(h.max()),
            "prior_weight_means": [float(value) for value in weights.mean(0)],
            "prior_weight_min": [float(value) for value in weights.min(0).values],
            "prior_weight_max": [float(value) for value in weights.max(0).values],
        }
    means = [result[subset]["h_mean"] for subset in ("Thin", "Moderate", "Thick")]
    result["checks"] = {
        "strict_h_monotonicity": means[0] < means[1] < means[2],
        "all_weights_within_0.15_0.70": all(
            min(result[subset]["prior_weight_min"]) >= 0.15 - 1e-6
            and max(result[subset]["prior_weight_max"]) <= 0.70 + 1e-6
            for subset in ("Thin", "Moderate", "Thick")
        ),
        "weight_sums_close_to_one": all(
            abs(sum(result[subset]["prior_weight_means"]) - 1.0) < 1e-5
            for subset in ("Thin", "Moderate", "Thick")
        ),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--initial-checkpoint", required=True)
    parser.add_argument("--final-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = os.path.expandvars(config["data"]["root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = config.get("teachers", {}).get("fusion", {})
    reports = {}
    for label, path in (("random_initialization", args.initial_checkpoint), ("calibrated", args.final_checkpoint)):
        model = JointThreePriorFusion(**model_config).to(device)
        state = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(state.get("fusion", state))
        model.eval()
        reports[label] = summarize(model, root, device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(reports, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
