"""Generate five single-factor variants from an E2 training configuration."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import yaml

VARIANTS = {
    "E2_no_LL_H": {"ll_weighting": "uniform"},
    "E2_HF_Tpriv": {"hf_target": "teacher"},
    "E2_LL_J": {"ll_target": "clean"},
    "E2_LL_rel": {"ll_weighting": "reliability"},
    "E2_LL_H_rel": {"ll_weighting": "h_reliability"},
}


def variants(anchor, diagnostics):
    dataset = "RICE1" if anchor["data"].get("dataset", "satehaze1k").lower() == "rice" else "SateHaze1k"
    gamma = diagnostics["datasets"][dataset]["recommended_gamma"]
    for name, overrides in VARIANTS.items():
        cfg = deepcopy(anchor)
        cfg["name"] = name
        cfg["distillation"].update(overrides)
        if overrides.get("ll_weighting") in {"reliability", "h_reliability"}:
            cfg["distillation"]["ll_reliability_gamma"] = gamma
        base = Path(anchor["training"]["output_dir"])
        cfg["training"]["output_dir"] = str(base.parent / "phase2" / name)
        cfg["training"]["resume"] = None
        yield name, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, default=Path("reports/phase1_subband_diag.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.anchor.read_text(encoding="utf-8"))
    diagnostics = json.loads(args.diagnostics.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, resolved in variants(cfg, diagnostics):
        with (args.output_dir / f"{name}.yaml").open("x", encoding="utf-8") as out:
            yaml.safe_dump(resolved, out, sort_keys=False)


if __name__ == "__main__":
    main()
