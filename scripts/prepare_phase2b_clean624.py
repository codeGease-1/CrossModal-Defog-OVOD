"""Resolve the nine clean624 student configurations. This script runs no model."""
from pathlib import Path
import argparse
import math
import json

import yaml
from scripts.prepare_phase2_configs import variants, VARIANTS
from scripts.satehaze1k_scene_scan import read_manifest

BASES = {
    "S0_baseline": "configs/gate2_v2/S0_baseline.yaml",
    "E0_rgb_distill_ctrl": "configs/gate2_students_v3/E0_rgb_distill_ctrl.yaml",
    "E1_priv_uniform": "configs/gate2_students_v3/E1_priv_uniform.yaml",
    "E2_priv_freq_H": "configs/gate2_students_v3/E2_priv_freq_H.yaml",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "manifest", "run", "diag", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    data_manifest = read_manifest(args.manifest)
    diagnostic = json.loads(args.diag.read_text(encoding="utf-8"))
    assert set(diagnostic["datasets"]) == {"SateHaze1k"}
    stats = diagnostic["datasets"]["SateHaze1k"]
    assert data_manifest["counts"]["train"] == stats["splits"]["train"]["images"] == 624
    assert data_manifest["counts"]["val"] == stats["splits"]["val"]["images"] == 158
    gamma = stats["recommended_gamma"]
    assert gamma == math.log(2) / stats["splits"]["train"]["e_LL"]["median"]
    run = args.run.resolve()
    targets = {
        "rgb": run / "T_rgb/checkpoints/T_rgb/best.pt",
        "privileged": run / "T_priv/checkpoints/best.pt",
    }
    fusion = run / "H/fusion_calibrated.pt"
    assert all(path.is_file() for path in (fusion, *targets.values()))
    assert not (run / "students").exists(), "Student output path must be fresh before Phase 2B"
    configs = {}
    for name, source in BASES.items():
        cfg = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
        cfg["data"].update(root=str(args.root.resolve()), split_manifest=str(args.manifest.resolve()))
        cfg["training"].update(output_dir=str(run / "students" / name), resume=None)
        assert cfg["training"]["epochs"] == 100 and cfg["training"]["seed"] == 42
        assert cfg["training"]["learning_rate"] == 2e-4 and "scheduler" not in cfg["training"]
        assert cfg["data"]["crop_size"] == 256 and cfg["data"]["eval_split"] == "val"
        if cfg["active_teachers"]:
            assert set(cfg["teacher_checkpoints"]) == set(cfg["active_teachers"])
            cfg["teacher_checkpoints"] = {teacher: str(targets[teacher]) for teacher in cfg["active_teachers"]}
        if cfg.get("fusion_checkpoint"):
            cfg["fusion_checkpoint"] = str(fusion)
        configs[name] = cfg

    anchor = configs["E2_priv_freq_H"]
    for name, cfg in variants(anchor, diagnostic):
        cfg["training"]["output_dir"] = str(run / "students" / name)
        assert {k: v for k, v in cfg["training"].items() if k != "output_dir"} == {
            k: v for k, v in anchor["training"].items() if k != "output_dir"
        }
        assert all(cfg[k] == anchor[k] for k in ("student", "data", "teacher_checkpoints", "fusion_checkpoint"))
        expected = dict(anchor["distillation"], **VARIANTS[name])
        if name in {"E2_LL_rel", "E2_LL_H_rel"}:
            expected["ll_reliability_gamma"] = gamma
        assert cfg["distillation"] == expected
        configs[name] = cfg

    assert len(configs) == 9
    args.output.mkdir(parents=True, exist_ok=False)
    for name, cfg in configs.items():
        out = args.output / f"{name}.yaml"
        with out.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(cfg, handle, sort_keys=False)
        assert yaml.safe_load(out.read_text()) == cfg
        print(out)


if __name__ == "__main__":
    main()
