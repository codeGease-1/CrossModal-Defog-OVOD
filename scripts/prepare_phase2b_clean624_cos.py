"""Generate the independent Cosine student configurations from frozen Phase 2A recipes."""
import argparse
import json
import math
from pathlib import Path

import yaml

from scripts.satehaze1k_scene_scan import read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("fixed-students", "manifest", "fixed-fusion", "run", "diag", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    manifest = args.manifest.resolve(strict=True)
    data = read_manifest(manifest)
    stats = json.loads(args.diag.read_text())["datasets"]["SateHaze1k"]
    assert data["counts"]["train"] == stats["splits"]["train"]["images"] == 624
    assert data["counts"]["val"] == stats["splits"]["val"]["images"] == 158
    gamma = stats["recommended_gamma"]
    assert gamma == math.log(2) / stats["splits"]["train"]["e_LL"]["median"]
    run = args.run.resolve()
    frozen_h = args.fixed_fusion.resolve(strict=True)
    checkpoints = {
        "rgb": run / "T_rgb/checkpoints/T_rgb/best.pt",
        "privileged": run / "T_priv/checkpoints/best.pt",
    }
    assert all(p.is_file() for p in checkpoints.values())
    assert not (run / "students").exists()
    arms = (
        "S0_baseline", "E0_rgb_distill_ctrl", "E1_priv_uniform", "E2_priv_freq_H",
        "E2_no_LL_H", "E2_HF_Tpriv", "E2_LL_J", "E2_LL_rel", "E2_LL_H_rel",
    )
    configs = {}
    for arm in arms:
        cfg = yaml.safe_load((args.fixed_students / (arm + ".yaml")).read_text())
        tr = cfg["training"]
        assert tr["epochs"] == 100 and tr["learning_rate"] == 2e-4 and tr["seed"] == 42
        assert cfg["data"]["crop_size"] == 256 and cfg["data"]["eval_split"] == "val"
        assert Path(cfg["data"]["split_manifest"]).resolve() == manifest
        assert tr.get("scheduler") is None and tr.get("resume") is None
        tr.update(output_dir=str(run / "students" / arm), scheduler="cosine", min_lr=1e-6)
        if cfg["active_teachers"]:
            assert set(cfg["active_teachers"]) == set(cfg["teacher_checkpoints"])
            cfg["teacher_checkpoints"] = {teacher: str(checkpoints[teacher]) for teacher in cfg["active_teachers"]}
        if "fusion_checkpoint" in cfg:
            assert Path(cfg["fusion_checkpoint"]).resolve() == frozen_h
        if "ll_reliability_gamma" in cfg["distillation"]:
            assert arm in {"E2_LL_rel", "E2_LL_H_rel"}
            cfg["distillation"]["ll_reliability_gamma"] = gamma
        configs[arm] = cfg

    reference = configs["E2_priv_freq_H"]
    for arm in arms[4:]:
        candidate = configs[arm]
        assert all(candidate[k] == reference[k] for k in ("student", "teacher_checkpoints", "fusion_checkpoint", "data"))
        assert {k: v for k, v in candidate["training"].items() if k != "output_dir"} == {
            k: v for k, v in reference["training"].items() if k != "output_dir"
        }
    for arm in ("E2_LL_rel", "E2_LL_H_rel"):
        assert configs[arm]["distillation"]["ll_reliability_gamma"] == gamma

    args.output.mkdir(parents=True, exist_ok=False)
    for arm, cfg in configs.items():
        path = args.output / f"{arm}.yaml"
        with path.open("x") as out:
            yaml.safe_dump(cfg, out, sort_keys=False)
        assert yaml.safe_load(path.read_text()) == cfg
        print(path)


if __name__ == "__main__":
    main()
