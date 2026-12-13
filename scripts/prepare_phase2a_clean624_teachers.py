"""Resolve Phase 2A H and teacher configurations without changing the archived recipe."""
import json
from pathlib import Path

import yaml

base = Path.cwd()
root = Path("/root/gpufree-share/datasets/SateHaze1k")
run = base / "runs/satehaze1k_clean624"
cfg_dir = base / "configs/satehaze1k_clean624"
manifest = base / "configs/satehaze1k_clean_split_manifest_seed42.json"
cfg_dir.mkdir(exist_ok=True)
fusion = run / "H" / "fusion_calibrated.pt"
inputs = (
    ("H", "configs/gate2_v2/calibration.yaml"),
    ("T_rgb", "configs/gate1_teachers.yaml"),
    ("T_priv", "configs/gate1_tpriv_v3.yaml"),
)
resolved = {}
for key, source in inputs:
    cfg = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
    cfg["data"].update(root=str(root), split_manifest=str(manifest))
    settings = cfg["training"]
    assert settings["seed"] == 42 and cfg["data"]["crop_size"] == 256
    if key != "H":
        assert settings["epochs"] == 100 and settings["learning_rate"] == 2e-4 and "scheduler" not in settings
        assert cfg["data"]["eval_split"] == "val"
        settings.update(output_dir=str(run / key), resume=None)
    else:
        assert settings["epochs"] == 15 and settings["learning_rate"] == 0.001
    if key == "T_rgb":
        settings["teacher_selection"] = ["rgb"]
    elif key == "T_priv":
        cfg["fusion_checkpoint"] = str(fusion)
    out = cfg_dir / f"{key}.yaml"
    with out.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False)
    resolved[key] = {"config": str(out), "archived_config": source}
print(json.dumps(resolved, indent=2))
