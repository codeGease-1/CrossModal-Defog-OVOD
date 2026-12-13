"""Freeze Phase 3B recipes and byte-verify their Train/Val read caches."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

import yaml

from pphd.data.rice import _canonical_manifest_sha

ROOT = Path(__file__).resolve().parents[1]
DISK = ROOT.parent
CONTROL = ROOT / "runs/phase3b_control"
RICE_RUN = ROOT / "runs/rice1_cos_locked"
SATE_RUN = ROOT / "runs/satehaze1k_clean624_baselines"
CONFIG = ROOT / "configs/rice1_cos_locked"
SATE_CONFIG = ROOT / "configs/satehaze1k_clean624_baselines/models.yaml"
RICE_ROOT = DISK / "datasets/RICE"
SATE_ROOT = DISK / "datasets/SateHaze1k"
RICE_MANIFEST = ROOT / "configs/rice1_zero_tuning/rice1_split_manifest_seed42.json"
SATE_MANIFEST = ROOT / "configs/satehaze1k_clean_split_manifest_seed42.json"
MODELS = ("AOD-Net", "GridDehazeNet", "FFA-Net", "DehazeFormer-S")
STUDENTS = ("S0", "E0", "E1", "E2", "E2_LL_J")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locked_manifests():
    rice = json.loads(RICE_MANIFEST.read_text())
    assert rice == json.loads((RICE_ROOT / RICE_MANIFEST.name).read_text())
    assert _canonical_manifest_sha(rice) == rice["manifest_sha256"] == "0d9801f45def70ddffddc976164a37d2fe6b93da3ef993a531dd0e05cea3e147"
    assert [len(rice[name]) for name in ("train", "val", "test")] == [360, 40, 100]
    sate = json.loads(SATE_MANIFEST.read_text())
    assert _canonical_manifest_sha(sate) == sate["manifest_sha256"] == "3c860f51fddfb144fc43ac4755cc3a19d1a12ff8700445cb32961ef506580fce"
    assert [len(sate[name]) for name in ("train", "val")] == [624, 158]
    assert {tier: len(rows) for tier, rows in sate["test"].items()} == dict(Thin=45, Moderate=45, Thick=45)
    return rice, sate


def stage_cache(root, manifest, prior=None):
    paths = sorted({root / row[key] for split in ("train", "val")
                    for row in manifest[split] for key in ("input", "target")})
    if prior is not None:
        assert set(prior) == {str(path) for path in paths}
    scratch = Path(tempfile.mkdtemp(prefix="pphd-phase3b-", dir="/tmp"))

    def stage(path):
        old = prior[str(path)] if prior is not None else None
        if old and Path(old["cache"]).is_file():
            cached = Path(old["cache"])
            assert sha256(cached) == old["sha256"] and cached.stat().st_size == old["bytes"]
            return str(path), old
        assert path.resolve().is_relative_to(root)
        original = path.read_bytes()
        digest = hashlib.sha256(original).hexdigest()
        assert old is None or old["sha256"] == digest
        cached = scratch / path.relative_to(root)
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(original)
        assert sha256(cached) == digest
        return str(path), {"cache": str(cached), "sha256": digest, "bytes": len(original)}

    with ThreadPoolExecutor(max_workers=12) as workers:
        result = dict(workers.map(stage, paths))
    if not any(str(scratch) in row["cache"] for row in result.values()):
        scratch.rmdir()
    return result


def yaml_write(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return path


def make_configs():
    old = ROOT / "configs/rice1_zero_tuning"
    base = ROOT / "configs/satehaze1k_clean624_cos_from_last/students"
    def rice_data():
        return {"dataset": "rice", "root": str(RICE_ROOT), "train_split": "train", "eval_split": "val",
                "split_manifest": str(RICE_MANIFEST), "crop_size": 256, "clear_fraction": 0.05}

    paths = []
    cfg = yaml.safe_load((old/"calibration.yaml").read_text())
    cfg["data"]["split_manifest"] = str(RICE_MANIFEST)
    paths.append(yaml_write(CONFIG/"H.yaml", cfg))
    fusion = RICE_RUN/"H/fusion_calibrated.pt"
    for name, template in (("T_rgb", "T_rgb"), ("T_priv", "T_priv_v3")):
        cfg = yaml.safe_load((old/f"teachers/{template}.yaml").read_text())
        cfg["data"] = rice_data()
        cfg.pop("fusion_checkpoint", None)
        cfg.pop("freeze_fusion", None)
        cfg["training"].update(scheduler="cosine", min_lr=1e-6, output_dir=str(RICE_RUN/"teachers"/name))
        if name == "T_priv":
            cfg["training"].update(fusion_checkpoint=str(fusion), freeze_fusion=True)
        paths.append(yaml_write(CONFIG/f"teachers/{name}.yaml", cfg))

    final = {}
    for name in STUDENTS:
        source = base/f"{name}.yaml"
        cfg = deepcopy(yaml.safe_load(source.read_text()))
        cfg["data"] = rice_data()
        cfg["training"]["output_dir"] = str(RICE_RUN/"students"/name)
        if name == "E0":
            cfg["teacher_checkpoints"] = {"rgb": str(RICE_RUN/"teachers/T_rgb/checkpoints/T_rgb/last.pt")}
        elif name != "S0":
            cfg["teacher_checkpoints"] = {"privileged": str(RICE_RUN/"teachers/T_priv/checkpoints/T_priv/last.pt")}
            cfg["fusion_checkpoint"] = str(fusion)
        assert cfg["training"]["seed"] == 42 and cfg["training"]["epochs"] == 100
        assert cfg["training"]["scheduler"] == "cosine" and cfg["training"]["min_lr"] == 1e-6
        assert cfg["training"]["learning_rate"] == 2e-4 and cfg["training"]["resume"] is None
        final[name] = cfg
        paths.append(yaml_write(CONFIG/f"students/{name}.yaml", cfg))

    anchor = deepcopy(final["E2"])
    anchor["distillation"]["ll_target"] = "clean"
    anchor["name"] = "E2_LL_J"
    anchor["training"]["output_dir"] = final["E2_LL_J"]["training"]["output_dir"]
    assert anchor == final["E2_LL_J"]

    specs = {
        "dataset": "satehaze1k", "root": str(SATE_ROOT), "manifest": str(SATE_MANIFEST),
        "seed": 42, "epochs": 100, "crop_size": 256, "batch_size": 8, "workers": 8,
        "learning_rate": 2e-4, "weight_decay": 1e-4, "optimizer": "AdamW",
        "scheduler": "constant", "selection": "validation_overall_psnr",
        "models": {name: {"amp": "bf16" if name=="FFA-Net" else "none",
                          "micro_batch_size": 2 if name=="FFA-Net" else 8,
                          "output": str(SATE_RUN/name)} for name in MODELS},
    }
    paths.append(yaml_write(SATE_CONFIG, specs))
    return paths


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    rice, sate = locked_manifests()
    paths = make_configs()
    prior_path = DISK/"CrossModal-Defog-OVOD-satehaze1k_clean624_cos_from_last/evidence/train_val_cache.json"
    prior = json.loads(prior_path.read_text())
    for name, root, payload, reference in (("rice", RICE_ROOT, rice, None), ("sate", SATE_ROOT, sate, prior)):
        index = stage_cache(root, payload, reference)
        with (CONTROL/f"{name}_cache.json").open("x",encoding="utf-8") as out:
            json.dump(index,out)
        print(name, len(index), sum(row["bytes"] for row in index.values()), flush=True)
    record = {"config_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in paths},
              "manifest_sha256": {"rice": rice["manifest_sha256"], "sate": sate["manifest_sha256"]}}
    (CONTROL/"preflight.json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record,indent=2))


if __name__ == "__main__":
    main()
