"""Pin the nine Phase 2B student recipes to the frozen epoch-100 teachers."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import yaml

from scripts.prepare_phase2_configs import VARIANTS
from scripts.satehaze1k_scene_scan import read_manifest

PREFIX = "satehaze1k_clean624_cos_from_last"
ROOT = Path(__file__).resolve().parents[1]
DISK = ROOT.parent
FIXED = DISK / "CrossModal-Defog-OVOD-satehaze1k_clean624"
COS = DISK / "CrossModal-Defog-OVOD-satehaze1k_clean624_cos"
CONFIG = ROOT / "configs" / PREFIX / "students"
RUN = ROOT / "runs" / PREFIX / "students"
MANIFEST = FIXED / "configs/satehaze1k_clean_split_manifest_seed42.json"
FUSION = FIXED / "runs/satehaze1k_clean624/H/fusion_calibrated.pt"
TEACHERS = {
    "rgb": COS / "runs/satehaze1k_clean624_cos/T_rgb/checkpoints/T_rgb/last.pt",
    "privileged": COS / "runs/satehaze1k_clean624_cos/T_priv/checkpoints/last.pt",
}
EXPECTED_HASH = {
    MANIFEST: "2730b6c55bb88543a7786a10940d77b114c8fb37aee6b8a282fb8d78b827274a",
    FUSION: "8ef308ea9094ead6c6a34aacb960014055273f4368ffbd92fe835819a3efb653",
    TEACHERS["rgb"]: "ea1312a91c476910f424890cc953727ab5aa0dc869a36ca68160d2ed6d4c341d",
    TEACHERS["privileged"]: "384a83890034d578c22fd409f69e35945855e4e684e2a4f4b999e5e4f02b5489",
}
MANIFEST_ID = "3c860f51fddfb144fc43ac4755cc3a19d1a12ff8700445cb32961ef506580fce"
GAMMA = 16.52925366
SOURCES = {
    "S0": "S0_baseline", "E0": "E0_rgb_distill_ctrl", "E1": "E1_priv_uniform", "E2": "E2_priv_freq_H",
    **{arm: arm for arm in VARIANTS},
}
ARMS = tuple(SOURCES)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_assets():
    hashes = {str(path): sha256(path) for path in EXPECTED_HASH}
    assert hashes == {str(path): digest for path, digest in EXPECTED_HASH.items()}
    data = read_manifest(MANIFEST)
    assert data["manifest_sha256"] == MANIFEST_ID
    assert (len(data["train"]), len(data["val"])) == (624, 158)
    assert {tier: len(rows) for tier, rows in data["test"].items()} == dict(Thin=45, Moderate=45, Thick=45)
    return hashes


def expected_configs():
    source_dir = COS / "configs/satehaze1k_clean624_cos/students"
    configs = {}
    common = None
    for name, source in SOURCES.items():
        config = yaml.safe_load((source_dir / f"{source}.yaml").read_text())
        assert config["name"] == source and config["mode"] == "student"
        config["name"] = name
        training = config["training"]
        for key, value in {
            "seed": 42, "epochs": 100, "batch_size": 8, "num_workers": 8, "learning_rate": 2e-4,
            "weight_decay": 1e-4, "scheduler": "cosine", "min_lr": 1e-6, "resume": None,
        }.items():
            assert training[key] == value, (name, key, training[key])
        training["output_dir"] = str(RUN / name)
        data = config["data"]
        assert data["root"] == str(DISK / "datasets/SateHaze1k")
        assert data["split_manifest"] == str(MANIFEST)
        assert (data["train_split"], data["eval_split"], data["crop_size"]) == ("train", "val", 256)
        assert data.get("dataset", "satehaze1k").lower() == "satehaze1k"
        required = [] if name == "S0" else ["rgb"] if name == "E0" else ["privileged"]
        assert config["active_teachers"] == required
        if required:
            assert set(config["teacher_checkpoints"]) == set(required)
            for role in required:
                assert Path(config["teacher_checkpoints"][role]) == TEACHERS[role].with_name("best.pt")
            config["teacher_checkpoints"] = {role: str(TEACHERS[role]) for role in required}
        else:
            assert not config.get("teacher_checkpoints")
        if required == ["privileged"]:
            assert Path(config["fusion_checkpoint"]) == FUSION
        else:
            assert "fusion_checkpoint" not in config
        if name in {"E2_LL_rel", "E2_LL_H_rel"}:
            config["distillation"]["ll_reliability_gamma"] = GAMMA
        identity = (data, config["student"], config["teachers"],
                    {key: value for key, value in training.items() if key != "output_dir"})
        if common is None:
            common = identity
        assert identity == common, name
        configs[name] = config

    anchor = configs["E2"]
    assert anchor["distillation"]["privileged_output_frequency_split"]
    assert anchor["distillation"]["use_h_guidance"]
    assert {"ll_target", "ll_weighting", "hf_target"}.isdisjoint(anchor["distillation"])
    for name, factor in VARIANTS.items():
        expected = deepcopy(anchor)
        expected["name"] = name
        expected["training"]["output_dir"] = str(RUN / name)
        expected["distillation"].update(factor)
        if name in {"E2_LL_rel", "E2_LL_H_rel"}:
            expected["distillation"]["ll_reliability_gamma"] = GAMMA
        assert configs[name] == expected, name
    return configs


def verify_configs():
    expected = expected_configs()
    assert {path.stem for path in CONFIG.glob("*.yaml")} == set(expected)
    for arm, config in expected.items():
        assert yaml.safe_load((CONFIG / f"{arm}.yaml").read_text()) == config, arm


def main():
    hashes = verify_assets()
    configs = expected_configs()
    CONFIG.mkdir(parents=True, exist_ok=False)
    for arm, config in configs.items():
        with (CONFIG / f"{arm}.yaml").open("x") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
    verify_configs()
    print(json.dumps({"configs": list(configs), "gamma": GAMMA, "input_sha256": hashes}, indent=2))


if __name__ == "__main__":
    main()
