"""Prepare the frozen RRSHID protocol and byte-verified Train/Val cache."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "rrshid_cluster_u80"
RUN = ROOT / "runs" / PREFIX
CONFIG = ROOT / "configs" / PREFIX
SOURCE = ROOT.parent / "datasets/RRSHID"
MANIFEST = ROOT / "configs/rrshid_clean_cluster_split_seed42.json"
MANIFEST_ID = "dee72b199ff2b33d9c7739543beda6a49d429a894140714c76ddd73ac3b4119a"
CACHE = Path("/tmp") / f"{PREFIX}_{MANIFEST_ID[:12]}" / "dataset"
H, RGB, PRIV = "H_rrshid", "T_rgb_hold80", "T_priv_hold80"
STUDENTS = ("S0_u80", "E0_u80", "E1_u80", "E2_LL_J_u80")
ARMS = (H, RGB, PRIV, *STUDENTS)
FUSION = RUN / H / "fusion_calibrated.pt"
TEMPLATES = {
    H: "rice1_cos_locked/H.yaml",
    RGB: "rice1_cos_locked/teachers/T_rgb.yaml",
    PRIV: "unified_hold80/rice/T_priv_hold80.yaml",
    "S0_u80": "hold80_cos20/rice/S0.yaml",
    "E0_u80": "rice1_cos_locked/students/E0.yaml",
    "E1_u80": "unified_hold80/rice/E1_u80.yaml",
    "E2_LL_J_u80": "unified_hold80/rice/E2_LL_J_u80.yaml",
}
TEACHERS = {RGB: ("rgb", "T_rgb"), PRIV: ("privileged", "T_priv")}
DEPENDENCIES = {"E0_u80": RGB, "E1_u80": PRIV, "E2_LL_J_u80": PRIV}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, payload):
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    partial.replace(path)


def locked_manifest():
    data = read(MANIFEST)
    body = {k: v for k, v in data.items() if k != "manifest_sha256"}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == data["manifest_sha256"] == MANIFEST_ID
    assert [len(data[p]) for p in ("train", "val", "test")] == [2173, 440, 440]
    assert all(r["confirmed_overlap"] == 0 for r in data["verification"]["cross_split"].values())
    return data


def artifact(arm, kind):
    folder = RUN / arm / "checkpoints"
    if arm in TEACHERS:
        folder /= TEACHERS[arm][1]
    return folder / f"{kind}.pt"


def configs():
    CONFIG.mkdir(parents=True, exist_ok=True)
    config_hashes = {}
    for arm in ARMS:
        source = ROOT / "configs" / TEMPLATES[arm]
        cfg = yaml.safe_load(source.read_text())
        training = cfg["training"]
        assert cfg["data"]["crop_size"] == 256 and training["seed"] == 42
        cfg["data"].update(dataset="rrshid", root=str(CACHE), split_manifest=str(MANIFEST))
        training["output_dir"] = str(RUN / arm)
        if arm == H:
            assert training["epochs"] == 15 and training["learning_rate"] == 1e-3
            assert training["weight_decay"] == 1e-5 and training["batch_size"] == 8
        else:
            assert training["epochs"] == 100 and training["learning_rate"] == 2e-4
            assert training["min_lr"] == 1e-6 and training["weight_decay"] == 1e-4
            assert training["batch_size"] == (4 if arm in TEACHERS else 8)
            assert training.get("resume") is None and training["scheduler"] == "cosine"
            assert cfg["data"]["train_split"] == "train" and cfg["data"]["eval_split"] == "val"
            assert cfg["data"]["clear_fraction"] == 0.05
            training["hold_epochs"] = 80
        if arm == PRIV:
            assert training["freeze_fusion"] is True
            training["fusion_checkpoint"] = str(FUSION)
        if arm in STUDENTS:
            teacher = DEPENDENCIES.get(arm)
            cfg["name"] = arm
            if teacher:
                role = TEACHERS[teacher][0]
                assert cfg["active_teachers"] == [role]
                cfg["teacher_checkpoints"] = {role: str(artifact(teacher, "last"))}
                if teacher == PRIV:
                    assert "fusion_checkpoint" in cfg
                    cfg["fusion_checkpoint"] = str(FUSION)
            else:
                assert not cfg.get("active_teachers") and "teacher_checkpoints" not in cfg
        path = CONFIG / f"{arm}.yaml"
        content = yaml.safe_dump(cfg, sort_keys=False)
        if path.exists():
            assert path.read_text() == content, path
        else:
            with path.open("x") as stream:
                stream.write(content)
        config_hashes[str(path.relative_to(ROOT))] = sha256(path)
    return config_hashes


def cache_train_val(data):
    paths = [row[key] for split in ("train", "val") for row in data[split] for key in ("input", "target")]
    assert len(paths) == len(set(paths)) == 5226
    source_root = SOURCE.resolve()

    def copy_and_check(relative):
        source = (SOURCE / relative).resolve()
        assert source.is_relative_to(source_root)
        cached = CACHE / relative
        payload = source.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if not cached.is_file() or sha256(cached) != digest:
            cached.parent.mkdir(parents=True, exist_ok=True)
            pending = cached.with_suffix(".png.stage")
            pending.write_bytes(payload)
            assert sha256(pending) == digest
            pending.replace(cached)
        assert cached.stat().st_size == len(payload) and sha256(cached) == digest
        return relative, {"sha256": digest, "bytes": len(payload)}

    with ThreadPoolExecutor(16) as workers:
        index = {}
        for i, (relative, row) in enumerate(workers.map(copy_and_check, paths), 1):
            index[relative] = row
            if i % 1000 == 0:
                print(f"SHA-256 verified for {i:,}/{len(paths):,} Train/Val files", flush=True)
    assert {p.relative_to(CACHE).as_posix() for p in CACHE.rglob("*.png")} == set(paths)
    return index


def main():
    start = time.monotonic()
    RUN.mkdir(parents=True, exist_ok=True)
    manifest = locked_manifest()
    config_hashes = configs()
    index = cache_train_val(manifest)
    atomic_json(RUN / "cache_index.json", index)
    atomic_json(RUN / "preflight.json", {
        "manifest_sha256": MANIFEST_ID, "configs_sha256": config_hashes,
        "cache_index_sha256": sha256(RUN / "cache_index.json"),
        "cache_files": len(index), "cache_bytes": sum(row["bytes"] for row in index.values()),
        "cache_path": str(CACHE), "preflight_seconds": time.monotonic() - start,
    })
    print(f"{len(index):,} Train/Val files verified; all {len(config_hashes)} configs locked", flush=True)


if __name__ == "__main__":
    main()
