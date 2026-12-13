"""Evaluate the frozen H and both Phase 2A teacher checkpoints on SateHaze1k."""
import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import itertools
import json
import math
from pathlib import Path
import time

from torch.utils.data import DataLoader
import numpy as np
import torch
import yaml

from pphd.data import SateHaze1k
from pphd.engine.trainer import _metric_batch
from pphd.models import JointThreePriorFusion, PrivilegedTeacher, RGBTeacher
from scripts.evaluate_rice1_zero_tuning import sha256_file
from scripts.satehaze1k_scene_scan import read_manifest

TIERS = ("Thin", "Moderate", "Thick")
KINDS = ("best", "last")
CHANNELS = ("DCP", "contrast", "rgb_color_difference")


@dataclass
class GuidanceSummary:
    means: list = field(default_factory=list)
    pixels: int = 0
    at_floor: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int64))
    at_ceiling: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int64))
    w_min: np.ndarray = field(default_factory=lambda: np.full(3, np.inf))
    w_max: np.ndarray = field(default_factory=lambda: np.full(3, -np.inf))
    h_min: float = float("inf")
    h_max: float = float("-inf")

    def add(self, h, w):
        shapes = h.shape
        self.pixels += shapes[0] * shapes[-2] * shapes[-1]
        self.means.extend(torch.cat((h, w), dim=1).mean((-2, -1)).cpu().numpy())
        axes = (0, 2, 3)
        self.at_floor += (w <= 0.15001).sum(axes).cpu().numpy()
        self.at_ceiling += (w >= 0.69999).sum(axes).cpu().numpy()
        self.w_min = np.minimum(self.w_min, w.amin(axes).cpu().numpy())
        self.w_max = np.maximum(self.w_max, w.amax(axes).cpu().numpy())
        self.h_min = min(self.h_min, float(h.amin()))
        self.h_max = max(self.h_max, float(h.amax()))

    def finish(self):
        cols = np.asarray(self.means).T
        mean = cols.mean(axis=1, dtype=np.float64)
        low, med, high = np.percentile(cols, (10, 50, 90), axis=1)
        out = {"images": len(self.means), "pixels": self.pixels,
               "H": dict(mean=float(mean[0]), image_mean_p10=float(low[0]),
                         image_mean_p50=float(med[0]), image_mean_p90=float(high[0]),
                         min=self.h_min, max=self.h_max), "weights": {}}
        for i, name in enumerate(CHANNELS):
            j = i + 1
            out["weights"][name] = dict(mean=float(mean[j]),
                image_mean_p10=float(low[j]), image_mean_p50=float(med[j]), image_mean_p90=float(high[j]),
                min=float(self.w_min[i]), max=float(self.w_max[i]),
                floor_fraction=float(self.at_floor[i] / self.pixels), ceiling_fraction=float(self.at_ceiling[i] / self.pixels))
        return out


def read_epochs(path, teacher):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 100 or [row["epoch"] for row in rows] != list(range(100)):
        raise ValueError(f"Expected all 100 epochs: {path}")
    rates = [1e-6 + (2e-4 - 1e-6) * (1 + math.cos(math.pi * step / 100)) / 2 for step in range(101)]
    for epoch, row in enumerate(rows):
        actual, following = row["learning_rate"], row["next_learning_rate"]
        if not (math.isclose(actual, rates[epoch], rel_tol=1e-12) and
                math.isclose(following, rates[epoch + 1], rel_tol=1e-12)):
            raise ValueError(f"Unexpected scheduler transition at epoch {epoch + 1}: {path}")
    series = [
        row["validation_overall_psnr"] if teacher == "T_priv" else row["validation_overall_psnr_by_teacher"]["T_rgb"]
        for row in rows
    ]
    return rows, series


def checkpoint_paths(run, teacher, kind):
    rel = "T_rgb/checkpoints/T_rgb" if teacher == "T_rgb" else "T_priv/checkpoints"
    return run / rel / f"{kind}.pt"


def load_teachers(run, device, fusion_state):
    models, training = {}, {}
    for teacher, cls in (("T_rgb", RGBTeacher), ("T_priv", PrivilegedTeacher)):
        epoch_path = run / teacher / "metrics.jsonl"
        rows, vals = read_epochs(epoch_path, teacher)
        best = max(range(len(vals)), key=vals.__getitem__)
        training[teacher] = {
            "best_epoch_1_based": best + 1, "best_val_psnr": vals[best],
            "last_five_val_psnr": [dict(epoch=i + 1, psnr=vals[i], learning_rate=rows[i]["learning_rate"],
                                        end_learning_rate=rows[i]["next_learning_rate"]) for i in range(95, 100)],
            "last_five_val_psnr_range": max(vals[-5:]) - min(vals[-5:]),
            "last_five_val_psnr_max_adjacent_change": max(abs(a-b) for a, b in zip(vals[-5:], vals[-4:])),
            "best_minus_last_val_psnr": vals[best] - vals[-1],
            "learning_rate_curve": [dict(epoch=row["epoch"] + 1, start=row["learning_rate"],
                                         end=row["next_learning_rate"]) for row in rows],
            "logged_training_wall_seconds": sum(
                row["training_elapsed_seconds"]
                for index, row in enumerate(rows)
                if index == len(rows) - 1
                or rows[index + 1]["training_elapsed_seconds"] < row["training_elapsed_seconds"]
            ),
            "epoch_seconds_mean": float(np.mean([x["epoch_seconds"] for x in rows])),
            "epoch_seconds_median": float(np.median([x["epoch_seconds"] for x in rows])),
            "checkpoint_sha256": {}, "epoch_log": str(epoch_path),
        }
        for kind, expected_epoch in (("best", best), ("last", 99)):
            ck = checkpoint_paths(run, teacher, kind)
            artifact = torch.load(ck, map_location="cpu", weights_only=False)
            resume = (torch.load(run / "T_rgb/checkpoints" / f"{kind}.pt", map_location="cpu", weights_only=False)
                      if teacher == "T_rgb" else artifact)
            schedule = resume["scheduler"]
            assert resume["epoch"] == expected_epoch and schedule["last_epoch"] == expected_epoch + 1
            assert schedule["T_max"] == 100 and schedule["eta_min"] == 1e-6
            assert resume["optimizer"]["param_groups"][0]["lr"] == rows[expected_epoch]["next_learning_rate"]
            if artifact["epoch"] != expected_epoch:
                raise ValueError(f"Incorrect best/last checkpoint selection: {ck}")
            if teacher == "T_priv" and not all(torch.equal(w, artifact["fusion"][k]) for k, w in fusion_state.items()):
                raise ValueError(f"Frozen H differs from the teacher checkpoint: {ck}")
            model = cls(48, (1, 1, 1, 2)).to(device)
            model.load_state_dict(artifact["model"])
            models[teacher, kind] = model.eval().requires_grad_(False)
            training[teacher]["checkpoint_sha256"][kind] = sha256_file(ck)
    return models, training


def verify_dataset(data, manifest, split, root):
    found = {(p.relative_to(root).as_posix(), gt.relative_to(root).as_posix()) for p, gt, _, _ in data.samples}
    if split == "test":
        for tier, rows in manifest["test"].items():
            observed = {(p.relative_to(root).as_posix(), gt.relative_to(root).as_posix())
                        for p, gt, tag, _ in data.samples if tag == tier}
            expected = {(r["input"], r["target"]) for r in rows}
            if observed != expected:
                raise ValueError(f"Test tier directory disagrees with locked manifest: {tier}")
    elif found != {(v["input"], v["target"]) for v in manifest["val"]}:
        raise ValueError("Validation loader disagrees with locked manifest")
    assert len(found) == (135 if split == "test" else 158)


@torch.inference_mode()
def evaluate(root, manifest_path, run, fusion_config, calib):
    started = time.perf_counter()
    device = torch.device("cuda")
    cfg = yaml.safe_load(fusion_config.read_text(encoding="utf-8"))
    manifest = read_manifest(manifest_path)
    state = torch.load(calib, map_location="cpu", weights_only=False)["fusion"]
    fusion = JointThreePriorFusion(**cfg["teachers"]["fusion"]).to(device)
    fusion.load_state_dict(state)
    fusion.eval().requires_grad_(False)
    models, training = load_teachers(run, device, state)
    guidance = defaultdict(GuidanceSummary)
    sums = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    validate_timing = {}

    for split in ("val", "test"):
        start_split = time.perf_counter()
        data = SateHaze1k(root, split=split, crop_size=None, augment=False, clear_fraction=0, split_manifest=manifest_path)
        verify_dataset(data, manifest, split, root)
        val_tiers = {r["name"]: r["tier"] for r in manifest["val"]}
        for batch in DataLoader(data, batch_size=1, shuffle=False, num_workers=4, pin_memory=True):
            x, y = [batch[key].to(device, non_blocking=True) for key in ("input", "target")]
            h, w = fusion(x, return_weights=True)
            if not torch.allclose(w.sum(dim=1), torch.ones_like(h[:, 0]), rtol=0, atol=1e-6):
                raise ValueError("Fusion weights do not sum to one")
            guidance[split, "Overall"].add(h, w)
            tags = batch["subset"] if split == "test" else [val_tiers[name] for name in batch["name"]]
            for tier in set(tags):
                selected = [i for i, tag in enumerate(tags) if tag == tier]
                guidance[split, tier].add(h[selected], w[selected])
            if split != "test":
                continue
            for (teacher, kind), model in models.items():
                pred = model(x, h) if teacher == "T_priv" else model(x)
                psnr, ssim = _metric_batch(pred, y)
                values = torch.stack((psnr, ssim, torch.ones_like(psnr)), dim=1).cpu().numpy()
                for tier, row in zip(tags, values):
                    sums[teacher, kind, tier] += row
                    sums[teacher, kind, "Overall"] += row
        validate_timing[split] = time.perf_counter() - start_split
        print(f"{split} finished ({len(data)} pairs), wall seconds {validate_timing[split]:.2f}", flush=True)

    groups = {split: {name: guidance[split, name].finish() for name in (*TIERS, "Overall")}
              for split in ("val", "test")}
    tier_means = [groups["test"][name]["H"]["mean"] for name in TIERS]
    metrics = {}
    for teacher, kind, group in itertools.product(("T_rgb", "T_priv"), KINDS, (*TIERS, "Overall")):
        p, s, n = sums[teacher, kind, group]
        assert n == (135 if group == "Overall" else 45)
        metrics.setdefault(teacher, {}).setdefault(kind, {})[group] = dict(psnr=float(p/n), ssim=float(s/n), images=int(n))
    return {"device": torch.cuda.get_device_name(), "manifest_sha256": manifest["manifest_sha256"],
            "fusion_sha256": sha256_file(calib), "guidance": groups, "training": training,
            "H_test_mean_strictly_increasing": tier_means[0] < tier_means[1] < tier_means[2],
            "evaluation_wall_seconds": time.perf_counter() - started, "split_wall_seconds": validate_timing,
            "test": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "manifest", "run", "fusion-config", "fusion-checkpoint", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    result = evaluate(a.root.resolve(), a.manifest.resolve(), a.run.resolve(), a.fusion_config, a.fusion_checkpoint)
    with a.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
