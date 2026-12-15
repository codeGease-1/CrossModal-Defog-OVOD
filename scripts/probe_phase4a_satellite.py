"""Evaluate locked satellite checkpoints across domains and intervene on frozen H."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from pphd.baselines.models import build_baseline
from pphd.data import RICE
from pphd.engine.trainer import _metric_batch
from pphd.models import JointThreePriorFusion, PrivilegedTeacher, PureRGBStudent
from scripts.evaluate_phase2a_clean624_cos import verify_dataset
from scripts.prepare_phase3c1_rrshid import FUSION as RR_FUSION, artifact
from scripts.prepare_phase3c2_closure import (
    MANIFEST, OUT, ROOT, SOURCE, TEST_COUNTS, atomic_json, cache_dir, manifest, read, sha256,
)
from scripts.run_phase3b_final_unified_hold80 import FUSIONS, checkpoint_path
from scripts.train_phase3c2_external import dataset

OUT_PROBE = ROOT / "runs/phase4a_ood_sft_hazydet_probe"
TIERS = ("Thin", "Moderate", "Thick", "Overall")
STUDENTS = ("S0", "E0_u80", "E1_u80", "E2_LL_J_u80")
BASELINES = ("GridDehazeNet", "MixDehazeNet-S", "DehazeFormer-S")


def archive(name):
    return read(ROOT / "reports" / f"{name}.json")


def satellite_dataset(domain, split):
    lock = manifest(domain)
    data = dict(dataset="satehaze1k" if domain == "sate" else domain,
                split_manifest=MANIFEST[domain])
    root = SOURCE[domain] if split == "test" else cache_dir(domain)
    value = dataset(data, split, root)
    if domain == "sate":
        verify_dataset(value, lock, split, root)
    elif split == "val":
        assert len(value) == 440
    else:
        assert len(value) == sum(TEST_COUNTS[domain].values())
    return value


def student_assets(domain):
    core = archive("phase3c1_rrshid_core_ladder")["runs"]
    closure = archive("phase3c2_external_sota_closure")["new_runs"]
    final = archive("phase3b_final_unified_hold80")["sate"]["runs"]
    fix = archive("phase3b_fix_hold80_verify")["runs"]["sate"]
    assets = {}
    for name in STUDENTS:
        if domain == "rrshid":
            arm = "S0_u80" if name == "S0" else name
            path, record = artifact(arm, "last"), core[arm]
        elif name == "S0":
            path = ROOT / "runs/hold80_cos20/sate/S0_hold80/checkpoints/last.pt"
            record = fix["S0_hold80"]
        elif name == "E0_u80":
            path = OUT["sate"] / name / "checkpoints/last.pt"
            record = closure["sate"][name]
        else:
            path, record = checkpoint_path("sate", name, "last"), final[name]
        assets[name] = (path, record["test"]["last"]["checkpoint_sha256"])
    return assets


def baseline_assets(domain):
    archive3b = archive("phase3b_rice1_and_clean624_baselines")["sate624_external"]
    closure = archive("phase3c2_external_sota_closure")["new_runs"]
    return {
        name: (OUT[domain] / name / "checkpoints/last.pt",
               closure[domain][name]["test"]["last"]["checkpoint_sha256"])
        if domain == "rrshid" or name == "MixDehazeNet-S"
        else (ROOT / "runs/satehaze1k_clean624_baselines" / name / "last.pt",
              archive3b[name]["test"]["last"]["sha256"])
        for name in BASELINES
    }


def verified_state(path, expected):
    assert path.name == "last.pt" and sha256(path) == expected, path
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["epoch"] in (99, 100), (path, state["epoch"])
    return state


@torch.inference_mode()
def ood(source, target):
    started = time.monotonic()
    rice = target == "rice"
    assets = student_assets(source)
    if rice:
        rice_lock = ROOT.parent / "datasets/RICE/rice1_split_manifest_seed42.json"
        assert read(rice_lock)["manifest_sha256"] == "0d9801f45def70ddffddc976164a37d2fe6b93da3ef993a531dd0e05cea3e147"
        data = RICE(ROOT.parent / "datasets/RICE", split="test", crop_size=None, split_manifest=rice_lock)
        assert len(data) == 100
        counts = {"Overall": 100}
    else:
        assets.update(baseline_assets(source))
        data = satellite_dataset(target, "test")
        counts = {**TEST_COUNTS[target], "Overall": len(data)}
    models = {}
    for name, (path, digest) in assets.items():
        external = name in BASELINES
        model = build_baseline(name) if external else PureRGBStudent()
        model.load_state_dict(verified_state(path, digest)["model" if external else "student"])
        models[name] = model.cuda().eval()
    values = defaultdict(list)
    loader = DataLoader(data, batch_size=1, num_workers=4, pin_memory=True)
    for batch in loader:
        x, y = (batch[k].cuda(non_blocking=True) for k in ("input", "target"))
        scores = []
        for name, model in models.items():
            prediction = model(x)
            if name in BASELINES:
                prediction = prediction.float().clamp(0, 1)
            p, s = _metric_batch(prediction, y)
            scores.append(torch.cat((p, s)))
        score = torch.stack(scores).cpu().numpy()
        values["Overall"].append(score)
        if not rice:
            values[batch["subset"][0]].append(score)
    assert {k: len(v) for k, v in values.items()} == counts
    table = {name: {} for name in models}
    for tier, per_image in values.items():
        arr = np.asarray(per_image, dtype=np.float64)
        assert np.isfinite(arr).all()
        for name, (psnr, ssim) in zip(models, arr.mean(axis=0)):
            table[name][tier] = {"count": len(arr), "psnr": psnr, "ssim": ssim}
    delta = {ref: {t: {m: table["E1_u80"][t][m] - table[ref][t][m]
                       for m in ("psnr", "ssim")} for t in counts} for ref in ("E0_u80", "S0")}
    result = dict(source=source, target=target, table=table, e1_minus=delta,
                  checkpoints={name: dict(path=str(path.relative_to(ROOT)), sha256=digest)
                               for name, (path, digest) in assets.items()},
                  seconds=time.monotonic()-started)
    atomic_json(OUT_PROBE / f"ood_{source}_to_{target}.json", result)
    print(source, target, result["seconds"], delta, flush=True)


class AffineSummary:
    """All-element moments and spatially sampled absolute quantiles."""
    def __init__(self):
        self.count = 0
        self.moments = []
        self.sample = []

    def add(self, tensor):
        flat = tensor.flatten(2)
        variance, mean = torch.var_mean(flat, correction=0)
        self.moments.append(torch.stack((mean, variance + mean.square())).cpu().numpy())
        self.count += flat.numel()
        length = flat.shape[-1]
        pos = ((torch.arange(min(64, length), device=flat.device) + 0.5)
               * length / min(64, length)).long()
        self.sample.append(flat.index_select(-1, pos).abs().cpu().numpy())
        return flat.numel()

    def result(self, weights):
        mean, second = np.average(self.moments, axis=0, weights=weights)
        sample = np.concatenate([piece.ravel() for piece in self.sample])
        p50, p95 = np.quantile(sample, (0.50, 0.95))
        return dict(mean=float(mean), std=float(np.sqrt(max(second - mean**2, 0))),
                    abs_p50=float(p50), abs_p95=float(p95),
                    elements=self.count, quantile_sample=int(sample.size))


@torch.inference_mode()
def sft(domain):
    started = time.monotonic()
    core = archive("phase3c1_rrshid_core_ladder")
    final = archive("phase3b_final_unified_hold80")
    arm = "T_priv_hold80"
    if domain == "sate":
        path = checkpoint_path("sate", arm, "last")
        fusion_path = FUSIONS["sate"]
        expect = final["sate"]["runs"][arm]["test"]["last"]["checkpoint_sha256"]
        fusion_hash = final["protocol"]["fusion_sha256"]["sate"]
        config = ROOT / f"configs/unified_hold80/sate/{arm}.yaml"
    else:
        path, fusion_path = artifact(arm, "last"), RR_FUSION
        expect = core["runs"][arm]["test"]["last"]["checkpoint_sha256"]
        fusion_hash = core["fusion"]["frozen_checkpoint_sha256"]
        config = ROOT / f"configs/rrshid_cluster_u80/{arm}.yaml"
    state = verified_state(path, expect)
    assert sha256(fusion_path) == fusion_hash
    frozen = torch.load(fusion_path, map_location="cpu", weights_only=False)["fusion"]
    assert state["fusion"].keys() == frozen.keys()
    assert all(torch.equal(state["fusion"][k], v) for k, v in frozen.items())
    cfg = yaml.safe_load(config.read_text())["teachers"]
    model = PrivilegedTeacher(cfg["base_dim"], cfg["depths"])
    model.load_state_dict(state["model"])
    model.cuda().eval()
    fusion = JointThreePriorFusion(**cfg["fusion"])
    fusion.load_state_dict(frozen)
    fusion.cuda().eval()
    stats = {}
    handles = []
    active = False

    def collect(name, layer):
        summaries = {field: AffineSummary() for field in ("gamma", "beta", "scale_minus_one")}
        weights = []
        stats[name] = (summaries, weights)

        def hook(module, args, affine):
            if active:
                gamma, beta = affine.chunk(2, dim=1)
                carrier = layer.prompt_gain * (args[0] * 2.0 - 1.0)
                weights.append(summaries["gamma"].add(gamma))
                summaries["beta"].add(beta)
                summaries["scale_minus_one"].add(gamma + carrier)
        return hook

    for name, layer in model.sft.items():
        handles.append(layer.affine.register_forward_hook(collect(name, layer)))
    generator = torch.Generator(device="cuda").manual_seed(42)
    vals, shifts = [], []
    data = satellite_dataset(domain, "val")
    for batch in DataLoader(data, batch_size=1, num_workers=4, pin_memory=True):
        x, y = (batch[k].cuda(non_blocking=True) for k in ("input", "target"))
        h = fusion(x)
        shuffled = h.flatten().index_select(0, torch.randperm(h.numel(), device=h.device,
                                                            generator=generator)).view_as(h)
        active = True
        original = model(x, h)
        active = False
        zero = model(x, torch.zeros_like(h))
        permuted = model(x, shuffled)
        predictions = (original, zero, permuted)
        vals.append(torch.cat([_metric_batch(out, y)[0] for out in predictions]).cpu().numpy())
        shifts.append(torch.stack([(out-original).abs().mean() for out in predictions[1:]]).cpu().numpy())
    for handle in handles:
        handle.remove()
    values = np.asarray(vals, dtype=np.float64)
    original, zero, shuffled = values.mean(axis=0)
    paired = values[:, 1:] - values[:, :1]
    layers = {name: {k: s.result(weights) for k, s in summaries.items()}
              for name, (summaries, weights) in stats.items()}
    result = dict(domain=domain, images=len(values), psnr=dict(original=original, zero=zero,
                  spatial_shuffle=shuffled), delta_psnr=dict(zero=zero-original, spatial_shuffle=shuffled-original),
                  paired_delta_p10_p50_p90=np.quantile(paired, (0.1, 0.5, 0.9), axis=0).T.tolist(),
                  output_rgb_mean_absolute_change=dict(zip(("zero", "spatial_shuffle"), np.mean(shifts, axis=0).tolist())),
                  affine=layers, checkpoint_sha256=expect, fusion_sha256=fusion_hash,
                  seconds=time.monotonic()-started)
    atomic_json(OUT_PROBE / f"sft_{domain}.json", result)
    print(domain, result["psnr"], result["delta_psnr"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("core", "rice"))
    args = parser.parse_args()
    OUT_PROBE.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.phase == "rice":
        for domain in ("rrshid", "sate"):
            ood(domain, "rice")
    else:
        ood("rrshid", "sate")
        ood("sate", "rrshid")
        sft("sate")
        sft("rrshid")


if __name__ == "__main__":
    main()
