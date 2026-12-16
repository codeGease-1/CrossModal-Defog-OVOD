"""Run fixed teacher interventions, student deployment checks and zero-shot metrics."""
from collections import defaultdict
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pphd.data import RICE
from pphd.engine.trainer import _metric_batch
from pphd.models import PrivilegedTeacher, PureRGBStudent
from pphd.paired_veil import POOL, PairedVeil, pooled_residual
from scripts.benchmark_efficiency import count_macs, measure, parameter_count
from scripts.evaluate_phase2a_clean624_cos import verify_dataset
from scripts.prepare_phase3c2_closure import ROOT, SOURCE, TEST_COUNTS, atomic_json, manifest, read, sha256
from scripts.probe_phase4a_satellite import TIERS, satellite_dataset, student_assets, verified_state
from scripts.run_phase4_pivot_truelupi import ARMS, CONFIG, RUN, TEACHER, history_at, make_dataset, val_score

KIND = ("last", "best")
MODES = ("oracle", "zero", "shuffled")
CANDIDATES = ARMS[1:]
OOD_DIRECTIONS = ("rrshid", "rice")


class Metrics:
    def __init__(self):
        self.values = defaultdict(list)

    def add(self, group, score):
        self.values["Overall"].append(score)
        if group != "Overall":
            self.values[group].append(score)

    def summarize(self, counts):
        assert {k: len(v) for k, v in self.values.items()} == counts
        summary = {}
        for group, observations in self.values.items():
            values = np.asarray(observations, dtype=np.float64)
            assert np.isfinite(values).all()
            avg = values.mean(axis=0)
            summary[group] = dict(count=len(values), psnr=float(avg[0]), ssim=float(avg[1]))
        return summary


def load_arm(arm, kind, protocol):
    path = RUN / arm / "checkpoints" / f"{kind}.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    cls, key = (PrivilegedTeacher, "model") if arm == TEACHER else (PureRGBStudent, "student")
    model = cls()
    model.load_state_dict(state[key], strict=True)
    rows = history_at(RUN / arm / "metrics.jsonl")
    expected = 99 if kind == "last" else max(range(100), key=lambda i: val_score(arm, rows[i]))
    assert state["epoch"] == expected
    assert sha256(CONFIG / f"{arm}.yaml") == protocol["configs_sha256"][arm]
    if arm == TEACHER:
        assert set(state["fusion"]) == {"scale"}
        assert state["fusion"]["scale"].item() == protocol["calibration"]["s_train"]
        if kind == "last":
            assert sha256(path) == read(RUN / "teacher_frozen.json")["last_sha256"]
    else:
        assert any("aux_veil_head" in k for k in state["criterion"]) == (arm == "E_lupi_aux")
        assert not any("aux_veil_head" in k for k in state["student"])
    record = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "epoch": expected+1}
    return model.cuda().eval(), record


def data_of(domain):
    if domain == "rice":
        lock = ROOT.parent / "datasets/RICE/rice1_split_manifest_seed42.json"
        assert read(lock)["manifest_sha256"] == "0d9801f45def70ddffddc976164a37d2fe6b93da3ef993a531dd0e05cea3e147"
        data = RICE(lock.parent, split="test", crop_size=None, split_manifest=lock)
        assert len(data) == 100
        return data, {"Overall": 100}
    data = satellite_dataset(domain, "test")
    return data, {**TEST_COUNTS[domain], "Overall": len(data)}


def split_loader(data):
    return DataLoader(data, batch_size=1, num_workers=4, pin_memory=True)


@torch.inference_mode()
def evaluate_teacher(protocol):
    model, artifact = load_arm(TEACHER, "last", protocol)
    scale = protocol["calibration"]["s_train"]
    veil = PairedVeil(scale).cuda()
    generator = torch.Generator(device="cuda").manual_seed(42)
    results = {}
    for split in ("val", "test"):
        root = protocol["local_cache"] if split == "val" else SOURCE["sate"]
        data = make_dataset(split, root)
        verify_dataset(data, manifest("sate"), split, data.root)
        counts = {"Overall": 158} if split == "val" else {**TEST_COUNTS["sate"], "Overall": 135}
        acc = {mode: Metrics() for mode in MODES}
        veil_values = defaultdict(list)
        for batch in split_loader(data):
            rgb, clear = (batch[k].cuda(non_blocking=True) for k in ("input", "target"))
            oracle = veil(rgb, clear)
            # Shuffle the low-resolution cells, then apply the same interpolation and crop.
            coarse = (veil.scale * pooled_residual(rgb, clear)).clamp_(0, 1)
            indices = torch.randperm(coarse.numel(), generator=generator, device="cuda")
            permuted = coarse.flatten().index_select(0, indices).view_as(coarse)
            shuffled = F.interpolate(permuted, scale_factor=POOL, mode="bilinear", align_corners=False)
            shuffled = shuffled[..., :rgb.shape[-2], :rgb.shape[-1]]
            packed = []
            for guide in (oracle, torch.zeros_like(oracle), shuffled):
                packed.append(torch.cat(_metric_batch(model(rgb, guide), clear)))
            packed.append(torch.stack((oracle.mean(), (coarse >= 1).float().mean())))
            values = torch.stack(packed).cpu().numpy()
            group = "Overall" if split == "val" else batch["subset"][0]
            for mode, sample in zip(MODES, values[:3]):
                acc[mode].add(group, sample)
            veil_values["Overall"].append(values[3])
            if group != "Overall":
                veil_values[group].append(values[3])
        metrics = {mode: v.summarize(counts) for mode, v in acc.items()}
        veil_stats = {}
        for tier, samples in veil_values.items():
            arr = np.asarray(samples, dtype=np.float64)
            veil_stats[tier] = dict(mean=arr[:, 0].mean(), per_image_mean_std=arr[:, 0].std(),
                                   saturated_coarse_cell_fraction_mean=arr[:, 1].mean(),
                                   count=len(samples))
        results[split] = dict(metrics=metrics, veil=veil_stats)
    return dict(checkpoint=artifact, split=results, shuffle="within-image 8x8 pooled-cell permutation; seed 42")


@torch.inference_mode()
def evaluate_students(domain, models):
    data, counts = data_of(domain)
    memberships = ("last", "best") if domain == "sate" else ("last",)
    keys = [(arm, kind) for arm in CANDIDATES for kind in memberships]
    accumulators = {key: Metrics() for key in keys}
    for batch in split_loader(data):
        rgb, clear = (batch[k].cuda(non_blocking=True) for k in ("input", "target"))
        values = torch.stack([torch.cat(_metric_batch(models[k](rgb), clear)) for k in keys]).cpu().numpy()
        tier = "Overall" if domain == "rice" else batch["subset"][0]
        for key, value in zip(keys, values):
            accumulators[key].add(tier, value)
    return {arm: {kind: accumulators[arm, kind].summarize(counts) for kind in memberships}
            for arm in CANDIDATES}


def deployment(models):
    path, digest = student_assets("sate")["E0_u80"]
    reference = PureRGBStudent()
    reference.load_state_dict(verified_state(path, digest)["student"])
    names = ("E0_u80", *CANDIDATES)
    arms = [reference.cuda().eval(), *(models[a, "last"] for a in CANDIDATES)]
    keys = set(reference.state_dict())
    assert all(set(m.state_dict()) == keys for m in arms)
    output = {}
    for name, model in zip(names, arms):
        row = dict(parameters=parameter_count(model), macs_256=count_macs(model))
        assert row == dict(parameters=1511814, macs_256=4740786176)
        if name in CANDIDATES:
            path = RUN / name / "student_last_inference.pt"
            if not path.exists():
                torch.save({"student": {k: v.cpu() for k, v in model.state_dict().items()}}, path.with_suffix(".pending"))
                path.with_suffix(".pending").replace(path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert set(checkpoint) == {"student"}
            assert all(torch.equal(v, checkpoint["student"][k]) for k, v in model.cpu().state_dict().items())
            model.cuda()
            row["inference_checkpoint"] = dict(path=str(path.relative_to(ROOT)), sha256=sha256(path))
        output[name] = row
    device = torch.device("cuda")
    for size in (256, 512):
        for name, samples in zip(names, measure(arms, size, 50, 200, device)):
            output[name][f"milliseconds_{size}"] = statistics.mean(samples)
    return output


def main():
    started = time.monotonic()
    assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    stages = history_at(RUN / "stages.jsonl")
    assert stages[-1]["stage"] == "training_complete"
    protocol = read(RUN / "preflight.json")
    hashes, models = {}, {}
    for arm in CANDIDATES:
        hashes[arm] = {}
        for kind in KIND:
            models[arm, kind], hashes[arm][kind] = load_arm(arm, kind, protocol)
    technical = deployment(models)
    teacher = evaluate_teacher(protocol)
    atomic_json(RUN / "teacher_probe.json", teacher)
    print("Teacher interventions complete", flush=True)
    results = {}
    for domain in ("sate", *OOD_DIRECTIONS):
        results[domain] = evaluate_students(domain, models)
        atomic_json(RUN / f"students_{domain}.json", results[domain])
        print(f"{domain} students complete", flush=True)
    atomic_json(RUN / "evaluation.json", dict(teacher=teacher, students=results, deployments=technical,
                                                student_checkpoint_sha256=hashes,
                                                seconds=time.monotonic()-started))


if __name__ == "__main__":
    main()
