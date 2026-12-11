"""Run the production student training step on one shared real batch per variant."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path

import torch
import yaml

from pphd.engine.trainer import StudentDistillationTrainer, _loaders, _seed_everything, _student_and_criterion
from pphd.models import JointThreePriorFusion, PrivilegedTeacher
from scripts.evaluate_rice1_zero_tuning import load_teacher, sha256_file
from scripts.prepare_phase2_configs import variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("project", "sate", "diagnostics", "legacy-loss", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    cfg = yaml.safe_load(Path("configs/gate2_students_v3/E2_priv_freq_H.yaml").read_text(encoding="utf-8"))
    diag = json.loads(args.diagnostics.read_text(encoding="utf-8"))
    _seed_everything(cfg["training"]["seed"])
    os.environ["SATEHAZE1K_ROOT"] = str(args.sate)
    loader, _ = _loaders(cfg)
    batch = next(iter(loader))
    device = torch.device("cuda")
    teacher_path = args.project / cfg["teacher_checkpoints"]["privileged"]
    fusion_path = args.project / cfg["fusion_checkpoint"]
    teachers = {"privileged": load_teacher(PrivilegedTeacher, teacher_path, device)}
    fusion = JointThreePriorFusion().to(device)
    state = torch.load(fusion_path, map_location=device, weights_only=False)
    fusion.load_state_dict(state.get("fusion", state))
    before = {str(p): sha256_file(p) for p in (teacher_path, fusion_path)}
    spec = importlib.util.spec_from_file_location("legacy_distill", args.legacy_loss)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    rows = {}
    variants_by_name = dict(variants(cfg, diag))
    for name, config in [("E2_legacy", cfg), ("E2", cfg), *variants_by_name.items()]:
        _seed_everything(cfg["training"]["seed"])
        channels = teachers["privileged"].feature_channels
        student, loss = _student_and_criterion(config, channels)
        if name == "E2_legacy":
            previous = legacy.PPHDDistillationLoss(student.feature_channels, channels, config["distillation"])
            previous.load_state_dict(loss.state_dict())
            loss = previous
        student, loss = student.to(device), loss.to(device)
        parameters = list(student.parameters()) + list(loss.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=config["training"]["learning_rate"], weight_decay=config["training"]["weight_decay"])
        runner = StudentDistillationTrainer(student, loss, fusion, teachers, optimizer, config["distillation"], device)
        metrics = runner.train_step(batch)
        assert all(math.isfinite(x) for x in metrics.values()), name
        grads = [p.grad for p in parameters if p.grad is not None]
        assert grads and all(torch.isfinite(g).all().item() for g in grads), name
        if name == "E2_legacy":
            expected = [g.clone() for g in grads]
        if name == "E2":
            assert metrics == rows["E2_legacy"]["losses"]
            assert len(expected) == len(grads) and all(torch.equal(a, b) for a, b in zip(expected, grads))
        rows[name] = {"losses": metrics, "finite_gradient_tensors": len(grads), "steps": runner.step}
        print(name, rows[name], flush=True)
    assert all(sha256_file(Path(p)) == h for p, h in before.items())
    payload = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "images": batch["name"],
               "shape": list(batch["input"].shape), "gamma": diag["datasets"]["SateHaze1k"]["recommended_gamma"],
               "legacy_default_E2_losses_and_gradients_bitwise_equal": True, "assets_sha256_verified_before_after": before, "variants": rows}
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
