"""Run one CUDA batch through the normal student entry point without saving a checkpoint."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml

from pphd.engine import trainer


class BatchComplete(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    assert cfg["mode"] == "student" and cfg["training"]["epochs"] == 100
    assert cfg["training"].get("resume") is None
    assert torch.cuda.is_available()
    report = {}
    build = trainer.build_training_scheduler
    train_step = trainer.StudentDistillationTrainer.train_step

    def remember_scheduler(optimizer, config):
        nonlocal scheduler
        scheduler = build(optimizer, config)
        assert scheduler.T_max == 100 and scheduler.eta_min == 1e-6
        assert optimizer.param_groups[0]["lr"] == 2e-4
        return scheduler

    def checked_step(student, batch):
        losses = train_step(student, batch)
        assert student.device.type == "cuda" and student.step == 1
        grads = [p.grad for group in student.optimizer.param_groups for p in group["params"] if p.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
        assert all(math.isfinite(value) for value in losses.values())
        start = student.optimizer.param_groups[0]["lr"]
        scheduler.step()
        report.update(config=str(args.config.resolve()), device=torch.cuda.get_device_name(),
                      input_shape=list(batch["input"].shape), optimizer_steps=student.step,
                      gradients_checked=len(grads), finite_gradients=True, losses=losses,
                      first_epoch_learning_rate=start, next_learning_rate=scheduler.get_last_lr()[0])
        raise BatchComplete

    scheduler = None
    with TemporaryDirectory(prefix="student_smoke_", dir=args.report.resolve().parent) as directory:
        scratch = Path(directory)
        cfg["training"]["output_dir"] = str(scratch / "run")
        tmp_cfg = scratch / "config.yaml"
        tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
        try:
            with patch.object(trainer, "build_training_scheduler", remember_scheduler), \
                    patch.object(trainer.StudentDistillationTrainer, "train_step", checked_step):
                trainer.run_training(tmp_cfg)
        except BatchComplete:
            pass
        else:
            raise RuntimeError("Training did not stop after one batch")
        assert not (scratch / "run/checkpoints").exists()
    with args.report.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
