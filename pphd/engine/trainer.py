import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from pphd.data import SateHaze1k
from pphd.losses import PPHDDistillationLoss
from pphd.losses.distill import CharbonnierLoss, edge_loss, ssim_loss
from pphd.models import (
    CleanTeacher,
    GrayTeacher,
    JointThreePriorFusion,
    PrivilegedTeacher,
    PureRGBStudent,
    RGBTeacher,
)


def freeze_module(module: torch.nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None


def save_checkpoint(path: str | Path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path, device: torch.device) -> dict:
    return torch.load(path, map_location=device, weights_only=False)


def _rng_checkpoint() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _charbonnier_edge(
    prediction: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pixel = CharbonnierLoss()(prediction, target)
    edge = edge_loss(prediction, target)
    return pixel + 0.05 * edge, {"pixel": pixel, "edge": edge}


def _metric_batch(
    prediction: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    mse = (prediction.clamp(0, 1) - target).square().mean(dim=(1, 2, 3))
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-10))
    scores = []
    for index in range(prediction.shape[0]):
        scores.append(1.0 - ssim_loss(prediction[index : index + 1], target[index : index + 1]))
    return psnr, torch.stack(scores)


def _to_device(batch: dict, device: torch.device):
    rgb = batch["input"].to(device, non_blocking=True)
    target = batch["target"].to(device, non_blocking=True)
    clear_mask = torch.as_tensor(
        batch["clear_identity"], device=device, dtype=torch.bool
    )
    return rgb, target, clear_mask


def _serialize_losses(losses: dict[str, torch.Tensor]) -> dict[str, float]:
    return {name: float(value.detach().cpu()) for name, value in losses.items()}


def evaluate_student(model, loader, device) -> dict[str, dict[str, float]]:
    model.eval()
    accumulators: dict[str, list[float]] = {}
    with torch.inference_mode():
        for batch in loader:
            rgb, target, _ = _to_device(batch, device)
            prediction = model(rgb)
            psnr, ssim = _metric_batch(prediction, target)
            subsets = batch["subset"]
            for index, subset in enumerate(subsets):
                values = accumulators.setdefault(subset, [0.0, 0.0, 0.0])
                values[0] += float(psnr[index])
                values[1] += float(ssim[index])
                values[2] += 1.0
    return {
        subset: {
            "count": int(values[2]),
            "psnr": values[0] / values[2],
            "ssim": values[1] / values[2],
        }
        for subset, values in sorted(accumulators.items())
    }


def evaluate_teachers(fusion, teachers, loader, device) -> dict:
    for module in (fusion, *teachers.values()):
        module.eval()
    accumulators: dict[str, dict[str, list[float]]] = {}
    with torch.inference_mode():
        for batch in loader:
            rgb, target, _ = _to_device(batch, device)
            guidance = fusion(rgb)
            predictions = {
                "T_priv": teachers["privileged"](rgb, guidance),
                "T_clean": teachers["clean"](target),
                "T_rgb": teachers["rgb"](rgb),
                "T_gray": teachers["gray"](rgb),
            }
            for name, prediction in predictions.items():
                psnr, ssim = _metric_batch(prediction, target)
                for index, subset in enumerate(batch["subset"]):
                    values = accumulators.setdefault(name, {}).setdefault(
                        subset, [0.0, 0.0, 0.0]
                    )
                    values[0] += float(psnr[index])
                    values[1] += float(ssim[index])
                    values[2] += 1.0
    return {
        name: {
            subset: {
                "count": int(values[2]),
                "psnr": values[0] / values[2],
                "ssim": values[1] / values[2],
            }
            for subset, values in sorted(by_subset.items())
        }
        for name, by_subset in sorted(accumulators.items())
    }


class TeacherTrainer:
    def __init__(
        self,
        fusion: JointThreePriorFusion,
        teachers: dict[str, torch.nn.Module],
        optimizer: torch.optim.Optimizer,
        device: torch.device,
    ) -> None:
        self.fusion = fusion
        self.teachers = teachers
        self.optimizer = optimizer
        self.device = device
        self.pixel = CharbonnierLoss()
        self.step = 0

    def train_step(self, batch: dict) -> dict[str, float]:
        self.fusion.train()
        for teacher in self.teachers.values():
            teacher.train()
        rgb, target, _ = _to_device(batch, self.device)
        self.optimizer.zero_grad(set_to_none=True)
        guidance = self.fusion(rgb)
        predictions = {
            "privileged": self.teachers["privileged"](rgb, guidance),
            "clean": self.teachers["clean"](target),
            "rgb": self.teachers["rgb"](rgb),
            "gray": self.teachers["gray"](rgb),
        }
        losses = {}
        total = rgb.new_zeros(())
        for name, prediction in predictions.items():
            losses[name], parts = _charbonnier_edge(prediction, target)
            losses[f"{name}_pixel"] = parts["pixel"]
            losses[f"{name}_edge"] = parts["edge"]
            total = total + losses[name]
        total.backward()
        self.optimizer.step()
        self.step += 1
        losses["total"] = total
        return _serialize_losses(losses)

    def checkpoint_state(self, epoch: int) -> dict:
        return {
            "epoch": epoch,
            "step": self.step,
            "fusion": self.fusion.state_dict(),
            "teachers": {
                name: model.state_dict() for name, model in self.teachers.items()
            },
            "optimizer": self.optimizer.state_dict(),
            "rng": _rng_checkpoint(),
        }

    def restore(self, state: dict) -> int:
        self.fusion.load_state_dict(state["fusion"])
        for name, model in self.teachers.items():
            model.load_state_dict(state["teachers"][name])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]
        _restore_rng(state.get("rng"))
        return int(state["epoch"]) + 1


class StudentDistillationTrainer:
    def __init__(
        self,
        student: PureRGBStudent,
        criterion: PPHDDistillationLoss,
        fusion: JointThreePriorFusion | None,
        teachers: dict[str, torch.nn.Module],
        optimizer: torch.optim.Optimizer,
        distillation: dict,
        device: torch.device,
    ) -> None:
        self.student = student
        self.criterion = criterion
        self.fusion = fusion
        self.teachers = teachers
        self.optimizer = optimizer
        self.distillation = distillation
        self.device = device
        self.step = 0
        if self.fusion is not None:
            freeze_module(self.fusion)
        for teacher in self.teachers.values():
            freeze_module(teacher)

    def train_step(self, batch: dict) -> dict[str, float]:
        self.student.train()
        self.criterion.train()
        rgb, target, clear_mask = _to_device(batch, self.device)
        with torch.no_grad():
            needs_guidance = (
                "privileged" in self.teachers or "clean" in self.teachers
            )
            if needs_guidance and self.fusion is None:
                raise ValueError("Active teacher configuration requires prior fusion")
            guidance = self.fusion(rgb) if needs_guidance else None
            teacher_values = {}
            if "privileged" in self.teachers:
                result = self.teachers["privileged"](
                    rgb, guidance, return_features=True
                )
                teacher_values["privileged_output"], teacher_values[
                    "privileged_features"
                ] = result
            if "rgb" in self.teachers:
                result = self.teachers["rgb"](rgb, return_features=True)
                teacher_values["rgb_output"], teacher_values["rgb_features"] = result
            if "gray" in self.teachers:
                result = self.teachers["gray"](rgb, return_features=True)
                teacher_values["gray_output"], teacher_values["gray_features"] = result
            if "clean" in self.teachers:
                _, teacher_values["clean_features"] = self.teachers["clean"](
                    target, return_features=True
                )

        prediction, student_features = self.student(rgb, return_features=True)
        losses = self.criterion(
            prediction,
            target,
            student_features=student_features,
            guidance=guidance,
            clear_mask=clear_mask,
            **teacher_values,
        )
        self.optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        self.optimizer.step()
        self.step += 1
        return _serialize_losses(losses)

    def checkpoint_state(self, epoch: int) -> dict:
        return {
            "epoch": epoch,
            "step": self.step,
            "student": self.student.state_dict(),
            "criterion": self.criterion.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rng": _rng_checkpoint(),
        }

    def restore(self, state: dict) -> int:
        self.student.load_state_dict(state["student"])
        self.criterion.load_state_dict(state["criterion"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]
        _restore_rng(state.get("rng"))
        return int(state["epoch"]) + 1


def _teacher_suite(config: dict):
    teacher_config = config.get("teachers", {})
    width = teacher_config.get("base_dim", 48)
    depths = tuple(teacher_config.get("depths", [1, 1, 1, 2]))
    return (
        JointThreePriorFusion(**teacher_config.get("fusion", {})),
        {
            "privileged": PrivilegedTeacher(width, depths),
            "clean": CleanTeacher(width, depths),
            "rgb": RGBTeacher(width, depths),
            "gray": GrayTeacher(width, depths),
        },
    )


def _student_and_criterion(config: dict, teacher_channels: dict[str, int]):
    model_config = config.get("student", {})
    student = PureRGBStudent(
        base_dim=model_config.get("base_dim", 32),
        depths=tuple(model_config.get("depths", [1, 1, 1, 2])),
    )
    criterion = PPHDDistillationLoss(
        student.feature_channels,
        teacher_channels,
        config.get("distillation", {}),
    )
    return student, criterion


def _loaders(config: dict):
    data_config = config["data"]
    root = os.path.expandvars(data_config["root"])
    subsets = data_config.get("subsets", "all")
    train_set = SateHaze1k(
        root,
        split=data_config.get("train_split", "train"),
        subsets=subsets,
        crop_size=data_config.get("crop_size", 256),
        augment=True,
        clear_fraction=data_config.get("clear_fraction", 0.05),
        seed=config.get("training", {}).get("seed", 42),
    )
    eval_set = SateHaze1k(
        root,
        split=data_config.get("eval_split", "val"),
        subsets=subsets,
        crop_size=None,
        augment=False,
        clear_fraction=0.0,
    )
    training = config["training"]
    common = {
        "batch_size": training.get("batch_size", 8),
        "num_workers": training.get("num_workers", 4),
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(
        train_set, shuffle=True, drop_last=False, **common
    )
    eval_loader = DataLoader(
        eval_set,
        shuffle=False,
        batch_size=1,
        num_workers=common["num_workers"],
        pin_memory=common["pin_memory"],
    )
    return train_loader, eval_loader


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _log_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def run_training(config_path: str | Path) -> None:
    with Path(config_path).open("r", encoding="utf-8") as source:
        config = yaml.safe_load(source)
    training = config["training"]
    _seed_everything(training.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, eval_loader = _loaders(config)
    output_dir = Path(os.path.expandvars(training["output_dir"]))
    log_path = output_dir / "metrics.jsonl"
    start_epoch = 0

    if config["mode"] == "teachers":
        fusion, teachers = _teacher_suite(config)
        fusion.to(device)
        for teacher in teachers.values():
            teacher.to(device)
        parameters = list(fusion.parameters()) + [
            parameter for model in teachers.values() for parameter in model.parameters()
        ]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=training.get("learning_rate", 2e-4),
            weight_decay=training.get("weight_decay", 1e-4),
        )
        trainer = TeacherTrainer(fusion, teachers, optimizer, device)
        if training.get("resume"):
            state = load_checkpoint(os.path.expandvars(training["resume"]), device)
            start_epoch = trainer.restore(state)
    elif config["mode"] == "student":
        active_names = config.get("active_teachers", [])
        teacher_config = config.get("teachers", {})
        teacher_width = teacher_config.get("base_dim", 48)
        teacher_channels = {
            "enc_1": teacher_width * 2,
            "bottleneck": teacher_width * 8,
            "dec_1": teacher_width * 2,
        }
        fusion = None
        all_teachers = {}
        if active_names:
            fusion, all_teachers = _teacher_suite(config)
            fusion.to(device)
            weights_path = os.path.expandvars(config["teacher_checkpoint"])
            teacher_state = load_checkpoint(weights_path, device)
            fusion.load_state_dict(teacher_state["fusion"])
            for name, teacher in all_teachers.items():
                teacher.load_state_dict(teacher_state["teachers"][name])
        student, criterion = _student_and_criterion(config, teacher_channels)
        student.to(device)
        criterion.to(device)
        teachers = {name: all_teachers[name].to(device) for name in active_names}
        parameters = list(student.parameters()) + [
            parameter for parameter in criterion.parameters() if parameter.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=training.get("learning_rate", 2e-4),
            weight_decay=training.get("weight_decay", 1e-4),
        )
        trainer = StudentDistillationTrainer(
            student,
            criterion,
            fusion,
            teachers,
            optimizer,
            config.get("distillation", {}),
            device,
        )
        if training.get("resume"):
            state = load_checkpoint(os.path.expandvars(training["resume"]), device)
            start_epoch = trainer.restore(state)
    else:
        raise ValueError("mode must be teachers or student")

    best_psnr = float("-inf")
    for epoch in range(start_epoch, training.get("epochs", 100)):
        started = time.perf_counter()
        train_totals: dict[str, float] = {}
        batches = 0
        for batch in train_loader:
            step_losses = trainer.train_step(batch)
            batches += 1
            for name, value in step_losses.items():
                train_totals[name] = train_totals.get(name, 0.0) + value
        train_metrics = {
            name: value / max(1, batches) for name, value in train_totals.items()
        }
        if isinstance(trainer, StudentDistillationTrainer):
            eval_metrics = evaluate_student(trainer.student, eval_loader, device)
            mean_psnr = sum(row["psnr"] for row in eval_metrics.values()) / max(
                1, len(eval_metrics)
            )
        else:
            eval_metrics = evaluate_teachers(
                trainer.fusion, trainer.teachers, eval_loader, device
            )
            privileged_metrics = eval_metrics.get("T_priv", {})
            mean_psnr = sum(
                row["psnr"] for row in privileged_metrics.values()
            ) / max(1, len(privileged_metrics))
        record = {
            "epoch": epoch,
            "step": trainer.step,
            "device": str(device),
            "train": train_metrics,
            "evaluation_by_subset": eval_metrics,
            "epoch_seconds": time.perf_counter() - started,
        }
        print(json.dumps(record, ensure_ascii=False, sort_keys=True))
        _log_record(log_path, record)
        state = trainer.checkpoint_state(epoch)
        save_checkpoint(output_dir / "checkpoints" / "last.pt", state)
        if mean_psnr > best_psnr:
            best_psnr = mean_psnr
            save_checkpoint(output_dir / "checkpoints" / "best.pt", state)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    run_training(arguments.config)


if __name__ == "__main__":
    main()
