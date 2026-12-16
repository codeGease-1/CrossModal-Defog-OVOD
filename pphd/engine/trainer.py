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
from PIL import Image

from pphd.data import SateHaze1k, paired_dataset_class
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


from pphd.paired_veil import PairedVeil, prior_guidance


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
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda"]])


def build_training_scheduler(optimizer, training):
    scheduler = training.get("scheduler")
    if not scheduler or scheduler == "none":
        return None
    hold_epochs = training.get("hold_epochs", 0)
    if isinstance(scheduler, dict):
        if scheduler.get("type", "cosine") != "cosine":
            raise ValueError("only cosine learning-rate scheduling is supported")
        min_lr = scheduler.get("eta_min", 1e-6)
        hold_epochs = scheduler.get("hold_epochs", hold_epochs)
    elif scheduler == "cosine":
        min_lr = training.get("min_lr", 1e-6)
    else:
        raise ValueError("scheduler must be 'none' or 'cosine'")
    epochs = training.get("epochs", 100)
    if type(hold_epochs) is not int or not 0 <= hold_epochs < epochs:
        raise ValueError("hold_epochs must be an integer in [0, epochs)")
    lr_scheduler = torch.optim.lr_scheduler
    if hold_epochs == 0:
        return lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    hold = lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=hold_epochs)
    anneal = lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - hold_epochs, eta_min=min_lr
    )
    return lr_scheduler.SequentialLR(
        optimizer, schedulers=[hold, anneal], milestones=[hold_epochs]
    )


def restore_training_scheduler(scheduler, state):
    if scheduler is not None:
        if "scheduler" not in state:
            raise ValueError("resume checkpoint has no scheduler state")
        scheduler.load_state_dict(state["scheduler"])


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
            guidance = fusion(rgb) if "privileged" in teachers else None
            predictions = {}
            if "privileged" in teachers:
                predictions["T_priv"] = teachers["privileged"](rgb, guidance)
            if "clean" in teachers:
                predictions["T_clean"] = teachers["clean"](target)
            if "rgb" in teachers:
                predictions["T_rgb"] = teachers["rgb"](rgb)
            if "gray" in teachers:
                predictions["T_gray"] = teachers["gray"](rgb)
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
        if any(parameter.requires_grad for parameter in self.fusion.parameters()):
            self.fusion.train()
        else:
            self.fusion.eval()
        for teacher in self.teachers.values():
            teacher.train()
        rgb, target, _ = _to_device(batch, self.device)
        self.optimizer.zero_grad(set_to_none=True)
        guidance = self.fusion(rgb) if "privileged" in self.teachers else None
        predictions = {}
        if "privileged" in self.teachers:
            predictions["privileged"] = self.teachers["privileged"](rgb, guidance)
        if "clean" in self.teachers:
            predictions["clean"] = self.teachers["clean"](target)
        if "rgb" in self.teachers:
            predictions["rgb"] = self.teachers["rgb"](rgb)
        if "gray" in self.teachers:
            predictions["gray"] = self.teachers["gray"](rgb)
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
        fusion: JointThreePriorFusion | PairedVeil | None,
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
            needs_guidance = bool(self.distillation.get("use_h_guidance", False))
            if needs_guidance and self.fusion is None:
                raise ValueError("H-weighted distillation requires a calibrated prior fusion checkpoint")
            guidance = prior_guidance(self.fusion, rgb, target) if needs_guidance else None
            teacher_values = {}
            if "privileged" in self.teachers:
                teacher_guide = guidance
                if self.distillation.get("zero_teacher_veil", False):
                    if not isinstance(self.fusion, PairedVeil) or guidance is None:
                        raise ValueError("zero_teacher_veil requires paired guidance")
                    teacher_guide = torch.zeros_like(guidance)
                result = self.teachers["privileged"](
                    rgb, teacher_guide, return_features=True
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
    dataset_kind = data_config.get("dataset", "satehaze1k").lower()
    dataset_cls = paired_dataset_class(dataset_kind)
    subsets = data_config.get("subsets", "all")
    split_manifest = data_config.get("split_manifest")
    common_kwargs = {
        "root": root,
        "crop_size": data_config.get("crop_size", 256),
        "clear_fraction": data_config.get("clear_fraction", 0.05),
        "seed": config.get("training", {}).get("seed", 42),
        "split_manifest": split_manifest,
    }
    if dataset_cls is SateHaze1k:
        common_kwargs["subsets"] = subsets
    train_set = dataset_cls(
        split=data_config.get("train_split", "train"),
        augment=True,
        **common_kwargs,
    )
    eval_kwargs = dict(common_kwargs)
    eval_kwargs.update({
        "split": data_config.get("eval_split", "val"),
        "crop_size": None,
        "augment": False,
        "clear_fraction": 0.0,
    })
    eval_set = dataset_cls(**eval_kwargs)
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



def _calibrate_training_prior_scales(config: dict, fusion, device) -> dict:
    data_config = config["data"]
    dataset_kind = data_config.get("dataset", "satehaze1k").lower()
    dataset_cls = paired_dataset_class(dataset_kind)
    dataset_kwargs = {
        "root": os.path.expandvars(data_config["root"]),
        "split": data_config.get("train_split", "train"),
        "crop_size": None,
        "augment": False,
        "clear_fraction": 0.0,
        "split_manifest": data_config.get("split_manifest"),
    }
    if dataset_cls is SateHaze1k:
        dataset_kwargs["subsets"] = data_config.get("subsets", "all")
    dataset = dataset_cls(**dataset_kwargs)
    image_groups: dict[tuple[int, int], list[tuple]] = {}
    total_pixels = 0
    for sample in dataset.samples:
        input_path = sample[0]
        with Image.open(input_path) as image:
            size = (image.height, image.width)
        image_groups.setdefault(size, []).append(sample)
        total_pixels += size[0] * size[1]

    contrast_values = np.empty(total_pixels, dtype=np.float32)
    color_values = np.empty(total_pixels, dtype=np.float32)
    offset = 0
    batch_size = config["training"].get("calibration_batch_size", 4)
    fusion.eval()
    with torch.inference_mode():
        for (height, width), samples in image_groups.items():
            for start in range(0, len(samples), batch_size):
                group = samples[start : start + batch_size]
                rgb = torch.stack(
                    [dataset._read_rgb(sample[0]) for sample in group]
                ).to(device)
                contrast, color = fusion.fixed_priors.calibration_maps(rgb)
                pixels = height * width
                end = offset + len(group) * pixels
                contrast_values[offset:end] = (
                    contrast.reshape(-1).cpu().numpy()
                )
                color_values[offset:end] = color.reshape(-1).cpu().numpy()
                offset = end

    lower = (total_pixels - 1) // 2
    upper = total_pixels // 2
    contrast_values.partition((lower, upper))
    color_values.partition((lower, upper))
    contrast_median = float(
        (contrast_values[lower] + contrast_values[upper]) * 0.5
    )
    color_median = float((color_values[lower] + color_values[upper]) * 0.5)
    fusion.fixed_priors.set_scales(contrast_median, color_median)
    return {
        "train_input_images": len(dataset),
        "train_input_pixels": total_pixels,
        "contrast_median": contrast_median,
        "color_median": color_median,
        "k_contrast": float(fusion.fixed_priors.k_contrast),
        "k_color": float(fusion.fixed_priors.k_color),
    }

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
        fusion, all_teachers = _teacher_suite(config)
        selected_names = training.get("teacher_selection", list(all_teachers))
        unknown = set(selected_names) - set(all_teachers)
        if not selected_names or unknown:
            raise ValueError(f"invalid teacher_selection: {sorted(unknown)}")
        teachers = {name: all_teachers[name] for name in selected_names}
        fusion.to(device)
        if training.get("fusion_checkpoint"):
            fusion_state = load_checkpoint(
                os.path.expandvars(training["fusion_checkpoint"]), device
            )
            fusion.load_state_dict(fusion_state.get("fusion", fusion_state))
        if training.get("freeze_fusion", False):
            freeze_module(fusion)
        for teacher in teachers.values():
            teacher.to(device)
        if training.get("calibrate_prior_scales", False) and not training.get("resume") and not training.get("fusion_checkpoint"):
            calibration = _calibrate_training_prior_scales(config, fusion, device)
            print(
                json.dumps(
                    {"prior_calibration": calibration},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )
        parameters = [
            parameter for parameter in fusion.parameters() if parameter.requires_grad
        ] + [
            parameter for model in teachers.values() for parameter in model.parameters()
        ]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=training.get("learning_rate", 2e-4),
            weight_decay=training.get("weight_decay", 1e-4),
        )
        trainer = TeacherTrainer(fusion, teachers, optimizer, device)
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
        legacy_teacher_state = None
        separate_checkpoints = config.get("teacher_checkpoints", {})
        fusion_checkpoint = config.get("fusion_checkpoint")
        legacy_checkpoint = config.get("teacher_checkpoint")
        paired_scale = config.get("paired_veil_scale")
        if paired_scale is not None:
            if fusion_checkpoint or legacy_checkpoint or "privileged" not in active_names:
                raise ValueError("paired guidance needs a separately loaded privileged teacher and no legacy fusion")
            if not config.get("distillation", {}).get("use_h_guidance"):
                raise ValueError("paired guidance requires use_h_guidance")
            fusion = PairedVeil(paired_scale).to(device)
        if config.get("distillation", {}).get("aux_veil_weight", 0) and paired_scale is None:
            raise ValueError("aux_veil_weight requires paired guidance")
        if active_names or fusion_checkpoint or legacy_checkpoint:
            candidate_fusion, all_teachers = _teacher_suite(config)
            if fusion_checkpoint or legacy_checkpoint:
                fusion = candidate_fusion.to(device)
            if legacy_checkpoint:
                legacy_teacher_state = load_checkpoint(
                    os.path.expandvars(legacy_checkpoint), device
                )
                if fusion is not None:
                    fusion.load_state_dict(legacy_teacher_state["fusion"])
            elif fusion_checkpoint:
                fusion_state = load_checkpoint(
                    os.path.expandvars(fusion_checkpoint), device
                )
                fusion.load_state_dict(fusion_state.get("fusion", fusion_state))

            for name in active_names:
                teacher = all_teachers[name]
                if name in separate_checkpoints:
                    teacher_state = load_checkpoint(
                        os.path.expandvars(separate_checkpoints[name]), device
                    )
                    model_state = teacher_state.get("model")
                    if model_state is None:
                        model_state = teacher_state.get("teachers", {}).get(name)
                    if model_state is None:
                        raise ValueError(f"No model state found for teacher {name}")
                    if name == "privileged" and paired_scale is not None:
                        prior_state = teacher_state.get("fusion", {})
                        if set(prior_state) != {"scale"} or not torch.equal(prior_state["scale"], fusion.scale):
                            raise ValueError("privileged checkpoint has a different paired-veil calibration")
                    teacher.load_state_dict(model_state)
                elif legacy_teacher_state is not None:
                    teacher.load_state_dict(legacy_teacher_state["teachers"][name])
                else:
                    raise ValueError(f"No checkpoint configured for active teacher {name}")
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
    else:
        raise ValueError("mode must be teachers or student")

    scheduler = build_training_scheduler(optimizer, training)
    if training.get("resume"):
        state = load_checkpoint(os.path.expandvars(training["resume"]), device)
        start_epoch = trainer.restore(state)
        restore_training_scheduler(scheduler, state)

    teacher_metric_names = {
        "privileged": "T_priv",
        "clean": "T_clean",
        "rgb": "T_rgb",
        "gray": "T_gray",
    }
    selected_metric_names = {
        key: teacher_metric_names[key]
        for key in teachers
    } if isinstance(trainer, TeacherTrainer) else {}
    best_psnr = float("-inf")
    best_psnr_by_teacher = {
        name: float("-inf") for name in selected_metric_names.values()
    }
    if training.get("resume"):
        best_psnr = state.get("best_psnr", best_psnr)
        best_psnr_by_teacher.update(state.get("best_psnr_by_teacher", {}))

    output_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(trainer, TeacherTrainer):
        initial_fusion_path = output_dir / "initial_fusion.pt"
        if not training.get("resume") and not initial_fusion_path.exists():
            initial_fusion = {
                name: value.detach().cpu().clone()
                for name, value in trainer.fusion.state_dict().items()
            }
            save_checkpoint(initial_fusion_path, {"fusion": initial_fusion})
        elif training.get("resume") and not initial_fusion_path.exists():
            raise FileNotFoundError(
                f"cannot resume teacher training without {initial_fusion_path}"
            )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    run_started = time.perf_counter()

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
        teacher_scores = {}
        if isinstance(trainer, StudentDistillationTrainer):
            eval_metrics = evaluate_student(trainer.student, eval_loader, device)
            mean_psnr = sum(row["psnr"] for row in eval_metrics.values()) / max(
                1, len(eval_metrics)
            )
        else:
            eval_metrics = evaluate_teachers(
                trainer.fusion, trainer.teachers, eval_loader, device
            )
            for metric_name in selected_metric_names.values():
                subset_metrics = eval_metrics.get(metric_name, {})
                scores = [row["psnr"] for row in subset_metrics.values()]
                teacher_scores[metric_name] = (
                    sum(scores) / len(scores) if scores else float("-inf")
                )
            if "T_priv" in teacher_scores:
                mean_psnr = teacher_scores["T_priv"]
            else:
                mean_psnr = sum(teacher_scores.values()) / max(1, len(teacher_scores))

        improved_global_best = mean_psnr > best_psnr
        if improved_global_best:
            best_psnr = mean_psnr

        elapsed_seconds = time.perf_counter() - run_started
        if torch.cuda.is_available():
            peak_allocated_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
            peak_reserved_mib = torch.cuda.max_memory_reserved(device) / (1024**2)
        else:
            peak_allocated_mib = 0.0
            peak_reserved_mib = 0.0
        record = {
            "epoch": epoch,
            "step": trainer.step,
            "device": str(device),
            "train": train_metrics,
            "evaluation_by_subset": eval_metrics,
            "validation_overall_psnr_by_teacher": teacher_scores,
            "learning_rate": trainer.optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - started,
            "training_elapsed_seconds": elapsed_seconds,
            "peak_gpu_allocated_mib": peak_allocated_mib,
            "peak_gpu_reserved_mib": peak_reserved_mib,
        }
        if scheduler is not None:
            scheduler.step()
            record["next_learning_rate"] = scheduler.get_last_lr()[0]
        print(json.dumps(record, ensure_ascii=False, sort_keys=True))
        _log_record(log_path, record)

        if isinstance(trainer, TeacherTrainer):
            for teacher_key, metric_name in selected_metric_names.items():
                model = trainer.teachers[teacher_key]
                artifact = {
                    "teacher_name": metric_name,
                    "epoch": epoch,
                    "step": trainer.step,
                    "model": {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    },
                    "validation_by_subset": eval_metrics.get(metric_name, {}),
                    "validation_overall_psnr": teacher_scores[metric_name],
                }
                if teacher_key == "privileged":
                    artifact["fusion"] = {
                        name: value.detach().cpu().clone()
                        for name, value in trainer.fusion.state_dict().items()
                    }
                teacher_dir = output_dir / "checkpoints" / metric_name
                save_checkpoint(teacher_dir / "last.pt", artifact)
                if teacher_scores[metric_name] > best_psnr_by_teacher[metric_name]:
                    best_psnr_by_teacher[metric_name] = teacher_scores[metric_name]
                    artifact["best_validation_psnr"] = teacher_scores[metric_name]
                    save_checkpoint(teacher_dir / "best.pt", artifact)

        state = trainer.checkpoint_state(epoch)
        state["best_psnr"] = best_psnr
        state["best_psnr_by_teacher"] = best_psnr_by_teacher
        if scheduler is not None:
            state["scheduler"] = scheduler.state_dict()
        save_checkpoint(output_dir / "checkpoints" / "last.pt", state)
        if improved_global_best:
            save_checkpoint(output_dir / "checkpoints" / "best.pt", state)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    run_training(arguments.config)


if __name__ == "__main__":
    main()
