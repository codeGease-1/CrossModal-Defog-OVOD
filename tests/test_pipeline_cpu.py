import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

from pphd.data import SateHaze1k
from pphd.engine.export import export_student, parameter_report
from pphd.engine.trainer import (
    StudentDistillationTrainer,
    TeacherTrainer,
    load_checkpoint,
    save_checkpoint,
)
from pphd.losses import PPHDDistillationLoss, spatial_weight_map
from pphd.models import (
    CleanTeacher,
    GrayTeacher,
    JointThreePriorFusion,
    PrivilegedTeacher,
    PureRGBStudent,
    RGBTeacher,
)
from pphd.models.blocks import haar_dwt2d, haar_idwt2d


torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
STUDENT_CONFIGS = sorted((ROOT / "configs" / "students").glob("S*.yaml"))


def _sha256_state(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _batch(clear=(False, False)):
    return {
        "input": torch.rand(2, 3, 256, 256),
        "target": torch.rand(2, 3, 256, 256),
        "clear_identity": torch.tensor(clear, dtype=torch.bool),
        "subset": ["Thin", "Moderate"],
        "name": ["a", "b"],
    }


def _teacher_suite(base_dim=8):
    return {
        "privileged": PrivilegedTeacher(base_dim=base_dim),
        "clean": CleanTeacher(base_dim=base_dim),
        "rgb": RGBTeacher(base_dim=base_dim),
        "gray": GrayTeacher(base_dim=base_dim),
    }


def _trainer_for_config(config, teacher_models, fusion):
    width = config.get("student", {}).get("base_dim", 32)
    student = PureRGBStudent(base_dim=width)
    criterion = PPHDDistillationLoss(
        student.feature_channels,
        teacher_models["privileged"].feature_channels,
        config.get("distillation", {}),
    )
    active = {
        name: teacher_models[name] for name in config.get("active_teachers", [])
    }
    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(criterion.parameters()), lr=1e-4
    )
    return StudentDistillationTrainer(
        student,
        criterion,
        fusion,
        active,
        optimizer,
        config.get("distillation", {}),
        torch.device("cpu"),
    )


def test_haar_dwt_idwt_round_trip():
    feature = torch.rand(2, 48, 128, 192)
    bands = haar_dwt2d(feature)
    reconstructed = haar_idwt2d(*bands)
    assert (feature - reconstructed).abs().max().item() < 1e-5


def test_clean_high_frequency_distillation_drops_low_frequency_gradient():
    from pphd.losses.distill import _high_frequency_features

    student = torch.rand(2, 8, 32, 48, requires_grad=True)
    teacher = torch.rand(2, 8, 32, 48)
    student_ll, student_lh, student_hl, student_hh = haar_dwt2d(student)
    student_ll.retain_grad()
    _, teacher_lh, teacher_hl, teacher_hh = haar_dwt2d(teacher)
    student_high = torch.cat((student_lh, student_hl, student_hh), dim=1)
    teacher_high = torch.cat((teacher_lh, teacher_hl, teacher_hh), dim=1)
    loss = torch.nn.functional.cosine_similarity(
        torch.nn.functional.normalize(student_high, dim=1),
        torch.nn.functional.normalize(teacher_high, dim=1),
        dim=1,
    ).mean()
    loss.backward()
    assert torch.isfinite(student.grad).all()
    assert student_ll.grad is None


def test_privileged_teacher_modulates_low_frequency_only():
    torch.manual_seed(4)
    teacher = PrivilegedTeacher(base_dim=8).eval()
    rgb = torch.rand(2, 3, 256, 256)
    first_guidance = torch.rand(2, 1, 256, 256)
    second_guidance = torch.rand(2, 1, 256, 256)
    _, _, first_trace = teacher.forward_with_band_traces(rgb, first_guidance)
    _, _, second_trace = teacher.forward_with_band_traces(rgb, second_guidance)
    low_frequency_changed = False
    for name in ("enc_1", "bottleneck"):
        for trace in (first_trace, second_trace):
            before = trace[name]["before"]
            after = trace[name]["after"]
            assert all(torch.equal(before[index], after[index]) for index in (1, 2, 3))
        low_frequency_changed |= not torch.equal(
            first_trace[name]["after"][0], second_trace[name]["after"][0]
        )
    assert torch.equal(
        first_trace["enc_1"]["before"][1],
        second_trace["enc_1"]["before"][1],
    )
    assert low_frequency_changed


def test_joint_three_prior_fusion_receives_teacher_gradient():
    torch.manual_seed(7)
    rgb = torch.rand(2, 3, 256, 256)
    target = torch.rand_like(rgb)
    fusion = JointThreePriorFusion(window_size=7, use_rgb_context=True)
    teacher = PrivilegedTeacher(base_dim=8)
    guidance, weights = fusion(rgb, return_weights=True)
    assert guidance.shape == (2, 1, 256, 256)
    assert torch.isfinite(guidance).all()
    assert guidance.min() >= 0 and guidance.max() <= 1
    assert torch.allclose(weights.sum(dim=1), torch.ones_like(guidance[:, 0]))
    loss = (teacher(rgb, guidance) - target).abs().mean()
    loss.backward()
    gradients = [
        parameter.grad
        for parameter in fusion.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert any(torch.isfinite(gradient).all() and gradient.abs().sum() > 0 for gradient in gradients)
    fusion_gradient = fusion.fusion[-1].weight.grad
    assert fusion_gradient is not None
    assert torch.isfinite(fusion_gradient).all()
    assert fusion_gradient.abs().sum() > 0


def test_gate1_teacher_trainer_smoke_and_checkpoint_restore(tmp_path):
    torch.manual_seed(9)
    fusion = JointThreePriorFusion(window_size=7)
    teachers = _teacher_suite(base_dim=8)
    parameters = list(fusion.parameters()) + [
        parameter for teacher in teachers.values() for parameter in teacher.parameters()
    ]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    trainer = TeacherTrainer(fusion, teachers, optimizer, torch.device("cpu"))
    losses = trainer.train_step(_batch())
    assert set(losses) == {
        "privileged",
        "privileged_pixel",
        "privileged_edge",
        "clean",
        "clean_pixel",
        "clean_edge",
        "rgb",
        "rgb_pixel",
        "rgb_edge",
        "gray",
        "gray_pixel",
        "gray_edge",
        "total",
    }
    assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())
    checkpoint_path = tmp_path / "gate1.pt"
    save_checkpoint(checkpoint_path, trainer.checkpoint_state(epoch=0))
    state = load_checkpoint(checkpoint_path, torch.device("cpu"))

    restored_fusion = JointThreePriorFusion(window_size=7)
    restored_teachers = _teacher_suite(base_dim=8)
    restored_optimizer = torch.optim.AdamW(
        list(restored_fusion.parameters())
        + [
            parameter
            for teacher in restored_teachers.values()
            for parameter in teacher.parameters()
        ],
        lr=1e-4,
    )
    restored = TeacherTrainer(
        restored_fusion,
        restored_teachers,
        restored_optimizer,
        torch.device("cpu"),
    )
    assert restored.restore(state) == 1
    assert restored.step == 1
    assert _sha256_state(restored_fusion) == _sha256_state(fusion)


def test_clean_teacher_is_not_an_identity_shortcut():
    torch.manual_seed(11)
    clear = torch.rand(2, 3, 256, 256)
    teacher = CleanTeacher(base_dim=8)
    reconstruction = teacher(clear)
    loss = (reconstruction - clear).abs().mean()
    assert loss.item() > 0.1
    loss.backward()
    assert teacher.backbone.intro.weight.grad is not None
    assert torch.isfinite(teacher.backbone.intro.weight.grad).all()
    assert teacher.backbone.intro.weight.grad.abs().sum() > 0
    assert not teacher.backbone.full_resolution_skip


def test_teachers_and_fusion_stay_frozen_during_student_step():
    torch.manual_seed(13)
    fusion = JointThreePriorFusion(window_size=7)
    teachers = _teacher_suite(base_dim=8)
    watched = [fusion, teachers["privileged"], teachers["clean"]]
    before = [_sha256_state(module) for module in watched]
    config = yaml.safe_load((ROOT / "configs/students/S3_dual_pphd.yaml").read_text())
    trainer = _trainer_for_config(config, teachers, fusion)
    losses = trainer.train_step(_batch())
    after = [_sha256_state(module) for module in watched]
    assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())
    assert before == after
    assert all(parameter.grad is None for module in watched for parameter in module.parameters())


def test_spatial_weight_boundaries_and_per_image_normalization():
    guidance = torch.rand(2, 1, 24, 32)
    uniform = spatial_weight_map(guidance, beta=0)
    assert torch.equal(uniform, torch.ones_like(uniform))

    constant = torch.full((2, 1, 24, 32), 0.8)
    constant_weights = spatial_weight_map(constant, beta=2.0)
    assert torch.equal(constant_weights, torch.ones_like(constant_weights))

    weighted = spatial_weight_map(guidance, beta=2.0, tau=0.35, gamma=2.0)
    means = weighted.mean(dim=(-2, -1))
    assert torch.allclose(means, torch.ones_like(means), atol=1e-6, rtol=0)

    clear_mask = torch.tensor([False, True])
    masked = spatial_weight_map(guidance, clear_mask=clear_mask)
    assert torch.allclose(masked[0].mean(), torch.tensor(1.0), atol=1e-6, rtol=0)
    assert torch.equal(masked[1], torch.zeros_like(masked[1]))


def test_all_six_student_configs_smoke_two_steps_and_checkpoint(tmp_path):
    assert len(STUDENT_CONFIGS) == 6
    torch.manual_seed(17)
    teacher_models = _teacher_suite(base_dim=48)
    fusion = JointThreePriorFusion(window_size=7)
    batch = _batch(clear=(False, True))
    for config_path in STUDENT_CONFIGS:
        config = yaml.safe_load(config_path.read_text())
        trainer = _trainer_for_config(config, teacher_models, fusion)
        for _ in range(2):
            losses = trainer.train_step(batch)
            assert torch.isfinite(torch.tensor(losses["total"]))
            assert any(
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
                for parameter in trainer.student.parameters()
            )
        checkpoint_path = tmp_path / f"{config['name']}.pt"
        save_checkpoint(checkpoint_path, trainer.checkpoint_state(epoch=2))
        restored_state = load_checkpoint(checkpoint_path, torch.device("cpu"))
        restored = _trainer_for_config(config, teacher_models, fusion)
        next_epoch = restored.restore(restored_state)
        assert next_epoch == 3
        assert restored.step == 2
        assert all(
            torch.equal(first, second)
            for first, second in zip(
                trainer.student.state_dict().values(),
                restored.student.state_dict().values(),
            )
        )


def test_dataset_reads_only_aligned_optical_pair_and_applies_aligned_augments(tmp_path):
    for subset in ("Thin", "Moderate", "Thick"):
        base = tmp_path / subset / "train"
        (base / "input").mkdir(parents=True)
        (base / "target").mkdir()
        (base / "sar").mkdir()
        image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        Image.fromarray(image + 20).save(base / "input" / "tile.png")
        Image.fromarray(image).save(base / "target" / "tile.png")
        (base / "sar" / "tile.png").write_bytes(b"unreadable SAR placeholder")
    dataset = SateHaze1k(
        tmp_path,
        split="train",
        subsets="all",
        crop_size=6,
        augment=True,
        clear_fraction=1.0,
        seed=2,
    )
    assert len(dataset) == 3
    sample = dataset[0]
    assert sample["input"].shape == sample["target"].shape == (3, 6, 6)
    assert sample["clear_identity"]
    assert torch.equal(sample["input"], sample["target"])
    paired_dataset = SateHaze1k(
        tmp_path,
        split="train",
        subsets="Thin",
        crop_size=6,
        augment=True,
        clear_fraction=0.0,
        seed=2,
    )
    paired_sample = paired_dataset[0]
    difference = paired_sample["input"] - paired_sample["target"]
    assert torch.allclose(
        difference, torch.full_like(difference, 20 / 255), atol=1e-6, rtol=0
    )
    assert {dataset[index]["subset"] for index in range(3)} == {
        "Thin",
        "Moderate",
        "Thick",
    }
    assert len(
        SateHaze1k(tmp_path, split="train", subsets="Thin", crop_size=None)
    ) == 1


def test_pure_rgb_torchscript_export_matches_square_and_rectangular_inputs(tmp_path):
    torch.manual_seed(19)
    student = PureRGBStudent(base_dim=32).eval()
    clear = torch.rand(2, 3, 256, 256)
    clear_output, features = student(clear, return_features=True)
    assert clear_output.shape == clear.shape
    assert clear_output.min() >= 0 and clear_output.max() <= 1
    assert clear_output.abs().sum() > 0
    assert set(features) == {"enc_1", "bottleneck", "dec_1"}
    result = export_student(
        student,
        tmp_path / "student.pt",
        verify_sizes=((256, 256), (128, 192)),
        benchmark_gpu=False,
    )
    assert result["max_absolute_error"]["256x256"] < 1e-5
    assert result["max_absolute_error"]["128x192"] < 1e-5
    assert result["gpu_latency_ms"] is None
    report = parameter_report(base_dim=32, teacher_dim=48)
    print("Parameter counts")
    for name, count in report.items():
        print(f"{name:20s} {count:,}")
    assert 1_200_000 <= report["PureRGBStudent"] <= 1_800_000
    assert report["T_priv"] == report["T_gray"]
    assert report["T_priv"] == report["T_rgb"]
