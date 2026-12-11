import math
from pathlib import Path

import pytest
import torch
import yaml
from torch.nn import functional as F

from pphd.losses.distill import PPHDDistillationLoss, _dwt_bands, _reliability_frequency_weights
from scripts.prepare_phase2_configs import variants

ANCHOR = Path(__file__).resolve().parents[1] / "configs/gate2_students_v3/E2_priv_freq_H.yaml"


def test_reliability_maps():
    residual = torch.tensor([0.0, 0.25, 0.5, 0.75]).view(1, 1, 2, 2).expand(2, 3, 2, 2)
    target = torch.zeros_like(residual)
    guidance = torch.tensor([0.1, 0.6, 0.3, 0.9]).view(1, 1, 2, 2).expand(2, 1, 2, 2)
    clear = torch.tensor([False, True])
    gamma = math.log(2) / 0.25
    for gate in (None, guidance):
        expected = torch.exp(-gamma * residual[:, :1])
        if gate is not None:
            expected = expected * (1 + gate)
        expected = expected / expected.mean(dim=(-2, -1), keepdim=True)
        expected[1] = 1
        actual = _reliability_frequency_weights(residual, target, gamma, gate, clear)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.mean(dim=(-2, -1)), torch.ones(2, 1), atol=2e-7, rtol=0)
    large = _reliability_frequency_weights(residual + 1, target, 1e6, None, None)
    assert torch.isfinite(large).all()
    assert torch.equal(large.mean(dim=(-2, -1)), torch.ones(2, 1))


def weighted_reference(prediction, target, weights):
    per_pixel = ((prediction - target).square() + 1e-6).sqrt().mean(dim=1, keepdim=True)
    return (per_pixel * weights).sum() / weights.sum().clamp_min(1e-6)


@pytest.mark.parametrize("name", ["E2", "E2_no_LL_H", "E2_HF_Tpriv", "E2_LL_J", "E2_LL_rel", "E2_LL_H_rel"])
def test_single_factor_losses_and_backward(name):
    base = yaml.safe_load(ANCHOR.read_text(encoding="utf-8"))
    gamma = 7.0
    fit = {"datasets": {"SateHaze1k": {"recommended_gamma": gamma}}}
    config = base if name == "E2" else dict(variants(base, fit))[name]
    assert config["student"] == base["student"]
    assert config["teacher_checkpoints"] == base["teacher_checkpoints"]
    assert {k: v for k, v in config["training"].items() if k != "output_dir"} == {k: v for k, v in base["training"].items() if k != "output_dir"}
    gen = torch.Generator().manual_seed(42)
    student, clean, teacher = [torch.rand(2, 3, 9, 11, generator=gen) for _ in range(3)]
    student.requires_grad_()
    h = torch.rand(2, 1, 9, 11, generator=gen)
    clear = torch.tensor([False, True])
    sl, *sh = _dwt_bands(student)
    tl, *th = _dwt_bands(teacher)
    jl, *jh = _dwt_bands(clean)
    small_h = F.interpolate(h, size=sl.shape[-2:], mode="bilinear", align_corners=False)
    low, high = (1 + small_h), (1 + (1 - small_h))
    if name == "E2_no_LL_H":
        low = torch.ones_like(low)
    if name in {"E2_LL_rel", "E2_LL_H_rel"}:
        rel = torch.exp(-gamma * (tl - jl).abs().mean(1, keepdim=True))
        low = low * rel if name == "E2_LL_H_rel" else rel
    low = low / low.mean(dim=(-2, -1), keepdim=True)
    high = high / high.mean(dim=(-2, -1), keepdim=True)
    low[1] = high[1] = 1
    for weights in (low, high):
        torch.testing.assert_close(weights.mean((-2, -1)), torch.ones(2, 1), atol=2e-7, rtol=0)
    config_options = config["distillation"]
    criterion = PPHDDistillationLoss({"enc_1": 2, "bottleneck": 2}, {"enc_1": 2, "bottleneck": 2}, config_options)
    losses = criterion(student, clean, student_features={}, privileged_output=teacher, guidance=h, clear_mask=clear)
    expected_ll = weighted_reference(sl, jl if name == "E2_LL_J" else tl, low)
    hf_teacher = name == "E2_HF_Tpriv"
    expected_hf = weighted_reference(torch.cat(sh, 1), torch.cat(th if hf_teacher else jh, 1), high)
    if name == "E2":
        assert torch.equal(losses["privileged_output_ll"], expected_ll)
        assert torch.equal(losses["hf_gt"], expected_hf)
    else:
        torch.testing.assert_close(losses["privileged_output_ll"], expected_ll)
        torch.testing.assert_close(losses["hf_teacher" if hf_teacher else "hf_gt"], expected_hf)
    losses["total"].backward()
    assert torch.isfinite(student.grad).all()
