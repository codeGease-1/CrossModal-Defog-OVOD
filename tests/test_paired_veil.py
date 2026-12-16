import torch
from torch.nn import functional as F

from pphd.engine.trainer import _student_and_criterion
from pphd.paired_veil import PairedVeil, drop_privileged, pooled_residual


def test_paired_veil_compression_and_range():
    rgb = torch.zeros(1, 3, 256, 256, requires_grad=True)
    target = torch.ones_like(rgb)
    target[..., :128, :] = 0.1
    coarse = pooled_residual(rgb, target)
    assert coarse.shape == (1, 1, 32, 32)
    assert rgb.numel() // coarse.numel() == 192
    veil = PairedVeil(2)(rgb, target)
    assert veil.shape == (1, 1, 256, 256) and not veil.requires_grad
    torch.testing.assert_close(veil[..., :100, :], torch.full((1, 1, 100, 256), 0.2))
    assert (veil[..., 150:, :] == 1).all()


def test_paired_veil_reflect_pad_crop_and_tiny_image():
    rgb = torch.linspace(0, 1, 3 * 9 * 15).reshape(1, 3, 9, 15)
    clear = torch.zeros_like(rgb)
    expected = F.avg_pool2d(F.pad(rgb.mean(dim=1, keepdim=True), (0, 1, 0, 7), "reflect"), 8)
    torch.testing.assert_close(pooled_residual(rgb, clear), expected)
    torch.testing.assert_close(PairedVeil(1)(rgb, clear), F.interpolate(
        expected, scale_factor=8, mode="bilinear", align_corners=False)[..., :9, :15])
    tiny = torch.full((1, 3, 1, 2), 0.4)
    torch.testing.assert_close(PairedVeil(1)(tiny, tiny*0), tiny[:, :1])


def test_dropout_is_independent_per_sample_and_default_consumes_no_rng():
    guidance = torch.ones(128, 1, 8, 8)
    before = torch.get_rng_state()
    assert drop_privileged(guidance, 0.0) is guidance
    assert torch.equal(torch.get_rng_state(), before)
    torch.manual_seed(42)
    realized = drop_privileged(guidance, 0.5)
    assert 40 < int(realized.sum() / 64) < 88
    assert (realized.amax(dim=(-1, -2)) == realized.amin(dim=(-1, -2))).all()
    assert not drop_privileged(guidance, 1.0).any()


def test_aux_head_stays_in_training_loss_and_backpropagates():
    torch.manual_seed(29)
    common, off = _student_and_criterion({}, {})
    common_rng = torch.get_rng_state()
    torch.manual_seed(29)
    aux, on = _student_and_criterion({"distillation": {"aux_veil_weight": 0.25}}, {})
    assert torch.equal(torch.get_rng_state(), common_rng)
    assert sum(p.numel() for p in aux.parameters()) == 1511814
    assert not any("aux" in key for key in aux.state_dict())
    assert not off.state_dict()
    x = torch.rand(1, 3, 32, 32)
    target = torch.rand_like(x)
    pred, features = aux(x, return_features=True)
    torch.testing.assert_close(common(x), pred, rtol=0, atol=0)
    guidance = PairedVeil(1.25)(x, target)
    base = off(pred, target, student_features=features, guidance=guidance)
    losses = on(pred, target, student_features=features, guidance=guidance)
    head = on.aux_veil_head
    out = head(features["bottleneck"])
    assert out.shape[1] == 1 and (out >= 0).all() and (out <= 1).all()
    torch.testing.assert_close(losses["total"], base["total"] + 0.25 * losses["aux_veil"])
    losses["aux_veil"].backward()
    for parameters in (aux.parameters(), head.parameters()):
        gradients = [p.grad for p in parameters if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any(g.abs().sum() > 0 for g in gradients)
