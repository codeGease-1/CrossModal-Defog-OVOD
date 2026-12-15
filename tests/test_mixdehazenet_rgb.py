import torch

from pphd.baselines.models import build_baseline


def test_mixdehazenet_rgb_forward_backward():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = build_baseline("MixDehazeNet-S")
    rgb = torch.rand(1, 3, 48, 52)
    prediction = model(rgb)
    assert prediction.shape == rgb.shape and torch.isfinite(prediction).all()
    (prediction - rgb).abs().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.inference_mode():
        expected = ((model.network(2 * rgb - 1) + 1) * 0.5).clamp(0, 1)
        actual = model(rgb)
        assert torch.equal(expected, actual)
        assert actual.min() >= 0 and actual.max() <= 1
