"""Coarse paired-image residual guidance for training and oracle diagnostics."""
import math

import torch
from torch import nn
from torch.nn import functional as F

POOL = 8


def _extend_reflect(tensor, axis, padding):
    if not padding:
        return tensor
    extent = tensor.shape[axis]
    if extent == 1:
        indices = torch.zeros(extent + padding, device=tensor.device, dtype=torch.long)
    else:
        period = 2 * (extent - 1)
        reflected = torch.arange(extent + padding, device=tensor.device) % period
        indices = torch.minimum(reflected, period - reflected)
    return tensor.index_select(axis, indices)


@torch.no_grad()
def pooled_residual(rgb: torch.Tensor, clear: torch.Tensor) -> torch.Tensor:
    if rgb.shape != clear.shape or rgb.ndim != 4 or rgb.shape[1] != 3 or min(rgb.shape[-2:]) == 0:
        raise ValueError("paired veil requires equal, nonempty NCHW RGB images")
    residual = (rgb - clear).abs().mean(dim=1, keepdim=True)
    pad_h, pad_w = (-rgb.shape[-2]) % POOL, (-rgb.shape[-1]) % POOL
    if pad_h or pad_w:
        if pad_h < residual.shape[-2] and pad_w < residual.shape[-1]:
            residual = F.pad(residual, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            residual = _extend_reflect(residual, -1, pad_w)
            residual = _extend_reflect(residual, -2, pad_h)
    return F.avg_pool2d(residual, POOL, stride=POOL)


class PairedVeil(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("paired_veil_scale must be finite and positive")
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float64))

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor, clear: torch.Tensor) -> torch.Tensor:
        pooled = (self.scale * pooled_residual(rgb, clear)).clamp_(0, 1)
        h, w = rgb.shape[-2:]
        expanded = F.interpolate(pooled, scale_factor=POOL, mode="bilinear", align_corners=False)
        return expanded[..., :h, :w].detach()


def prior_guidance(module, rgb, clear):
    return module(rgb, clear) if isinstance(module, PairedVeil) else module(rgb)


def drop_privileged(guidance: torch.Tensor, probability: float) -> torch.Tensor:
    if not 0 <= probability <= 1:
        raise ValueError("priv_dropout_prob must be between 0 and 1")
    if not probability:
        return guidance
    keep = torch.rand((guidance.shape[0], 1, 1, 1), device=guidance.device) >= probability
    return guidance * keep
