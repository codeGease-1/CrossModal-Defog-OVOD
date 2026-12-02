from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).square().mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first, second = x.chunk(2, dim=1)
        return first * second


class NAFBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        expanded = channels * 2
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, expanded, 1)
        self.depthwise = nn.Conv2d(
            expanded, expanded, 3, padding=1, groups=expanded
        )
        self.gate1 = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1)
        )
        self.conv2 = nn.Conv2d(channels, channels, 1)
        self.norm2 = LayerNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, expanded, 1)
        self.gate2 = SimpleGate()
        self.conv4 = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.depthwise(self.conv1(self.norm1(x)))
        y = self.gate1(y)
        y = self.conv2(y * self.sca(y))
        x = x + self.beta * y
        y = self.gate2(self.conv3(self.norm2(x)))
        return x + self.gamma * self.conv4(y)


class NAFStack(nn.Sequential):
    def __init__(self, channels: int, depth: int) -> None:
        super().__init__(*(NAFBlock(channels) for _ in range(depth)))


def haar_dwt2d(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if x.ndim != 4 or x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError("Haar DWT expects NCHW input with even spatial dimensions")
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    ll = (a + b + c + d) * 0.5
    lh = (a + b - c - d) * 0.5
    hl = (a - b + c - d) * 0.5
    hh = (a - b - c + d) * 0.5
    return ll, lh, hl, hh


def haar_idwt2d(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
) -> torch.Tensor:
    a = (ll + lh + hl + hh) * 0.5
    b = (ll + lh - hl - hh) * 0.5
    c = (ll - lh + hl - hh) * 0.5
    d = (ll - lh - hl + hh) * 0.5
    output = ll.new_empty((*ll.shape[:-2], ll.shape[-2] * 2, ll.shape[-1] * 2))
    output[..., 0::2, 0::2] = a
    output[..., 0::2, 1::2] = b
    output[..., 1::2, 0::2] = c
    output[..., 1::2, 1::2] = d
    return output


class HaarDWT2D(nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return haar_dwt2d(x)


class HaarIDWT2D(nn.Module):
    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
    ) -> torch.Tensor:
        return haar_idwt2d(ll, lh, hl, hh)


class LowFrequencySFT(nn.Module):
    """Zero-initialized learned SFT residual plus a small low-frequency H carrier."""

    def __init__(self, channels: int, prompt_gain: float = 0.02) -> None:
        super().__init__()
        self.affine = nn.Conv2d(1, channels * 2, 1)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)
        self.prompt_gain = prompt_gain

    def forward(
        self, ll: torch.Tensor, guidance: torch.Tensor
    ) -> torch.Tensor:
        guidance = F.interpolate(
            guidance, size=ll.shape[-2:], mode="bilinear", align_corners=False
        )
        gamma, beta = self.affine(guidance).chunk(2, dim=1)
        carrier = self.prompt_gain * (guidance * 2.0 - 1.0)
        return ll * (1.0 + carrier + gamma) + beta


class SoftReconstructionHead(nn.Module):
    def __init__(self, channels: int, output_channels: int = 3) -> None:
        super().__init__()
        self.coefficients = nn.Conv2d(channels, output_channels * 2, 3, padding=1)
        nn.init.normal_(self.coefficients.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.coefficients.bias)
        inverse_softplus_one = 0.5413248546
        with torch.no_grad():
            self.coefficients.bias[:output_channels].fill_(inverse_softplus_one)

    def forward(self, features: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        raw_k, raw_b = self.coefficients(features).chunk(2, dim=1)
        k = F.softplus(raw_k)
        b = torch.sigmoid(raw_b)
        return (k * rgb - k + b).clamp(0.0, 1.0)


class NAFUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_dim: int = 32,
        depths: tuple[int, int, int, int] = (1, 1, 1, 2),
        soft_reconstruction: bool = False,
        full_resolution_skip: bool = True,
    ) -> None:
        super().__init__()
        c0, c1, c2, c3 = (
            base_dim,
            base_dim * 2,
            base_dim * 4,
            base_dim * 8,
        )
        self.intro = nn.Conv2d(in_channels, c0, 3, padding=1)
        self.enc0 = NAFStack(c0, depths[0])
        self.down1 = nn.Conv2d(c0, c1, 2, stride=2)
        self.enc1 = NAFStack(c1, depths[0])
        self.down2 = nn.Conv2d(c1, c2, 2, stride=2)
        self.enc2 = NAFStack(c2, depths[1])
        self.down3 = nn.Conv2d(c2, c3, 2, stride=2)
        self.middle = NAFStack(c3, depths[3])

        self.up2 = nn.Conv2d(c3, c2, 1)
        self.merge2 = nn.Conv2d(c2 * 2, c2, 1)
        self.dec2 = NAFStack(c2, depths[2])
        self.up1 = nn.Conv2d(c2, c1, 1)
        self.merge1 = nn.Conv2d(c1 * 2, c1, 1)
        self.dec1 = NAFStack(c1, depths[1])
        self.up0 = nn.Conv2d(c1, c0, 1)
        self.full_resolution_skip = full_resolution_skip
        self.merge0 = nn.Conv2d(c0 * 2, c0, 1) if full_resolution_skip else nn.Identity()
        self.dec0 = NAFStack(c0, depths[0])
        self.output = (
            SoftReconstructionHead(c0)
            if soft_reconstruction
            else nn.Sequential(nn.Conv2d(c0, 3, 3, padding=1), nn.Sigmoid())
        )

    @staticmethod
    def _up(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(
        self,
        rgb: torch.Tensor,
        feature_transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
        return_features: bool = False,
    ):
        x0 = self.enc0(self.intro(rgb))
        x1 = self.enc1(self.down1(x0))
        if feature_transform is not None:
            x1 = feature_transform("enc_1", x1)
        x2 = self.enc2(self.down2(x1))
        bottleneck = self.middle(self.down3(x2))
        if feature_transform is not None:
            bottleneck = feature_transform("bottleneck", bottleneck)

        d2 = self.dec2(
            self.merge2(
                torch.cat(
                    (self.up2(self._up(bottleneck, x2.shape[-2:])), x2), dim=1
                )
            )
        )
        d1 = self.dec1(
            self.merge1(
                torch.cat((self.up1(self._up(d2, x1.shape[-2:])), x1), dim=1)
            )
        )
        d0 = self.up0(self._up(d1, x0.shape[-2:]))
        if self.full_resolution_skip:
            d0 = self.merge0(torch.cat((d0, x0), dim=1))
        d0 = self.dec0(d0)
        prediction = (
            self.output(d0, rgb)
            if isinstance(self.output, SoftReconstructionHead)
            else self.output(d0)
        )
        if return_features:
            return prediction, {
                "enc_1": x1,
                "bottleneck": bottleneck,
                "dec_1": d1,
            }
        return prediction


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())
