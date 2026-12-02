import math

import torch
from torch import nn
from torch.nn import functional as F


def _box_filter(x: torch.Tensor, radius: int) -> torch.Tensor:
    window = 2 * radius + 1
    return F.avg_pool2d(
        x,
        kernel_size=window,
        stride=1,
        padding=radius,
        count_include_pad=False,
    )


def guided_filter(
    guide: torch.Tensor,
    source: torch.Tensor,
    radius: int = 15,
    eps: float = 0.01,
) -> torch.Tensor:
    """Single-channel guided filter using only batched PyTorch box filters."""
    if guide.ndim != 4 or source.ndim != 4:
        raise ValueError("guide and source must be NCHW tensors")
    if guide.shape[0] != source.shape[0] or guide.shape[-2:] != source.shape[-2:]:
        raise ValueError("guide and source must share batch and spatial dimensions")
    if guide.shape[1] != 1 or source.shape[1] != 1:
        raise ValueError("guided_filter expects single-channel guide and source")
    if radius < 0 or eps <= 0:
        raise ValueError("radius must be non-negative and eps must be positive")

    mean_guide = _box_filter(guide, radius)
    mean_source = _box_filter(source, radius)
    correlation_guide = _box_filter(guide * guide, radius)
    correlation_cross = _box_filter(guide * source, radius)
    variance = (correlation_guide - mean_guide.square()).clamp_min(0.0)
    covariance = correlation_cross - mean_guide * mean_source
    linear_a = covariance / (variance + eps)
    linear_b = mean_source - linear_a * mean_guide
    return _box_filter(linear_a, radius) * guide + _box_filter(linear_b, radius)


class FixedThreePriors(nn.Module):
    """Project-native priors with fixed scales calibrated on training inputs."""

    def __init__(
        self,
        window_size: int = 15,
        guided_radius: int = 15,
        guided_eps: float = 0.01,
    ) -> None:
        super().__init__()
        if window_size < 1 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer")
        if guided_radius < 0 or guided_eps <= 0:
            raise ValueError("guided filter settings are invalid")
        self.window_size = window_size
        self.guided_radius = guided_radius
        self.guided_eps = guided_eps
        self.register_buffer("k_contrast", torch.tensor(1.0))
        self.register_buffer("k_color", torch.tensor(1.0))

    def _gray(self, rgb: torch.Tensor) -> torch.Tensor:
        return (
            0.299 * rgb[:, 0:1]
            + 0.587 * rgb[:, 1:2]
            + 0.114 * rgb[:, 2:3]
        )

    def calibration_maps(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return smoothed contrast and color differences before scale mapping."""
        gray = self._gray(rgb)
        pad = self.window_size // 2
        local_mean = F.avg_pool2d(
            gray,
            self.window_size,
            stride=1,
            padding=pad,
            count_include_pad=False,
        )
        absolute_contrast = (gray - local_mean).abs()
        color_difference = 0.5 * (
            (rgb[:, 0:1] - rgb[:, 1:2]).abs()
            + (rgb[:, 0:1] - rgb[:, 2:3]).abs()
        )
        contrast = guided_filter(
            gray, absolute_contrast, self.guided_radius, self.guided_eps
        ).clamp(0.0, 1.0)
        color = guided_filter(
            gray, color_difference, self.guided_radius, self.guided_eps
        ).clamp(0.0, 1.0)
        return contrast, color

    def set_scales(self, contrast_median: float, color_median: float) -> None:
        if not math.isfinite(contrast_median) or contrast_median <= 0:
            raise ValueError("training contrast median must be finite and positive")
        if not math.isfinite(color_median) or color_median <= 0:
            raise ValueError("training color median must be finite and positive")
        self.k_contrast.fill_(math.log(2.0) / contrast_median)
        self.k_color.fill_(math.log(2.0) / color_median)

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("rgb must have shape [N, 3, H, W]")
        pad = self.window_size // 2
        dark = -F.max_pool2d(-rgb, self.window_size, stride=1, padding=pad)
        dark = dark.amin(dim=1, keepdim=True)
        gray = self._gray(rgb)
        dark = guided_filter(
            gray, dark, self.guided_radius, self.guided_eps
        ).clamp(0.0, 1.0)
        contrast, color = self.calibration_maps(rgb)
        contrast_prior = torch.exp(-self.k_contrast * contrast)
        color_prior = torch.exp(-self.k_color * color)
        return dark, contrast_prior, color_prior


class JointThreePriorFusion(nn.Module):
    def __init__(
        self,
        window_size: int = 15,
        use_rgb_context: bool = True,
        hidden_channels: int = 16,
        guided_radius: int = 15,
        guided_eps: float = 0.01,
    ) -> None:
        super().__init__()
        self.fixed_priors = FixedThreePriors(
            window_size, guided_radius, guided_eps
        )
        self.use_rgb_context = use_rgb_context
        context_channels = 8 if use_rgb_context else 0
        if use_rgb_context:
            self.context = nn.Sequential(
                nn.Conv2d(3, context_channels, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(context_channels, context_channels, 3, padding=1),
                nn.GELU(),
            )
        self.fusion = nn.Sequential(
            nn.Conv2d(3 + context_channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 3, 1),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, rgb: torch.Tensor, return_weights: bool = False):
        priors = self.fixed_priors(rgb)
        features = list(priors)
        if self.use_rgb_context:
            size = (max(1, rgb.shape[-2] // 16), max(1, rgb.shape[-1] // 16))
            context = F.interpolate(
                rgb, size=size, mode="bilinear", align_corners=False
            )
            context = self.context(context)
            features.append(
                F.interpolate(
                    context,
                    size=rgb.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            )
        logits = self.fusion(torch.cat(features, dim=1))
        weights = 0.15 + 0.55 * torch.softmax(logits, dim=1)
        guidance = sum(
            weights[:, index : index + 1] * priors[index]
            for index in range(3)
        )
        if return_weights:
            return guidance, weights
        return guidance
