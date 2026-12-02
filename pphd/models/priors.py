import torch
from torch import nn
from torch.nn import functional as F


def _min_max_per_image(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    minimum = x.amin(dim=(-2, -1), keepdim=True)
    maximum = x.amax(dim=(-2, -1), keepdim=True)
    return ((x - minimum) / (maximum - minimum).clamp_min(eps)).clamp(0.0, 1.0)


class FixedThreePriors(nn.Module):
    """The three project-native RGB priors, without learned parameters."""

    def __init__(self, window_size: int = 15) -> None:
        super().__init__()
        if window_size < 1 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer")
        self.window_size = window_size

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("rgb must have shape [N, 3, H, W]")
        pad = self.window_size // 2
        dark = -F.max_pool2d(-rgb, self.window_size, stride=1, padding=pad)
        dark = _min_max_per_image(dark.amin(dim=1, keepdim=True))

        gray = (
            0.299 * rgb[:, 0:1]
            + 0.587 * rgb[:, 1:2]
            + 0.114 * rgb[:, 2:3]
        )
        local_mean = F.avg_pool2d(
            gray - gray[..., :1, :1],
            self.window_size,
            stride=1,
            padding=pad,
            count_include_pad=False,
        ) + gray[..., :1, :1]
        contrast = 1.0 - _min_max_per_image((gray - local_mean).abs())

        color_difference = (
            (rgb[:, 0:1] - rgb[:, 1:2]).abs()
            + (rgb[:, 0:1] - rgb[:, 2:3]).abs()
        )
        color = 1.0 - _min_max_per_image(color_difference)
        return dark.clamp(0.0, 1.0), contrast.clamp(0.0, 1.0), color.clamp(0.0, 1.0)


class JointThreePriorFusion(nn.Module):
    def __init__(
        self,
        window_size: int = 15,
        use_rgb_context: bool = True,
        hidden_channels: int = 16,
    ) -> None:
        super().__init__()
        self.fixed_priors = FixedThreePriors(window_size)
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
            nn.Conv2d(hidden_channels, 4, 1),
        )

    def forward(
        self, rgb: torch.Tensor, return_weights: bool = False
    ):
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
                    context, size=rgb.shape[-2:], mode="bilinear", align_corners=False
                )
            )
        logits = self.fusion(torch.cat(features, dim=1))
        weights = torch.softmax(logits[:, :3], dim=1)
        weighted_prior = sum(
            weights[:, index : index + 1] * priors[index] for index in range(3)
        )
        guidance = (weighted_prior + 0.1 * torch.tanh(logits[:, 3:4])).clamp(0, 1)
        if return_weights:
            return guidance, weights
        return guidance
