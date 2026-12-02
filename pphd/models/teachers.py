import torch
from torch import nn
from torch.nn import functional as F

from .blocks import (
    LowFrequencySFT,
    NAFUNet,
    haar_dwt2d,
    haar_idwt2d,
)


class _HaarTeacher(nn.Module):
    def __init__(
        self,
        base_dim: int = 48,
        depths: tuple[int, int, int, int] = (1, 1, 1, 2),
        prompt_gain: float = 0.02,
        full_resolution_skip: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = NAFUNet(
            in_channels=3,
            base_dim=base_dim,
            depths=depths,
            soft_reconstruction=False,
            full_resolution_skip=full_resolution_skip,
        )
        channels = {"enc_1": base_dim * 2, "bottleneck": base_dim * 8}
        self.sft = nn.ModuleDict(
            {
                name: LowFrequencySFT(count, prompt_gain=prompt_gain)
                for name, count in channels.items()
            }
        )
        self.feature_channels = {
            "enc_1": base_dim * 2,
            "bottleneck": base_dim * 8,
            "dec_1": base_dim * 2,
        }

    def _run(
        self,
        rgb: torch.Tensor,
        guidance: torch.Tensor | None,
        return_features: bool = False,
        capture_bands: bool = False,
    ):
        traces = {}

        def transform(name: str, features: torch.Tensor) -> torch.Tensor:
            height, width = features.shape[-2:]
            pad_bottom = height % 2
            pad_right = width % 2
            padded = (
                F.pad(features, (0, pad_right, 0, pad_bottom), mode="replicate")
                if pad_bottom or pad_right
                else features
            )
            before = haar_dwt2d(padded)
            if guidance is None:
                guide = features.new_zeros(
                    (features.shape[0], 1, features.shape[-2], features.shape[-1])
                )
            else:
                guide = guidance
            low = self.sft[name](before[0], guide)
            after = (low, before[1], before[2], before[3])
            reconstructed = haar_idwt2d(*after)[..., :height, :width]
            if capture_bands:
                traces[name] = {"before": before, "after": after}
            return reconstructed

        output = self.backbone(
            rgb, feature_transform=transform, return_features=return_features
        )
        if capture_bands:
            prediction, features = output
            return prediction, features, traces
        return output

    def forward(self, rgb: torch.Tensor, return_features: bool = False):
        raise NotImplementedError

    def forward_with_band_traces(self, rgb: torch.Tensor, guidance: torch.Tensor):
        return self._run(rgb, guidance, return_features=True, capture_bands=True)


class PrivilegedTeacher(_HaarTeacher):
    def forward(
        self,
        rgb: torch.Tensor,
        guidance: torch.Tensor,
        return_features: bool = False,
    ):
        return self._run(rgb, guidance, return_features=return_features)


class CleanTeacher(nn.Module):
    def __init__(
        self,
        base_dim: int = 48,
        depths: tuple[int, int, int, int] = (1, 1, 1, 2),
    ) -> None:
        super().__init__()
        self.backbone = NAFUNet(
            in_channels=3,
            base_dim=base_dim,
            depths=depths,
            soft_reconstruction=False,
            full_resolution_skip=False,
        )
        self.feature_channels = {
            "enc_1": base_dim * 2,
            "bottleneck": base_dim * 8,
            "dec_1": base_dim * 2,
        }

    def forward(self, clear_rgb, return_features: bool = False):
        return self.backbone(clear_rgb, return_features=return_features)


class RGBTeacher(_HaarTeacher):
    def __init__(
        self,
        base_dim: int = 48,
        depths: tuple[int, int, int, int] = (1, 1, 1, 2),
    ) -> None:
        super().__init__(base_dim, depths, prompt_gain=0.0)

    def forward(self, rgb, return_features: bool = False):
        return self._run(rgb, None, return_features=return_features)


def rgb_to_gray(rgb: torch.Tensor) -> torch.Tensor:
    return (
        0.299 * rgb[:, 0:1]
        + 0.587 * rgb[:, 1:2]
        + 0.114 * rgb[:, 2:3]
    )


class GrayTeacher(_HaarTeacher):
    def forward(self, rgb, return_features: bool = False):
        return self._run(
            rgb, rgb_to_gray(rgb), return_features=return_features
        )
