from torch import nn

from .blocks import NAFUNet


class PureRGBStudent(nn.Module):
    def __init__(
        self,
        base_dim: int = 32,
        depths: tuple[int, int, int, int] = (1, 1, 1, 2),
    ) -> None:
        super().__init__()
        self.backbone = NAFUNet(
            in_channels=3,
            base_dim=base_dim,
            depths=depths,
            soft_reconstruction=True,
            full_resolution_skip=True,
        )
        self.feature_channels = {
            "enc_1": base_dim * 2,
            "bottleneck": base_dim * 8,
            "dec_1": base_dim * 2,
        }

    def forward(self, rgb, return_features: bool = False):
        return self.backbone(rgb, return_features=return_features)
