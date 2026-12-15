"""Use the official MixDehazeNet-S within the project's RGB convention."""
from torch import nn

from .mixdehazenet_official import MixDehazeNet_s


class MixDehazeNetRGB(nn.Module):
    """Map RGB to the upstream range and bound the final evaluation output."""

    def __init__(self):
        super().__init__()
        self.network = MixDehazeNet_s()

    def forward(self, rgb):
        restored = (self.network(2 * rgb - 1) + 1) * 0.5
        return restored if self.training else restored.clamp(0, 1)
