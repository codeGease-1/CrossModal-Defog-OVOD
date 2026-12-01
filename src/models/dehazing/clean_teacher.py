"""Clear-image autoencoder teacher with a direct RGB prediction head."""
import torch
from torch import nn

from .compact import CompactDehazer


class CleanImageAutoencoder(CompactDehazer):
    def __init__(self, base=24):
        super().__init__(base=base, guided=False)
        nn.init.kaiming_normal_(self.head.weight, mode="fan_in", nonlinearity="linear")
        nn.init.zeros_(self.head.bias)

    def forward_with_features(self, clean_rgb):
        features = self.extract_features(clean_rgb)
        height, width = clean_rgb.shape[-2:]
        logits = self.head(features["decoder_full"])[..., :height, :width]
        return torch.sigmoid(logits), features

    def forward(self, clean_rgb):
        prediction, _ = self.forward_with_features(clean_rgb)
        return prediction
