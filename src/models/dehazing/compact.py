"""Compact RGB dehazing encoder-decoder with optional frozen-map guidance."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value):
        return value + 0.1 * self.body(value)


class CompactDehazer(nn.Module):
    def __init__(self, base=24, guided=False):
        super().__init__()
        self.base = base
        self.guided = guided
        self.stem = nn.Conv2d(4 if guided else 3, base, 3, padding=1)
        self.e1 = nn.Sequential(Block(base), Block(base))
        self.down1 = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
        self.e2 = nn.Sequential(Block(base * 2), Block(base * 2))
        self.down2 = nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1)
        self.middle = nn.Sequential(
            Block(base * 4),
            Block(base * 4),
            Block(base * 4),
            Block(base * 4),
        )
        self.up2 = nn.Conv2d(base * 6, base * 2, 1)
        self.d2 = nn.Sequential(Block(base * 2), Block(base * 2))
        self.up1 = nn.Conv2d(base * 3, base, 1)
        self.d1 = nn.Sequential(Block(base), Block(base))
        self.head = nn.Conv2d(base, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def extract_features(self, rgb, guide=None):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("Expected N,3,H,W RGB")
        height, width = rgb.shape[-2:]
        if self.guided:
            if guide is None or guide.shape != (rgb.shape[0], 1, height, width):
                raise ValueError("A matching predicted guide is required")
            value = torch.cat((rgb, guide.to(rgb.dtype)), dim=1)
        else:
            if guide is not None:
                raise ValueError("RGB baseline does not consume a guide")
            value = rgb

        pad_height, pad_width = (-height) % 4, (-width) % 4
        value = F.pad(value, (0, pad_width, 0, pad_height), mode="replicate")
        shallow = self.e1(self.stem(value))
        encoder_half = self.e2(self.down1(shallow))
        bottleneck_quarter = self.middle(self.down2(encoder_half))
        decoder_half = self.d2(
            self.up2(
                torch.cat(
                    (
                        F.interpolate(
                            bottleneck_quarter,
                            size=encoder_half.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                        encoder_half,
                    ),
                    dim=1,
                )
            )
        )
        decoder_full = self.d1(
            self.up1(
                torch.cat(
                    (
                        F.interpolate(
                            decoder_half,
                            size=shallow.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                        shallow,
                    ),
                    dim=1,
                )
            )
        )
        return {
            "encoder_half": encoder_half,
            "bottleneck_quarter": bottleneck_quarter,
            "decoder_half": decoder_half,
            "decoder_full": decoder_full,
        }

    def forward_with_features(self, rgb, guide=None):
        features = self.extract_features(rgb, guide)
        height, width = rgb.shape[-2:]
        residual = self.head(features["decoder_full"])[..., :height, :width]
        return rgb + residual, features

    def forward(self, rgb, guide=None):
        prediction, _ = self.forward_with_features(rgb, guide)
        return prediction


def build_model(base, guided, seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        reference = CompactDehazer(base, False)
        if not guided:
            return reference
        model = CompactDehazer(base, True)
        target = model.state_dict()
        for key, value in reference.state_dict().items():
            if key == "stem.weight":
                target[key].zero_()
                target[key][:, :3].copy_(value)
            else:
                target[key].copy_(value)
        model.load_state_dict(target)
        return model
