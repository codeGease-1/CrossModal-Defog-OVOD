"""MixDehazeNet training loss adapted from upstream utils/CR_res.py (MIT)."""
import torch
from torch import nn
from torch.nn import functional as F


class MixDehazeNetLoss(nn.Module):
    """Published L1 plus the frozen-parameter ResNet152 contrastive term."""

    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet152_Weights, resnet152

        net = resnet152(weights=ResNet152_Weights.IMAGENET1K_V1)
        layers = list(net.children())
        self.stages = nn.ModuleList([
            nn.Sequential(*layers[:-5]), nn.Sequential(*layers[-5:-4]),
            nn.Sequential(*layers[-4:-3]), nn.Sequential(*layers[-3:-2]),
        ])
        self.stages.requires_grad_(False)
        self.weights = (1 / 16, 1 / 8, 1 / 4, 1)

    def features(self, image):
        outputs = []
        for stage in self.stages:
            image = stage(image)
            outputs.append(image)
        return outputs

    def forward(self, prediction, target, source):
        prediction, target, source = (2 * x - 1 for x in (prediction, target, source))
        anchors = self.features(prediction)
        with torch.no_grad():
            positives = self.features(target)
            negatives = self.features(source)
        terms = [
            weight * F.l1_loss(a, p) / (F.l1_loss(a, n) + 1e-7)
            for weight, a, p, n in zip(self.weights, anchors, positives, negatives)
        ]
        return F.l1_loss(prediction, target) + 0.1 * sum(terms)
