"""Training-only H-weighted feature imitation components."""
import torch
from torch import nn
from torch.nn import functional as F


def compute_normalized_spatial_weight(
    haze_hint,
    target_size,
    alpha=1.0,
    clear_mask=None,
):
    if haze_hint.ndim != 4 or haze_hint.shape[1] != 1:
        raise ValueError("H must have shape N,1,H,W")
    if not torch.isfinite(haze_hint).all():
        raise ValueError("H contains non-finite values")
    minimum = float(haze_hint.detach().min())
    maximum = float(haze_hint.detach().max())
    if minimum < -1e-6 or maximum > 1.0 + 1e-6:
        raise ValueError(f"H must lie in [0,1], got [{minimum}, {maximum}]")
    if alpha < 0:
        raise ValueError("alpha must be nonnegative")

    batch_size = haze_hint.shape[0]
    height, width = target_size
    if alpha == 0:
        weight = torch.ones(
            (batch_size, 1, height, width),
            device=haze_hint.device,
            dtype=torch.float32,
        )
    else:
        hint = haze_hint.detach().float().clamp(0, 1)
        if hint.shape[-2:] != (height, width):
            hint = F.interpolate(
                hint,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        unnormalized = 1.0 + float(alpha) * hint
        mean = unnormalized.mean(dim=(2, 3), keepdim=True)
        weight = unnormalized / mean
        constant_hint = hint.amax(dim=(2, 3), keepdim=True) == hint.amin(
            dim=(2, 3), keepdim=True
        )
        weight = torch.where(constant_hint, torch.ones_like(weight), weight)

    if clear_mask is not None:
        clear_mask = clear_mask.to(device=weight.device, dtype=torch.bool).view(-1)
        if clear_mask.numel() != batch_size:
            raise ValueError("clear_mask must contain one value per batch item")
        weight = torch.where(
            clear_mask[:, None, None, None],
            torch.ones_like(weight),
            weight,
        )
    return weight.detach()


class HWeightedFeatureImitationLoss(nn.Module):
    def __init__(self, student_channels, layer_names, alpha=1.0, teacher_channels=None):
        super().__init__()
        self.layer_names = tuple(layer_names)
        self.alpha = float(alpha)
        teacher_channels = teacher_channels or student_channels
        self.projections = nn.ModuleDict()
        for name in self.layer_names:
            projection = nn.Conv2d(
                student_channels[name],
                teacher_channels[name],
                kernel_size=1,
            )
            if student_channels[name] == teacher_channels[name]:
                with torch.no_grad():
                    projection.weight.zero_()
                    channels = student_channels[name]
                    projection.weight[:, :, 0, 0].copy_(torch.eye(
                        channels,
                        device=projection.weight.device,
                        dtype=projection.weight.dtype,
                    ))
                    projection.bias.zero_()
            self.projections[name] = projection

    def forward(self, student_features, teacher_features, haze_hint, clear_mask=None):
        total = None
        layer_losses = {}
        weight_stats = {}
        for name in self.layer_names:
            student = student_features[name]
            teacher = teacher_features[name].detach()
            if student.shape[0] != teacher.shape[0]:
                raise ValueError(f"Batch mismatch at feature level {name}")
            if student.shape[-2:] != teacher.shape[-2:]:
                raise ValueError(f"Spatial mismatch at feature level {name}")

            projected = self.projections[name](student)
            if projected.shape != teacher.shape:
                raise ValueError(f"Channel mismatch after projection at {name}")
            weight = compute_normalized_spatial_weight(
                haze_hint,
                teacher.shape[-2:],
                alpha=self.alpha,
                clear_mask=clear_mask,
            )
            layer_loss = (weight * (projected - teacher).abs()).mean()
            layer_losses[name] = layer_loss
            weight_stats[name] = {
                "mean": weight.mean().detach(),
                "minimum": weight.min().detach(),
                "maximum": weight.max().detach(),
            }
            total = layer_loss if total is None else total + layer_loss

        if total is None:
            raise ValueError("At least one feature level is required")
        return total, layer_losses, weight_stats
