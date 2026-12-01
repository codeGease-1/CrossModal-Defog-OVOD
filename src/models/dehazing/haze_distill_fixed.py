"""Fixed training-only feature imitation for residual RGB dehazers."""
import torch
from torch import nn
from torch.nn import functional as F

FEATURE_LAYERS = ("encoder_half", "bottleneck_quarter")


class FixedFeatureImitationLoss(nn.Module):
    """Two-level nonlinear adapters with unit-normalized feature matching."""

    def __init__(self, student_channels, teacher_channels):
        super().__init__()
        self.layer_names = FEATURE_LAYERS
        self.adapters = nn.ModuleDict()
        for name in self.layer_names:
            self.adapters[name] = nn.Sequential(
                nn.Conv2d(int(student_channels[name]), int(teacher_channels[name]), 1),
                nn.GELU(),
                nn.Conv2d(int(teacher_channels[name]), int(teacher_channels[name]), 1),
            )

    @staticmethod
    def spatial_weight(prompt, target_size, method, clear_mask, batch_size, device):
        if method == "B_fixed":
            weight = torch.ones((batch_size, 1, *target_size), device=device, dtype=torch.float32)
        else:
            if prompt is None or prompt.ndim != 4 or prompt.shape[0] != batch_size or prompt.shape[1] != 1:
                raise ValueError("Spatial prompt must have shape N,1,H,W")
            hint = prompt.detach().float()
            if not torch.isfinite(hint).all():
                raise ValueError("Spatial prompt contains non-finite values")
            minimum, maximum = float(hint.min()), float(hint.max())
            if minimum < -1e-6 or maximum > 1.0 + 1e-6:
                raise ValueError(f"Spatial prompt must lie in [0,1], got [{minimum}, {maximum}]")
            if hint.shape[-2:] != tuple(target_size):
                hint = F.interpolate(hint, size=target_size, mode="bilinear", align_corners=False)
            raw = 1.0 + hint.clamp(0.0, 1.0)
            weight = raw / raw.mean(dim=(2, 3), keepdim=True)
        weight = weight.detach()
        clear_mask = clear_mask.to(device=device, dtype=torch.bool).view(-1)
        if clear_mask.numel() != batch_size:
            raise ValueError("clear_mask must contain one flag per image")
        active = (~clear_mask).view(batch_size, 1, 1, 1)
        return torch.where(active, weight, torch.zeros_like(weight)).detach(), weight

    def forward(self, student_features, teacher_features, prompt, method, clear_mask, capture_stats=False):
        total, layer_losses, weight_stats = None, {}, {}
        for name in self.layer_names:
            student, teacher = student_features[name], teacher_features[name].detach()
            if student.shape[0] != teacher.shape[0] or student.shape[-2:] != teacher.shape[-2:]:
                raise ValueError(f"Student/teacher feature shape mismatch at {name}")
            projected = self.adapters[name](student)
            if projected.shape != teacher.shape:
                raise ValueError(f"Adapter output mismatch at {name}")
            student_unit = F.normalize(projected.float(), dim=1)
            teacher_unit = F.normalize(teacher.float(), dim=1)
            weight, unmasked_weight = self.spatial_weight(
                prompt, teacher.shape[-2:], method, clear_mask, teacher.shape[0], teacher.device
            )
            layer_loss = (weight * (student_unit - teacher_unit).abs()).mean()
            layer_losses[name] = layer_loss
            active = ~clear_mask.to(device=teacher.device, dtype=torch.bool).view(-1)
            values = unmasked_weight[active].flatten()
            if values.numel():
                stats = {
                    "active_mean": values.mean().detach(),
                    "active_min": values.min().detach(),
                    "active_max": values.max().detach(),
                    "clear_weight_mean": torch.zeros((), device=teacher.device),
                }
                if capture_stats:
                    q = torch.quantile(values, torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=teacher.device))
                    stats.update({f"active_q{percent:02d}": q[index].detach() for index, percent in enumerate((5, 25, 50, 75, 95))})
                weight_stats[name] = stats
            else:
                weight_stats[name] = {key: torch.zeros((), device=teacher.device) for key in ("active_mean", "active_min", "active_max", "clear_weight_mean")}
            total = layer_loss if total is None else total + layer_loss
        return total, layer_losses, weight_stats
