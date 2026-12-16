import math

import torch
from torch import nn
from torch.nn import functional as F

from pphd.models.blocks import haar_dwt2d


class CharbonnierLoss(nn.Module):
    def __init__(self, epsilon: float = 1e-3) -> None:
        super().__init__()
        self.epsilon = epsilon

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((prediction - target).square() + self.epsilon**2).mean()


def edge_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_x = prediction[..., :, 1:] - prediction[..., :, :-1]
    pred_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_x = target[..., :, 1:] - target[..., :, :-1]
    target_y = target[..., 1:, :] - target[..., :-1, :]
    return (pred_x - target_x).abs().mean() + (pred_y - target_y).abs().mean()


def ssim_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mu_x = F.avg_pool2d(prediction, 3, stride=1, padding=1)
    mu_y = F.avg_pool2d(target, 3, stride=1, padding=1)
    sigma_x = F.avg_pool2d(prediction.square(), 3, stride=1, padding=1) - mu_x.square()
    sigma_y = F.avg_pool2d(target.square(), 3, stride=1, padding=1) - mu_y.square()
    sigma_xy = F.avg_pool2d(prediction * target, 3, stride=1, padding=1) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    score = (
        (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
        / ((mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2))
    )
    return 1.0 - score.mean()


def spatial_weight_map(
    guidance: torch.Tensor,
    beta: float = 2.0,
    tau: float = 0.35,
    gamma: float = 2.0,
    clear_mask: torch.Tensor | None = None,
    clear_samples_zero: bool = True,
) -> torch.Tensor:
    if guidance.ndim != 4 or guidance.shape[1] != 1:
        raise ValueError("guidance must have shape [N, 1, H, W]")
    if beta < 0 or not math.isfinite(beta) or gamma <= 0 or not math.isfinite(gamma):
        raise ValueError("beta must be finite and nonnegative and gamma finite and positive")
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must be between 0 and 1")
    if beta == 0:
        weights = torch.ones_like(guidance)
    else:
        excess = (guidance - tau).clamp_min(0.0)
        unnormalized = 1.0 + beta * excess.pow(gamma)
        weights = unnormalized / unnormalized.mean(dim=(-2, -1), keepdim=True)
        constant = guidance.amax(dim=(-2, -1), keepdim=True) == guidance.amin(
            dim=(-2, -1), keepdim=True
        )
        weights = torch.where(constant, torch.ones_like(weights), weights)
    if clear_mask is not None and clear_samples_zero:
        mask = clear_mask.to(device=weights.device, dtype=torch.bool).reshape(-1, 1, 1, 1)
        weights = torch.where(mask, torch.zeros_like(weights), weights)
    return weights


class MiniKTM(nn.Sequential):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__(
            nn.Conv2d(input_channels, output_channels, 1),
            nn.GELU(),
            nn.Conv2d(output_channels, output_channels, 1),
        )


def _high_frequency_features(features: torch.Tensor) -> torch.Tensor:
    _, lh, hl, hh = haar_dwt2d(features)
    return torch.cat((lh, hl, hh), dim=1)


def _dwt_bands(features: torch.Tensor) -> tuple[torch.Tensor, ...]:
    height, width = features.shape[-2:]
    pad_bottom = height % 2
    pad_right = width % 2
    if pad_bottom or pad_right:
        features = F.pad(features, (0, pad_right, 0, pad_bottom), mode="replicate")
    bands = haar_dwt2d(features)
    return tuple(band[..., : (height + 1) // 2, : (width + 1) // 2] for band in bands)


def _weighted_charbonnier(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor | None = None,
    epsilon: float = 1e-3,
) -> torch.Tensor:
    error = torch.sqrt((prediction - target.detach()).square() + epsilon**2)
    if weights is None:
        return error.mean()
    weighted = error.mean(dim=1, keepdim=True) * weights
    return weighted.sum() / weights.sum().clamp_min(1e-6)


def _frequency_guidance_weights(
    guidance: torch.Tensor | None,
    size: tuple[int, int],
    clear_mask: torch.Tensor | None,
    low_frequency: bool,
) -> torch.Tensor | None:
    if guidance is None:
        return None
    resized = F.interpolate(guidance.detach(), size=size, mode="bilinear", align_corners=False)
    if low_frequency:
        raw = 1.0 + resized
    else:
        raw = 1.0 + (1.0 - resized)
    weights = raw / raw.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    if clear_mask is not None:
        mask = clear_mask.to(device=weights.device, dtype=torch.bool).reshape(-1, 1, 1, 1)
        weights = torch.where(mask, torch.ones_like(weights), weights)
    return weights


def _reliability_frequency_weights(
    teacher_ll: torch.Tensor,
    target_ll: torch.Tensor,
    gamma: float,
    guidance: torch.Tensor | None,
    clear_mask: torch.Tensor | None,
) -> torch.Tensor:
    residual = (teacher_ll.detach().float() - target_ll.detach().float()).abs().mean(1, keepdim=True)
    logits = -gamma * (residual - residual.amin(dim=(-2, -1), keepdim=True))
    if guidance is not None:
        h = F.interpolate(guidance.detach().float(), size=residual.shape[-2:], mode="bilinear", align_corners=False)
        logits = logits + torch.log1p(h)
    raw = (logits - logits.amax(dim=(-2, -1), keepdim=True)).exp()
    weights = raw / raw.mean(dim=(-2, -1), keepdim=True)
    if clear_mask is not None:
        mask = clear_mask.to(device=weights.device, dtype=torch.bool).reshape(-1, 1, 1, 1)
        weights = torch.where(mask, torch.ones_like(weights), weights)
    return weights


def _normalized_cosine_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    spatial_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    prediction = F.normalize(prediction, p=2, dim=1, eps=1e-6)
    target = F.normalize(target.detach(), p=2, dim=1, eps=1e-6)
    error = 1.0 - (prediction * target).sum(dim=1, keepdim=True)
    if spatial_weights is not None:
        spatial_weights = F.interpolate(
            spatial_weights, size=error.shape[-2:], mode="bilinear", align_corners=False
        )
        return (error * spatial_weights).mean()
    return error.mean()


class PPHDDistillationLoss(nn.Module):
    def __init__(
        self,
        student_channels: dict[str, int],
        teacher_channels: dict[str, int],
        options: dict | None = None,
    ) -> None:
        super().__init__()
        options = options or {}
        self.options = options
        self.ll_weighting = options.get("ll_weighting", "h")
        self.ll_target = options.get("ll_target", "teacher")
        self.hf_target = options.get("hf_target", "clean")
        if self.ll_weighting not in {"h", "uniform", "reliability", "h_reliability"}:
            raise ValueError(f"unknown LL weighting: {self.ll_weighting}")
        if self.ll_target not in {"teacher", "clean"} or self.hf_target not in {"clean", "teacher"}:
            raise ValueError("frequency targets must be 'teacher' or 'clean'")
        if self.ll_weighting in {"reliability", "h_reliability"}:
            self.ll_gamma = float(options.get("ll_reliability_gamma", 0))
            if not math.isfinite(self.ll_gamma) or self.ll_gamma <= 0:
                raise ValueError("LL reliability requires a finite positive ll_reliability_gamma")
        if any(key in options for key in ("ll_weighting", "ll_target", "hf_target")) and not options.get("privileged_output_frequency_split"):
            raise ValueError("LL/HF controls require privileged_output_frequency_split")
        self.pixel = CharbonnierLoss(options.get("charbonnier_epsilon", 1e-3))
        self.adapters = nn.ModuleDict()
        for option, name in (
            ("privileged_features", "privileged"),
            ("rgb_teacher_features", "rgb"),
            ("gray_teacher_features", "gray"),
        ):
            if options.get(option, False):
                for key in ("enc_1", "bottleneck"):
                    self.adapters[f"{name}_{key}"] = MiniKTM(
                        student_channels[key], teacher_channels[key]
                    )
        if options.get("clean_features", False):
            self.adapters["clean_dec_1"] = MiniKTM(
                student_channels["dec_1"], teacher_channels["dec_1"]
            )
        self.aux_veil_weight = float(options.get("aux_veil_weight", 0.0))
        if not math.isfinite(self.aux_veil_weight) or self.aux_veil_weight < 0:
            raise ValueError("aux_veil_weight must be finite and nonnegative")
        self.aux_veil_head = None
        if self.aux_veil_weight:
            channels = student_channels["bottleneck"]
            # Keep the sampler and common trainable tensors on the baseline RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.aux_veil_head = nn.Sequential(
                    nn.Conv2d(channels, channels // 2, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(channels // 2, 1, 1),
                    nn.Sigmoid(),
                )

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        student_features: dict[str, torch.Tensor] | None = None,
        privileged_output: torch.Tensor | None = None,
        privileged_features: dict[str, torch.Tensor] | None = None,
        rgb_output: torch.Tensor | None = None,
        rgb_features: dict[str, torch.Tensor] | None = None,
        gray_output: torch.Tensor | None = None,
        gray_features: dict[str, torch.Tensor] | None = None,
        clean_features: dict[str, torch.Tensor] | None = None,
        guidance: torch.Tensor | None = None,
        clear_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        options = self.options
        losses = {"pixel": self.pixel(prediction, target)}
        losses["edge"] = edge_loss(prediction, target)
        total = losses["pixel"] + options.get("edge_weight", 0.05) * losses["edge"]
        ssim_weight = options.get("ssim_weight", 0.0)
        if ssim_weight:
            losses["ssim"] = ssim_loss(prediction, target)
            total = total + ssim_weight * losses["ssim"]
        l1_weight = options.get("l1_weight", 0.0)
        if l1_weight:
            losses["l1"] = F.l1_loss(prediction, target)
            total = total + l1_weight * losses["l1"]

        if student_features is not None:
            spatial_weights = None
            if guidance is not None:
                spatial_weights = spatial_weight_map(
                    guidance,
                    beta=options.get("spatial_beta", 2.0),
                    tau=options.get("spatial_tau", 0.35),
                    gamma=options.get("spatial_gamma", 2.0),
                    clear_mask=clear_mask,
                    clear_samples_zero=options.get("clear_samples_zero", True),
                )
                if options.get("clear_samples_uniform", False) and clear_mask is not None:
                    mask = clear_mask.to(device=spatial_weights.device, dtype=torch.bool).reshape(-1, 1, 1, 1)
                    spatial_weights = torch.where(
                        mask, torch.ones_like(spatial_weights), spatial_weights
                    )
            deep_sources = (
                ("privileged", privileged_features, "privileged_features"),
                ("rgb", rgb_features, "rgb_teacher_features"),
                ("gray", gray_features, "gray_teacher_features"),
            )
            for name, teacher_features, enabled_key in deep_sources:
                if teacher_features is None or not options.get(enabled_key, False):
                    continue
                for key in ("enc_1", "bottleneck"):
                    deep_weights = (
                        spatial_weights
                        if name == "gray" and options.get("dehaze_h_weight", False)
                        else None
                    )
                    value = _normalized_cosine_loss(
                        self.adapters[f"{name}_{key}"](student_features[key]),
                        teacher_features[key],
                        deep_weights,
                    )
                    losses[f"{name}_{key}"] = value
                    total = total + options.get("deep_feature_weight", 1.0) * value
            if clean_features is not None and options.get("clean_features", False):
                student_dec = self.adapters["clean_dec_1"](student_features["dec_1"])
                clean_dec = clean_features["dec_1"]
                if options.get("clean_hf_only", False):
                    student_dec = _high_frequency_features(student_dec)
                    clean_dec = _high_frequency_features(clean_dec)
                clean_weights = (
                    spatial_weights
                    if options.get("dehaze_h_weight", False)
                    else None
                )
                value = _normalized_cosine_loss(
                    student_dec,
                    clean_dec,
                    clean_weights,
                )
                losses["clean_dec_1"] = value
                clean_scale = options.get("clean_hf_weight", 0.25) if options.get("clean_hf_only", False) else 1.0
                total = total + options.get("clean_feature_weight", 1.0) * clean_scale * value
            if privileged_output is not None and options.get(
                "privileged_output_frequency_split", False
            ):
                student_ll, _, _, _ = _dwt_bands(prediction)
                teacher_ll, _, _, _ = _dwt_bands(privileged_output.detach())
                lf_weights = _frequency_guidance_weights(
                    guidance, student_ll.shape[-2:], clear_mask, low_frequency=True
                )
                ll_target = teacher_ll
                if self.ll_target == "clean":
                    ll_target = _dwt_bands(target)[0]
                if self.ll_weighting == "uniform":
                    lf_weights = torch.ones_like(student_ll[:, :1])
                elif self.ll_weighting in {"reliability", "h_reliability"}:
                    h = guidance if self.ll_weighting == "h_reliability" else None
                    if self.ll_weighting == "h_reliability" and h is None:
                        raise ValueError("LL h_reliability weighting requires H guidance")
                    lf_weights = _reliability_frequency_weights(
                        teacher_ll, _dwt_bands(target)[0], self.ll_gamma, h, clear_mask
                    )
                value = _weighted_charbonnier(
                    student_ll, ll_target, lf_weights, self.pixel.epsilon
                )
                losses["privileged_output_ll"] = value
                total = total + options["privileged_output_weight"] * value
                hf_gt_weight = options.get("lambda_hf_gt", 0.0)
                if hf_gt_weight:
                    _, student_lh, student_hl, student_hh = _dwt_bands(prediction)
                    hf_reference = privileged_output.detach() if self.hf_target == "teacher" else target
                    _, target_lh, target_hl, target_hh = _dwt_bands(hf_reference)
                    student_hf = torch.cat((student_lh, student_hl, student_hh), dim=1)
                    target_hf = torch.cat((target_lh, target_hl, target_hh), dim=1)
                    hf_weights = _frequency_guidance_weights(
                        guidance, student_hf.shape[-2:], clear_mask, low_frequency=False
                    )
                    value = _weighted_charbonnier(
                        student_hf, target_hf, hf_weights, self.pixel.epsilon
                    )
                    losses["hf_teacher" if self.hf_target == "teacher" else "hf_gt"] = value
                    total = total + hf_gt_weight * value
            elif privileged_output is not None and options.get(
                "privileged_output_weight", 0.0
            ):
                output_weights = spatial_weights if options.get(
                    "privileged_output_use_h_weight", False
                ) else None
                if output_weights is None:
                    value = self.pixel(prediction, privileged_output)
                else:
                    error = torch.sqrt(
                        (prediction - privileged_output.detach()).square()
                        + self.pixel.epsilon**2
                    )
                    denominator = output_weights.sum().clamp_min(1e-6) * error.shape[1]
                    value = (error * output_weights).sum() / denominator
                losses["privileged_output"] = value
                total = total + options["privileged_output_weight"] * value
            if rgb_output is not None and options.get("rgb_output_weight", 0.0):
                value = self.pixel(prediction, rgb_output)
                losses["rgb_output"] = value
                total = total + options["rgb_output_weight"] * value
            if gray_output is not None and options.get("gray_output_weight", 0.0):
                if guidance is not None and (
                    options.get("dehaze_h_weight", False)
                    or options.get("gray_output_use_h_weight", False)
                ):
                    output_weights = spatial_weights
                    error = torch.sqrt(
                        (prediction - gray_output.detach()).square()
                        + self.pixel.epsilon**2
                    ).mean(dim=1, keepdim=True)
                    value = (error * output_weights).sum() / output_weights.sum().clamp_min(1e-6)
                else:
                    value = self.pixel(prediction, gray_output)
                losses["gray_output"] = value
                total = total + options["gray_output_weight"] * value
        if self.aux_veil_head is not None:
            if student_features is None or guidance is None:
                raise ValueError("auxiliary veil supervision requires student features and paired guidance")
            predicted_veil = self.aux_veil_head(student_features["bottleneck"])
            veil_target = F.interpolate(
                guidance.detach(), size=predicted_veil.shape[-2:], mode="bilinear", align_corners=False
            )
            losses["aux_veil"] = self.pixel(predicted_veil, veil_target)
            total = total + self.aux_veil_weight * losses["aux_veil"]
        losses["total"] = total
        return losses
