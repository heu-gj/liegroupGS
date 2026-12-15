"""Photometric losses used by the 3DGS training loop."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def _as_nchw(image: Tensor) -> Tensor:
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[-1] != 3:
        raise ValueError(f"Expected image shape [H,W,3] or [N,H,W,3], got {tuple(image.shape)}")
    return image.permute(0, 3, 1, 2)


def l1_loss(prediction: Tensor, target: Tensor) -> Tensor:
    return torch.abs(prediction - target).mean()


def ssim(prediction: Tensor, target: Tensor, window_size: int = 11) -> Tensor:
    prediction_nchw = _as_nchw(prediction)
    target_nchw = _as_nchw(target)
    if prediction_nchw.shape != target_nchw.shape:
        raise ValueError("Prediction and target shapes must match")
    if window_size < 1 or window_size % 2 != 1:
        raise ValueError("SSIM window_size must be positive and odd")
    coords = torch.arange(window_size, device=prediction.device, dtype=prediction.dtype)
    gaussian = torch.exp(-((coords - window_size // 2) ** 2) / (2 * 1.5**2))
    gaussian = gaussian / gaussian.sum()
    window = (gaussian[:, None] * gaussian[None, :]).expand(3, 1, -1, -1).contiguous()
    padding = window_size // 2
    def filter_image(image: Tensor) -> Tensor:
        return F.conv2d(image, window, padding=padding, groups=3)

    mu_x = filter_image(prediction_nchw)
    mu_y = filter_image(target_nchw)
    sigma_x = filter_image(prediction_nchw.square()) - mu_x.square()
    sigma_y = filter_image(target_nchw.square()) - mu_y.square()
    sigma_xy = filter_image(prediction_nchw * target_nchw) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    return (numerator / denominator.clamp_min(torch.finfo(prediction.dtype).eps**2)).mean()


def dssim_loss(prediction: Tensor, target: Tensor) -> Tensor:
    return (1.0 - ssim(prediction, target)) * 0.5


def render_loss(
    prediction: Tensor,
    target: Tensor,
    lambda_dssim: float = 0.2,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    if not 0.0 <= lambda_dssim <= 1.0:
        raise ValueError("lambda_dssim must be in [0, 1]")
    l1 = l1_loss(prediction, target)
    dssim = dssim_loss(prediction, target)
    total = (1.0 - lambda_dssim) * l1 + lambda_dssim * dssim
    return total, {"l1": l1, "dssim": dssim}


def psnr(prediction: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    mse = (prediction - target).square().mean().clamp_min(eps)
    return -10.0 * torch.log10(mse)
