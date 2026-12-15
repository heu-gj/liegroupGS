"""Pose Encoder models used by the independent Step 12 experiment."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class LegacySingleSceneBackbone(nn.Module):
    """The five-layer CNN from the legacy Pose Encoder, adapted to one scene."""

    def __init__(self, channel: int = 3, hidden_dim: int = 96):
        super().__init__()
        self.conv1 = nn.Conv2d(channel, 64, 4, 2, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 4, 2, padding=1)
        self.conv3 = nn.Conv2d(128, 256, 4, 2, padding=1)
        self.conv4 = nn.Conv2d(256, 256, 4, 2, padding=1)
        self.conv5 = nn.Conv2d(256, 256, 4, 2, padding=1)
        self.gamma1 = nn.Parameter(torch.randn(1, 64) * 1e-3)
        self.beta1 = nn.Parameter(torch.randn(1, 64) * 1e-3)
        self.gamma2 = nn.Parameter(torch.randn(1, 128) * 1e-3)
        self.beta2 = nn.Parameter(torch.randn(1, 128) * 1e-3)
        self.gamma3 = nn.Parameter(torch.randn(1, 256) * 1e-3)
        self.beta3 = nn.Parameter(torch.randn(1, 256) * 1e-3)
        self.gamma4 = nn.Parameter(torch.randn(1, 256) * 1e-3)
        self.beta4 = nn.Parameter(torch.randn(1, 256) * 1e-3)
        self.gamma5 = nn.Parameter(torch.randn(1, 256) * 1e-3)
        self.beta5 = nn.Parameter(torch.randn(1, 256) * 1e-3)
        self.loc_head = nn.Linear(256 * 4 * 4, hidden_dim)
        self.view_head = nn.Linear(256 * 4 * 4, hidden_dim)

    @staticmethod
    def _instance_norm(value: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        mean = value.mean(dim=(2, 3), keepdim=True)
        sigma = torch.sqrt((value - mean).square().mean(dim=(2, 3), keepdim=True) + 1e-7)
        return gamma[:, :, None, None] * (value - mean) / sigma + beta[:, :, None, None]

    def features(self, images: Tensor) -> Tensor:
        value = self.conv1(images)
        value = F.leaky_relu(self._instance_norm(value, self.gamma1, self.beta1))
        value = self.conv2(value)
        value = F.leaky_relu(self._instance_norm(value, self.gamma2, self.beta2))
        value = self.conv3(value)
        value = F.leaky_relu(self._instance_norm(value, self.gamma3, self.beta3))
        value = self.conv4(value)
        value = F.leaky_relu(self._instance_norm(value, self.gamma4, self.beta4))
        value = self.conv5(value)
        value = F.leaky_relu(self._instance_norm(value, self.gamma5, self.beta5))
        return value.reshape(value.shape[0], -1)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        features = self.features(images)
        location = self.loc_head(features).reshape(images.shape[0], 6, 16)
        location = location / (location.norm(dim=-1, keepdim=True).clamp_min(1e-8) * 6.0)
        view = F.normalize(self.view_head(features), dim=-1)
        return location.reshape(images.shape[0], -1), view


class DirectPoseEncoder(nn.Module):
    """Same backbone capacity, directly regressing normalized x/z and yaw circle."""

    def __init__(self, channel: int = 3):
        super().__init__()
        self.backbone = LegacySingleSceneBackbone(channel, hidden_dim=96)
        # The direct baseline shares only the convolutional/normalization
        # backbone; remove the unused code heads so its trainable capacity is
        # not accidentally larger than the Deep Lie encoder.
        del self.backbone.loc_head
        del self.backbone.view_head
        self.pose_head = nn.Linear(256 * 4 * 4, 4)

    def forward(self, images: Tensor) -> Tensor:
        return self.pose_head(self.backbone.features(images))


class ContinuousPoseDecoder(nn.Module):
    """D_psi: frozen-code to normalized x/z and a periodic yaw vector."""

    def __init__(self, code_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(code_dim, 128), nn.LeakyReLU(0.2),
            nn.Linear(128, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 4),
        )

    def forward(self, code: Tensor) -> Tensor:
        return self.net(code)


def pose_loss(prediction: Tensor, pose: Tensor) -> Tensor:
    """Regression loss for normalized x/z and a unit-circle yaw target."""
    target_xy = pose[:, :2] - 1.0
    theta = torch.deg2rad(pose[:, 2])
    target_circle = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    pred_circle = F.normalize(prediction[:, 2:], dim=-1)
    return F.mse_loss(prediction[:, :2], target_xy) + (1.0 - (pred_circle * target_circle).sum(-1)).mean()


def decode_pose(prediction: Tensor) -> Tensor:
    """Decode normalized x/z and periodic yaw logits to [x,z,yaw_degree]."""
    xy = prediction[:, :2] + 1.0
    yaw = torch.remainder(torch.rad2deg(torch.atan2(prediction[:, 3], prediction[:, 2])), 360.0)
    return torch.cat((xy, yaw[:, None]), dim=-1)


def pose_metrics(prediction: Tensor, pose: Tensor) -> dict[str, float]:
    decoded = decode_pose(prediction)
    target_yaw = pose[:, 2]
    yaw_error = torch.remainder(decoded[:, 2] - target_yaw + 180.0, 360.0) - 180.0
    translation_error = decoded[:, :2] - pose[:, :2]
    return {
        "translation_rmse": float(translation_error.square().mean().sqrt()),
        "translation_mae": float(translation_error.abs().mean()),
        "yaw_rmse_degree": float(yaw_error.square().mean().sqrt()),
        "yaw_mae_degree": float(yaw_error.abs().mean()),
    }
