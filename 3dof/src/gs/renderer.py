"""Differentiable 3D Gaussian rendering adapters."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from src.cameras.planar_camera import (
    CAMERA_HEIGHT,
    CX,
    CY,
    FX,
    FY,
    legacy_c2w_to_renderer,
    pose_to_c2w,
)

try:
    import gsplat
    from gsplat import rasterization as gsplat_rasterization

    GSPLAT_VERSION = getattr(gsplat, "__version__", "unknown")
except Exception:  # pragma: no cover - environment dependent.
    gsplat = None
    gsplat_rasterization = None
    GSPLAT_VERSION = "unavailable"


def resolve_backend(requested: str, device: torch.device) -> str:
    """Resolve ``auto`` to gsplat on CUDA and the reference renderer on CPU."""
    if requested not in {"auto", "gsplat", "reference"}:
        raise ValueError(f"Unknown renderer backend: {requested}")
    if requested == "auto":
        return "gsplat" if device.type == "cuda" else "reference"
    if requested == "gsplat" and device.type != "cuda":
        raise RuntimeError("gsplat backend requires a CUDA device")
    return requested


def scaled_intrinsics(
    width: int,
    height: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Scale the legacy intrinsics to the requested render size."""
    sx = width / 128.0
    sy = height / 128.0
    return torch.tensor(
        [[[FX * sx, 0.0, CX * sx], [0.0, FY * sy, CY * sy], [0.0, 0.0, 1.0]]],
        dtype=dtype,
        device=device,
    )


def pose_to_viewmat(poses: Tensor) -> Tensor:
    """Convert legacy [x,z,yaw_degree] poses to gsplat world-to-camera matrices."""
    if poses.ndim == 1:
        poses = poses.unsqueeze(0)
    c2w_legacy = pose_to_c2w(
        poses[:, 0], poses[:, 1], poses[:, 2], camera_height=CAMERA_HEIGHT
    )
    c2w_renderer = legacy_c2w_to_renderer(c2w_legacy)
    return torch.linalg.inv(c2w_renderer)


def _quat_to_rotmat(quaternions: Tensor) -> Tensor:
    q = F.normalize(quaternions, p=2, dim=-1)
    w, x, y, z = torch.unbind(q, dim=-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(quaternions.shape[:-1] + (3, 3))


def _render_reference(
    tensors: Dict[str, Tensor],
    viewmat: Tensor,
    intrinsics: Tensor,
    width: int,
    height: int,
    background: float,
) -> Tensor:
    """Small differentiable reference renderer for CPU smoke tests."""
    means = tensors["means"]
    scales = tensors["scales"]
    quaternions = tensors["quats"]
    opacities = tensors["opacities"]
    colors = tensors["colors"]
    if colors.ndim == 3:
        colors = torch.clamp_min(0.5 + 0.2820947917738781 * colors[:, 0], 0.0)

    rotation = _quat_to_rotmat(quaternions)
    covars = (rotation * scales[:, None, :]) @ (rotation * scales[:, None, :]).transpose(-1, -2)
    view_rotation = viewmat[:3, :3]
    means_camera = means @ view_rotation.T + viewmat[:3, 3]
    covars_camera = view_rotation @ covars @ view_rotation.T
    depth = means_camera[:, 2].clamp_min(0.05)
    x, y = means_camera[:, 0], means_camera[:, 1]
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    means_2d = torch.stack((fx * x / depth + cx, fy * y / depth + cy), dim=-1)

    jacobian = torch.zeros((means.shape[0], 2, 3), dtype=means.dtype, device=means.device)
    jacobian[:, 0, 0] = fx / depth
    jacobian[:, 0, 2] = -fx * x / depth.square()
    jacobian[:, 1, 1] = fy / depth
    jacobian[:, 1, 2] = -fy * y / depth.square()
    covars_2d = jacobian @ covars_camera @ jacobian.transpose(-1, -2)
    covars_2d = covars_2d + torch.eye(2, dtype=means.dtype, device=means.device)[None] * 0.08
    precision = torch.linalg.inv(covars_2d)

    pixel_y, pixel_x = torch.meshgrid(
        torch.arange(height, dtype=means.dtype, device=means.device),
        torch.arange(width, dtype=means.dtype, device=means.device),
        indexing="ij",
    )
    offset = torch.stack(
        (pixel_x[None] - means_2d[:, 0, None, None], pixel_y[None] - means_2d[:, 1, None, None]),
        dim=-1,
    )
    quadratic = torch.einsum("nhwi,nij,nhwj->nhw", offset, precision, offset)
    weights = opacities[:, None, None] * torch.exp(-0.5 * quadratic)
    image = (weights[..., None] * colors[:, None, None, :]).sum(dim=0)
    alpha = 1.0 - torch.exp(-weights.sum(dim=0))
    return image + background * (1.0 - alpha[..., None])


def render_gaussians(
    tensors: Dict[str, Tensor],
    poses: Tensor,
    width: int = 128,
    height: int = 128,
    backend: str = "gsplat",
    background: float = 0.03,
) -> Tensor:
    """Render one or more cameras, returning [C,H,W,3]."""
    if poses.ndim == 1:
        poses = poses.unsqueeze(0)
    if poses.shape[-1] != 3:
        raise ValueError(f"poses must have shape [C,3], got {tuple(poses.shape)}")
    device = tensors["means"].device
    dtype = tensors["means"].dtype
    viewmats = pose_to_viewmat(poses.to(device=device, dtype=dtype))
    intrinsics = scaled_intrinsics(width, height, dtype, device).expand(poses.shape[0], -1, -1)

    if backend == "gsplat":
        if gsplat_rasterization is None:
            raise RuntimeError("gsplat is not importable in the active environment")
        if device.type != "cuda":
            raise RuntimeError("gsplat backend requires CUDA tensors")
        colors, _, _ = gsplat_rasterization(
            tensors["means"],
            tensors["quats"],
            tensors["scales"],
            tensors["opacities"],
            tensors["colors"],
            viewmats,
            intrinsics,
            width,
            height,
            sh_degree=0 if tensors["colors"].ndim == 3 else None,
            packed=False,
            backgrounds=torch.full(
                (poses.shape[0], 3), background, dtype=dtype, device=device
            ),
        )
        return colors

    if backend != "reference":
        raise ValueError(f"Unknown renderer backend: {backend}")
    return torch.stack(
        [
            _render_reference(
                tensors,
                viewmats[index],
                intrinsics[index],
                width,
                height,
                background,
            )
            for index in range(poses.shape[0])
        ],
        dim=0,
    )
