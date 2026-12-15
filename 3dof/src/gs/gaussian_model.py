"""Trainable 3D Gaussian parameter container."""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import torch
from torch import Tensor, nn

from src.cameras.planar_camera import CAMERA_HEIGHT, pose_to_c2w


class GaussianModel(nn.Module):
    """Minimal 3DGS model with RGB and degree-0 SH appearance modes."""

    def __init__(
        self,
        xyz: Tensor,
        scale: Tensor,
        rotation: Tensor,
        opacity: Tensor,
        color: Optional[Tensor] = None,
        sh: Optional[Tensor] = None,
        color_mode: str = "rgb",
    ) -> None:
        super().__init__()
        if color_mode not in {"rgb", "sh"}:
            raise ValueError(f"Unsupported color_mode: {color_mode}")
        if (color is None) == (sh is None):
            raise ValueError("Provide exactly one of color or sh")

        self.color_mode = color_mode
        self.xyz = nn.Parameter(xyz)
        self.scale = nn.Parameter(scale)
        self.rotation = nn.Parameter(rotation)
        self.opacity = nn.Parameter(opacity)
        self.color = nn.Parameter(color) if color is not None else None
        self.sh = nn.Parameter(sh) if sh is not None else None

    @classmethod
    def initialize(
        cls,
        poses: Tensor,
        num_gaussians: int,
        seed: int,
        color_mode: str = "rgb",
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> "GaussianModel":
        """Deterministically initialize Gaussians in the observed camera volume."""
        if poses.ndim != 2 or poses.shape[-1] != 3 or poses.shape[0] == 0:
            raise ValueError("poses must have shape [C, 3] and contain at least one pose")
        if num_gaussians < 1:
            raise ValueError("num_gaussians must be positive")

        device = device or poses.device
        poses = poses.to(device=device, dtype=dtype)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        camera_index = torch.arange(num_gaussians, device=device) % poses.shape[0]
        selected_poses = poses[camera_index]
        c2w = pose_to_c2w(
            selected_poses[:, 0],
            selected_poses[:, 1],
            selected_poses[:, 2],
            camera_height=CAMERA_HEIGHT,
        )

        random = lambda shape: torch.rand(shape, generator=generator, dtype=dtype).to(device)
        local_x = (random((num_gaussians,)) - 0.5) * 2.2
        local_y = (random((num_gaussians,)) - 0.5) * 1.6
        depth = 1.4 + random((num_gaussians,)) * 4.0
        local_points = torch.stack((local_x, local_y, -depth), dim=-1)
        xyz = c2w[:, :3, 3] + torch.einsum("nij,nj->ni", c2w[:, :3, :3], local_points)

        initial_scale = 0.075 + 0.04 * random((num_gaussians, 3))
        scale = torch.log(torch.expm1(initial_scale))
        rotation = torch.randn((num_gaussians, 4), generator=generator, dtype=dtype).to(device)
        rotation[:, 0] += 1.5
        initial_opacity = torch.full((num_gaussians,), 0.35, dtype=dtype, device=device)
        opacity = torch.logit(initial_opacity)

        if color_mode == "rgb":
            initial_color = 0.25 + 0.5 * random((num_gaussians, 3))
            color = torch.logit(initial_color.clamp(1e-4, 1.0 - 1e-4))
            sh = None
        else:
            color = None
            # The degree-0 SH basis is 0.28209479. A zero-centered raw SH
            # coefficient produces the gsplat background color initially.
            sh = 0.15 * torch.randn(
                (num_gaussians, 1, 3), generator=generator, dtype=dtype
            ).to(device)

        return cls(xyz, scale, rotation, opacity, color, sh, color_mode=color_mode)

    @classmethod
    def from_checkpoint(cls, checkpoint: Dict[str, object], device: torch.device) -> "GaussianModel":
        """Restore the saved tensors without rerunning random initialization."""
        state = checkpoint["model_state"]
        model = cls(
            xyz=state["xyz"].to(device),
            scale=state["scale"].to(device),
            rotation=state["rotation"].to(device),
            opacity=state["opacity"].to(device),
            color=state["color"].to(device) if "color" in state else None,
            sh=state["sh"].to(device) if "sh" in state else None,
            color_mode=checkpoint["color_mode"],
        )
        model.load_state_dict(state)
        return model

    @property
    def num_gaussians(self) -> int:
        return int(self.xyz.shape[0])

    def render_tensors(self) -> Dict[str, Tensor]:
        """Return renderer-ready tensors while keeping gradients connected."""
        values: Dict[str, Tensor] = {
            "means": self.xyz,
            "quats": self.rotation,
            "scales": torch.nn.functional.softplus(self.scale) + 1e-4,
            "opacities": torch.sigmoid(self.opacity),
        }
        if self.color_mode == "rgb":
            values["colors"] = torch.sigmoid(self.color)
        else:
            values["colors"] = self.sh
        return values

    def parameter_groups(self, learning_rate: float) -> Iterable[Dict[str, object]]:
        """Expose one optimizer group for the model."""
        return [{"params": list(self.parameters()), "lr": learning_rate}]

    def state_dict_for_checkpoint(self) -> Dict[str, object]:
        """Return model state plus the appearance mode needed for restoration."""
        return {"state_dict": self.state_dict(), "color_mode": self.color_mode}

    def extra_repr(self) -> str:
        return f"num_gaussians={self.num_gaussians}, color_mode={self.color_mode!r}"
