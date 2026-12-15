"""Device-agnostic Deep Lie representation extracted from the mentor code.

The external grid convention follows the legacy implementation:
rotation grid indices are in ``[0, 2 * grid_num]`` and location grid
coordinates are ``[x_index, y_index]``.  Angles passed to the Lie operators
are radians; location residuals are normalized by the configured grid spacing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Union

import torch
from torch import Tensor, nn


Number = Union[int, float, Tensor]


@dataclass(frozen=True)
class DeepLieConfig:
    """Legacy defaults shared by pose estimation and diff synthesis."""

    num_block: int = 6
    block_size: int = 16
    grid_num: int = 18
    grid_angle: float = math.pi / 18.0
    num_B_loc: int = 144
    num_B_dtheta: int = 5
    x_location_num: int = 40
    x_location_length: float = 2.0 / 40.0
    y_location_num: int = 40
    y_location_length: float = 2.0 / 40.0
    init_scale: float = 1e-3
    include_t_loc: bool = False

    @property
    def hidden_dim(self) -> int:
        return self.num_block * self.block_size

    @property
    def antisym_parameters(self) -> int:
        return self.block_size * (self.block_size - 1) // 2

    @property
    def location_grid_spacing(self) -> tuple[float, float]:
        return self.x_location_length, self.y_location_length


def construct_antisym_matrix(value: Tensor, dim: int) -> Tensor:
    """Expand packed upper-triangular values into batched skew matrices."""

    expected = dim * (dim - 1) // 2
    if value.shape[-1] != expected:
        raise ValueError(f"Expected packed dimension {expected}, got {value.shape[-1]}")
    rows, cols = torch.triu_indices( dim, dim, offset=1, device=value.device)
    matrix = value.new_zeros(*value.shape[:-1], dim, dim)
    matrix[..., rows, cols] = value
    return matrix - matrix.transpose(-1, -2)


def block_diagonal(matrices: Union[Tensor, Sequence[Tensor]]) -> Tensor:
    """Build a differentiable batched block-diagonal matrix.

    A tensor input is interpreted like the legacy call: its first dimension
    enumerates blocks and all remaining leading dimensions are batch
    dimensions.  A sequence input contains matrices with identical batch
    shapes.
    """

    if isinstance(matrices, Tensor):
        if matrices.ndim < 3:
            raise ValueError("Tensor input must have shape [blocks, ..., dim, dim]")
        blocks = list(matrices.unbind(0))
    else:
        blocks = list(matrices)
    if not blocks:
        raise ValueError("At least one matrix block is required")
    if any(block.ndim < 2 or block.shape[-1] != block.shape[-2] for block in blocks):
        raise ValueError("Every block must be square")
    batch_shape = blocks[0].shape[:-2]
    if any(block.shape[:-2] != batch_shape for block in blocks):
        raise ValueError("All blocks must have the same batch shape")

    total = sum(block.shape[-1] for block in blocks)
    pieces = []
    left = 0
    for index, block in enumerate(blocks):
        right = total - left - block.shape[-1]
        pieces.append(torch.nn.functional.pad(block, (left, right, 0, 0)))
        left += block.shape[-1]
    return torch.cat(pieces, dim=-2)


class DeepLieRepresentation(nn.Module):
    """Learnable grid codes and block-diagonal Lie generators.

    This module intentionally contains the representation/motion portion of
    the mentor models only.  Image encoders and decoders remain separate so
    this component can be tested and reused by the later Deep Lie pipeline.
    """

    def __init__(self, config: Optional[DeepLieConfig] = None, *, device=None, dtype=torch.float32):
        super().__init__()
        self.config = config or DeepLieConfig()
        cfg = self.config
        if cfg.num_block < 1 or cfg.block_size < 2:
            raise ValueError("num_block must be positive and block_size must be at least 2")
        if cfg.num_B_loc < 1 or cfg.grid_num < 1:
            raise ValueError("grid_num and num_B_loc must be positive")
        if cfg.x_location_num < 1 or cfg.y_location_num < 1:
            raise ValueError("location grid counts must be positive")
        factory = {"device": device, "dtype": dtype}
        packed = cfg.antisym_parameters
        self.v_location = nn.Parameter(torch.randn(cfg.x_location_num + 1, cfg.y_location_num + 1, cfg.hidden_dim, **factory) * cfg.init_scale)
        self.v_view = nn.Parameter(torch.randn(2 * cfg.grid_num + 1, cfg.hidden_dim, **factory) * cfg.init_scale)
        self.B_rot_M = nn.Parameter(torch.randn(cfg.num_block, 1, packed, **factory) * cfg.init_scale)
        self.B_loc_M = nn.Parameter(torch.randn(cfg.num_block, cfg.num_B_loc, packed, **factory) * cfg.init_scale)
        if cfg.include_t_loc:
            self.T_loc_M = nn.Parameter(torch.randn(cfg.num_block, 1, packed, **factory) * cfg.init_scale)
        else:
            self.register_parameter("T_loc_M", None)

    @property
    def num_block(self) -> int:
        return self.config.num_block

    @property
    def block_size(self) -> int:
        return self.config.block_size

    @property
    def hidden_dim(self) -> int:
        return self.config.hidden_dim

    @property
    def grid_num(self) -> int:
        return self.config.grid_num

    @property
    def grid_angle(self) -> float:
        return self.config.grid_angle

    @property
    def num_B_loc(self) -> int:
        return self.config.num_B_loc

    @property
    def x_location_num(self) -> int:
        return self.config.x_location_num

    @property
    def y_location_num(self) -> int:
        return self.config.y_location_num

    @property
    def location_grid_spacing(self) -> tuple[float, float]:
        return self.config.location_grid_spacing

    def build_generators(self) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        """Materialize ``B_rot``, ``B_loc`` and optional ``T_loc`` on parameters' device."""

        b_rot_blocks = construct_antisym_matrix(self.B_rot_M, self.block_size)
        b_loc_blocks = construct_antisym_matrix(self.B_loc_M, self.block_size)
        b_rot = block_diagonal(b_rot_blocks).reshape(self.hidden_dim, self.hidden_dim)
        b_loc = block_diagonal(b_loc_blocks)
        t_loc = None
        if self.T_loc_M is not None:
            t_loc = block_diagonal(construct_antisym_matrix(self.T_loc_M, self.block_size)).reshape(self.hidden_dim, self.hidden_dim)
        return b_rot, b_loc, t_loc

    def normalized_codes(self) -> tuple[Tensor, Tensor]:
        """Return the legacy block-normalized location and unit view codes."""

        view = self.v_view / self.v_view.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(self.v_view.dtype).eps)
        location = self.v_location.reshape(self.x_location_num + 1, self.y_location_num + 1, self.num_block, self.block_size)
        location = location / (location.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(location.dtype).eps) * self.num_block)
        return location.reshape(self.x_location_num + 1, self.y_location_num + 1, self.hidden_dim), view

    def get_M_rot(self, B: Tensor, a: Number) -> Tensor:
        """Legacy second-order exponential approximation ``I + aB + a²B²/2``."""

        if B.shape[-2:] != (self.hidden_dim, self.hidden_dim):
            raise ValueError(f"B must end in [{self.hidden_dim}, {self.hidden_dim}], got {tuple(B.shape)}")
        angle = torch.as_tensor(a, device=B.device, dtype=B.dtype)
        if B.ndim == 2:
            generator = B.unsqueeze(0)
        else:
            generator = B
        if generator.shape[0] not in (1, angle.numel()) and angle.numel() != 1:
            raise ValueError("B batch and angle batch are incompatible")
        angle = angle.reshape(-1, 1, 1)
        if generator.shape[0] == 1 and angle.shape[0] != 1:
            generator = generator.expand(angle.shape[0], -1, -1)
        elif angle.shape[0] == 1 and generator.shape[0] != 1:
            angle = angle.expand(generator.shape[0], -1, -1)
        identity = torch.eye(self.hidden_dim, device=B.device, dtype=B.dtype).expand(generator.shape[0], -1, -1)
        return identity + generator * angle + torch.bmm(generator, generator) * angle.square() / 2.0

    def _dx_to_theta_id_dr(self, dx: Tensor) -> tuple[Tensor, Tensor]:
        if dx.ndim != 2 or dx.shape[-1] != 2:
            raise ValueError(f"dx must have shape [N, 2], got {tuple(dx.shape)}")
        theta = torch.remainder(torch.atan2(dx[:, 1], dx[:, 0]), 2.0 * math.pi)
        theta_id = torch.round(theta / (2.0 * math.pi / self.num_B_loc)).long().clamp(0, self.num_B_loc - 1)
        return theta_id, torch.linalg.vector_norm(dx, dim=-1)

    def get_M_loc(self, B: Tensor, dx: Tensor) -> Tensor:
        """Construct location motion matrices from planar displacement vectors."""

        if B.ndim != 3 or B.shape[0] != self.num_B_loc:
            raise ValueError(f"B must have shape [{self.num_B_loc}, H, H], got {tuple(B.shape)}")
        theta_id, distance = self._dx_to_theta_id_dr(dx.to(device=B.device, dtype=B.dtype))
        generator = B[theta_id]
        identity = torch.eye(self.hidden_dim, device=B.device, dtype=B.dtype).expand(dx.shape[0], -1, -1)
        scale = distance.reshape(-1, 1, 1)
        return identity + generator * scale + torch.bmm(generator, generator) * scale.square() / 2.0

    def motion_model(self, M: Tensor, grid_code: Tensor) -> Tensor:
        """Apply batched matrix motion without CPU/GPU transfers."""

        if grid_code.shape[-1] != self.hidden_dim:
            raise ValueError(f"grid_code must end with {self.hidden_dim}, got {tuple(grid_code.shape)}")
        if M.ndim == 2:
            M = M.unsqueeze(0)
        code = grid_code.to(device=M.device, dtype=M.dtype)
        if M.shape[0] == 1 and code.shape[0] != 1:
            M = M.expand(code.shape[0], -1, -1)
        if M.shape[0] != code.shape[0]:
            raise ValueError("M and grid_code batch sizes differ")
        return torch.bmm(M, code.unsqueeze(-1)).squeeze(-1)

    def get_grid_code_rot(self, v: Tensor, grid_angle: Tensor, rest_angle: Tensor) -> Tensor:
        """Lookup and apply a fractional rotation-grid motion."""

        expected = (2 * self.grid_num + 1, self.hidden_dim)
        if tuple(v.shape) != expected:
            raise ValueError(f"v must have shape {expected}, got {tuple(v.shape)}")
        indices = grid_angle.to(device=v.device, dtype=torch.long).clamp(0, 2 * self.grid_num)
        code = v[indices]
        angle = rest_angle.to(device=v.device, dtype=v.dtype).reshape(-1) * self.grid_angle
        M, _, _ = self.build_generators()
        return self.motion_model(self.get_M_rot(M, angle), code)

    def get_grid_code_loc(self, v: Tensor, grid_loc: Tensor, rest_loc: Tensor) -> Tensor:
        """Lookup and apply a fractional location-grid motion."""

        expected = (self.x_location_num + 1, self.y_location_num + 1, self.hidden_dim)
        if tuple(v.shape) != expected:
            raise ValueError(f"v must have shape {expected}, got {tuple(v.shape)}")
        grid_loc = grid_loc.to(device=v.device, dtype=torch.long)
        if grid_loc.ndim != 2 or grid_loc.shape[-1] != 2:
            raise ValueError("grid_loc must have shape [N, 2]")
        flat = v.reshape(-1, self.hidden_dim)
        index = grid_loc[:, 0] * (self.y_location_num + 1) + grid_loc[:, 1]
        # Match the legacy flattened-index clamp exactly.  Clamping x/y
        # independently maps some out-of-range inputs to a different cell.
        index = index.clamp(0, (self.x_location_num + 1) * (self.y_location_num + 1) - 1)
        code = flat[index]
        spacing = torch.as_tensor(self.location_grid_spacing, device=v.device, dtype=v.dtype)
        displacement = rest_loc.to(device=v.device, dtype=v.dtype) * spacing
        _, B, _ = self.build_generators()
        return self.motion_model(self.get_M_loc(B, displacement), code)

    def get_t_loc_rotation_table(self) -> Optional[Tensor]:
        """Return the optional legacy T_loc second-order table."""

        if self.T_loc_M is None:
            return None
        _, _, t_loc = self.build_generators()
        steps = torch.arange(self.config.num_B_dtheta + 1, device=t_loc.device, dtype=t_loc.dtype)
        angles = steps * (2.0 * math.pi / self.num_B_loc)
        return self.get_M_rot(t_loc, angles)
