"""Legacy-compatible planar camera geometry for MP3D poses.

External poses use ``[x, z, yaw_degree]``. Angles are converted to radians
inside the geometry operations and converted back to degrees at API outputs.
"""

from __future__ import annotations

import math
from typing import Tuple, Union

import torch
import torch.nn.functional as F


Number = Union[int, float, torch.Tensor]

# These values come from the legacy NeRF implementation. They are not camera
# ground truth stored directly in the MP3D data files.
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128
FX = 64.0
FY = 64.0
CX = 64.0
CY = 64.0
CAMERA_HEIGHT = 1.8244


def _dtype_and_device(*values: Number) -> Tuple[torch.dtype, torch.device]:
    for value in values:
        if torch.is_tensor(value):
            dtype = value.dtype if value.is_floating_point() else torch.float64
            return dtype, value.device
    return torch.float64, torch.device("cpu")


def _as_tensor(value: Number, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(value, dtype=dtype, device=device)


def _as_pose_tensor(pose: Number) -> torch.Tensor:
    if torch.is_tensor(pose):
        dtype = pose.dtype if pose.is_floating_point() else torch.float64
        tensor = pose.to(dtype=dtype)
    else:
        tensor = torch.as_tensor(pose, dtype=torch.float64)
    if tensor.shape[-1:] != (3,):
        raise ValueError(f"Expected pose shape (..., 3), got {tuple(tensor.shape)}")
    return tensor


def angle_wrap(angle: Number) -> torch.Tensor:
    """Wrap an angle in radians to the half-open interval ``[-pi, pi)``."""
    dtype, device = _dtype_and_device(angle)
    angle_tensor = _as_tensor(angle, dtype, device)
    return torch.remainder(angle_tensor + math.pi, 2.0 * math.pi) - math.pi


def _yaw_degrees_0_360(yaw_radians: torch.Tensor) -> torch.Tensor:
    yaw_degree = torch.remainder(torch.rad2deg(yaw_radians), 360.0)
    return torch.where(
        torch.isclose(yaw_degree, torch.full_like(yaw_degree, 360.0), atol=1e-10, rtol=0.0),
        torch.zeros_like(yaw_degree),
        yaw_degree,
    )


def pose_to_c2w(
    x: Number,
    z: Number,
    yaw: Number,
    camera_height: Number = CAMERA_HEIGHT,
) -> torch.Tensor:
    """Convert legacy ``[x, z, yaw_degree]`` values to camera-to-world matrices.

    This exactly follows the legacy NeRF rotation convention::

        R = [[ cos(yaw), 0, sin(yaw)],
             [        0, 1,        0],
             [-sin(yaw), 0, cos(yaw)]]

    The camera center is ``[x, camera_height, z]`` and its local forward axis
    is ``-Z``.
    """
    dtype, device = _dtype_and_device(x, z, yaw, camera_height)
    x_tensor = _as_tensor(x, dtype, device)
    z_tensor = _as_tensor(z, dtype, device)
    yaw_tensor = _as_tensor(yaw, dtype, device)
    x_tensor, z_tensor, yaw_tensor = torch.broadcast_tensors(
        x_tensor, z_tensor, yaw_tensor
    )

    theta = torch.deg2rad(yaw_tensor)
    cosine = torch.cos(theta)
    sine = torch.sin(theta)
    zero = torch.zeros_like(cosine)
    one = torch.ones_like(cosine)

    rotation = torch.stack(
        (
            torch.stack((cosine, zero, sine), dim=-1),
            torch.stack((zero, one, zero), dim=-1),
            torch.stack((-sine, zero, cosine), dim=-1),
        ),
        dim=-2,
    )

    matrix = torch.zeros(
        (*x_tensor.shape, 4, 4), dtype=dtype, device=device
    )
    matrix[..., :3, :3] = rotation
    matrix[..., 0, 3] = x_tensor
    matrix[..., 1, 3] = _as_tensor(camera_height, dtype, device)
    matrix[..., 2, 3] = z_tensor
    matrix[..., 3, 3] = 1.0
    return matrix


def c2w_to_pose(c2w: torch.Tensor) -> torch.Tensor:
    """Recover ``[x, z, yaw_degree]`` from a legacy camera-to-world matrix."""
    if not torch.is_tensor(c2w):
        c2w = torch.as_tensor(c2w, dtype=torch.float64)
    if c2w.shape[-2:] != (4, 4):
        raise ValueError(f"Expected c2w shape (..., 4, 4), got {tuple(c2w.shape)}")
    if not c2w.is_floating_point():
        c2w = c2w.to(dtype=torch.float64)

    yaw_radians = torch.atan2(c2w[..., 0, 2], c2w[..., 0, 0])
    yaw_degree = _yaw_degrees_0_360(yaw_radians)
    return torch.stack(
        (c2w[..., 0, 3], c2w[..., 2, 3], yaw_degree), dim=-1
    )


def compose_pose_delta(pose: Number, delta: Number) -> torch.Tensor:
    """Compose a pose with a local planar delta.

    ``delta = [dx, dz, dyaw_degree]`` is expressed in the input camera's local
    legacy X-Z axes. The result remains ``[x, z, yaw_degree]``.
    """
    pose_tensor = _as_pose_tensor(pose)
    delta_tensor = _as_pose_tensor(delta).to(
        dtype=pose_tensor.dtype, device=pose_tensor.device
    )
    pose_tensor, delta_tensor = torch.broadcast_tensors(pose_tensor, delta_tensor)

    yaw_radians = torch.deg2rad(pose_tensor[..., 2])
    cosine = torch.cos(yaw_radians)
    sine = torch.sin(yaw_radians)
    dx = delta_tensor[..., 0]
    dz = delta_tensor[..., 1]

    x_new = pose_tensor[..., 0] + cosine * dx + sine * dz
    z_new = pose_tensor[..., 1] - sine * dx + cosine * dz
    yaw_new = _yaw_degrees_0_360(
        yaw_radians + torch.deg2rad(delta_tensor[..., 2])
    )
    return torch.stack((x_new, z_new, yaw_new), dim=-1)


def relative_planar_pose(source_pose: Number, target_pose: Number) -> torch.Tensor:
    """Return the local delta that maps ``source_pose`` to ``target_pose``.

    The returned yaw delta is in degrees and wrapped to ``[-180, 180)``.
    """
    source = _as_pose_tensor(source_pose)
    target = _as_pose_tensor(target_pose).to(
        dtype=source.dtype, device=source.device
    )
    source, target = torch.broadcast_tensors(source, target)

    yaw_radians = torch.deg2rad(source[..., 2])
    cosine = torch.cos(yaw_radians)
    sine = torch.sin(yaw_radians)
    world_dx = target[..., 0] - source[..., 0]
    world_dz = target[..., 1] - source[..., 1]

    local_dx = cosine * world_dx - sine * world_dz
    local_dz = sine * world_dx + cosine * world_dz
    local_dyaw = torch.rad2deg(
        angle_wrap(torch.deg2rad(target[..., 2] - source[..., 2]))
    )
    return torch.stack((local_dx, local_dz, local_dyaw), dim=-1)


def get_rays(
    xs: Number,
    ys: Number,
    c2w: torch.Tensor,
    fx: Number = FX,
    fy: Number = FY,
    cx: Number = CX,
    cy: Number = CY,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reproduce the legacy NeRF pixel-ray construction.

    Pixel Y is negated and the camera-space forward component is ``-1``, so
    the center pixel points along the camera's local ``-Z`` axis.
    """
    if not torch.is_tensor(c2w):
        c2w = torch.as_tensor(c2w, dtype=torch.float64)
    if c2w.shape[-2:] != (4, 4):
        raise ValueError(f"Expected c2w shape (..., 4, 4), got {tuple(c2w.shape)}")
    if not c2w.is_floating_point():
        c2w = c2w.to(dtype=torch.float64)

    dtype, device = c2w.dtype, c2w.device
    xs_tensor = _as_tensor(xs, dtype, device)
    ys_tensor = _as_tensor(ys, dtype, device)
    xs_tensor, ys_tensor = torch.broadcast_tensors(xs_tensor, ys_tensor)

    directions_camera = torch.stack(
        (
            (xs_tensor - _as_tensor(cx, dtype, device)) / _as_tensor(fx, dtype, device),
            -(ys_tensor - _as_tensor(cy, dtype, device)) / _as_tensor(fy, dtype, device),
            -torch.ones_like(xs_tensor),
        ),
        dim=-1,
    )
    directions_camera = F.normalize(directions_camera, dim=-1)
    directions_world = torch.matmul(
        directions_camera, c2w[..., :3, :3].transpose(-1, -2)
    )
    directions_world = F.normalize(directions_world, dim=-1)
    origins_world = c2w[..., :3, 3].expand_as(directions_world)
    return origins_world, directions_world


def legacy_camera_forward(c2w: torch.Tensor) -> torch.Tensor:
    """Return the world-space direction of the legacy local ``-Z`` axis."""
    if not torch.is_tensor(c2w):
        c2w = torch.as_tensor(c2w, dtype=torch.float64)
    local_forward = torch.tensor(
        [0.0, 0.0, -1.0], dtype=c2w.dtype, device=c2w.device
    )
    return torch.matmul(c2w[..., :3, :3], local_forward)


def legacy_c2w_to_renderer(c2w: torch.Tensor) -> torch.Tensor:
    """Convert legacy c2w to the gsplat camera convention.

    Legacy uses local ``-Z`` as forward and local ``+Y`` as image-up. gsplat
    uses positive camera ``Z`` depth and positive camera ``Y`` toward the image
    bottom. The basis conversion is therefore ``diag(1, -1, -1)`` on the
    camera-coordinate side. This does not change the MP3D pose definition.
    """
    if not torch.is_tensor(c2w):
        c2w = torch.as_tensor(c2w, dtype=torch.float64)
    if c2w.shape[-2:] != (4, 4):
        raise ValueError(f"Expected c2w shape (..., 4, 4), got {tuple(c2w.shape)}")
    if not c2w.is_floating_point():
        c2w = c2w.to(dtype=torch.float64)

    basis = torch.eye(4, dtype=c2w.dtype, device=c2w.device)
    basis[1, 1] = -1.0
    basis[2, 2] = -1.0
    return torch.matmul(c2w, basis)
