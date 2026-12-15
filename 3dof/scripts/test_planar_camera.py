#!/usr/bin/env python3
"""Validate the legacy-compatible MP3D planar camera model."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cameras.planar_camera import (
    CAMERA_HEIGHT,
    CX,
    CY,
    FX,
    FY,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    angle_wrap,
    c2w_to_pose,
    compose_pose_delta,
    get_rays,
    legacy_c2w_to_renderer,
    legacy_camera_forward,
    pose_to_c2w,
    relative_planar_pose,
)
from src.data.mp3d_dataset import MP3DDataset


METADATA_PATH = REPO_ROOT / "data" / "processed" / "mp3d_dev500" / "metadata.json"
FIGURE_PATH = REPO_ROOT / "figures" / "mp3d_camera_frustums.png"
FRUSTUM_START_IMAGE_ID = 11108
NUM_FRUSTUMS = 30


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def angular_error_degrees(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    return torch.abs(
        torch.rad2deg(angle_wrap(torch.deg2rad(actual - expected)))
    )


def expected_forward(yaw_degree: float) -> torch.Tensor:
    yaw_radians = math.radians(yaw_degree)
    return torch.tensor(
        [-math.sin(yaw_radians), 0.0, -math.cos(yaw_radians)],
        dtype=torch.float64,
    )


def run_geometry_tests() -> dict[str, float]:
    cardinal_yaws = torch.tensor(
        [0.0, 90.0, 180.0, 270.0, 360.0], dtype=torch.float64
    )
    x = torch.full_like(cardinal_yaws, 1.25)
    z = torch.full_like(cardinal_yaws, 0.75)
    matrices = pose_to_c2w(x, z, cardinal_yaws)
    rotations = matrices[..., :3, :3]

    identity = torch.eye(3, dtype=torch.float64).expand_as(rotations)
    orthogonality_error = torch.max(
        torch.abs(rotations.transpose(-1, -2) @ rotations - identity)
    ).item()
    determinant_error = torch.max(
        torch.abs(torch.linalg.det(rotations) - 1.0)
    ).item()
    require(orthogonality_error < 1e-12, "R^T R is not identity")
    require(determinant_error < 1e-12, "det(R) is not one")

    expected_centers = torch.stack(
        (x, torch.full_like(x, CAMERA_HEIGHT), z), dim=-1
    )
    center_error = torch.max(
        torch.abs(matrices[..., :3, 3] - expected_centers)
    ).item()
    require(center_error < 1e-12, "Camera center does not match [x, height, z]")

    for index, yaw_degree in enumerate(cardinal_yaws.tolist()):
        actual_forward = legacy_camera_forward(matrices[index])
        require(
            torch.allclose(
                actual_forward,
                expected_forward(yaw_degree),
                atol=1e-12,
                rtol=0.0,
            ),
            f"Unexpected forward direction at yaw={yaw_degree}",
        )

    require(
        torch.allclose(matrices[0], matrices[-1], atol=1e-12, rtol=0.0),
        "Yaw 0 and 360 degrees are not equivalent",
    )

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    poses = torch.tensor(
        [
            [frame["x"], frame["z"], frame["yaw_degree"]]
            for frame in metadata["frames"]
        ],
        dtype=torch.float64,
    )
    roundtrip = c2w_to_pose(
        pose_to_c2w(poses[:, 0], poses[:, 1], poses[:, 2])
    )
    position_roundtrip_error = torch.max(
        torch.abs(roundtrip[:, :2] - poses[:, :2])
    ).item()
    yaw_roundtrip_error = torch.max(
        angular_error_degrees(roundtrip[:, 2], poses[:, 2])
    ).item()
    roundtrip_error = max(position_roundtrip_error, yaw_roundtrip_error)
    require(roundtrip_error < 1e-10, "Pose/c2w roundtrip error is too large")

    source = torch.tensor([0.3, 1.6, 350.0], dtype=torch.float64)
    target = torch.tensor([1.7, 0.2, 15.0], dtype=torch.float64)
    delta = relative_planar_pose(source, target)
    recomposed = compose_pose_delta(source, delta)
    composition_position_error = torch.max(
        torch.abs(recomposed[:2] - target[:2])
    ).item()
    composition_yaw_error = angular_error_degrees(
        recomposed[2], target[2]
    ).item()
    require(
        max(composition_position_error, composition_yaw_error) < 1e-12,
        "Relative pose and pose composition are inconsistent",
    )

    center_x = torch.tensor([CX], dtype=torch.float64)
    center_y = torch.tensor([CY], dtype=torch.float64)
    center_c2w = pose_to_c2w(1.25, 0.75, 0.0)
    ray_origins, ray_directions = get_rays(
        center_x, center_y, center_c2w, fx=FX, fy=FY, cx=CX, cy=CY
    )
    center_ray_error = torch.max(
        torch.abs(ray_directions[0] - torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64))
    ).item()
    require(center_ray_error < 1e-12, "Center-pixel ray is not local -Z at yaw=0")
    require(
        torch.allclose(
            ray_origins[0],
            torch.tensor([1.25, CAMERA_HEIGHT, 0.75], dtype=torch.float64),
            atol=1e-12,
            rtol=0.0,
        ),
        "Ray origin does not equal the camera center",
    )

    yaw_90_c2w = pose_to_c2w(1.25, 0.75, 90.0)
    _, yaw_90_center_ray = get_rays(center_x, center_y, yaw_90_c2w)
    require(
        torch.allclose(
            yaw_90_center_ray[0],
            torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float64),
            atol=1e-12,
            rtol=0.0,
        ),
        "Positive yaw does not rotate the center ray from -Z toward -X",
    )

    require(
        torch.allclose(
            legacy_c2w_to_renderer(center_c2w),
            center_c2w
            @ torch.diag(
                torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64)
            ),
            atol=1e-12,
            rtol=0.0,
        ),
        "Renderer boundary must apply the documented gsplat basis conversion",
    )

    return {
        "orthogonality_error": orthogonality_error,
        "determinant_error": determinant_error,
        "center_error": center_error,
        "position_roundtrip_error": position_roundtrip_error,
        "yaw_roundtrip_error_degree": yaw_roundtrip_error,
        "roundtrip_max_error": roundtrip_error,
        "center_ray_error": center_ray_error,
    }


def camera_frustum_world(c2w: torch.Tensor, depth: float = 0.10) -> np.ndarray:
    pixels = np.array(
        [
            [0.0, 0.0],
            [float(IMAGE_WIDTH), 0.0],
            [float(IMAGE_WIDTH), float(IMAGE_HEIGHT)],
            [0.0, float(IMAGE_HEIGHT)],
        ],
        dtype=np.float64,
    )
    corners_camera = np.column_stack(
        (
            (pixels[:, 0] - CX) / FX * depth,
            -(pixels[:, 1] - CY) / FY * depth,
            -np.full(4, depth, dtype=np.float64),
        )
    )
    matrix = c2w.detach().cpu().numpy()
    corners_world = corners_camera @ matrix[:3, :3].T + matrix[:3, 3]
    return np.vstack((matrix[:3, 3], corners_world))


def make_frustum_figure() -> None:
    dataset = MP3DDataset()
    image_ids = list(
        range(FRUSTUM_START_IMAGE_ID, FRUSTUM_START_IMAGE_ID + NUM_FRUSTUMS)
    )
    poses = [dataset.pose(image_id) for image_id in image_ids]
    matrices = [pose_to_c2w(*pose) for pose in poses]
    centers = np.array([matrix[:3, 3].cpu().numpy() for matrix in matrices])

    figure = plt.figure(figsize=(9, 7), dpi=160)
    axis = figure.add_subplot(111, projection="3d")
    axis.plot(
        centers[:, 0], centers[:, 2], centers[:, 1], color="#111827", linewidth=1.6
    )
    colors = plt.cm.viridis(np.linspace(0.0, 1.0, NUM_FRUSTUMS))
    corner_loop = (1, 2, 3, 4, 1)

    for matrix, color in zip(matrices, colors):
        frustum = camera_frustum_world(matrix)
        center = frustum[0]
        for corner_index in range(1, 5):
            corner = frustum[corner_index]
            axis.plot(
                [center[0], corner[0]],
                [center[2], corner[2]],
                [center[1], corner[1]],
                color=color,
                linewidth=0.8,
                alpha=0.75,
            )
        loop = frustum[list(corner_loop)]
        axis.plot(loop[:, 0], loop[:, 2], loop[:, 1], color=color, linewidth=0.9)

    axis.scatter(
        centers[0, 0], centers[0, 2], centers[0, 1], marker="*", s=90, c="#16a34a", label="start"
    )
    axis.scatter(
        centers[-1, 0], centers[-1, 2], centers[-1, 1], marker="X", s=65, c="#dc2626", label="end"
    )
    axis.set_xlabel("world x")
    axis.set_ylabel("world z")
    axis.set_zlabel("world y")
    axis.set_title(
        f"Legacy MP3D camera frustums: image {image_ids[0]}-{image_ids[-1]}"
    )
    axis.legend()
    axis.view_init(elev=28, azim=-58)
    x_span = max(np.ptp(centers[:, 0]), 0.2)
    z_span = max(np.ptp(centers[:, 2]), 0.2)
    axis.set_box_aspect((x_span, z_span, max(0.25 * max(x_span, z_span), 0.15)))
    figure.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    metrics = run_geometry_tests()
    make_frustum_figure()
    print("Planar camera tests: ALL PASSED")
    for name, value in metrics.items():
        print(f"{name}: {value:.12g}")
    print(f"frustum_figure: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
