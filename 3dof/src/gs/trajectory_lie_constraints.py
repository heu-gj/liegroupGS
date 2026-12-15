"""Trajectory-graph Lie constraints for the isolated Step 15C experiment."""

from __future__ import annotations

import torch

from src.cameras.planar_camera import pose_to_c2w
from src.gs.lie_constraints import FrozenPoseConstraints
from src.lie.differentiable_lie import circular_generator_interpolation


class TrajectoryFrozenPoseConstraints(FrozenPoseConstraints):
    """A-adapt constraints with explicit relative-camera construction.

    A-adapt was trained with world X-Z displacement for ``M_loc``.  We still
    construct ``T_ij = inv(T_i) @ T_j`` for every edge, then rotate its local
    translation back into world X-Z before applying the learned operator.
    """

    def relative_world_delta(self, poses, edges):
        a, b = edges[:, 0], edges[:, 1]
        source = poses[a]
        target = poses[b]
        source_c2w = pose_to_c2w(source[:, 0], source[:, 1], source[:, 2])
        target_c2w = pose_to_c2w(target[:, 0], target[:, 1], target[:, 2])
        relative = torch.linalg.inv(source_c2w) @ target_c2w
        local = torch.stack(
            (relative[:, 0, 3], torch.zeros_like(relative[:, 0, 3]), relative[:, 2, 3]),
            dim=-1,
        )
        world = torch.bmm(source_c2w[:, :3, :3], local.unsqueeze(-1)).squeeze(-1)
        delta_world = world[:, (0, 2)]
        expected = target[:, :2] - source[:, :2]
        yaw = torch.remainder(target[:, 2] - source[:, 2] + 180.0, 360.0) - 180.0
        return delta_world, yaw, relative, expected

    def motion_loss(self, poses, image_location, image_view, edges):
        if len(edges) == 0:
            raise ValueError("Trajectory E4 requires non-empty strict trajectory edges")
        rep = self.representation
        br, bl, _ = rep.build_generators()
        a, b = edges[:, 0], edges[:, 1]
        delta_world, yaw, _, _ = self.relative_world_delta(poses, edges)
        generators, distance = circular_generator_interpolation(bl, delta_world)
        identity = torch.eye(rep.hidden_dim, dtype=bl.dtype, device=bl.device).expand(len(edges), -1, -1)
        scale = distance.reshape(-1, 1, 1)
        matrix_loc = identity + generators * scale + torch.bmm(generators, generators) * scale.square() / 2.0
        moved = rep.motion_model(matrix_loc, image_location[a])
        matrix_view = rep.get_M_rot(br, torch.deg2rad(yaw))
        rotated = rep.motion_model(matrix_view, image_view[a])
        location_loss = 0.5 * (moved - image_location[b]).square().sum(-1).mean()
        view_loss = 0.5 * (rotated - image_view[b]).square().sum(-1).mean()
        return location_loss + view_loss, {"location": location_loss, "view": view_loss}
