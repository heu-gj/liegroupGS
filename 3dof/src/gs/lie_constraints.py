"""Frozen Step 12 priors with gradients only to physical [x,z,yaw_degree]."""

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from src.lie.deep_lie import DeepLieConfig, DeepLieRepresentation
from src.lie.differentiable_lie import bilinear_table, periodic_linear_table, circular_generator_interpolation
from src.pose_encoder import LegacySingleSceneBackbone, DirectPoseEncoder, decode_pose


class FrozenPoseConstraints(nn.Module):
    def __init__(self, bundle_path: Path, direct_path: Path, device="cpu"):
        super().__init__()
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        config = bundle["representation_config"]
        fields = DeepLieConfig.__dataclass_fields__
        kwargs = {k: v for k, v in config.items() if k in fields}
        kwargs["include_t_loc"] = True
        self.representation = DeepLieRepresentation(DeepLieConfig(**kwargs))
        self.representation.load_state_dict(bundle["representation_state_dict"])
        self.encoder = LegacySingleSceneBackbone()
        self.encoder.load_state_dict(bundle["encoder_state_dict"])
        self.direct = DirectPoseEncoder()
        self.direct.load_state_dict(torch.load(direct_path, map_location="cpu", weights_only=False)["model"])
        self.requires_grad_(False)
        self.to(device)
        self.eval()

    def encode_pose(self, pose):
        rep = self.representation
        loc, view = rep.normalized_codes()
        ll = bilinear_table(loc, pose[:, :2] / pose.new_tensor(rep.location_grid_spacing))
        vv = periodic_linear_table(view, pose[:, 2] / (180.0 / rep.grid_num), 2 * rep.grid_num)
        return ll, vv

    @torch.no_grad()
    def encode_images(self, images):
        # Renderer targets are [N,H,W,3], RGB [0,1]. No pose GT is used here.
        images = images.permute(0, 3, 1, 2) * 2.0 - 1.0
        location, view = self.encoder(images)
        physical = decode_pose(self.direct(images))
        return location.detach(), view.detach(), physical.detach()

    def code_loss(self, poses, location, view):
        ll, vv = self.encode_pose(poses)
        return 0.5 * ((ll - location).square().sum(-1) + (vv - view).square().sum(-1)).mean()

    @staticmethod
    def direct_loss(poses, predicted):
        xy = (poses[:, :2] - predicted[:, :2]).square().sum(-1) * 0.5
        angle = torch.deg2rad(poses[:, 2] - predicted[:, 2])
        return (xy + 1.0 - angle.cos()).mean()

    @staticmethod
    def prior_loss(poses, initial, translation_scale, yaw_scale):
        xy = ((poses[:, :2] - initial[:, :2]) / translation_scale).square().sum(-1)
        yaw = torch.remainder(poses[:, 2] - initial[:, 2] + 180.0, 360.0) - 180.0
        return 0.5 * (xy + (yaw / yaw_scale).square()).mean()

    def motion_loss(self, poses, image_location, image_view, edges):
        if len(edges) == 0:
            raise ValueError("E4 requires RGB-geometrically-verified training edges")
        rep = self.representation
        br, bl, _ = rep.build_generators()
        a, b = edges[:, 0], edges[:, 1]
        delta = poses[b, :2] - poses[a, :2]  # world X-Z, NOT camera-local
        yaw = torch.remainder(poses[b, 2] - poses[a, 2] + 180.0, 360.0) - 180.0
        generators, distance = circular_generator_interpolation(bl, delta)
        # Exact action of I+rB+r^2 B^2/2, without materializing identity batches.
        source = image_location[a]
        first = torch.bmm(generators, source.unsqueeze(-1)).squeeze(-1)
        second = torch.bmm(generators, first.unsqueeze(-1)).squeeze(-1)
        moved = source + distance[:, None] * first + 0.5 * distance[:, None].square() * second
        rotated = rep.motion_model(rep.get_M_rot(br, torch.deg2rad(yaw)), image_view[a])
        location_loss = 0.5 * (moved - image_location[b]).square().sum(-1).mean()
        view_loss = 0.5 * (rotated - image_view[b]).square().sum(-1).mean()
        return location_loss + view_loss, {"location": location_loss, "view": view_loss}
