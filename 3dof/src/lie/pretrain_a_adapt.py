"""Independent Deep Lie A-adapt model with continuous pose readout."""

from __future__ import annotations

import torch

from src.lie.differentiable_lie import (
    bilinear_table,
    circular_generator_interpolation,
    periodic_linear_table,
)
from src.lie.pretrain_a import DeepLiePretrainA


class DeepLiePretrainAAdapt(DeepLiePretrainA):
    """A model preserving A-v1 parameters and losses except continuous readout."""

    def __init__(self, config, device="cpu"):
        super().__init__(config, device)
        # The seam term is an explicit A-adapt addition.  It makes the two
        # learned anchors bordering the 360/0 boundary compatible instead of
        # relying on an untrained periodic lookup to repair them.
        self.periodic_seam_weight = float(config.get("periodic_seam_weight", 0.0))

    def code_pair(self, target, location, view, b_rot, b_loc):
        rep = self.representation
        angle_coordinate = target["grid_angle"].to(view.dtype) + target["rest_angle"]
        view_code = periodic_linear_table(view, angle_coordinate, 2 * rep.grid_num)
        location_coordinate = target["grid_loc"].to(location.dtype) + target["rest_loc"]
        loc_code = bilinear_table(location, location_coordinate)
        return view_code, loc_code

    def motion_losses(self, first, second, view0, loc0, view1, loc1, b_rot, b_loc):
        rep = self.representation
        spacing = b_loc.new_tensor(rep.location_grid_spacing)
        delta = ((second["grid_loc"].float() + second["rest_loc"])
                 - (first["grid_loc"].float() + first["rest_loc"])) * spacing
        angle_units = (second["grid_angle"].float() + second["rest_angle"]
                       - first["grid_angle"].float() - first["rest_angle"])
        period = float(2 * rep.grid_num)
        angle_units = torch.remainder(angle_units + period / 2.0, period) - period / 2.0
        angle = angle_units * rep.grid_angle
        generator, distance = circular_generator_interpolation(b_loc, delta)
        identity = torch.eye(rep.hidden_dim, dtype=b_loc.dtype, device=b_loc.device)
        identity = identity.expand(delta.shape[0], -1, -1)
        scale = distance.reshape(-1, 1, 1)
        matrix_loc = identity + generator * scale + torch.bmm(generator, generator) * scale.square() / 2.0
        moved_loc = rep.motion_model(matrix_loc, loc0)
        moved_view = rep.motion_model(rep.get_M_rot(b_rot, angle), view0)
        return (0.5 * (moved_loc - loc1).square().mean(dim=0).sum(),
                0.5 * (moved_view - view1).square().mean(dim=0).sum())

    def forward(self, batch):
        losses = super().forward(batch)
        if self.periodic_seam_weight:
            _, view = self.representation.normalized_codes()
            seam = (view[0] - view[-2]).square().mean()
            losses["periodic_seam"] = seam
            losses["total"] = losses["total"] + self.periodic_seam_weight * seam
        return losses


def assert_a_adapt(model):
    if not isinstance(model, DeepLiePretrainAAdapt):
        raise TypeError(type(model).__name__)
    forbidden = ("diffusion", "unet", "refiner", "condition_proj")
    names = [name for name, _ in model.named_modules()] + list(model.state_dict())
    if any(any(word in name.lower() for word in forbidden) for name in names):
        raise AssertionError("Unexpected refinement-network module or state")
    return {"model_class": type(model).__name__, "unet_instances": 0,
            "parameter_count": sum(value.numel() for value in model.parameters())}
