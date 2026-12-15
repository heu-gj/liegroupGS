"""Deep Lie A: the legacy image-decoder objective without a refinement network."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.lie.deep_lie import DeepLieConfig, DeepLieRepresentation


class DeepLiePretrainA(nn.Module):
    def __init__(self, config, device="cpu"):
        super().__init__()
        fields = ("num_block", "block_size", "grid_num", "grid_angle", "num_B_loc",
                  "num_B_dtheta", "x_location_num", "x_location_length",
                  "y_location_num", "y_location_length")
        # Replay legacy CPU-torch and NumPy initialization in its original order.
        state = torch.get_rng_state()
        self.representation = DeepLieRepresentation(DeepLieConfig(
            **{name: config[name] for name in fields}, include_t_loc=True))
        torch.set_rng_state(state)
        self.v_instance = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=(1, 768)), dtype=torch.float32))
        with torch.no_grad():
            for parameter in (self.representation.v_location, self.representation.v_view):
                parameter.copy_(torch.tensor(np.random.normal(scale=0.001, size=tuple(parameter.shape)), dtype=torch.float32))
            for parameter in (self.representation.B_rot_M, self.representation.B_loc_M, self.representation.T_loc_M):
                parameter.copy_(torch.randn_like(parameter) * 0.001)
        for index, channels in ((2, 256), (4, 256), (6, 128), (8, 64)):
            for prefix in ("gamma", "beta"):
                setattr(self, f"{prefix}{index}", nn.Parameter(torch.tensor(
                    np.random.normal(scale=0.001, size=(1, channels)), dtype=torch.float32)))
        self.h1_dense = nn.Linear(960, 4 * 4 * 256)
        self.h2_conv_transpose = nn.ConvTranspose2d(256, 256, 4, 2, 1)
        self.h4_conv_transpose = nn.ConvTranspose2d(256, 256, 3, 1, 1)
        self.h6_conv_transpose = nn.ConvTranspose2d(256, 128, 3, 1, 1)
        self.h8_conv_transpose = nn.ConvTranspose2d(128, 64, 3, 1, 1)
        self.h10_conv_transpose = nn.ConvTranspose2d(64, 3, 3, 1, 1)
        self.recons_weight = config["recons_weight"]
        self.rot_reg_weight = config["rot_reg_weight"]
        self.B_reg_weight = config["B_reg_weight"]
        self.to(device)

    @staticmethod
    def ins_norm(value, gamma, beta):
        mean = value.mean(dim=(2, 3), keepdim=True)
        sigma = torch.sqrt((value - mean).square().mean(dim=(2, 3), keepdim=True) + 1e-7)
        return gamma[:, :, None, None] * (value - mean) / sigma + beta[:, :, None, None]

    def decoder(self, latent):
        indices = torch.zeros(latent.shape[0], device=latent.device, dtype=torch.long)

        def normalized(value, index):
            return F.leaky_relu(self.ins_norm(value, getattr(self, f"gamma{index}")[indices],
                                              getattr(self, f"beta{index}")[indices]), negative_slope=0.2)

        h1 = F.leaky_relu(self.h1_dense(latent).reshape(-1, 256, 4, 4), negative_slope=0.2)
        h2 = normalized(self.h2_conv_transpose(h1), 2)
        h3 = F.interpolate(h2, scale_factor=2, mode="nearest")
        h4 = normalized(self.h4_conv_transpose(h3), 4) + h3
        h5 = F.interpolate(h4, scale_factor=2, mode="nearest")
        h6 = normalized(self.h6_conv_transpose(h5), 6)
        h7 = F.interpolate(h6, scale_factor=2, mode="nearest")
        h8 = normalized(self.h8_conv_transpose(h7), 8)
        return torch.tanh(self.h10_conv_transpose(F.interpolate(h8, scale_factor=2, mode="nearest")))

    def code_pair(self, target, location, view, b_rot, b_loc):
        rep = self.representation
        angle = target["rest_angle"] * rep.grid_angle
        view_code = rep.motion_model(rep.get_M_rot(b_rot, angle), view[target["grid_angle"].long()])
        grid = target["grid_loc"]
        index = (grid[:, 0] * (rep.y_location_num + 1) + grid[:, 1]).clamp(
            0, (rep.x_location_num + 1) * (rep.y_location_num + 1) - 1).long()
        displacement = target["rest_loc"] * b_loc.new_tensor(rep.location_grid_spacing)
        loc_code = rep.motion_model(rep.get_M_loc(b_loc, displacement), location.reshape(-1, rep.hidden_dim)[index])
        return view_code, loc_code

    def motion_losses(self, first, second, view0, loc0, view1, loc1, b_rot, b_loc):
        spacing = b_loc.new_tensor(self.representation.location_grid_spacing)
        # Reconstruct each endpoint before subtraction, as in the source.
        delta = ((second["grid_loc"].float() + second["rest_loc"]) * spacing
                 - (first["grid_loc"].float() + first["rest_loc"]) * spacing)
        angle = (second["grid_angle"].float() + second["rest_angle"]
                 - first["grid_angle"].float() - first["rest_angle"]) * self.representation.grid_angle
        moved_loc = self.representation.motion_model(self.representation.get_M_loc(b_loc, delta), loc0)
        moved_view = self.representation.motion_model(self.representation.get_M_rot(b_rot, angle), view0)
        return (0.5 * (moved_loc - loc1).square().mean(dim=0).sum(),
                0.5 * (moved_view - view1).square().mean(dim=0).sum())

    def forward(self, batch):
        b_rot, b_loc, _ = self.representation.build_generators()
        location, view = self.representation.normalized_codes()
        view0, loc0 = self.code_pair(batch["target0"], location, view, b_rot, b_loc)
        view1, loc1 = self.code_pair(batch["target1"], location, view, b_rot, b_loc)
        add_view0, add_loc0 = self.code_pair(batch["add_target0"], location, view, b_rot, b_loc)
        add_view1, add_loc1 = self.code_pair(batch["add_target1"], location, view, b_rot, b_loc)
        instance = self.v_instance / self.v_instance.norm(dim=-1, keepdim=True)
        image0 = self.decoder(torch.cat((instance.expand(view0.shape[0], -1), view0, loc0), dim=-1))
        image1 = self.decoder(torch.cat((instance.expand(view1.shape[0], -1), view1, loc1), dim=-1))
        recon = (0.5 * (image0 - batch["image0"]).square().mean(dim=0).sum()
                 + 0.5 * (image1 - batch["image1"]).square().mean(dim=0).sum())
        loc_real, view_real = self.motion_losses(batch["target0"], batch["target1"],
                                               view0, loc0, view1, loc1, b_rot, b_loc)
        loc_add, view_add = self.motion_losses(batch["add_target0"], batch["add_target1"],
                                             add_view0, add_loc0, add_view1, add_loc1, b_rot, b_loc)
        theta = torch.arange(self.representation.num_B_loc, device=b_loc.device)
        dtheta = torch.arange(1, self.representation.config.num_B_dtheta + 1, device=b_loc.device)
        dd, tt = torch.meshgrid(dtheta, theta, indexing="ij")
        dd, tt = dd.reshape(-1), tt.reshape(-1)
        table = self.representation.get_t_loc_rotation_table()
        b_rotation = ((torch.bmm(table[dd], b_loc[tt]) - b_loc[(tt + dd) % len(theta)]).square()
                      .mean(dim=0).sum() / tt.numel() * 36.0)
        loc_loss, view_loss = loc_real + loc_add, view_real + view_add
        losses = {"recon": recon, "rot_loc": loc_loss, "rot_view": view_loss,
                  "rot_loc_real": loc_real, "rot_loc_add": loc_add,
                  "rot_view_real": view_real, "rot_view_add": view_add, "b_rotation": b_rotation}
        losses["total"] = self.recons_weight * recon + self.rot_reg_weight * (loc_loss + view_loss) + self.B_reg_weight * b_rotation
        if not all(bool(torch.isfinite(value).all()) for value in losses.values()):
            raise FloatingPointError("Nonfinite A loss")
        return {**losses, "image0": image0, "image1": image1}


def assert_a_only(model, optimizer=None):
    names = [name for name, _ in model.named_modules()] + list(model.state_dict())
    types = [type(module).__name__ for module in model.modules()]
    forbidden = ("diffusion", "unet", "refiner", "condition_proj")
    if any(any(word in name.lower() for word in forbidden) for name in names + types):
        raise AssertionError("Unexpected refinement-network module or state")
    if optimizer is not None:
        ids = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
        if len(ids) != len(set(ids)) or set(ids) != {id(value) for value in model.parameters()}:
            raise AssertionError("Optimizer is not exactly the A model parameter set")
    return {"model_class": type(model).__name__, "unet_instances": 0,
            "refinement_parameters": 0, "parameter_count": sum(value.numel() for value in model.parameters()),
            "parameter_names": list(dict(model.named_parameters()))}
