#!/usr/bin/env python3
"""Shape, algebra, finiteness and device tests for Deep Lie."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lie.deep_lie import DeepLieConfig, DeepLieRepresentation


def finite(name, tensor):
    assert torch.isfinite(tensor).all(), f"{name} contains NaN/Inf"


def make_inputs(device: torch.device):
    return {
        "grid_angle": torch.tensor([0, 3, 18, 27, 36], device=device),
        "rest_angle": torch.tensor([0.0, 0.25, -0.5, 0.75, -0.2], device=device),
        "grid_loc": torch.tensor([[0, 0], [1, 2], [20, 20], [40, 40], [41, 3]], device=device),
        "rest_loc": torch.tensor([[0.0, 0.0], [0.2, -0.4], [-0.5, 0.25], [0.9, -0.8], [0.1, 0.3]], device=device),
    }


def run(device: torch.device, state_dict=None):
    torch.manual_seed(7)
    cfg = DeepLieConfig(include_t_loc=True)
    model = DeepLieRepresentation(cfg, device=device)
    if state_dict is not None:
        model.load_state_dict({name: value.to(device=device) for name, value in state_dict.items()})
    assert model.hidden_dim == 96
    assert model.v_location.shape == (41, 41, 96)
    assert model.v_view.shape == (37, 96)
    assert model.B_rot_M.shape == (6, 1, 120)
    assert model.B_loc_M.shape == (6, 144, 120)
    assert model.T_loc_M.shape == (6, 1, 120)

    b_rot, b_loc, t_loc = model.build_generators()
    assert b_rot.shape == (96, 96)
    assert b_loc.shape == (144, 96, 96)
    assert t_loc.shape == (96, 96)
    assert torch.allclose(b_rot, -b_rot.transpose(-1, -2))
    assert torch.allclose(b_loc, -b_loc.transpose(-1, -2))
    assert torch.allclose(t_loc, -t_loc.transpose(-1, -2))

    inputs = make_inputs(device)
    grid_angle = inputs["grid_angle"]
    rest_angle = inputs["rest_angle"]
    grid_loc = inputs["grid_loc"]
    rest_loc = inputs["rest_loc"]
    batch = grid_angle.shape[0]
    loc_codes, view_codes = model.normalized_codes()
    rot_code = model.get_grid_code_rot(view_codes, grid_angle, rest_angle)
    loc_code = model.get_grid_code_loc(loc_codes, grid_loc, rest_loc)
    M_rot = model.get_M_rot(b_rot, rest_angle * model.grid_angle)
    M_loc = model.get_M_loc(b_loc, rest_loc * torch.tensor(model.location_grid_spacing, device=device))
    moved = model.motion_model(M_rot, view_codes[grid_angle])
    for name, value in {"b_rot": b_rot, "b_loc": b_loc, "t_loc": t_loc, "M_rot": M_rot, "M_loc": M_loc, "rot_code": rot_code, "loc_code": loc_code, "moved": moved}.items():
        finite(name, value)
    assert M_rot.shape == (batch, 96, 96)
    assert M_loc.shape == (batch, 96, 96)
    assert rot_code.shape == (batch, 96)
    assert loc_code.shape == (batch, 96)
    (rot_code.square().mean() + loc_code.square().mean()).backward()
    assert model.B_rot_M.grad is not None and model.B_loc_M.grad is not None
    finite("B_rot_M.grad", model.B_rot_M.grad)
    finite("B_loc_M.grad", model.B_loc_M.grad)
    return {"device": str(device), "hidden_dim": model.hidden_dim, "shapes": {"B_rot": list(b_rot.shape), "B_loc": list(b_loc.shape), "M_rot": list(M_rot.shape), "M_loc": list(M_loc.shape)}, "finite": True, "backward": True, "state_dict": model.state_dict(), "values": {"b_rot": b_rot.detach(), "b_loc": b_loc.detach(), "t_loc": t_loc.detach(), "M_rot": M_rot.detach(), "M_loc": M_loc.detach(), "rot_code": rot_code.detach(), "loc_code": loc_code.detach(), "moved": moved.detach()}}


def main():
    results = {"cpu": run(torch.device("cpu"))}
    if torch.cuda.is_available():
        gpu = run(torch.device("cuda:0"), results["cpu"]["state_dict"])
        cpu = results["cpu"]
        results["gpu"] = gpu
        results["cpu_gpu_shapes_match"] = cpu["shapes"] == gpu["shapes"]
        results["cpu_gpu_values_match"] = all(torch.allclose(cpu["values"][name].cpu(), gpu["values"][name].cpu(), atol=1e-6, rtol=1e-5) for name in cpu["values"])
        results["cpu_gpu_tested"] = True
    else:
        results["cpu_gpu_tested"] = False
        results["gpu_skip_reason"] = "torch.cuda.is_available() is false in this process"
    results["cpu"].pop("state_dict", None)
    results["cpu"].pop("values", None)
    if "gpu" in results:
        results["gpu"].pop("state_dict", None)
        results["gpu"].pop("values", None)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
