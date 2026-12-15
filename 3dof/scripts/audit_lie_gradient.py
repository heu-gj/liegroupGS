#!/usr/bin/env python3
"""Numerical and gradient audit for the Deep Lie representation.

This is an audit only: it does not train, write experiment artifacts, or
modify any legacy source.  The pose path mirrors the legacy preprocessing:
continuous pose values are rounded to a grid anchor and the residual is sent
through the actual DeepLieRepresentation methods.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lie.deep_lie import (  # noqa: E402
    DeepLieConfig,
    DeepLieRepresentation,
    block_diagonal,
    construct_antisym_matrix,
)


def scalar(value: torch.Tensor) -> float:
    return float(value.detach().cpu())


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return scalar((a.detach().cpu() - b.detach().cpu()).abs().max())


def close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.allclose(a, b, atol=1e-10, rtol=1e-8))


def legacy_construct(value: torch.Tensor, dim: int) -> torch.Tensor:
    expected = dim * (dim - 1) // 2
    assert value.shape[-1] == expected
    batch_shape = value.shape[:-1]
    ones = torch.ones(dim, dim, dtype=torch.int64, device=value.device)
    indices = torch.triu(ones, diagonal=1).nonzero(as_tuple=False)
    out = torch.zeros(*batch_shape, dim, dim, dtype=value.dtype, device=value.device)
    out[..., indices[:, 0], indices[:, 1]] = value.reshape(*batch_shape, expected)
    return out - out.transpose(-2, -1)


def legacy_block(matrices):
    # Exact source behavior from utils_new_data.py, including its CPU output.
    blocked_rows = sum(matrix.size(-2) for matrix in matrices)
    blocked_cols = sum(matrix.size(-1) for matrix in matrices)
    batch_shape = matrices[0].shape[:-2]
    out = torch.zeros(*batch_shape, blocked_rows, blocked_cols, dtype=matrices[0].dtype)
    row = col = 0
    for matrix in matrices:
        rows, cols = matrix.size(-2), matrix.size(-1)
        out[..., row:row + rows, col:col + cols] = matrix
        row += rows
        col += cols
    return out


def legacy_m_rot(B: torch.Tensor, a: torch.Tensor, hidden_dim: int) -> torch.Tensor:
    B_re = B.unsqueeze(0)
    a_re = a.reshape(-1, 1, 1)
    E = torch.eye(hidden_dim, dtype=B.dtype, device=B.device).unsqueeze(0)
    return E + B_re * a_re + torch.matmul(B_re, B_re) * (a_re ** 2) / 2


def legacy_theta_dr(dx: torch.Tensor, num_B_loc: int):
    theta = torch.atan2(dx[:, 1], dx[:, 0]) % (2 * math.pi)
    theta_id = torch.round(theta / (2 * math.pi / num_B_loc)).to(torch.int32)
    theta_id = torch.clamp(theta_id, 0, num_B_loc - 1)
    dr = torch.sqrt(torch.sum(dx ** 2, dim=-1))
    return theta_id, dr


def legacy_m_loc(B: torch.Tensor, dx: torch.Tensor, hidden_dim: int, num_B_loc: int) -> torch.Tensor:
    theta_id, dr = legacy_theta_dr(dx, num_B_loc)
    dr = dr.view(-1, 1, 1)
    B_theta = B[theta_id.long()]
    E = torch.eye(hidden_dim, dtype=B.dtype, device=B.device).unsqueeze(0)
    return E + B_theta * dr + torch.matmul(B_theta, B_theta) * (dr ** 2) / 2


def legacy_rot(rep: DeepLieRepresentation, v, grid_angle, rest_angle):
    grid_code = v[grid_angle.long()]
    angle = rest_angle.unsqueeze(-1) * rep.grid_angle
    return rep.motion_model(legacy_m_rot(rep.build_generators()[0], angle, rep.hidden_dim), grid_code)


def legacy_loc(rep: DeepLieRepresentation, v, grid_loc, rest_loc):
    flat = v.reshape(-1, rep.hidden_dim)
    index = grid_loc[:, 0] * (rep.y_location_num + 1) + grid_loc[:, 1]
    index = torch.clamp(index, 0, (rep.x_location_num + 1) * (rep.y_location_num + 1) - 1).long()
    code = flat[index]
    spacing = torch.tensor(rep.location_grid_spacing, dtype=rest_loc.dtype, device=rest_loc.device)
    dx = rest_loc * spacing
    return rep.motion_model(legacy_m_loc(rep.build_generators()[1], dx, rep.hidden_dim, rep.num_B_loc), code)


def compare(rep: DeepLieRepresentation) -> dict:
    cfg = rep.config
    packed = cfg.antisym_parameters
    parameter = next(rep.parameters())
    value = torch.linspace(-0.2, 0.2, 2 * 3 * packed, dtype=parameter.dtype, device=parameter.device).reshape(2, 3, packed)
    anti_new = construct_antisym_matrix(value, cfg.block_size)
    anti_old = legacy_construct(value, cfg.block_size)
    blocks = [anti_new[0, i] for i in range(3)]
    block_new = block_diagonal(blocks)
    # The legacy helper always allocates its output on CPU.  Preserve that
    # behavior for the comparison instead of introducing a device fix there.
    block_old = legacy_block([block.detach().cpu() for block in blocks])

    b_rot, b_loc, _ = rep.build_generators()
    grid_angle = torch.tensor([0, 3, 18, 36], dtype=torch.long, device=parameter.device)
    rest_angle = torch.tensor([0.0, 0.25, -0.5, 0.75], dtype=parameter.dtype, device=parameter.device)
    grid_loc = torch.tensor([[0, 0], [1, 2], [40, 40], [41, 3]], dtype=torch.long, device=parameter.device)
    rest_loc = torch.tensor([[0.0, 0.0], [0.2, -0.4], [-0.5, 0.25], [0.9, -0.8]], dtype=parameter.dtype, device=parameter.device)
    loc_codes, view_codes = rep.normalized_codes()
    m_rot_new = rep.get_M_rot(b_rot, rest_angle * rep.grid_angle)
    m_rot_old = legacy_m_rot(b_rot, rest_angle * rep.grid_angle, rep.hidden_dim)
    spacing = torch.tensor(rep.location_grid_spacing, dtype=parameter.dtype, device=parameter.device)
    m_loc_new = rep.get_M_loc(b_loc, rest_loc * spacing)
    m_loc_old = legacy_m_loc(b_loc, rest_loc * spacing, rep.hidden_dim, rep.num_B_loc)
    rot_new = rep.get_grid_code_rot(view_codes, grid_angle, rest_angle)
    rot_old = legacy_rot(rep, view_codes, grid_angle, rest_angle)
    loc_new = rep.get_grid_code_loc(loc_codes, grid_loc, rest_loc)
    loc_old = legacy_loc(rep, loc_codes, grid_loc, rest_loc)
    moved_new = rep.motion_model(m_rot_new, view_codes[grid_angle])
    moved_old = rep.motion_model(m_rot_old, view_codes[grid_angle])
    return {
        "construct_antisym_matrix": {"max_abs_error": max_abs(anti_new, anti_old), "consistent": torch.equal(anti_new, anti_old)},
        "block_diagonal": {"max_abs_error": max_abs(block_new, block_old), "consistent": torch.equal(block_new.detach().cpu(), block_old), "legacy_device": str(block_old.device), "new_device": str(block_new.device)},
        "get_M_rot": {"max_abs_error": max_abs(m_rot_new, m_rot_old), "consistent": close(m_rot_new, m_rot_old)},
        "get_M_loc": {"max_abs_error": max_abs(m_loc_new, m_loc_old), "consistent": close(m_loc_new, m_loc_old)},
        "get_grid_code_rot": {"max_abs_error": max_abs(rot_new, rot_old), "consistent": close(rot_new, rot_old)},
        "get_grid_code_loc": {"max_abs_error": max_abs(loc_new, loc_old), "consistent": close(loc_new, loc_old), "note": "comparison includes an out-of-range input and checks legacy flattened-index clamp"},
        "motion_model": {"max_abs_error": max_abs(moved_new, moved_old), "consistent": close(moved_new, moved_old)},
    }


def pose_forward(rep: DeepLieRepresentation, pose: torch.Tensor) -> torch.Tensor:
    # Legacy preprocessing: round to anchors, retain continuous residuals.
    spacing = torch.tensor(rep.location_grid_spacing, dtype=pose.dtype, device=pose.device)
    loc_grid_float = torch.round(pose[:, :2] / spacing)
    loc_grid = loc_grid_float.to(torch.long)
    loc_rest = pose[:, :2] / spacing - loc_grid_float
    angle_units = pose[:, 2] / rep.grid_angle
    angle_grid_float = torch.round(angle_units)
    angle_grid = angle_grid_float.to(torch.long).clamp(0, 2 * rep.grid_num)
    angle_rest = angle_units - angle_grid_float
    loc_codes, view_codes = rep.normalized_codes()
    view = rep.get_grid_code_rot(view_codes, angle_grid, angle_rest)
    loc = rep.get_grid_code_loc(loc_codes, loc_grid, loc_rest)
    return torch.cat((view, loc), dim=-1)


def finite_difference(rep: DeepLieRepresentation, base: torch.Tensor, probe: torch.Tensor, eps: float, axis: int) -> float:
    plus = base.detach().clone(); minus = base.detach().clone()
    plus[0, axis] += eps; minus[0, axis] -= eps
    plus_loss = (pose_forward(rep, plus) * probe).sum()
    minus_loss = (pose_forward(rep, minus) * probe).sum()
    return scalar((plus_loss - minus_loss) / (2 * eps))


def gradient_audit(rep: DeepLieRepresentation) -> dict:
    parameter = next(rep.parameters())
    dtype = parameter.dtype
    device = parameter.device
    cases = {
        "interior": torch.tensor([[0.37, -0.21, 0.37]], dtype=dtype, device=device),
        "location_boundary": torch.tensor([[rep.x_location_num * rep.location_grid_spacing[0] - 1e-3, 0.37, 0.0]], dtype=dtype, device=device),
        "yaw_359": torch.tensor([[0.0, 0.0, math.radians(359.0)]], dtype=dtype, device=device),
        "yaw_0": torch.tensor([[0.0, 0.0, 0.0]], dtype=dtype, device=device),
        "yaw_1": torch.tensor([[0.0, 0.0, math.radians(1.0)]], dtype=dtype, device=device),
        "yaw_switch_left": torch.tensor([[0.0, 0.0, rep.grid_angle * (0.5 - 1e-4)]], dtype=dtype, device=device),
        "yaw_switch_right": torch.tensor([[0.0, 0.0, rep.grid_angle * (0.5 + 1e-4)]], dtype=dtype, device=device),
    }
    records = {}
    for name, value in cases.items():
        value = value.to(dtype=next(rep.parameters()).dtype)
        pose = value.clone().requires_grad_(True)
        output = pose_forward(rep, pose)
        probe = torch.linspace(-0.73, 0.91, output.shape[-1], dtype=output.dtype, device=output.device)
        loss = (output * probe).sum()
        grad = torch.autograd.grad(loss, pose, allow_unused=True)[0]
        eps_records = []
        for eps in (1e-2, 1e-3, 1e-4, 1e-5):
            for axis, axis_name in enumerate(("x", "z", "yaw")):
                fd = finite_difference(rep, value, probe, eps, axis)
                ag = scalar(grad[0, axis]) if grad is not None else None
                abs_err = abs(ag - fd) if ag is not None else None
                rel_err = abs_err / max(abs(fd), 1e-8) if abs_err is not None else None
                eps_records.append({"epsilon": eps, "axis": axis_name, "autograd": ag, "finite_difference": fd, "absolute_error": abs_err, "relative_error": rel_err, "sign_agreement": (ag == 0 and fd == 0) or (ag is not None and fd != 0 and ag * fd > 0)})
        records[name] = {
            "output_depends_on_pose": bool(output.grad_fn is not None),
            "output_grad_fn": type(output.grad_fn).__name__ if output.grad_fn is not None else None,
            "loss_grad_fn": type(loss.grad_fn).__name__ if loss.grad_fn is not None else None,
            "grad": None if grad is None else grad.detach().cpu().tolist(),
            "grad_is_none": grad is None,
            "grad_is_zero": None if grad is None else [bool(x) for x in (grad[0] == 0)],
            "grad_finite": grad is not None and bool(torch.isfinite(grad).all()),
            "grad_nonzero": grad is not None and bool((grad.abs() > 1e-12).any()),
            "finite_difference": eps_records,
        }
    return records


def boundary_audit(rep: DeepLieRepresentation) -> dict:
    spacing = rep.location_grid_spacing[0]
    tiny = 1e-6
    parameter = next(rep.parameters())

    def output(x: float, z: float, yaw: float) -> torch.Tensor:
        pose = torch.tensor([[x, z, yaw]], dtype=parameter.dtype, device=parameter.device)
        return pose_forward(rep, pose).detach()

    location_left = output(5.5 * spacing - tiny, 0.37, 0.0)
    location_right = output(5.5 * spacing + tiny, 0.37, 0.0)
    yaw_359 = output(0.0, 0.0, math.radians(359.0))
    yaw_0 = output(0.0, 0.0, 0.0)
    yaw_1 = output(0.0, 0.0, math.radians(1.0))
    return {
        "location_internal_grid_switch": {
            "left_right_output_max_abs_jump": max_abs(location_left, location_right),
            "continuous_at_switch": bool(max_abs(location_left, location_right) < 1e-5),
        },
        "yaw_359_to_0": {
            "output_max_abs_difference": max_abs(yaw_359, yaw_0),
            "periodic_output_match": bool(max_abs(yaw_359, yaw_0) < 1e-5),
        },
        "yaw_0_to_1": {
            "output_max_abs_difference": max_abs(yaw_0, yaw_1),
            "small_change": bool(max_abs(yaw_0, yaw_1) < 1e-3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    result = {"device_requested": args.device, "cuda_available": torch.cuda.is_available(), "cuda_device_count": torch.cuda.device_count()}
    if device.type == "cuda":
        if not torch.cuda.is_available():
            result["status"] = "gpu_unavailable"
            result["reason"] = "torch.cuda.is_available() is false; CUDA initialization/NVML unavailable in this process"
            print(json.dumps(result, indent=2))
            return
        torch.cuda.set_device(device)
    torch.manual_seed(7)
    rep = DeepLieRepresentation(DeepLieConfig(include_t_loc=True), device=device, dtype=torch.float64)
    result["status"] = "completed"
    result["numeric_comparison"] = compare(rep)
    result["gradient_audit"] = gradient_audit(rep)
    result["boundary_audit"] = boundary_audit(rep)
    result["classification"] = {
        "network_parameter_gradients": "tested separately by scripts/test_deep_lie.py; this script reports pose gradients",
        "continuous_pose_path": "piecewise differentiable within fixed grid anchors; discontinuous derivative at round/grid switches; location direction selection is detached by round/long indexing",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
