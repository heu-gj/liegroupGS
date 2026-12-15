#!/usr/bin/env python3
"""Pose optimization correctness audit for E2.

This script does not alter formal experiment outputs and does not train a
Deep Lie model. It uses the frozen E0 Gaussian checkpoint for all pose-only
diagnostics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_e2_po3dgs import angle_error_degree, current_pose, pose_metrics, validate_inputs
from scripts.train_3dgs import load_config, load_json, load_target_images, resolve_device
from src.cameras.planar_camera import compose_pose_delta, c2w_to_pose, pose_to_c2w, relative_planar_pose
from src.gs.gaussian_model import GaussianModel
from src.gs.losses import render_loss
from src.gs.renderer import pose_to_viewmat, render_gaussians
from src.cameras.planar_camera import CAMERA_HEIGHT


def finite(value: Tensor) -> bool:
    return bool(torch.isfinite(value).all())


def frozen(model: GaussianModel) -> None:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None


def pose_optimizer(dx: nn.Parameter, dz: nn.Parameter, dyaw: nn.Parameter, translation_lr: float, yaw_lr: float) -> torch.optim.Optimizer:
    return torch.optim.Adam([
        {"params": [dx], "lr": translation_lr},
        {"params": [dz], "lr": translation_lr},
        {"params": [dyaw], "lr": yaw_lr},
    ])


def loss_at_pose(model: GaussianModel, pose: Tensor, target: Tensor, background: float) -> Tensor:
    rendered = render_gaussians(model.render_tensors(), pose, 128, 128, backend="gsplat", background=background)
    loss, _ = render_loss(rendered, target, 0.2)
    if not finite(loss):
        raise FloatingPointError("non-finite render loss")
    return loss


def finite_difference_check(model: GaussianModel, gt: Tensor, targets: Tensor, background: float, image_ids=None) -> dict:
    records = []
    axes = ("x", "z", "yaw")
    epsilons = (1e-4, 1e-4, 1e-3)
    for camera_index in range(len(gt)):
        delta = nn.Parameter(torch.zeros(3, dtype=torch.float32, device=gt.device))
        loss = loss_at_pose(model, current_pose(gt[camera_index:camera_index + 1], delta[0:1], delta[1:2], delta[2:3]), targets[camera_index:camera_index + 1], background)
        loss.backward()
        autograd_values = delta.grad.detach().clone()
        for axis_index, (axis, epsilon) in enumerate(zip(axes, epsilons)):
            plus = torch.zeros_like(delta); minus = torch.zeros_like(delta)
            plus[axis_index] = epsilon; minus[axis_index] = -epsilon
            loss_plus = loss_at_pose(model, current_pose(gt[camera_index:camera_index + 1], plus[0:1], plus[1:2], plus[2:3]), targets[camera_index:camera_index + 1], background)
            loss_minus = loss_at_pose(model, current_pose(gt[camera_index:camera_index + 1], minus[0:1], minus[1:2], minus[2:3]), targets[camera_index:camera_index + 1], background)
            finite_difference = (loss_plus - loss_minus) / (2.0 * epsilon)
            auto_value = autograd_values[axis_index]
            relative_error = abs(float(auto_value - finite_difference)) / max(abs(float(finite_difference)), 1e-8)
            records.append({
                "camera_index": camera_index, "axis": axis,
                "image_id": int(image_ids[camera_index]) if image_ids is not None else None,
                "autograd": float(auto_value), "finite_difference": float(finite_difference),
                "relative_error": relative_error,
                "sign_agreement": bool(torch.sign(auto_value) == torch.sign(finite_difference)),
            })
    return {
        "records": records,
        "max_relative_error": max(record["relative_error"] for record in records),
        "mean_relative_error": float(np.mean([record["relative_error"] for record in records])),
        "all_signs_agree": all(record["sign_agreement"] for record in records),
        "by_axis": {
            axis: {
                "max_relative_error": max(record["relative_error"] for record in records if record["axis"] == axis),
                "mean_relative_error": float(np.mean([record["relative_error"] for record in records if record["axis"] == axis])),
                "all_signs_agree": all(record["sign_agreement"] for record in records if record["axis"] == axis),
            }
            for axis in ("x", "z", "yaw")
        },
    }


def one_step_grid(model: GaussianModel, gt: Tensor, initial: Tensor, targets: Tensor, background: float) -> dict:
    results = []
    for camera_index in range(len(gt)):
        for translation_lr in (1e-6, 1e-5, 1e-4, 1e-3):
            for yaw_lr in (1e-6, 1e-5, 1e-4, 1e-3):
                dx = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=gt.device))
                dz = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=gt.device))
                dyaw = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=gt.device))
                optimizer = pose_optimizer(dx, dz, dyaw, translation_lr, yaw_lr)
                pose_before = current_pose(initial[camera_index:camera_index + 1], dx, dz, dyaw)
                loss_before = loss_at_pose(model, pose_before, targets[camera_index:camera_index + 1], background)
                loss_before.backward(); optimizer.step()
                with torch.no_grad():
                    pose_after = current_pose(initial[camera_index:camera_index + 1], dx, dz, dyaw)
                    loss_after = loss_at_pose(model, pose_after, targets[camera_index:camera_index + 1], background)
                results.append({
                    "camera_index": camera_index, "translation_lr": translation_lr, "yaw_lr": yaw_lr,
                    "initial_loss": float(loss_before.detach().cpu()), "loss_after_one_step": float(loss_after.cpu()),
                    "loss_decreased": bool(loss_after < loss_before.detach()),
                    "initial_pose_error": pose_metrics(initial[camera_index:camera_index + 1], gt[camera_index:camera_index + 1]),
                    "pose_error_after_one_step": pose_metrics(pose_after, gt[camera_index:camera_index + 1]),
                    "delta": [float(dx.detach().cpu()), float(dz.detach().cpu()), float(dyaw.detach().cpu())],
                })
    return {
        "records": results,
        "loss_decrease_rate": float(np.mean([record["loss_decreased"] for record in results])),
        "by_lr": {
            f"{translation_lr:g}/{yaw_lr:g}": {
                "loss_decrease_rate": float(np.mean([record["loss_decreased"] for record in results if record["translation_lr"] == translation_lr and record["yaw_lr"] == yaw_lr]))
            }
            for translation_lr in (1e-6, 1e-5, 1e-4, 1e-3)
            for yaw_lr in (1e-6, 1e-5, 1e-4, 1e-3)
        },
    }


def optimize_pose_only(model: GaussianModel, gt: Tensor, initial: Tensor, targets: Tensor, background: float, iterations: int, enabled_axis: str | None = None) -> dict:
    frozen(model)
    dx = nn.Parameter(torch.zeros(len(gt), dtype=torch.float32, device=gt.device))
    dz = nn.Parameter(torch.zeros(len(gt), dtype=torch.float32, device=gt.device))
    dyaw = nn.Parameter(torch.zeros(len(gt), dtype=torch.float32, device=gt.device))
    variables = {"x": dx, "z": dz, "yaw": dyaw}
    for axis, parameter in variables.items():
        parameter.requires_grad_(enabled_axis is None or axis == enabled_axis)
    optimizer = pose_optimizer(dx, dz, dyaw, 1e-4, 1e-4)
    losses = []
    last_grad_norm = 0.0
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        pose = current_pose(initial, dx, dz, dyaw)
        loss = loss_at_pose(model, pose, targets, background)
        loss.backward()
        grads = [parameter.grad for parameter in (dx, dz, dyaw) if parameter.requires_grad]
        last_grad_norm = float(torch.sqrt(sum(torch.sum(grad.square()) for grad in grads)).detach().cpu()) if grads else 0.0
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    with torch.no_grad():
        final_pose = current_pose(initial, dx, dz, dyaw)
        final_loss = float(loss_at_pose(model, final_pose, targets, background).cpu())
    return {
        "axis": enabled_axis or "all", "iterations": iterations,
        "initial_pose_error": pose_metrics(initial, gt), "final_pose_error": pose_metrics(final_pose, gt),
        "initial_loss": losses[0], "final_loss": final_loss, "last_gradient_norm": last_grad_norm,
        "learning_rates": {"translation_m": 1e-4, "yaw_degree": 1e-4},
        "max_delta": {"x": float(dx.abs().max().cpu()), "z": float(dz.abs().max().cpu()), "yaw": float(dyaw.abs().max().cpu())},
        "gaussian_parameters_frozen": all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters()),
    }


def noisy_pose(gt: Tensor, translation_sigma: float, yaw_sigma: float) -> Tensor:
    """Use matched unit-normal draws across noise magnitudes."""
    generator = torch.Generator(device="cpu").manual_seed(0)
    noise = torch.zeros_like(gt, device="cpu")
    noise[:, :2] = torch.randn((len(gt), 2), generator=generator) * translation_sigma
    noise[:, 2] = torch.randn(len(gt), generator=generator) * yaw_sigma
    initial = gt.cpu() + noise
    initial[:, 2] = torch.remainder(initial[:, 2], 360.0)
    return initial.to(gt.device)


def capture_range(model: GaussianModel, gt: Tensor, targets: Tensor, background: float) -> dict:
    results = {}
    for translation_sigma, yaw_sigma, name in ((0.01, 1.0, "1cm_1deg"), (0.03, 3.0, "3cm_3deg"), (0.05, 5.0, "5cm_5deg")):
        initial = noisy_pose(gt, translation_sigma, yaw_sigma)
        results[name] = optimize_pose_only(model, gt, initial, targets, background, 500)
    return results


def zero_noise(model: GaussianModel, gt: Tensor, targets: Tensor, background: float) -> dict:
    initial = gt.detach().clone()
    result = optimize_pose_only(model, gt, initial, targets, background, 100)
    return {"max_delta": result["max_delta"], "loss_first": result["initial_loss"], "loss_last": result["final_loss"], "final_pose_error": result["final_pose_error"]}


def relative_roundtrip() -> dict:
    generator = torch.Generator(device="cpu").manual_seed(123)
    poses = torch.empty((200, 3), dtype=torch.float64)
    poses[:, 0:2] = torch.randn((200, 2), generator=generator)
    poses[:, 2] = torch.rand((200,), generator=generator) * 360.0
    source = poses[:100]; target = poses[100:]
    relative = relative_planar_pose(source, target)
    recovered = compose_pose_delta(source, relative)
    translation_error = torch.linalg.vector_norm(recovered[:, :2] - target[:, :2], dim=-1)
    yaw_error = angle_error_degree(recovered[:, 2], target[:, 2]).abs()
    transform_errors = []
    formula_errors = []
    for index in range(100):
        t_i = pose_to_c2w(*source[index]); t_j = pose_to_c2w(*target[index])
        relative_transform = torch.linalg.inv(t_i) @ t_j
        matrix_relative_pose = c2w_to_pose(relative_transform)
        matrix_recovered = compose_pose_delta(source[index], matrix_relative_pose)
        if not torch.allclose(matrix_recovered[:2], target[index, :2], atol=1e-10, rtol=0):
            raise AssertionError("Relative matrix extraction translation failed")
        if abs(float(angle_error_degree(matrix_recovered[2], target[index, 2]))) >= 1e-10:
            raise AssertionError("Relative matrix extraction yaw failed")
        reconstructed = t_i @ pose_to_c2w(*relative[index], camera_height=0.0)
        transform_errors.append(float((reconstructed - t_j).abs().max()))
        formula_errors.append(float((relative_transform - pose_to_c2w(*relative[index], camera_height=0.0)).abs().max()))
    return {
        "pair_count": 100,
        "convention": "T_ij = inv(T_i) @ T_j",
        "translation_roundtrip_max": float(translation_error.max()),
        "yaw_roundtrip_max_degree": float(yaw_error.max()),
        "transform_roundtrip_max": max(transform_errors),
        "relative_formula_matrix_max": max(formula_errors),
        "passes": bool(translation_error.max() < 1e-5 and yaw_error.max() < 1e-5 and max(transform_errors) < 1e-10 and max(formula_errors) < 1e-10),
    }


def axis_synthetic(model: GaussianModel, background: float, device: torch.device) -> dict:
    # At yaw=0 legacy forward is -Z. The requested +Z points are a culling
    # control, while these -Z points measure visible image motion.
    means = torch.tensor([[0.0, CAMERA_HEIGHT, -3.0], [1.0, CAMERA_HEIGHT, -3.0], [-1.0, CAMERA_HEIGHT, -3.0]], device=device)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, device=device)
    scales = torch.full((3, 3), 0.12, device=device)
    opacities = torch.full((3,), 0.95, device=device)
    colors = torch.eye(3, device=device)
    tensors = {"means": means, "quats": quats, "scales": scales, "opacities": opacities, "colors": colors}
    poses = {
        "yaw_0": torch.tensor([0.0, 0.0, 0.0], device=device),
        "yaw_plus_10": torch.tensor([0.0, 0.0, 10.0], device=device),
        "yaw_minus_10": torch.tensor([0.0, 0.0, -10.0], device=device),
        "x_plus_0.1": torch.tensor([0.1, 0.0, 0.0], device=device),
        "z_plus_0.1": torch.tensor([0.0, 0.1, 0.0], device=device),
    }
    projected = {}
    rendered_centroids = {}
    masses = {}
    valid = True
    centroid_errors = []
    with torch.no_grad():
        behind = dict(tensors)
        behind["means"] = torch.tensor([[0.0, 0.0, 3.0], [1.0, 0.0, 3.0], [-1.0, 0.0, 3.0]], device=device)
        behind_image = render_gaussians(behind, poses["yaw_0"], 128, 128, backend="gsplat", background=0.0)[0]
        behind_mass = float(behind_image.abs().sum().cpu())
    for name, pose in poses.items():
        view = pose_to_viewmat(pose)[0]
        camera_points = means @ view[:3, :3].T + view[:3, 3]
        valid = valid and bool((camera_points[:, 2] > 0).all())
        projected[name] = (torch.stack((64.0 * camera_points[:, 0] / camera_points[:, 2] + 64.0, 64.0 * camera_points[:, 1] / camera_points[:, 2] + 64.0), dim=-1)).detach().cpu().tolist()
        with torch.no_grad():
            image = render_gaussians(tensors, pose, 128, 128, backend="gsplat", background=0.0)[0]
            yy, xx = torch.meshgrid(torch.arange(128, device=device, dtype=image.dtype), torch.arange(128, device=device, dtype=image.dtype), indexing="ij")
            centroids = []
            channel_masses = []
            for channel in range(3):
                weights = image[..., channel].clamp_min(0.0)
                mass = weights.sum()
                channel_masses.append(float(mass.cpu()))
                if not finite(mass) or float(mass) < 1e-5:
                    valid = False
                    centroids.append(None)
                    continue
                center = [float((weights * xx).sum().div(mass).cpu()), float((weights * yy).sum().div(mass).cpu())]
                centroids.append(center)
                # gsplat samples at pixel centers (x+0.5,y+0.5).
                centroid_errors.append(float(np.max(np.abs(np.asarray(center) + 0.5 - np.asarray(projected[name][channel])))))
            rendered_centroids[name] = centroids
            masses[name] = channel_masses
    directions = {}
    if valid:
        centers = {name: np.asarray(value) for name, value in rendered_centroids.items()}
        baseline = centers["yaw_0"][:, 0]
        directions = {
            "yaw_plus_10_moves_right": bool((centers["yaw_plus_10"][:, 0] > baseline).all()),
            "yaw_minus_10_moves_left": bool((centers["yaw_minus_10"][:, 0] < baseline).all()),
            "x_plus_moves_left": bool((centers["x_plus_0.1"][:, 0] < baseline).all()),
            "z_plus_contracts_spacing": bool(abs(centers["z_plus_0.1"][1, 0] - centers["z_plus_0.1"][2, 0]) < abs(baseline[1] - baseline[2])),
        }
    return {
        "front_world_points": means.cpu().tolist(),
        "behind_positive_z_mass": behind_mass,
        "projected_centers": projected,
        "rendered_channel_centroids": rendered_centroids,
        "rendered_channel_masses": masses,
        "direction_checks": directions,
        "max_centroid_error_pixel": max(centroid_errors) if centroid_errors else None,
        "render_path": "legacy pose -> pose_to_viewmat (including renderer basis conversion) -> gsplat",
        "passes": bool(valid and directions and all(directions.values()) and behind_mass < 1e-5 and centroid_errors and max(centroid_errors) < 1.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/E2_po3dgs.yaml")
    parser.add_argument("--checks", choices=["all", "axis"], default="all")
    args = parser.parse_args()
    config = load_config(args.config)
    device = resolve_device(config["device"], False)
    output = ROOT / "outputs/E2_PO_3DGS/diagnostics/pose_optimization_audit_v2.json"
    if args.checks == "axis":
        result = {"audit_version": 2, "axis_synthetic": axis_synthetic(None, float(config["background"]), device)}
        output = output.with_name("axis_synthetic_audit_v2.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0 if result["axis_synthetic"]["passes"] else 2
    dataset, image_ids, gt_cpu, initial_cpu, _ = validate_inputs(config)
    gt = gt_cpu.to(device=device, dtype=torch.float32)
    initial = initial_cpu.to(device=device, dtype=torch.float32)
    targets = load_target_images(dataset, image_ids, 128, 128, device)
    selected = np.linspace(0, len(image_ids) - 1, 5, dtype=int)
    e0_checkpoint = torch.load(ROOT / "outputs/E0_GT_POSE/checkpoints/checkpoint_latest.pt", map_location="cpu", weights_only=False)
    model = GaussianModel.from_checkpoint(e0_checkpoint, device)
    frozen(model)
    result = {
        "audit_version": 2,
        "image_ids": [int(image_ids[index]) for index in selected],
        "code_audit": {
            "e0_checkpoint": "GaussianModel.from_checkpoint(E0 checkpoint); model parameters set requires_grad=False",
            "pose_parameters": "delta_x/delta_z/delta_yaw are nn.Parameter and require_grad=True in Stage B",
            "optimizer": "pose-only tests use Adam containing only pose parameters; Gaussian optimizer is absent",
            "zero_grad": "optimizer.zero_grad(set_to_none=True) before every iteration",
            "render_pose_path": "current_pose -> pose_to_viewmat -> pose_to_c2w -> legacy_c2w_to_renderer -> torch.linalg.inv -> gsplat viewmat",
            "detach_or_numpy_break": "none between pose parameters and renderer; NumPy is used only for offline sampling/statistics",
            "integer_rounding_break": "none on pose values; only camera index selection uses integer indices",
            "metric_pose_consistency": "render and pose metrics both use current_pose from the same delta parameters",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    result["relative_roundtrip"] = relative_roundtrip()
    result["finite_difference"] = finite_difference_check(
        model, gt[selected], targets[selected], float(config["background"]), result["image_ids"]
    )
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["finite_difference"]["all_signs_agree"]:
        print(json.dumps(result, indent=2))
        print("STOP: finite-difference gradient sign mismatch; subsequent tests were not run.")
        return 2
    result["one_step_grid"] = one_step_grid(model, gt[selected], initial[selected], targets[selected], float(config["background"]))
    result["zero_noise"] = zero_noise(model, gt[selected], targets[selected], float(config["background"]))
    result["capture_range"] = capture_range(model, gt[selected], targets[selected], float(config["background"]))
    single_axis_initial = noisy_pose(gt[selected], 0.03, 3.0)
    result["single_axis_noise"] = {"sigma_translation": 0.03, "sigma_yaw_degree": 3.0}
    result["single_axis"] = {
        axis: optimize_pose_only(model, gt[selected], single_axis_initial, targets[selected], float(config["background"]), 500, axis)
        for axis in ("x", "z", "yaw")
    }
    result["axis_synthetic"] = axis_synthetic(model, float(config["background"]), device)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"audit_json: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
