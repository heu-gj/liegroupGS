#!/usr/bin/env python3
"""Diagnose E2 pose optimization without modifying legacy code or formal results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np
import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_e2_po3dgs import angle_error_degree, current_pose, pose_metrics, validate_inputs
from scripts.train_3dgs import load_config, load_json, load_poses, load_target_images, resolve_device, resolve_path, set_seed
from src.cameras.planar_camera import compose_pose_delta, c2w_to_pose, pose_to_c2w, relative_planar_pose
from src.data.mp3d_dataset import MP3DDataset
from src.gs.gaussian_model import GaussianModel
from src.gs.losses import render_loss
from src.gs.renderer import render_gaussians


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def freeze_model(model: GaussianModel) -> None:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def make_pose_optimizer(dx: nn.Parameter, dz: nn.Parameter, dyaw: nn.Parameter, t_lr: float, yaw_lr: float) -> torch.optim.Optimizer:
    return torch.optim.Adam([
        {"params": [dx], "lr": t_lr},
        {"params": [dz], "lr": t_lr},
        {"params": [dyaw], "lr": yaw_lr},
    ])


def pose_only_e0(
    model: GaussianModel,
    gt: Tensor,
    initial: Tensor,
    targets: Tensor,
    config: dict,
    device: torch.device,
    iterations: int = 3000,
) -> dict:
    freeze_model(model)
    dx = nn.Parameter(torch.zeros(len(gt), dtype=torch.float32, device=device))
    dz = nn.Parameter(torch.zeros(len(gt), dtype=torch.float32, device=device))
    dyaw = nn.Parameter(torch.zeros(len(gt), dtype=torch.float32, device=device))
    optimizer = make_pose_optimizer(dx, dz, dyaw, float(config["translation_lr"]), float(config["yaw_lr"]))
    gradient_records = []
    for iteration in range(1, iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        pose = current_pose(initial, dx, dz, dyaw)
        rendered = render_gaussians(model.render_tensors(), pose, 128, 128, backend="gsplat", background=float(config["background"]))
        loss, components = render_loss(rendered, targets, float(config["lambda_dssim"]))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"pose-only loss is non-finite at {iteration}")
        loss.backward()
        component_grad_norms = {
            "delta_x": float(torch.linalg.vector_norm(dx.grad).detach().cpu()),
            "delta_z": float(torch.linalg.vector_norm(dz.grad).detach().cpu()),
            "delta_yaw": float(torch.linalg.vector_norm(dyaw.grad).detach().cpu()),
        }
        gradient_records.append(component_grad_norms)
        optimizer.step()
        if iteration == 1 or iteration == iterations or iteration % 500 == 0:
            print(f"pose-only iteration={iteration} loss={float(loss):.6f} grads={component_grad_norms}", flush=True)
    final_pose = current_pose(initial, dx, dz, dyaw).detach()
    return {
        "iterations": iterations,
        "learning_rates": {"translation": float(config["translation_lr"]), "yaw": float(config["yaw_lr"])},
        "initial_pose_error": pose_metrics(initial, gt),
        "final_pose_error": pose_metrics(final_pose, gt),
        "delta_final": {"delta_x": dx.detach().cpu().tolist(), "delta_z": dz.detach().cpu().tolist(), "delta_yaw": dyaw.detach().cpu().tolist()},
        "gradient_norm": {
            name: {
                "mean": float(np.mean([record[name] for record in gradient_records])),
                "max": float(np.max([record[name] for record in gradient_records])),
                "final": gradient_records[-1][name],
            }
            for name in ("delta_x", "delta_z", "delta_yaw")
        },
        "gradient_records": gradient_records[::100],
    }


def relative_pose_diagnostic(
    model: GaussianModel,
    source_gt: Tensor,
    target_gt: Tensor,
    targets: Tensor,
    config: dict,
    device: torch.device,
    iterations: int = 400,
) -> dict:
    freeze_model(model)
    gt_relative = relative_planar_pose(source_gt, target_gt)
    generator = torch.Generator(device="cpu").manual_seed(0)
    noise = torch.zeros_like(gt_relative, device="cpu")
    noise[:, :2] = torch.randn((len(gt_relative), 2), generator=generator) * 0.05
    noise[:, 2] = torch.randn((len(gt_relative),), generator=generator) * 5.0
    noise[:, 2] = torch.remainder(noise[:, 2] + 180.0, 360.0) - 180.0
    initial_relative = gt_relative.cpu() + noise
    initial_relative[:, 2] = torch.remainder(initial_relative[:, 2] + 180.0, 360.0) - 180.0
    initial_relative = initial_relative.to(device=device, dtype=torch.float32)
    gt_relative = gt_relative.to(device=device, dtype=torch.float32)
    dx = nn.Parameter(torch.zeros(len(gt_relative), dtype=torch.float32, device=device))
    dz = nn.Parameter(torch.zeros(len(gt_relative), dtype=torch.float32, device=device))
    dyaw = nn.Parameter(torch.zeros(len(gt_relative), dtype=torch.float32, device=device))
    optimizer = make_pose_optimizer(dx, dz, dyaw, float(config["translation_lr"]), float(config["yaw_lr"]))
    gradient_records = []
    for iteration in range(1, iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        relative = torch.stack((initial_relative[:, 0] + dx, initial_relative[:, 1] + dz, initial_relative[:, 2] + dyaw), dim=-1)
        absolute_target = compose_pose_delta(source_gt, relative)
        rendered = render_gaussians(model.render_tensors(), absolute_target, 128, 128, backend="gsplat", background=float(config["background"]))
        loss, _ = render_loss(rendered, targets, float(config["lambda_dssim"]))
        loss.backward()
        gradient_records.append({
            "delta_x": float(torch.linalg.vector_norm(dx.grad).detach().cpu()),
            "delta_z": float(torch.linalg.vector_norm(dz.grad).detach().cpu()),
            "delta_yaw": float(torch.linalg.vector_norm(dyaw.grad).detach().cpu()),
        })
        optimizer.step()
    with torch.no_grad():
        relative_final = torch.stack((initial_relative[:, 0] + dx, initial_relative[:, 1] + dz, initial_relative[:, 2] + dyaw), dim=-1)
        translation_initial = torch.linalg.vector_norm(initial_relative[:, :2] - gt_relative[:, :2], dim=-1)
        translation_final = torch.linalg.vector_norm(relative_final[:, :2] - gt_relative[:, :2], dim=-1)
        yaw_initial = angle_error_degree(initial_relative[:, 2], gt_relative[:, 2]).abs()
        yaw_final = angle_error_degree(relative_final[:, 2], gt_relative[:, 2]).abs()
    def stats(values: Tensor) -> dict:
        return {"rmse": float(torch.sqrt(torch.mean(values.square())).cpu()), "mae": float(torch.mean(values).cpu())}
    return {
        "pair_count": len(gt_relative), "iterations": iterations,
        "initial_translation": stats(translation_initial), "final_translation": stats(translation_final),
        "initial_yaw_degree": stats(yaw_initial), "final_yaw_degree": stats(yaw_final),
        "gradient_norm": {
            name: {"mean": float(np.mean([record[name] for record in gradient_records])), "max": float(np.max([record[name] for record in gradient_records]))}
            for name in ("delta_x", "delta_z", "delta_yaw")
        },
        "pairs": [
            {
                "source_index": int(index), "target_index": int(index + 1),
                "initial_translation_rmse": float(translation_initial[index].cpu()),
                "final_translation_rmse": float(translation_final[index].cpu()),
                "initial_yaw_error_degree": float(yaw_initial[index].cpu()),
                "final_yaw_error_degree": float(yaw_final[index].cpu()),
            }
            for index in range(len(gt_relative))
        ],
    }


def final_state_gradient_audit(model: GaussianModel, gt: Tensor, initial: Tensor, targets: Tensor, checkpoint: dict, config: dict) -> dict:
    freeze_model(model)
    delta = checkpoint["pose_delta"]
    dx = nn.Parameter(delta["delta_x"].to(gt.device), requires_grad=True)
    dz = nn.Parameter(delta["delta_z"].to(gt.device), requires_grad=True)
    dyaw = nn.Parameter(delta["delta_yaw"].to(gt.device), requires_grad=True)
    values = {"delta_x": [], "delta_z": [], "delta_yaw": [], "total": []}
    for index in range(len(gt)):
        dx.grad = dz.grad = dyaw.grad = None
        pose = current_pose(initial, dx, dz, dyaw)
        rendered = render_gaussians(model.render_tensors(), pose[index:index + 1], 128, 128, backend="gsplat", background=float(config["background"]))
        loss, _ = render_loss(rendered, targets[index:index + 1], float(config["lambda_dssim"]))
        loss.backward()
        gx = float(abs(dx.grad[index]).cpu()); gz = float(abs(dz.grad[index]).cpu()); gy = float(abs(dyaw.grad[index]).cpu())
        values["delta_x"].append(gx); values["delta_z"].append(gz); values["delta_yaw"].append(gy); values["total"].append(float(np.sqrt(gx * gx + gz * gz + gy * gy)))
    return {name: {"mean": float(np.mean(items)), "max": float(np.max(items)), "min": float(np.min(items))} for name, items in values.items()}


def unit_diagnostic() -> dict:
    gt = torch.tensor([1.0, 2.0, 30.0], dtype=torch.float64)
    noisy = torch.tensor([1.0, 2.0, 35.0], dtype=torch.float64)
    delta = noisy - gt
    c2w_gt = pose_to_c2w(*gt)
    c2w_noisy = pose_to_c2w(*noisy)
    return {
        "gt_pose_degree": gt.tolist(), "noisy_pose_degree": noisy.tolist(), "delta_parameter_degree": delta.tolist(),
        "pose_to_c2w_uses_degree_api": True,
        "rotation_matrix_gt": c2w_gt[:3, :3].tolist(), "rotation_matrix_yaw_plus_5_degree": c2w_noisy[:3, :3].tolist(),
        "rotation_matrix_max_difference": float((c2w_noisy[:3, :3] - c2w_gt[:3, :3]).abs().max()),
        "c2w_roundtrip_noisy_pose": c2w_to_pose(c2w_noisy).tolist(),
        "compose_pose_delta_result": compose_pose_delta(gt, delta).tolist(),
        "angle_wrap_input_radian": float(np.deg2rad(365.0)),
        "angle_wrap_output_radian": float(torch.remainder(torch.tensor(np.deg2rad(365.0)) + np.pi, 2 * np.pi) - np.pi),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/E2_po3dgs.yaml")
    parser.add_argument("--pose-only-iterations", type=int, default=3000)
    parser.add_argument("--relative-iterations", type=int, default=400)
    args = parser.parse_args()
    config = load_config(args.config)
    device = resolve_device(config["device"], False)
    dataset, image_ids, gt_cpu, initial_cpu, noise_stats = validate_inputs(config)
    gt = gt_cpu.to(device=device, dtype=torch.float32)
    initial = initial_cpu.to(device=device, dtype=torch.float32)
    targets = load_target_images(dataset, image_ids, 128, 128, device)
    e0_checkpoint_path = ROOT / "outputs/E0_GT_POSE/checkpoints/checkpoint_latest.pt"
    e2_checkpoint_path = ROOT / "outputs/E2_PO_3DGS/checkpoints/checkpoint_latest.pt"
    e0_checkpoint = torch.load(e0_checkpoint_path, map_location="cpu", weights_only=False)
    e2_checkpoint = torch.load(e2_checkpoint_path, map_location="cpu", weights_only=False)
    e0_model = GaussianModel.from_checkpoint(e0_checkpoint, device)
    e2_model = GaussianModel.from_checkpoint(e2_checkpoint, device)
    selected = np.linspace(0, len(image_ids) - 1, 20, dtype=int)
    pose_only = pose_only_e0(e0_model, gt[selected], initial[selected], targets[selected], config, device, args.pose_only_iterations)
    source_idx = torch.arange(20, device=device)
    relative = relative_pose_diagnostic(e0_model, gt[source_idx], gt[source_idx + 1], targets[source_idx + 1], config, device, args.relative_iterations)
    final_audit = final_state_gradient_audit(e2_model, gt, initial, targets, e2_checkpoint, config)
    initial_model = GaussianModel.initialize(gt, int(config["num_gaussians"]), int(config["seed"]), config["color_mode"], device=torch.device("cpu"))
    final_state = {key: value.detach().cpu() for key, value in e2_model.state_dict().items()}
    xyz_change = final_state["xyz"] - initial_model.state_dict()["xyz"]
    gaussian_change = {
        "xyz_rms_m": float(torch.sqrt(torch.mean(xyz_change.square()))),
        "xyz_max_abs_m": float(xyz_change.abs().max()),
        "xyz_mean_abs_m": float(xyz_change.abs().mean()),
    }
    logs = [json.loads(line) for line in (ROOT / "outputs/E2_PO_3DGS/logs/train_log.jsonl").read_text().splitlines() if line.strip()]
    gradients = [row["pose_gradient_norm"] for row in logs]
    checkpoint_pose_changes = []
    checkpoint_dir = ROOT / "outputs/E2_PO_3DGS/checkpoints"
    for checkpoint_path in sorted(checkpoint_dir.glob("checkpoint_[0-9]*.pt")):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "pose_delta" not in checkpoint:
            continue
        checkpoint_pose_changes.append({
            "iteration": int(checkpoint["iteration"]),
            "delta_x_max_abs": float(torch.as_tensor(checkpoint["pose_delta"]["delta_x"]).abs().max()),
            "delta_z_max_abs": float(torch.as_tensor(checkpoint["pose_delta"]["delta_z"]).abs().max()),
            "delta_yaw_max_abs": float(torch.as_tensor(checkpoint["pose_delta"]["delta_yaw"]).abs().max()),
        })
    e2_summary = {
        "aggregate_pose_gradient_norm_from_log": {"mean": float(np.mean(gradients)), "max": float(np.max(gradients)), "stage_a_mean": float(np.mean([row["pose_gradient_norm"] for row in logs if row["stage"] == "A"])), "stage_b_mean": float(np.mean([row["pose_gradient_norm"] for row in logs if row["stage"] == "B"]))},
        "final_state_per_coordinate_gradient_audit": final_audit,
        "final_delta_max_abs": {name: float(torch.as_tensor(e2_checkpoint["pose_delta"][name]).abs().max()) for name in ("delta_x", "delta_z", "delta_yaw")},
        "final_delta_rms": {name: float(torch.sqrt(torch.mean(torch.as_tensor(e2_checkpoint["pose_delta"][name]).square()))) for name in ("delta_x", "delta_z", "delta_yaw")},
        "gaussian_xyz_change": gaussian_change,
        "render_loss": {"first": logs[0]["render_loss"], "last": logs[-1]["render_loss"], "min": min(row["render_loss"] for row in logs), "max": max(row["render_loss"] for row in logs)},
        "checkpoint_pose_change_every_500": checkpoint_pose_changes,
    }
    output = ROOT / "outputs/E2_PO_3DGS/diagnostics"
    result = {"e2_summary": e2_summary, "unit_diagnostic": unit_diagnostic(), "pose_only_e0_fixed_gaussian": pose_only, "relative_pose": relative, "noise_stats": noise_stats}
    save_json(output / "diagnostics.json", result)
    print(json.dumps({"e2_summary": e2_summary, "unit_diagnostic": result["unit_diagnostic"], "pose_only_initial": pose_only["initial_pose_error"], "pose_only_final": pose_only["final_pose_error"], "relative_initial": {"translation": relative["initial_translation"], "yaw": relative["initial_yaw_degree"]}, "relative_final": {"translation": relative["final_translation"], "yaw": relative["final_yaw_degree"]}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
