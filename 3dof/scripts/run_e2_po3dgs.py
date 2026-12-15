#!/usr/bin/env python3
"""Run E2 pose-offset 3DGS with a short pose learning-rate search."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_3dgs import evaluate
from scripts.train_3dgs import (
    load_config, load_json, load_poses, load_target_images, resolve_device,
    resolve_path, set_seed,
)
from src.data.mp3d_dataset import MP3DDataset
from src.gs.gaussian_model import GaussianModel
from src.gs.losses import render_loss, psnr
from src.gs.renderer import GSPLAT_VERSION, render_gaussians


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def angle_error_degree(actual: Tensor, target: Tensor) -> Tensor:
    error = actual - target
    return torch.remainder(error + 180.0, 360.0) - 180.0


def pose_metrics(current: Tensor, gt: Tensor) -> Dict[str, float]:
    translation_error = torch.linalg.vector_norm(current[:, :2] - gt[:, :2], dim=-1)
    yaw_error = angle_error_degree(current[:, 2], gt[:, 2]).abs()
    return {
        "translation_rmse": float(torch.sqrt(torch.mean(translation_error.square())).detach().cpu()),
        "translation_mae": float(torch.mean(translation_error).detach().cpu()),
        "yaw_rmse_degree": float(torch.sqrt(torch.mean(yaw_error.square())).detach().cpu()),
        "yaw_mae_degree": float(torch.mean(yaw_error).detach().cpu()),
    }


def validate_inputs(config: dict) -> Tuple[MP3DDataset, list[int], Tensor, Tensor, dict]:
    root = resolve_path(config["dataset_root"])
    dataset = MP3DDataset(root)
    split = load_json(root / "split.json")
    image_ids = [int(value) for value in split[config["train_split"]]]
    if len(image_ids) != config["expected_split_counts"]["train"]:
        raise ValueError("E2 requires all 400 train cameras")
    gt_poses_cpu = np.asarray([dataset.pose(image_id) for image_id in image_ids], dtype=np.float64)
    with np.load(resolve_path(config["initial_pose_file"])) as data:
        required = {"gt_pose", "noisy_pose", "image_ids", "seed", "sigma_translation", "sigma_yaw"}
        if not required.issubset(data.files):
            raise ValueError(f"Initial pose file missing fields: {sorted(required.difference(data.files))}")
        if not np.array_equal(data["image_ids"], np.asarray(image_ids, dtype=np.int64)):
            raise ValueError("Initial pose file image_ids do not match train split")
        if not np.allclose(data["gt_pose"], gt_poses_cpu, rtol=0.0, atol=1e-12):
            raise ValueError("Initial pose file GT pose does not match dataset")
        initial_poses_cpu = np.asarray(data["noisy_pose"], dtype=np.float64)
        noise_stats = {
            "seed": int(data["seed"]),
            "sigma_translation": float(data["sigma_translation"]),
            "sigma_yaw": float(data["sigma_yaw"]),
            "file": str(resolve_path(config["initial_pose_file"])),
            "sha256": hashlib.sha256(resolve_path(config["initial_pose_file"]).read_bytes()).hexdigest(),
        }
    if not np.isfinite(initial_poses_cpu).all():
        raise ValueError("Initial noisy pose contains non-finite values")
    if noise_stats["seed"] != 0 or noise_stats["sigma_translation"] != 0.05 or noise_stats["sigma_yaw"] != 5.0:
        raise ValueError("E2 requires the E1 noise_t005_r5_seed0 pose file")
    return dataset, image_ids, torch.from_numpy(gt_poses_cpu), torch.from_numpy(initial_poses_cpu), noise_stats


def make_model(gt_poses: Tensor, config: dict, device: torch.device) -> GaussianModel:
    return GaussianModel.initialize(
        gt_poses.to(device), int(config["num_gaussians"]), int(config["seed"]),
        config["color_mode"], device=device, dtype=torch.float32,
    ).to(device)


def current_pose(initial_pose: Tensor, delta_x: Tensor, delta_z: Tensor, delta_yaw: Tensor) -> Tensor:
    yaw = torch.remainder(initial_pose[:, 2] + delta_yaw, 360.0)
    return torch.stack((initial_pose[:, 0] + delta_x, initial_pose[:, 1] + delta_z, yaw), dim=-1)


def make_gaussian_optimizer(model: GaussianModel, config: dict) -> torch.optim.Optimizer:
    rates = config["learning_rates"]
    return torch.optim.Adam([
        {"params": [parameter], "lr": float(rates.get(name, config["learning_rate_gaussian"])), "name": name}
        for name, parameter in model.named_parameters()
    ])


def make_pose_optimizer(delta_x: nn.Parameter, delta_z: nn.Parameter, delta_yaw: nn.Parameter, translation_lr: float, yaw_lr: float) -> torch.optim.Optimizer:
    return torch.optim.Adam([
        {"params": [delta_x], "lr": translation_lr, "name": "delta_x"},
        {"params": [delta_z], "lr": translation_lr, "name": "delta_z"},
        {"params": [delta_yaw], "lr": yaw_lr, "name": "delta_yaw"},
    ])


def make_batch_generator(seed: int) -> Tuple[torch.Generator, Tensor, int]:
    return torch.Generator(device="cpu").manual_seed(seed + 7), torch.empty(0, dtype=torch.long), 0


def select_batch(generator: torch.Generator, permutation: Tensor, cursor: int, count: int, batch_size: int) -> Tuple[Tensor, Tensor, int]:
    if cursor >= len(permutation):
        permutation = torch.randperm(count, generator=generator)
        cursor = 0
    indices = permutation[cursor : cursor + batch_size]
    return permutation, indices, cursor + len(indices)


def run_iterations(
    config: dict,
    gt_poses: Tensor,
    initial_poses: Tensor,
    targets: Tensor,
    device: torch.device,
    total_iterations: int,
    stage_a_iterations: int,
    translation_lr: float,
    yaw_lr: float,
    model: Optional[GaussianModel] = None,
    start_iteration: int = 0,
    output_dir: Optional[Path] = None,
    save_checkpoints: bool = False,
) -> Dict[str, Any]:
    if model is None:
        model = make_model(gt_poses, config, device)
    delta_x = nn.Parameter(torch.zeros(len(initial_poses), dtype=torch.float32, device=device))
    delta_z = nn.Parameter(torch.zeros(len(initial_poses), dtype=torch.float32, device=device))
    delta_yaw = nn.Parameter(torch.zeros(len(initial_poses), dtype=torch.float32, device=device))
    gaussian_optimizer = make_gaussian_optimizer(model, config)
    pose_optimizer = make_pose_optimizer(delta_x, delta_z, delta_yaw, translation_lr, yaw_lr)
    generator, permutation, cursor = make_batch_generator(int(config["seed"]))
    logs = []
    start_time = time.perf_counter()
    for iteration in range(start_iteration + 1, total_iterations + 1):
        is_stage_b = iteration > stage_a_iterations
        delta_x.requires_grad_(is_stage_b)
        delta_z.requires_grad_(is_stage_b)
        delta_yaw.requires_grad_(is_stage_b)
        gaussian_optimizer.zero_grad(set_to_none=True)
        pose_optimizer.zero_grad(set_to_none=True)
        permutation, indices_cpu, cursor = select_batch(generator, permutation, cursor, len(initial_poses), int(config["batch_size"]))
        indices = indices_cpu.to(device)
        pose = current_pose(initial_poses, delta_x, delta_z, delta_yaw)
        rendered = render_gaussians(
            model.render_tensors(), pose[indices], int(config["render_width"]), int(config["render_height"]),
            backend="gsplat", background=float(config["background"]),
        )
        total_loss, components = render_loss(rendered, targets[indices], float(config["lambda_dssim"]))
        if not torch.isfinite(rendered).all() or not torch.isfinite(total_loss):
            raise FloatingPointError(f"Non-finite render/loss at iteration {iteration}")
        total_loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"Invalid Gaussian gradient {name} at iteration {iteration}")
        if is_stage_b:
            pose_grad_norm = torch.sqrt(delta_x.grad.square().sum() + delta_z.grad.square().sum() + delta_yaw.grad.square().sum())
            if not torch.isfinite(pose_grad_norm):
                raise FloatingPointError(f"Invalid pose gradient at iteration {iteration}")
        else:
            pose_grad_norm = torch.zeros((), dtype=torch.float32, device=device)
        gaussian_optimizer.step()
        if is_stage_b:
            pose_optimizer.step()
        with torch.no_grad():
            detached_pose = current_pose(initial_poses, delta_x, delta_z, delta_yaw)
            metrics = pose_metrics(detached_pose, gt_poses)
            record = {
                "iteration": iteration, "stage": "B" if is_stage_b else "A",
                "render_loss": float(total_loss.detach().cpu()),
                "L1": float(components["l1"].detach().cpu()),
                "DSSIM": float(components["dssim"].detach().cpu()),
                "PSNR": float(psnr(rendered.detach(), targets[indices]).cpu()),
                "translation_rmse": metrics["translation_rmse"],
                "translation_mae": metrics["translation_mae"],
                "yaw_rmse_degree": metrics["yaw_rmse_degree"],
                "yaw_mae_degree": metrics["yaw_mae_degree"],
                "pose_gradient_norm": float(pose_grad_norm.detach().cpu()),
                "gaussian_count": model.num_gaussians,
                "image_ids": indices_cpu.tolist(),
            }
            logs.append(record)
        if save_checkpoints and output_dir is not None and (iteration == 1 or iteration % int(config["checkpoint_every"]) == 0 or iteration == total_iterations):
            checkpoint = {
                "iteration": iteration, "config": config, "model_state": model.state_dict(),
                "color_mode": model.color_mode, "optimizer_state": gaussian_optimizer.state_dict(),
                "pose_optimizer_state": pose_optimizer.state_dict(), "gt_poses": gt_poses.cpu(),
                "initial_poses": initial_poses.cpu(), "pose_delta": {
                    "delta_x": delta_x.detach().cpu(), "delta_z": delta_z.detach().cpu(), "delta_yaw": delta_yaw.detach().cpu(),
                }, "backend": "gsplat", "device": str(device), "seed": int(config["seed"]),
                "gpu": torch.cuda.get_device_name(device), "gsplat_version": GSPLAT_VERSION,
                "training_seconds": time.perf_counter() - start_time,
            }
            checkpoint_dir = output_dir / config["checkpoint_subdir"]
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, checkpoint_dir / f"checkpoint_{iteration:06d}.pt")
            torch.save(checkpoint, checkpoint_dir / "checkpoint_latest.pt")
        if iteration == 1 or iteration == total_iterations or iteration % int(config.get("log_every", 100)) == 0:
            print(f"iteration={iteration} stage={'B' if is_stage_b else 'A'} loss={record['render_loss']:.6f} PSNR={record['PSNR']:.3f} trans_rmse={record['translation_rmse']:.6f} yaw_rmse={record['yaw_rmse_degree']:.6f}", flush=True)
    with torch.no_grad():
        optimized_pose = current_pose(initial_poses, delta_x, delta_z, delta_yaw).detach()
    return {"model": model, "optimized_pose": optimized_pose, "delta": (delta_x.detach(), delta_z.detach(), delta_yaw.detach()), "logs": logs, "seconds": time.perf_counter() - start_time}


def run_lr_search(config: dict, gt_poses: Tensor, initial_poses: Tensor, targets: Tensor, device: torch.device) -> dict:
    results = []
    for translation_lr in config["lr_search_translation"]:
        for yaw_lr in config["lr_search_yaw"]:
            set_seed(int(config["seed"]))
            result = run_iterations(
                config, gt_poses, initial_poses, targets, device,
                int(config["lr_search_iterations"]), int(config["lr_search_stage_a_iterations"]),
                float(translation_lr), float(yaw_lr), save_checkpoints=False,
            )
            final = result["logs"][-1]
            finite = all(np.isfinite([record["render_loss"], record["translation_rmse"], record["yaw_rmse_degree"], record["pose_gradient_norm"]]).all() for record in result["logs"])
            stable = finite and final["translation_rmse"] < 0.2 and final["yaw_rmse_degree"] < 30.0
            results.append({
                "translation_lr": float(translation_lr), "yaw_lr": float(yaw_lr),
                "final_render_loss": final["render_loss"], "final_psnr": final["PSNR"],
                "final_translation_rmse": final["translation_rmse"], "final_yaw_rmse_degree": final["yaw_rmse_degree"],
                "max_render_loss": max(record["render_loss"] for record in result["logs"]),
                "finite": finite, "stable": stable,
            })
            print(f"LR search translation={translation_lr:g} yaw={yaw_lr:g}: loss={final['render_loss']:.6f} trans_rmse={final['translation_rmse']:.6f} yaw_rmse={final['yaw_rmse_degree']:.6f} stable={stable}", flush=True)
    stable_results = [result for result in results if result["stable"]]
    if not stable_results:
        raise RuntimeError("No stable pose learning-rate pair passed the short search")
    selected = min(stable_results, key=lambda result: (result["final_render_loss"], result["final_translation_rmse"], result["final_yaw_rmse_degree"]))
    return {"candidates": results, "selected": selected, "criterion": "lowest final render loss among finite stable runs"}


def save_trajectory_figure(path: Path, gt: np.ndarray, initial: np.ndarray, optimized: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=160)
    ax = axes[0]
    ax.plot(gt[:, 0], gt[:, 1], color="#111827", linewidth=1.2, label="GT")
    ax.scatter(initial[:, 0], initial[:, 1], s=8, color="#dc2626", alpha=0.55, label="Initial noisy")
    ax.scatter(optimized[:, 0], optimized[:, 1], s=8, color="#16a34a", alpha=0.55, label="Optimized")
    ax.set_xlabel("x"); ax.set_ylabel("z"); ax.set_title("E2 train camera trajectories")
    ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    ax = axes[1]
    idx = np.arange(len(gt))
    ax.plot(idx, gt[:, 2], color="#111827", linewidth=1.0, label="GT yaw")
    ax.plot(idx, initial[:, 2], color="#dc2626", linewidth=0.8, alpha=0.7, label="Initial noisy yaw")
    ax.plot(idx, optimized[:, 2], color="#16a34a", linewidth=0.8, alpha=0.7, label="Optimized yaw")
    ax.set_xlabel("train camera index"); ax.set_ylabel("yaw degree"); ax.set_title("E2 yaw trajectories")
    ax.set_ylim(-5, 365); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def write_report(config: dict, metrics: dict, initial_metrics: dict, final_metrics: dict, search: dict, noise_stats: dict) -> None:
    report = ROOT / "results/E2_PO_3DGS.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    def improvement(before: float, after: float) -> float:
        return before - after
    improved = final_metrics["translation_rmse"] < 0.9 * initial_metrics["translation_rmse"] and final_metrics["yaw_rmse_degree"] < 0.9 * initial_metrics["yaw_rmse_degree"]
    if improved:
        analysis = "Pose error improved by more than 10% for both translation RMSE and yaw RMSE."
    else:
        analysis = "Pose error did not improve by more than 10% on both metrics; do not enter the Deep Lie stage. Possible causes are weak photometric observability, Gaussian scene compensation, or insufficient pose learning rate/search duration."
    report.write_text(
        "# E2_PO_3DGS\n\n"
        "Status: completed.\n\n"
        "E2 uses pose increments around E1's fixed noisy initialization. The learned variables are `delta_x`, `delta_z`, and `delta_yaw`, all initialized to zero; absolute pose is never optimized directly. Stage A freezes these variables for the first 1000 iterations, and Stage B jointly optimizes them with a separate pose optimizer. The only training loss is `L_render`.\n\n"
        f"- Configuration: `configs/E2_po3dgs.yaml`\n- Seed: `{config['seed']}`\n- GPU: `{metrics.get('gpu')}`\n- Renderer: `gsplat {metrics.get('gsplat_version')}`\n- Train/val/test: `400/50/50`\n- Gaussian count: `{metrics['gaussian_count']}`\n- Final iteration: `{metrics['final_iteration']}`\n- Stage A/B: `{config['stage_a_iterations']}/{config['iterations'] - config['stage_a_iterations']}`\n- Selected translation/yaw LR: `{search['selected']['translation_lr']}` / `{search['selected']['yaw_lr']}`\n- Loss: `0.8 L1 + 0.2 DSSIM`\n\n"
        "## Pose Learning-Rate Search\n\n"
        f"Search criterion: `{search['criterion']}`. Selected pair: `{search['selected']}`.\n\n"
        "## Pose Error\n\n"
        "| Metric | E1 initial noisy | E2 final optimized | Improvement |\n|---|---:|---:|---:|\n"
        f"| Translation RMSE (m) | {initial_metrics['translation_rmse']:.9f} | {final_metrics['translation_rmse']:.9f} | {improvement(initial_metrics['translation_rmse'], final_metrics['translation_rmse']):.9f} |\n"
        f"| Translation MAE (m) | {initial_metrics['translation_mae']:.9f} | {final_metrics['translation_mae']:.9f} | {improvement(initial_metrics['translation_mae'], final_metrics['translation_mae']):.9f} |\n"
        f"| Yaw RMSE (deg) | {initial_metrics['yaw_rmse_degree']:.9f} | {final_metrics['yaw_rmse_degree']:.9f} | {improvement(initial_metrics['yaw_rmse_degree'], final_metrics['yaw_rmse_degree']):.9f} |\n"
        f"| Yaw MAE (deg) | {initial_metrics['yaw_mae_degree']:.9f} | {final_metrics['yaw_mae_degree']:.9f} | {improvement(initial_metrics['yaw_mae_degree'], final_metrics['yaw_mae_degree']):.9f} |\n\n"
        "## Test Rendering\n\n"
        "GT test cameras; arithmetic mean over 50 images.\n\n"
        f"- PSNR: `{metrics['PSNR']}`\n- SSIM: `{metrics['SSIM']}`\n- LPIPS: `{metrics['LPIPS']}`\n\n"
        f"## Decision\n\n{analysis}\n",
        encoding="utf-8",
    )
    return improved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/E2_po3dgs.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    if config["seed"] != 0 or config["device"] != "cuda:0" or config["camera_mode"] != "optimize_pose_delta":
        raise ValueError("E2 configuration does not match the requested experiment")
    device = resolve_device(config["device"], False)
    dataset, image_ids, gt_cpu, initial_cpu, noise_stats = validate_inputs(config)
    gt = gt_cpu.to(device=device, dtype=torch.float32)
    initial = initial_cpu.to(device=device, dtype=torch.float32)
    targets = load_target_images(dataset, image_ids, int(config["render_width"]), int(config["render_height"]), device)
    output = resolve_path(config["output_dir"])
    for subdir in ("checkpoints", "renders", "logs"):
        (output / subdir).mkdir(parents=True, exist_ok=True)
    set_seed(int(config["seed"]))
    search = run_lr_search(config, gt, initial, targets, device)
    config["translation_lr"] = search["selected"]["translation_lr"]
    config["yaw_lr"] = search["selected"]["yaw_lr"]
    config["lr_search_selected"] = search["selected"]
    import yaml
    args.config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(output / "logs" / "lr_search.json", search)
    write_json(output / "logs" / "noise_stats.json", noise_stats)
    model = make_model(gt, config, device)
    result = run_iterations(
        config, gt, initial, targets, device, int(config["iterations"]), int(config["stage_a_iterations"]),
        float(config["translation_lr"]), float(config["yaw_lr"]), model=model, output_dir=output, save_checkpoints=True,
    )
    log_path = output / config["log_subdir"] / "train_log.jsonl"
    log_path.write_text("\n".join(json.dumps(record, sort_keys=True) for record in result["logs"]) + "\n", encoding="utf-8")
    optimized_cpu = result["optimized_pose"].cpu().numpy()
    gt_np = gt_cpu.numpy(); initial_np = initial_cpu.numpy()
    trajectory_path = output / "trajectories.npz"
    np.savez_compressed(trajectory_path, image_ids=np.asarray(image_ids, dtype=np.int64), gt_pose=gt_np, initial_noisy_pose=initial_np, optimized_pose=optimized_cpu)
    figure_path = ROOT / "figures/E2_PO_3DGS_trajectory.png"
    save_trajectory_figure(figure_path, gt_np, initial_np, optimized_cpu)
    initial_metrics = pose_metrics(initial, gt)
    final_metrics = pose_metrics(result["optimized_pose"], gt)
    metrics = evaluate(output / config["checkpoint_subdir"] / "checkpoint_latest.pt", "test")
    metrics.update({"initial_pose_error": initial_metrics, "final_pose_error": final_metrics, "lr_search": search, "noise_stats": noise_stats, "trajectory_file": str(trajectory_path), "trajectory_figure": str(figure_path), "configuration": config, "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)), "final_iteration": int(config["iterations"]), "training_seconds": result["seconds"]})
    write_json(output / "metrics.json", metrics)
    improved = write_report(config, metrics, initial_metrics, final_metrics, search, noise_stats)
    print(json.dumps({"status": "completed", "pose_error_improved": improved, "test_metrics": {key: metrics[key] for key in ("PSNR", "SSIM", "LPIPS")}, "initial_pose_error": initial_metrics, "final_pose_error": final_metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
