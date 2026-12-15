#!/usr/bin/env python3
"""E2.1 frozen-scene pose diagnostics. Results never leave diagnostics/E2_1."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_3dgs import load_json, load_poses, load_target_images, set_seed
from src.data.mp3d_dataset import MP3DDataset
from src.gs.gaussian_model import GaussianModel
from src.gs.losses import render_loss
from src.gs.renderer import GSPLAT_VERSION, pose_to_viewmat, render_gaussians, scaled_intrinsics

OUTPUT = ROOT / "outputs/E2_PO_3DGS/diagnostics/E2_1"
AXES = ("x", "z", "yaw_degree")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_hash(values: dict) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def save_json(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def offsets_pose(initial: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    pose = initial + delta
    return torch.cat((pose[:, :2], torch.remainder(pose[:, 2:3], 360.0)), dim=1)


def pose_error(pose: torch.Tensor, gt: torch.Tensor) -> dict:
    difference = (pose - gt).detach()
    angle = torch.remainder(difference[:, 2] + 180, 360) - 180
    distance = torch.linalg.vector_norm(difference[:, :2], dim=1)
    return {
        "translation_rmse_m": float(distance.square().mean().sqrt()),
        "translation_mae_m": float(distance.mean()),
        "yaw_rmse_degree": float(angle.square().mean().sqrt()),
        "yaw_mae_degree": float(angle.abs().mean()),
        "per_camera_translation_m": distance.cpu().tolist(),
        "per_camera_yaw_degree": angle.abs().cpu().tolist(),
    }


def perturbations(count: int, seed: int, translation_m: float, yaw_degree: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(count, 2))
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    signs = rng.choice(np.array([-1.0, 1.0]), size=count)
    return np.column_stack((direction * translation_m, signs * yaw_degree))


def make_config() -> dict:
    return {
        "diagnostic": "E2.1", "schema_version": 1, "device": "cuda:0",
        "checkpoint": "outputs/E0_GT_POSE/checkpoints/checkpoint_latest.pt",
        "dataset_root": "data/processed/mp3d_dev500", "camera_count": 5,
        "camera_selection": "linspace indices through ordered train split",
        "seeds": [0, 1, 2], "width": 128, "height": 128, "background": 0.03,
        "lambda_dssim": 0.2, "loss": "existing 0.8*L1+0.2*(1-SSIM)/2; no clipping",
        "yaw_parameter_unit": "degree", "translation_parameter_unit": "meter",
        "a_iterations": 500, "a_zero_iterations": 100,
        "baseline_translation_lr": 1e-4, "baseline_yaw_lr_degree": 1e-4,
        "a_perturbation_levels": [1, 3, 5], "a_modes": ["translation", "yaw", "joint"],
        "translation_scan_range_m": [-0.06, 0.06], "translation_scan_step_m": 0.001,
        "yaw_scan_range_degree": [-6.0, 6.0], "yaw_scan_step_degree": 0.1,
        "xz_scan_step_m": 0.003, "scan_batch": 16,
        "translation_epsilons_m": [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6],
        "yaw_epsilons_degree": [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5],
        "finite_difference_repeats": 2, "numeric_loss_tolerance": 1e-6,
        "d_iterations": 300, "d_recovery_iterations": 500,
        "d_translation_rates": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
        "d_yaw_rates_degree": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0],
        "d_optimizers": ["Adam", "SGD"], "sgd_momentum": 0.0,
        "learning_rates_are_optimizer_hyperparameters_not_measured_pose_steps": True,
        "d_search_method": "translation sweep at baseline yaw LR, then yaw sweep at selected translation LR",
        "d_search_target": "joint 3cm/3degree; identical initial poses for all optimizers/rates/targets",
        "d_selection": "lowest mean final loss across fixed cameras and 3 seeds, only fully finite candidates",
        "recovery_tolerance_translation_m": 0.001, "recovery_tolerance_yaw_degree": 0.1,
        "recovery_requirement": "every selected camera below both tolerances",
    }


def prepare() -> dict:
    config = make_config()
    checkpoint_path = ROOT / config["checkpoint"]
    dataset_root = ROOT / config["dataset_root"]
    split = read_json(dataset_root / "split.json")
    if tuple(len(split[name]) for name in ("train", "val", "test")) != (400, 50, 50):
        raise ValueError("MP3D-dev500 split counts changed")
    indices = np.linspace(0, len(split["train"]) - 1, config["camera_count"], dtype=int)
    config["image_ids"] = [int(split["train"][index]) for index in indices]
    dataset = MP3DDataset(dataset_root)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["backend"] != "gsplat" or checkpoint["config"]["camera_mode"] != "fixed_gt":
        raise ValueError("Expected E0 trained with real gsplat and frozen GT")
    e0 = checkpoint["config"]
    for key in ("render_width", "render_height", "background", "lambda_dssim"):
        expected = config[{"render_width": "width", "render_height": "height"}.get(key, key)]
        if e0.get(key, 0.03 if key == "background" else None) != expected:
            raise ValueError(f"E0 renderer/loss configuration differs: {key}")
    expected_gt = load_poses(dataset, checkpoint["train_image_ids"], torch.device("cpu"))
    if not torch.equal(expected_gt, checkpoint["gt_poses"]):
        raise ValueError("E0 checkpoint poses differ from metadata")
    for image_id in config["image_ids"]:
        dataset.load_image(image_id)
    config["checkpoint_sha256"] = file_hash(checkpoint_path)
    config["gaussian_state_sha256"] = tensor_hash(checkpoint["model_state"])
    config["script_sha256"] = file_hash(Path(__file__))
    config["input_sha256"] = {
        str(path.relative_to(ROOT)): file_hash(path)
        for path in (dataset_root / "metadata.json", dataset_root / "split.json",
                     ROOT / "src/gs/renderer.py", ROOT / "src/gs/losses.py", ROOT / "src/cameras/planar_camera.py")
    }
    config["image_sha256"] = {str(image_id): file_hash(dataset.image_path(image_id)) for image_id in config["image_ids"]}
    config_path = OUTPUT / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("E2_1 already contains a different configuration or code fingerprint; no files overwritten")
    save_json(config_path, config)
    manifest = {
        "status": "preflight_passed", "experiments_executed": False,
        "config": str(config_path), "image_ids": config["image_ids"],
        "checkpoint_iteration": checkpoint["iteration"], "gaussian_count": len(checkpoint["model_state"]["xyz"]),
        "checkpoint_sha256": config["checkpoint_sha256"], "gaussian_state_sha256": config["gaussian_state_sha256"],
        "A_trial_count": 3 * (3 * 3 + 1),
        "D_search_trial_count_upper_bound": 2 * 2 * (5 + 9) * 3,
        "results_policy": "Independent output files; existing checkpoints and previous diagnostics are read-only",
    }
    save_json(OUTPUT / "preflight.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    return config


class Context:
    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device(config["device"])
        if not torch.cuda.is_available():
            raise RuntimeError("Real gsplat CUDA required. CPU rendering cannot substitute for E2.1.")
        torch.cuda.set_device(self.device)
        self.dataset = MP3DDataset(ROOT / config["dataset_root"])
        self.gt = load_poses(self.dataset, config["image_ids"], self.device)
        checkpoint = torch.load(ROOT / config["checkpoint"], map_location="cpu", weights_only=False)
        self.model = GaussianModel.from_checkpoint(checkpoint, self.device).eval().requires_grad_(False)
        for parameter in self.model.parameters():
            parameter.grad = None
        self.tensors = {name: value.detach() for name, value in self.model.render_tensors().items()}
        self.targets = {
            "rgb": load_target_images(self.dataset, config["image_ids"], config["width"], config["height"], self.device),
        }
        with torch.no_grad():
            self.targets["self"] = self.render(self.gt).detach()
        for name, value in self.targets.items():
            target_path = OUTPUT / f"targets_{name}.npy"
            if target_path.exists():
                previous = torch.as_tensor(np.load(target_path, allow_pickle=False), device=self.device)
                if previous.shape != value.shape or not torch.allclose(previous, value, atol=1e-6, rtol=0):
                    raise ValueError(f"Cached {name} target changed; earlier supervision will not be overwritten")
                self.targets[name] = previous
            else:
                np.save(target_path, value.cpu().numpy())
        self.environment = {
            "torch": torch.__version__, "torch_cuda": torch.version.cuda, "gsplat": GSPLAT_VERSION,
            "gpu": torch.cuda.get_device_name(self.device), "device": str(self.device),
            "intrinsics": scaled_intrinsics(config["width"], config["height"], self.gt.dtype, self.device).cpu().tolist(),
            "camera_height": self.dataset.camera.camera_height,
            "parameter_units": {"x": "meter", "z": "meter", "yaw": "degree; deg2rad inside pose_to_c2w"},
        }
        save_json(OUTPUT / "environment.json", self.environment)

    def render(self, pose: torch.Tensor) -> torch.Tensor:
        return render_gaussians(self.tensors, pose, self.config["width"], self.config["height"],
                                backend="gsplat", background=self.config["background"])

    def loss(self, prediction: torch.Tensor, target: torch.Tensor):
        return render_loss(prediction, target, self.config["lambda_dssim"])

    def check_frozen(self) -> None:
        if any(parameter.requires_grad or parameter.grad is not None for parameter in self.model.parameters()):
            raise AssertionError("Gaussian parameters became trainable or acquired gradients")
        if tensor_hash(self.model.state_dict()) != self.config["gaussian_state_sha256"]:
            raise AssertionError("Frozen Gaussian tensors changed")
        if file_hash(ROOT / self.config["checkpoint"]) != self.config["checkpoint_sha256"]:
            raise AssertionError("E0 checkpoint changed")


def recovery(config: dict, errors: dict) -> bool:
    return (max(errors["per_camera_translation_m"]) <= config["recovery_tolerance_translation_m"]
            and max(errors["per_camera_yaw_degree"]) <= config["recovery_tolerance_yaw_degree"])


def trial(ctx: Context, label: str, target_name: str, perturbation: np.ndarray,
          optimizer_name: str, translation_lr: float, yaw_lr: float, iterations: int) -> dict:
    directory = OUTPUT / label
    result_path = directory / "result.json"
    specification = {
        "target": target_name, "optimizer": optimizer_name, "translation_lr_m": translation_lr,
        "yaw_lr_degree": yaw_lr, "iterations": iterations, "perturbation": perturbation.tolist(),
    }
    if result_path.exists():
        previous = read_json(result_path)
        if previous["specification"] != specification:
            raise ValueError(f"Trial cache differs: {label}")
        return previous
    directory.mkdir(parents=True, exist_ok=True)
    initial = offsets_pose(ctx.gt, torch.as_tensor(perturbation, dtype=ctx.gt.dtype, device=ctx.device))
    dx, dz, dyaw = [nn.Parameter(torch.zeros(len(ctx.gt), device=ctx.device)) for _ in AXES]
    groups = [{"params": [dx, dz], "lr": translation_lr}, {"params": [dyaw], "lr": yaw_lr}]
    if optimizer_name == "Adam":
        optimizer = torch.optim.Adam(groups)
    elif optimizer_name == "SGD":
        optimizer = torch.optim.SGD(groups, momentum=0.0)
    else:
        raise ValueError(optimizer_name)
    target = ctx.targets[target_name]
    history = directory / "iterations.jsonl"
    initial_error = pose_error(initial, ctx.gt)
    peak_step = np.zeros(3)
    gradient_peak = np.zeros(3)
    state = "completed"
    reason = None
    initial_loss = None
    completed_iterations = 0
    started = time.perf_counter()
    try:
        with history.open("w", encoding="utf-8") as stream:
            for iteration in range(1, iterations + 1):
                optimizer.zero_grad(set_to_none=True)
                delta = torch.stack((dx, dz, dyaw), dim=1)
                pose = offsets_pose(initial, delta)
                prediction = ctx.render(pose)
                loss, components = ctx.loss(prediction, target)
                if not torch.isfinite(prediction).all() or not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite render or loss")
                loss.backward()
                if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in (dx, dz, dyaw)):
                    raise FloatingPointError("missing or nonfinite pose gradient")
                before = delta.detach().clone()
                gradient = torch.stack((dx.grad, dz.grad, dyaw.grad), dim=1).detach()
                optimizer.step()
                after = torch.stack((dx, dz, dyaw), dim=1).detach()
                step = after - before
                after_pose = offsets_pose(initial, after).detach()
                physical_step = after_pose - pose.detach()
                physical_step[:, 2] = torch.remainder(physical_step[:, 2] + 180, 360) - 180
                if not torch.isfinite(after_pose).all():
                    raise FloatingPointError("nonfinite updated pose")
                if initial_loss is None:
                    initial_loss = float(loss.detach())
                peak_step = np.maximum(peak_step, step.abs().max(dim=0).values.cpu().numpy())
                gradient_peak = np.maximum(gradient_peak, gradient.abs().max(dim=0).values.cpu().numpy())
                record = {
                    "iteration": iteration, "loss_before_update": float(loss.detach()),
                    "L1_before_update": float(components["l1"].detach()),
                    "DSSIM_before_update": float(components["dssim"].detach()),
                    "pose_error_before_update": pose_error(pose, ctx.gt),
                    "pose_error_after_update": pose_error(after_pose, ctx.gt),
                    "delta_before": before.cpu().tolist(), "delta_after": after.cpu().tolist(),
                    "pose_gradient": gradient.cpu().tolist(), "parameter_step": step.cpu().tolist(),
                    "actual_camera_step_m_m_degree": physical_step.cpu().tolist(),
                }
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                completed_iterations = iteration
        with torch.no_grad():
            final_delta = torch.stack((dx, dz, dyaw), dim=1)
            final_pose = offsets_pose(initial, final_delta)
            final_loss = float(ctx.loss(ctx.render(final_pose), target)[0])
            final_error = pose_error(final_pose, ctx.gt)
        if not np.isfinite(final_loss):
            raise FloatingPointError("nonfinite final loss")
    except (FloatingPointError, RuntimeError) as error:
        state = "failed"
        reason = str(error)
        final_loss = None
        final_error = None
    result = {
        "status": state, "reason": reason, "specification": specification,
        "completed_iterations": completed_iterations, "initial_loss": initial_loss, "final_loss": final_loss,
        "initial_pose_error": initial_error, "final_pose_error": final_error,
        "recovered_gt": recovery(ctx.config, final_error) if final_error is not None else False,
        "max_abs_parameter_step_m_m_degree": peak_step.tolist(),
        "max_abs_pose_gradient": gradient_peak.tolist(), "seconds": time.perf_counter() - started,
    }
    if state == "completed":
        np.savez_compressed(directory / "poses.npz", image_ids=ctx.config["image_ids"], gt=ctx.gt.cpu().numpy(),
                            initial=initial.cpu().numpy(), final=final_pose.cpu().numpy(), delta=final_delta.cpu().numpy())
    save_json(result_path, result)
    print(f"{label}: {state} loss={initial_loss}->{final_loss} recovered_gt={result['recovered_gt']}", flush=True)
    return result


def stage_a(ctx: Context) -> dict:
    path = OUTPUT / "A_self_reference/summary.json"
    if path.exists():
        return read_json(path)
    config = ctx.config
    with torch.no_grad():
        reference_repeat = ctx.render(ctx.gt)
        zero_losses = [float(ctx.loss(reference_repeat[index:index+1], ctx.targets["self"][index:index+1])[0]) for index in range(len(ctx.gt))]
        repeat_difference = float((reference_repeat - ctx.targets["self"]).abs().max())
    result = {
        "status": "completed", "zero_pose_loss_per_camera": zero_losses,
        "zero_pose_loss_within_numeric_tolerance": max(abs(value) for value in zero_losses) <= config["numeric_loss_tolerance"],
        "repeat_render_max_pixel_difference": repeat_difference, "trials": [],
    }
    for seed in config["seeds"]:
        for level, mode in itertools.product(config["a_perturbation_levels"], config["a_modes"]):
            offset = perturbations(len(ctx.gt), seed, level * 0.01 if mode != "yaw" else 0,
                                   float(level) if mode != "translation" else 0)
            result["trials"].append(trial(ctx, f"A_self_reference/seed{seed}_{mode}_{level}", "self", offset, "Adam",
                                          config["baseline_translation_lr"], config["baseline_yaw_lr_degree"], config["a_iterations"]))
        result["trials"].append(trial(ctx, f"A_self_reference/seed{seed}_zero", "self", np.zeros((len(ctx.gt), 3)), "Adam",
                                      config["baseline_translation_lr"], config["baseline_yaw_lr_degree"], config["a_zero_iterations"]))
    result["all_nonzero_trials_recovered"] = all(record["recovered_gt"] for record in result["trials"] if np.any(record["specification"]["perturbation"]))
    ctx.check_frozen()
    save_json(path, result)
    return result


@torch.no_grad()
def sampled_losses(ctx: Context, poses: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    values = []
    for begin in range(0, len(poses), ctx.config["scan_batch"]):
        prediction = ctx.render(poses[begin:begin + ctx.config["scan_batch"]])
        for image in prediction:
            loss = ctx.loss(image[None], target[None])[0]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite sampled loss")
            values.append(float(loss))
    return np.asarray(values)


def plot_landscape(directory: Path, offsets: dict, curves: dict, grid_axis: np.ndarray, grid: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=140)
    for axis, panel in enumerate(axes.flat[:3]):
        coordinates = offsets[axis]
        values = curves[axis]
        best = int(values.argmin())
        panel.plot(coordinates, values, color="#166534")
        panel.axvline(0, color="#334155", linestyle="--", linewidth=0.8, label="GT")
        panel.scatter([coordinates[best]], [values[best]], color="#dc2626", s=20, label="Sampled minimum")
        panel.set_xlabel(AXES[axis] + (" (m)" if axis < 2 else " (degree)"))
        panel.set_ylabel("Render loss")
        panel.grid(alpha=0.2)
        panel.legend(fontsize=8)
    panel = axes[1, 1]
    image = panel.imshow(grid, origin="lower", extent=(grid_axis[0], grid_axis[-1], grid_axis[0], grid_axis[-1]), aspect="equal", cmap="viridis")
    index_z, index_x = np.unravel_index(grid.argmin(), grid.shape)
    panel.scatter([0], [0], color="white", marker="+", label="GT")
    panel.scatter([grid_axis[index_x]], [grid_axis[index_z]], color="#ef4444", s=20, label="Sampled minimum")
    panel.set_xlabel("x offset (m)")
    panel.set_ylabel("z offset (m)")
    panel.legend(fontsize=8)
    figure.colorbar(image, ax=panel, label="Render loss")
    figure.tight_layout()
    figure.savefig(directory / "landscape.png")
    plt.close(figure)


def stage_b(ctx: Context) -> dict:
    path = OUTPUT / "B_rgb_landscape/summary.json"
    if path.exists():
        return read_json(path)
    config = ctx.config
    offsets = {
        0: np.linspace(-0.06, 0.06, 121), 1: np.linspace(-0.06, 0.06, 121),
        2: np.linspace(-6.0, 6.0, 121),
    }
    grid_axis = np.linspace(-0.06, 0.06, 41)
    grid_x, grid_z = np.meshgrid(grid_axis, grid_axis, indexing="xy")
    records = []
    for camera, image_id in enumerate(config["image_ids"]):
        directory = OUTPUT / f"B_rgb_landscape/camera_{image_id}"
        directory.mkdir(parents=True, exist_ok=True)
        gt = ctx.gt[camera]
        target = ctx.targets["rgb"][camera]
        curves = {}
        camera_record = {"image_id": image_id, "gt_pose": gt.cpu().tolist(), "directions": {}}
        for axis in range(3):
            perturbation = torch.zeros((len(offsets[axis]), 3), device=ctx.device)
            perturbation[:, axis] = torch.as_tensor(offsets[axis], device=ctx.device, dtype=gt.dtype)
            poses = offsets_pose(gt[None], perturbation)
            curve = sampled_losses(ctx, poses, target)
            curves[axis] = curve
            zero = len(curve) // 2
            best = int(curve.argmin())
            tolerance = config["numeric_loss_tolerance"]
            camera_record["directions"][AXES[axis]] = {
                "scan_range": offsets[axis][[0, -1]].tolist(),
                "spacing": float(offsets[axis][1] - offsets[axis][0]),
                "GT_loss": float(curve[zero]), "sampled_min_loss": float(curve[best]),
                "sampled_min_offset": float(offsets[axis][best]),
                "sampled_min_pose": poses[best].cpu().tolist(),
                "minimum_at_scan_boundary": bool(best in (0, len(curve) - 1)),
                "GT_local_minimum_at_sampling_resolution": bool(curve[zero] <= min(curve[zero - 1], curve[zero + 1]) + tolerance),
                "GT_global_sampled_minimum_within_numeric_tolerance": bool(curve[zero] <= curve[best] + tolerance),
                "loss_improvement_over_GT": float(curve[zero] - curve[best]),
            }
        perturbation = torch.zeros((grid_x.size, 3), device=ctx.device)
        perturbation[:, 0] = torch.as_tensor(grid_x.reshape(-1), device=ctx.device, dtype=gt.dtype)
        perturbation[:, 1] = torch.as_tensor(grid_z.reshape(-1), device=ctx.device, dtype=gt.dtype)
        poses = offsets_pose(gt[None], perturbation)
        grid = sampled_losses(ctx, poses, target).reshape(grid_x.shape)
        best = np.unravel_index(grid.argmin(), grid.shape)
        center = len(grid_axis) // 2
        center_loss = grid[center, center]
        camera_record["xz_grid"] = {
            "range_m": [-0.06, 0.06], "spacing_m": float(grid_axis[1] - grid_axis[0]),
            "shape": list(grid.shape), "GT_loss": float(center_loss),
            "sampled_min_loss": float(grid[best]),
            "sampled_min_offset_xz_m": [float(grid_axis[best[1]]), float(grid_axis[best[0]])],
            "sampled_min_pose": poses[np.ravel_multi_index(best, grid.shape)].cpu().tolist(),
            "minimum_at_scan_boundary": bool(any(index in (0, len(grid_axis) - 1) for index in best)),
            "GT_local_minimum_at_sampling_resolution": bool(center_loss <= grid[center-1:center+2, center-1:center+2].min() + config["numeric_loss_tolerance"]),
        }
        np.savez_compressed(directory / "samples.npz", x_offset=offsets[0], z_offset=offsets[1], yaw_offset_degree=offsets[2],
                            x_loss=curves[0], z_loss=curves[1], yaw_loss=curves[2], grid_axis_m=grid_axis, xz_loss=grid)
        plot_landscape(directory, offsets, curves, grid_axis, grid)
        save_json(directory / "minima.json", camera_record)
        records.append(camera_record)
        print(f"B camera={image_id} sampled minima: {camera_record['directions']}", flush=True)
    result = {"status": "completed", "cameras": records,
              "scope": "sampled 1D/2D minima with other DoFs fixed; not a claim of a continuous global optimum"}
    ctx.check_frozen()
    save_json(path, result)
    return result


def projected_metadata(ctx: Context, pose: torch.Tensor) -> dict:
    """Visibility/culling/tile/order signatures from the actual gsplat backend."""
    import gsplat
    with torch.no_grad():
        tensors = ctx.tensors
        view = pose_to_viewmat(pose)
        intrinsics = scaled_intrinsics(ctx.config["width"], ctx.config["height"], pose.dtype, pose.device)
        image, _, metadata = gsplat.rasterization(
            tensors["means"], tensors["quats"], tensors["scales"], tensors["opacities"], tensors["colors"],
            view, intrinsics, ctx.config["width"], ctx.config["height"], packed=False,
            sh_degree=0 if tensors["colors"].ndim == 3 else None,
            backgrounds=torch.full((1, 3), ctx.config["background"], device=pose.device, dtype=pose.dtype),
        )
        radii = metadata["radii"]
        visible = radii > 0
        signature = {"visible_count": int(visible.sum()), "visible_mask_sha256": tensor_hash({"visible": visible})}
        for name in ("radii", "flatten_ids", "isect_offsets"):
            value = metadata.get(name)
            if torch.is_tensor(value):
                signature[name + "_sha256"] = tensor_hash({name: value})
        isect_ids = metadata.get("isect_ids")
        if torch.is_tensor(isect_ids):
            # gsplat packs continuous float-depth bits in the lower 32 bits.
            # Only camera/tile bits and sorted Gaussian IDs indicate changes
            # in discrete tile membership/order, rather than depth variation.
            signature["camera_tile_ids_sha256"] = tensor_hash({"tiles": isect_ids >> 32})
        depths = metadata.get("depths")
        if depths is not None:
            indices = torch.nonzero(visible.reshape(-1), as_tuple=True)[0]
            order = indices[torch.argsort(depths.reshape(-1)[indices])]
            signature["visible_depth_order_sha256"] = tensor_hash({"order": order})
        return {"signature": signature, "image": image}


def stage_c(ctx: Context) -> dict:
    path = OUTPUT / "C_gradient_epsilon/summary.json"
    if path.exists():
        return read_json(path)
    records = []
    unit_offsets = perturbations(len(ctx.gt), 0, 0.03, 3.0)
    for target_name in ("self", "rgb"):
        for location in ("GT", "joint_3cm_3degree_seed0"):
            bases = ctx.gt if location == "GT" else offsets_pose(ctx.gt, torch.as_tensor(unit_offsets, device=ctx.device, dtype=ctx.gt.dtype))
            for camera, image_id in enumerate(ctx.config["image_ids"]):
                base = bases[camera:camera+1].detach()
                target = ctx.targets[target_name][camera:camera+1]
                delta = nn.Parameter(torch.zeros((1, 3), device=ctx.device))
                prediction = ctx.render(offsets_pose(base, delta))
                loss = ctx.loss(prediction, target)[0]
                loss.backward()
                if delta.grad is None or not torch.isfinite(delta.grad).all():
                    raise AssertionError("C detected missing or nonfinite camera gradients")
                auto = delta.grad.detach()[0].cpu().numpy()
                with torch.no_grad():
                    baseline = projected_metadata(ctx, base)
                    wrapper_error = float((baseline["image"] - prediction.detach()).abs().max())
                    if wrapper_error > ctx.config["numeric_loss_tolerance"]:
                        raise AssertionError("Instrumented renderer differs from shared renderer")
                    loss_repeat = [float(ctx.loss(ctx.render(base), target)[0]) for _ in range(3)]
                for axis in range(3):
                    epsilons = ctx.config["translation_epsilons_m" if axis < 2 else "yaw_epsilons_degree"]
                    for epsilon in epsilons:
                        estimates = []
                        details = []
                        for _ in range(ctx.config["finite_difference_repeats"]):
                            offset = torch.zeros_like(base)
                            offset[0, axis] = epsilon
                            plus_pose = offsets_pose(base, offset)
                            minus_pose = offsets_pose(base, -offset)
                            plus = projected_metadata(ctx, plus_pose)
                            minus = projected_metadata(ctx, minus_pose)
                            with torch.no_grad():
                                lp = float(ctx.loss(plus["image"], target)[0])
                                lm = float(ctx.loss(minus["image"], target)[0])
                            estimate = (lp - lm) / (2 * epsilon)
                            effective_span = float(plus_pose[0, axis] - minus_pose[0, axis])
                            if axis == 2:
                                effective_span = (effective_span + 180) % 360 - 180
                            changed = [name for name, value in baseline["signature"].items()
                                       if plus["signature"].get(name) != value or minus["signature"].get(name) != value]
                            estimates.append(estimate)
                            details.append({
                                "L_plus": lp, "L_minus": lm, "effective_pose_span": effective_span,
                                "zero_effective_span": effective_span == 0,
                                "finite_difference_using_effective_span": (lp-lm)/effective_span if effective_span != 0 else None,
                                "changed_discrete_metadata": changed,
                                "visible_counts": [baseline["signature"]["visible_count"], plus["signature"]["visible_count"], minus["signature"]["visible_count"]],
                            })
                        mean_fd = float(np.mean(estimates))
                        record = {
                            "target": target_name, "pose_location": location, "image_id": image_id,
                            "axis": AXES[axis], "epsilon": epsilon,
                            "autograd": float(auto[axis]), "finite_difference_mean": mean_fd,
                            "finite_difference_std": float(np.std(estimates)),
                            "relative_error": abs(float(auto[axis])-mean_fd)/max(abs(mean_fd), 1e-8),
                            "absolute_error": abs(float(auto[axis])-mean_fd),
                            "sign_agreement": bool(np.sign(auto[axis]) == np.sign(mean_fd)),
                            "repeat_same_pose_loss_range": max(loss_repeat)-min(loss_repeat),
                            "self_GT_L1_subgradient_point": target_name == "self" and location == "GT",
                            "samples": details,
                        }
                        records.append(record)
    groups = []
    for target, location, axis in itertools.product(("self", "rgb"), ("GT", "joint_3cm_3degree_seed0"), AXES):
        sequence = []
        subset = [row for row in records if row["target"] == target and row["pose_location"] == location and row["axis"] == axis]
        for epsilon in sorted({row["epsilon"] for row in subset}, reverse=True):
            values = [row for row in subset if row["epsilon"] == epsilon]
            sequence.append({
                "epsilon": epsilon, "mean_relative_error": float(np.mean([row["relative_error"] for row in values])),
                "max_relative_error": max(row["relative_error"] for row in values),
                "mean_absolute_error": float(np.mean([row["absolute_error"] for row in values])),
                "sign_agreement_count": sum(row["sign_agreement"] for row in values),
                "zero_effective_span_count": sum(any(sample["zero_effective_span"] for sample in row["samples"]) for row in values),
                "discrete_change_count": sum(any(sample["changed_discrete_metadata"] for sample in row["samples"]) for row in values),
            })
        subgradient_point = target == "self" and location == "GT"
        eligible = [entry for entry in sequence if entry["zero_effective_span_count"] == 0]
        improves_toward_smallest = (len(eligible) >= 3 and all(
            eligible[index]["mean_relative_error"] <= eligible[index-1]["mean_relative_error"]
            for index in range(len(eligible)-2, len(eligible))))
        groups.append({
            "target": target, "pose_location": location, "axis": axis, "epsilon_sequence": sequence,
            "verdict": "L1 subgradient at exact reference; assess absolute stationarity separately" if subgradient_point else (
                "errors decreased over final 3 resolvable epsilons; inspect all cameras and metadata" if improves_toward_smallest
                else "no consistent convergence over final resolvable epsilons; numerical/visibility sensitivity unresolved"),
            "passed": None,
        })
    result = {"status": "completed", "records": records, "groups": groups,
              "policy": "No pass verdict from a single best epsilon. Integer tile/depth-order changes are diagnostic indicators, not proof of their causal contribution."}
    ctx.check_frozen()
    save_json(path, result)
    plot_gradients(result)
    print("C completed: full epsilon curves saved; no cherry-picked epsilon pass.", flush=True)
    return result


def plot_gradients(result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for target, location in itertools.product(("self", "rgb"), ("GT", "joint_3cm_3degree_seed0")):
        figure, panels = plt.subplots(1, 3, figsize=(13, 4), dpi=140)
        for axis, panel in zip(AXES, panels):
            rows = [row for row in result["records"] if row["target"] == target and row["pose_location"] == location and row["axis"] == axis]
            for image_id in sorted({row["image_id"] for row in rows}):
                camera = sorted([row for row in rows if row["image_id"] == image_id], key=lambda row: row["epsilon"])
                panel.plot([row["epsilon"] for row in camera], [max(row["relative_error"], 1e-10) for row in camera], marker=".", label=str(image_id))
            panel.set_xscale("log")
            panel.set_yscale("log")
            panel.set_xlabel("epsilon (m)" if axis != "yaw_degree" else "epsilon (degree)")
            panel.set_ylabel("Relative gradient error")
            panel.set_title(axis)
            panel.grid(alpha=0.2)
            panel.legend(fontsize=7)
        figure.tight_layout()
        figure.savefig(OUTPUT / f"C_gradient_epsilon/{target}_{location}.png")
        plt.close(figure)


def aggregate_trials(records: list[dict]) -> dict:
    completed = [record for record in records if record["status"] == "completed"]
    result = {"trials": len(records), "completed": len(completed),
              "recovered_gt_count": sum(record["recovered_gt"] for record in completed)}
    if not completed:
        result["statistics"] = None
        return result
    def statistics(values) -> dict:
        values = np.asarray(values, dtype=float)
        return {"mean": float(values.mean()), "std_across_seeds": float(values.std(ddof=1)) if len(values) > 1 else None}

    result["statistics"] = {
        "final_loss": statistics([record["final_loss"] for record in completed]),
        "initial_loss": statistics([record["initial_loss"] for record in completed]),
        **{name: statistics([record["final_pose_error"][name] for record in completed]) for name in (
            "translation_rmse_m", "translation_mae_m", "yaw_rmse_degree", "yaw_mae_degree")},
        "max_abs_actual_delta_parameter_step": {
            axis: statistics([record["max_abs_parameter_step_m_m_degree"][index] for record in completed])
            for index, axis in enumerate(AXES)
        },
    }
    result["all_finite"] = len(completed) == len(records)
    return result


def stage_d(ctx: Context) -> dict:
    path = OUTPUT / "D_optimizer_search/summary.json"
    if path.exists():
        return read_json(path)
    for prerequisite in ("A_self_reference", "B_rgb_landscape", "C_gradient_epsilon"):
        status = read_json(OUTPUT / prerequisite / "summary.json")["status"]
        if status != "completed":
            raise RuntimeError(f"D cannot run before {prerequisite} is completed")
    config = ctx.config
    targets = {}
    for target in ("self", "rgb"):
        by_optimizer = {}
        for optimizer in config["d_optimizers"]:
            candidates = []
            def evaluate_candidate(translation_lr: float, yaw_lr: float, phase: str) -> dict:
                records = []
                for seed in config["seeds"]:
                    set_seed(seed)
                    records.append(trial(
                        ctx, f"D_optimizer_search/{target}/{optimizer}/{phase}_t{translation_lr:.0e}_y{yaw_lr:.0e}/seed{seed}",
                        target, perturbations(len(ctx.gt), seed, 0.03, 3.0), optimizer,
                        translation_lr, yaw_lr, config["d_iterations"],
                    ))
                candidate = {"translation_lr_m": translation_lr, "yaw_lr_degree": yaw_lr,
                             "phase": phase, "aggregate": aggregate_trials(records), "per_seed": records}
                candidates.append(candidate)
                return candidate

            def choose(records: list[dict]) -> dict | None:
                eligible = [record for record in records if record["aggregate"].get("all_finite")]
                if not eligible:
                    return None
                return min(eligible, key=lambda record: record["aggregate"]["statistics"]["final_loss"]["mean"])

            translation_candidates = [evaluate_candidate(float(rate), config["baseline_yaw_lr_degree"], "translation")
                                      for rate in config["d_translation_rates"]]
            best_translation = choose(translation_candidates)
            if best_translation is None:
                by_optimizer[optimizer] = {"status": "failed", "reason": "No fully finite translation LR candidate", "candidates": candidates}
                continue
            yaw_candidates = [evaluate_candidate(best_translation["translation_lr_m"], float(rate), "yaw")
                              for rate in config["d_yaw_rates_degree"]]
            selected = choose(yaw_candidates + translation_candidates)
            if selected is None:
                by_optimizer[optimizer] = {"status": "failed", "reason": "No fully finite LR candidate", "candidates": candidates}
                continue
            boundary = {
                "translation": selected["translation_lr_m"] in (min(config["d_translation_rates"]), max(config["d_translation_rates"])),
                "yaw": selected["yaw_lr_degree"] in (min(config["d_yaw_rates_degree"]), max(config["d_yaw_rates_degree"])),
            }
            by_optimizer[optimizer] = {"status": "completed", "candidates": candidates, "selected": selected,
                                       "selected_at_search_boundary": boundary}
            save_json(OUTPUT / f"D_optimizer_search/{target}/{optimizer}/selection.json", by_optimizer[optimizer])
        eligible = [name for name, value in by_optimizer.items() if value["status"] == "completed"]
        if not eligible:
            targets[target] = {"status": "failed", "optimizers": by_optimizer, "best_tested": None}
            continue
        best_optimizer = min(eligible, key=lambda name: by_optimizer[name]["selected"]["aggregate"]["statistics"]["final_loss"]["mean"])
        selected = by_optimizer[best_optimizer]["selected"]
        validation = []
        for seed in config["seeds"]:
            validation.append(trial(
                ctx, f"D_optimizer_search/{target}/best_tested_validation/seed{seed}", target,
                perturbations(len(ctx.gt), seed, 0.03, 3.0), best_optimizer,
                selected["translation_lr_m"], selected["yaw_lr_degree"], config["d_iterations"],
            ))
        target_result = {
            "status": "completed", "optimizers": by_optimizer,
            "best_tested": {"optimizer": best_optimizer, "translation_lr_m": selected["translation_lr_m"],
                            "yaw_lr_degree": selected["yaw_lr_degree"], "aggregate": aggregate_trials(validation)},
            "same_seed_repeat_reproducibility": {
                "loss_difference_per_seed": [abs(left["final_loss"] - right["final_loss"])
                                             if right["status"] == "completed" else None
                                             for left, right in zip(selected["per_seed"], validation)],
            },
        }
        if target == "self":
            generalization_records = []
            for seed, level, mode in itertools.product(config["seeds"], config["a_perturbation_levels"], config["a_modes"]):
                offset = perturbations(len(ctx.gt), seed, level*0.01 if mode != "yaw" else 0, float(level) if mode != "translation" else 0)
                generalization_records.append(trial(
                    ctx, f"D_optimizer_search/self/best_tested_recovery/seed{seed}_{mode}_{level}", "self", offset,
                    best_optimizer, selected["translation_lr_m"], selected["yaw_lr_degree"], config["d_recovery_iterations"],
                ))
            # Keep the explicit seed/level/mode ordering, including failed runs.
            grouping = {}
            for specification, record in zip(itertools.product(config["seeds"], config["a_perturbation_levels"], config["a_modes"]), generalization_records):
                seed, level, mode = specification
                grouping.setdefault(f"{mode}_{level}", []).append(record)
            target_result["recovery_by_level_mode"] = {name: aggregate_trials(records) for name, records in grouping.items()}
            target_result["all_recovery_trials_passed"] = all(record["recovered_gt"] for record in generalization_records)
        targets[target] = target_result
    result = {"status": "completed" if all(value["status"] == "completed" for value in targets.values()) else "failed",
              "targets": targets, "selection_criterion": config["d_selection"],
              "limitations": "Coordinate LR search is not an exhaustive joint grid or a global optimum claim. Seeds are repeated diagnostic perturbations, not held-out generalization data. Search-boundary winners require caution."}
    ctx.check_frozen()
    save_json(path, result)
    return result


def summarize(a: dict, b: dict, c: dict, d: dict, config: dict) -> dict:
    rgb_offsets = {
        name: sum(abs(camera["directions"][name]["sampled_min_offset"]) > 1e-10
                  and camera["directions"][name]["loss_improvement_over_GT"] > config["numeric_loss_tolerance"]
                  for camera in b["cameras"])
        for name in AXES
    }
    gradient_checks = []
    for target, location, axis in itertools.product(("self", "rgb"), ("GT", "joint_3cm_3degree_seed0"), AXES):
        if target == "self" and location == "GT":
            continue
        rows = [row for row in c["records"] if row["target"] == target and row["pose_location"] == location and row["axis"] == axis]
        epsilons = sorted({row["epsilon"] for row in rows}, reverse=True)
        agreements = []
        for epsilon in epsilons:
            values = [row for row in rows if row["epsilon"] == epsilon]
            agreements.append(all(
                not any(sample["zero_effective_span"] for sample in row["samples"])
                and (row["absolute_error"] <= 1e-5 or (row["relative_error"] <= 0.1 and row["sign_agreement"]))
                for row in values))
        consecutive = any(all(agreements[index:index+3]) for index in range(len(agreements)-2))
        gradient_checks.append({"target": target, "pose_location": location, "axis": axis,
                                "three_adjacent_epsilons_agree": consecutive, "agreement_by_epsilon": dict(zip(map(str, epsilons), agreements))})
    gradient_demonstrated = all(record["three_adjacent_epsilons_agree"] for record in gradient_checks)
    self_recovered = d["targets"].get("self", {}).get("all_recovery_trials_passed", False)
    boundary = any(any(value.get("selected_at_search_boundary", {}).values())
                   for target in d["targets"].values() for value in target.get("optimizers", {}).values()
                   if value.get("status") == "completed")
    prerequisites = bool(a["zero_pose_loss_within_numeric_tolerance"] and self_recovered and gradient_demonstrated and not boundary)
    summary = {
        "diagnostic": "E2.1", "status": "completed_diagnostics_with_explicit_unresolved_checks",
        "camera_ids": config["image_ids"], "seeds": config["seeds"],
        "self_reference": {
            "zero_pose_numeric_loss_check": a["zero_pose_loss_within_numeric_tolerance"],
            "zero_pose_loss_per_camera": a["zero_pose_loss_per_camera"],
            "baseline_all_perturbations_recovered": a["all_nonzero_trials_recovered"],
            "best_tested_all_perturbations_recovered": d["targets"].get("self", {}).get("all_recovery_trials_passed"),
        },
        "rgb_sampled_minimum_offset_camera_counts": rgb_offsets,
        "rgb_minimum_details": b["cameras"],
        "gradient_epsilon_groups": c["groups"],
        "multi_epsilon_agreement": {
            "criterion": "All 5 cameras, 3 adjacent epsilons: absolute_error<=1e-5 OR (relative_error<=10% and same sign); no quantized-zero span",
            "groups": gradient_checks, "demonstrated": gradient_demonstrated,
            "interpretation": "A declared diagnostic criterion; empirical agreement does not prove all renderer derivatives correct.",
        },
        "best_tested_configurations": {name: value.get("best_tested") for name, value in d["targets"].items()},
        "evidence": {
            "optimizer_gradient_step_problem": {
                "support": "Inspect A failure/success, C epsilon sequences, and D measured updates; no LR-to-angle equivalence is assumed.",
                "counterevidence": "Successful self-reference recovery with a tested optimizer would argue against a complete gradient disconnection; it does not certify exact gradient magnitudes.",
            },
            "fixed_gaussian_RGB_target_bias": {
                "support": "Measured lower RGB losses away from GT are directional evidence at the recorded scan spacing.",
                "counterevidence": "Scan axes with GT minima or self-reference failures alone do not establish RGB target bias.",
            },
            "DOF_convergence_imbalance": {
                "support": "Compare actual translation/yaw updates, normalized residual errors, and optimizer-specific LR sweeps.",
                "counterevidence": "An optimizer whose tested settings recover both DoFs consistently would weaken this as a remaining bottleneck.",
            },
        },
        "ready_for_followup_pose_method_experiments": prerequisites,
        "readiness_checks": {"GT_self_loss_numeric_minimum": a["zero_pose_loss_within_numeric_tolerance"],
                             "best_tested_self_recovery_all_cases": self_recovered,
                             "multi_epsilon_agreement_demonstrated": gradient_demonstrated,
                             "no_LR_search_boundary_winner": not boundary},
        "readiness_reason": "Proceed-readiness requires the declared checks, not just decreasing RGB loss. This diagnostic stops here regardless of readiness.",
        "Deep_Lie_started": False,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true", help="Validate existing inputs and write the plan without CUDA.")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (OUTPUT / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another E2.1 process already holds the output lock")
        config = prepare()
        if args.prepare_only:
            return 0
        status_path = OUTPUT / "execution_status.json"
        if (OUTPUT / "summary.json").exists():
            print(json.dumps(read_json(OUTPUT / "summary.json"), indent=2), flush=True)
            return 0
        stage = "CUDA initialization"
        try:
            set_seed(0)
            ctx = Context(config)
            products = []
            for name, function in (("A", stage_a), ("B", stage_b), ("C", stage_c), ("D", stage_d)):
                stage = name
                save_json(status_path, {"status": "running", "stage": stage, "experiments_completed": ["A", "B", "C", "D"][:len(products)]})
                products.append(function(ctx))
                print(f"Stage {name}: {products[-1]['status']}", flush=True)
                if products[-1]["status"] != "completed":
                    raise RuntimeError(f"Stage {name} incomplete; subsequent stages will not run")
            ctx.check_frozen()
            summary = summarize(*products, config)
            save_json(OUTPUT / "summary.json", summary)
            save_json(status_path, {"status": "completed", "frozen_checkpoint_unchanged": True,
                                    "results": str(OUTPUT / "summary.json"), "Deep_Lie_started": False})
            print(json.dumps(summary, indent=2), flush=True)
        except Exception as error:
            save_json(status_path, {"status": "failed_or_blocked", "stage": stage,
                                    "error": type(error).__name__ + ": " + str(error), "Deep_Lie_started": False})
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
