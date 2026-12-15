#!/usr/bin/env python3
"""Independent E3_protocol_v1 evaluation harness.

This script never writes to historical E2/E3/E4 artifacts.  It separates:
  A: estimated pose from test RGB + controlled noisy initialization;
  B: rendering with the estimated pose, with optional explicitly-labelled
     test-time RGB refinement;
  C: oracle-camera rendering using test GT poses for diagnosis only.

The default ``--smoke`` path performs dependency-free static checks.  Full
runtime evaluation lazily imports torch and the project renderer.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def wrap_angle_deg(value):
    return (value + 180.0) % 360.0 - 180.0


def config_paths(config: dict[str, Any]) -> dict[str, Path]:
    return {name: resolve(config[name]) for name in (
        "dataset_root", "core_protocol", "checkpoint", "interface", "direct_checkpoint"
    )}


def static_preflight(config_path: Path, output: Path | None = None) -> dict[str, Any]:
    config = read_json(config_path)
    paths = config_paths(config)
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    expected_name = "E3_protocol_v1"
    check("protocol_name", config.get("protocol_version") == expected_name,
          f"protocol_version={config.get('protocol_version')!r}")
    output_dir = resolve(config["output_dir"])
    check("independent_output", expected_name in output_dir.name and output_dir != ROOT / "outputs/LiePoseGS/step13",
          str(output_dir))

    for name, path in paths.items():
        check(f"path_exists:{name}", path.exists(), str(path))

    split_path = paths["dataset_root"] / "split.json"
    core_protocol_path = paths["core_protocol"]
    if split_path.exists() and core_protocol_path.exists():
        split = read_json(split_path)
        core = read_json(core_protocol_path)
        train = set(map(int, core["train_ids"]))
        val = set(map(int, core["val_ids"]))
        test = set(map(int, core["test_ids"]))
        check("core_split_disjoint", not (train & val or train & test or val & test),
              f"train={len(train)}, val={len(val)}, test={len(test)}")
        check("core_train_is_dataset_train", train <= set(map(int, split["train"])),
              "all E3 train ids are in dev500 train split")
        check("test_not_in_core_train", not (test & train), "test ids excluded from train")
        check("test_not_in_core_val", not (test & val), "test ids excluded from validation")
        check("expected_counts", (len(train), len(val), len(test)) == tuple(config["expected_counts"]),
              f"actual={(len(train), len(val), len(test))}")
    else:
        check("core_split_disjoint", False, "split.json or core_protocol.json unavailable")

    source_text = (ROOT / "scripts/evaluate_e3_protocol_v1.py").read_text()
    optimize_block = source_text.split("def optimize_code_poses", 1)[-1].split("def render_metrics", 1)[0]
    source_checks = {
        "uses_estimated_pose_render": "estimated_camera" in source_text,
        "has_oracle_mode": '"oracle_camera"' in source_text,
        "no_historical_output_target": "outputs/LiePoseGS/step13" not in str(output_dir),
        "pose_objective_has_no_gt_argument": "gt_poses" not in optimize_block,
        "pose_objective_has_no_render_loss": "render_gaussians" not in optimize_block and "render_loss" not in optimize_block,
        "camera_contract_128x128": config.get("width") == 128 and config.get("height") == 128,
        "test_time_refinement_disabled": config.get("test_time_refinement") is False,
    }
    for name, passed in source_checks.items():
        check(name, passed, "independent protocol source contract")

    protected = {}
    for name, path in {
        "core_protocol": core_protocol_path,
        "step13_config": ROOT / "configs/step13_lieposegs.json",
        "step12_interface": paths["interface"],
        "e3_checkpoint": paths["checkpoint"],
        "historical_core_summary": ROOT / "outputs/LiePoseGS/step13/core_v1/summary.json",
        "historical_final_summary": ROOT / "outputs/LiePoseGS/step13/final_evaluation/summary.json",
        "historical_e4_summary": ROOT / "outputs/E4_LIEPOSE_GS/trajectory_v1/summary.json",
        "historical_e2_metrics": ROOT / "outputs/E2_PO_3DGS/metrics.json",
        "historical_pilot_table": ROOT / "results/main_pilot_table_trajectory_v1.csv",
    }.items():
        if path.exists():
            protected[str(path.relative_to(ROOT))] = sha256(path)
    check("protected_artifact_fingerprints", bool(protected), f"fingerprinted={len(protected)}")

    static_passed = all(item["passed"] for item in checks)
    result = {
        "protocol_version": config.get("protocol_version"),
        "status": "static_passed" if static_passed else "static_failed",
        "checks": checks,
        "protected_sha256": protected,
        "runtime_dependency": {"torch": "not_checked_in_static_mode", "gsplat": "not_checked_in_static_mode"},
        "manual_checks_required": [
            "Run in the project environment with torch, gsplat, and lpips installed.",
            "Confirm CUDA renderer backend and physical GPU match the checkpoint provenance.",
            "Inspect runtime audit fields showing test GT appears only in controlled initialization and final metrics.",
        ],
    }
    if output is not None:
        write_json(output / "static_preflight.json", result)
    return result


@dataclass
class RuntimeContext:
    torch: Any
    dataset: Any
    constraints: Any
    model: Any
    config: dict[str, Any]
    device: Any
    perceptual: Any


def load_runtime(config: dict[str, Any], device_name: str, renderer_backend_override: str | None = None, compute_lpips_override: bool | None = None) -> RuntimeContext:
    import torch
    from src.data.mp3d_dataset import MP3DDataset
    from src.gs.gaussian_model import GaussianModel
    from src.gs.lie_constraints import FrozenPoseConstraints

    torch_device = torch.device(device_name)
    if torch_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(torch_device)
    paths = config_paths(config)
    dataset = MP3DDataset(paths["dataset_root"])
    constraints = FrozenPoseConstraints(paths["interface"], paths["direct_checkpoint"], torch_device)
    checkpoint = torch.load(paths["checkpoint"], map_location=torch_device, weights_only=False)
    model = GaussianModel.from_checkpoint(checkpoint, torch_device).eval()
    model_config = checkpoint.get("config", {})
    merged = dict(config)
    if renderer_backend_override is not None:
        merged["renderer_backend"] = renderer_backend_override
    if compute_lpips_override is not None:
        merged["compute_lpips"] = compute_lpips_override
    for key in ("width", "height", "background", "lambda_dssim", "num_gaussians"):
        if key in model_config:
            merged[key] = model_config[key]
    perceptual = None
    if merged.get("compute_lpips", True):
        import lpips
        perceptual = lpips.LPIPS(net=config.get("lpips_net", "vgg"), version="0.1", verbose=False)
        perceptual = perceptual.to(torch_device).eval().requires_grad_(False)
    return RuntimeContext(torch, dataset, constraints, model, merged, torch_device, perceptual)


def load_images(ctx: RuntimeContext, image_ids: list[int]):
    import numpy as np
    from scripts.train_3dgs import load_target_images, load_poses
    poses = load_poses(ctx.dataset, image_ids, ctx.device)
    images = load_target_images(ctx.dataset, image_ids, int(ctx.config["width"]), int(ctx.config["height"]), ctx.device)
    return poses, images


def make_noisy(poses, seed: int, translation: float, yaw: float, torch):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.zeros_like(poses, device="cpu")
    noise[:, :2] = torch.randn((len(poses), 2), generator=generator) * translation
    noise[:, 2] = torch.randn((len(poses),), generator=generator) * yaw
    return poses + noise.to(device=poses.device, dtype=poses.dtype)


def pose_metrics(estimated, gt, torch) -> dict[str, float]:
    translation = torch.linalg.vector_norm(estimated[:, :2] - gt[:, :2], dim=-1)
    yaw = torch.remainder(estimated[:, 2] - gt[:, 2] + 180.0, 360.0) - 180.0
    return {
        "translation_rmse_m": float(torch.sqrt(torch.mean(translation.square())).detach().cpu()),
        "rotation_geodesic_rmse_degree": float(torch.sqrt(torch.mean(yaw.square())).detach().cpu()),
        "translation_mae_m": float(torch.mean(translation).detach().cpu()),
        "rotation_geodesic_mae_degree": float(torch.mean(yaw.abs()).detach().cpu()),
        "coordinate_convention": "planar legacy [x,z,yaw_degree]; rotation geodesic equals wrapped planar yaw angle",
    }


def optimize_code_poses(ctx: RuntimeContext, images, initial, noise, seed: int, config: dict[str, Any]):
    torch = ctx.torch
    pose_optimizer = torch.optim.Adam([torch.nn.Parameter(initial.detach().clone())], lr=float(config["pose_lr"]))
    parameter = pose_optimizer.param_groups[0]["params"][0]
    location, view, _ = ctx.constraints.encode_images(images)
    logs = []
    started = time.perf_counter()
    for step in range(1, int(config["pose_iterations"]) + 1):
        pose_optimizer.zero_grad(set_to_none=True)
        code = ctx.constraints.code_loss(parameter, location, view)
        prior = ctx.constraints.prior_loss(parameter, initial, noise["translation"], noise["yaw"])
        total = float(config["code_weight"]) * code + float(config["lambda_prior"]) * prior
        if not torch.isfinite(total):
            raise FloatingPointError(f"nonfinite pose objective at step {step}")
        total.backward()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"invalid pose gradient at step {step}")
        pose_optimizer.step()
        with torch.no_grad():
            parameter[:, 2].remainder_(360.0)
        if step == 1 or step == int(config["pose_iterations"]) or step % max(1, int(config["log_every"])) == 0:
            logs.append({"step": step, "code_loss": float(code.detach()), "prior_loss": float(prior.detach()), "total_loss": float(total.detach())})
    return parameter.detach(), {"logs": logs, "seconds": time.perf_counter() - started, "target_code_source": "test_rgb_pose_encoder", "gt_pose_used_in_objective": False}


def render_metrics(ctx: RuntimeContext, poses, targets, mode: str, image_ids: list[int], output_examples: Path | None = None):
    import numpy as np
    from src.gs.losses import psnr, ssim
    from src.gs.renderer import render_gaussians
    rows = []
    started = time.perf_counter()
    with ctx.torch.no_grad():
        for index, image_id in enumerate(image_ids):
            prediction = render_gaussians(
                ctx.model.render_tensors(), poses[index:index + 1], int(ctx.config["width"]), int(ctx.config["height"]),
                backend=ctx.config["renderer_backend"], background=float(ctx.config["background"]),
            ).clamp(0, 1)
            row = {"image_id": int(image_id), "mode": mode,
                   "PSNR": float(psnr(prediction, targets[index:index + 1])),
                   "SSIM": float(ssim(prediction, targets[index:index + 1]))}
            if ctx.perceptual is not None:
                row["LPIPS"] = float(ctx.perceptual(
                    prediction.permute(0, 3, 1, 2), targets[index:index + 1].permute(0, 3, 1, 2), normalize=True
                ).mean())
            else:
                row["LPIPS"] = None
            if output_examples is not None and index < 4:
                from PIL import Image
                output_examples.mkdir(parents=True, exist_ok=True)
                Image.fromarray((prediction[0].cpu().numpy() * 255).round().astype(np.uint8)).save(output_examples / f"{image_id:05d}_render.png")
                Image.fromarray((targets[index].cpu().numpy() * 255).round().astype(np.uint8)).save(output_examples / f"{image_id:05d}_gt.png")
            rows.append(row)
    keys = ["PSNR", "SSIM"] + (["LPIPS"] if ctx.perceptual is not None else [])
    mean = {key: float(np.mean([row[key] for row in rows])) for key in keys} if rows else {}
    return {"mode": mode, "mean": mean, "per_image": rows, "seconds": time.perf_counter() - started}


def run_runtime(config: dict[str, Any], output: Path, mode: str, device_name: str, test_limit: int | None,
                noise_translation: float | None, noise_yaw: float | None, seed: int,
                renderer_backend_override: str | None = None, compute_lpips_override: bool | None = None,
                pose_iterations_override: int | None = None) -> dict[str, Any]:
    runtime_config = dict(config)
    if pose_iterations_override is not None:
        runtime_config["pose_iterations"] = int(pose_iterations_override)
    ctx = load_runtime(runtime_config, device_name, renderer_backend_override, compute_lpips_override)
    paths = config_paths(config)
    split = read_json(paths["dataset_root"] / "split.json")
    test_ids = [int(x) for x in split["test"]]
    if test_limit is not None:
        test_ids = test_ids[:test_limit]
    gt_poses, test_images = load_images(ctx, test_ids)
    noise = {"translation": float(noise_translation if noise_translation is not None else config["noise_translation"]),
             "yaw": float(noise_yaw if noise_yaw is not None else config["noise_yaw"])}
    torch = ctx.torch
    if torch.cuda.is_available() and ctx.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(ctx.device)
    started = time.perf_counter()
    failures = []

    if mode == "oracle_camera":
        estimated = gt_poses.detach().clone()
        pose_audit = {"gt_pose_used_in_objective": False, "gt_pose_used_as_camera": True,
                      "initialization": "test_gt_pose_directly_for_oracle_camera_diagnostic"}
        pose_estimation = None
    else:
        initial = make_noisy(gt_poses, seed, noise["translation"], noise["yaw"], torch)
        try:
            estimated, pose_estimation = optimize_code_poses(ctx, test_images, initial, noise, seed, runtime_config)
        except Exception as exc:
            for image_id in test_ids:
                failures.append({"image_id": int(image_id), "stage": "pose_estimation", "reason": type(exc).__name__ + ": " + str(exc)})
            estimated = initial
            pose_estimation = {"error": type(exc).__name__ + ": " + str(exc), "gt_pose_used_in_objective": False}
        pose_audit = {"gt_pose_used_in_objective": False, "gt_pose_used_for_initialization": True,
                      "initialization": "controlled_noisy_test_gt",
                      "test_rgb_used_for": "frozen_pose_encoder_code_target",
                      "test_rgb_used_for_pose_estimation": True}

    pose_error = pose_metrics(estimated, gt_poses, torch)
    render_mode = "not_run" if mode == "estimated_pose" else mode
    if mode == "estimated_pose":
        rendering = {"mode": "not_run", "mean": {}, "per_image": [],
                     "note": "Mode A reports pose estimation only; run estimated_camera for Mode B."}
    else:
        try:
            rendering = render_metrics(ctx, estimated, test_images, render_mode, test_ids, output / "renders" if config.get("save_examples") else None)
        except Exception as exc:
            rendering = {"mode": render_mode, "mean": {}, "per_image": [], "error": type(exc).__name__ + ": " + str(exc)}
            failures.extend({"image_id": int(image_id), "stage": "render", "reason": rendering["error"]} for image_id in test_ids)

    runtime_seconds = time.perf_counter() - started
    peak = None
    if torch.cuda.is_available() and ctx.device.type == "cuda":
        peak = int(torch.cuda.max_memory_allocated(ctx.device))
    result = {
        "protocol_version": config["protocol_version"],
        "mode": mode,
        "render_mode": render_mode,
        "status": "completed" if not failures else "completed_with_failures",
        "checkpoint": str(paths["checkpoint"]),
        "test_image_ids": test_ids,
        "seed": int(seed),
        "noise": noise,
        "pose_metrics": pose_error,
        "pose_estimation": pose_estimation,
        "render_metrics": rendering,
        "failure_count": len(failures),
        "failures": failures,
        "runtime_seconds": runtime_seconds,
        "peak_cuda_memory_bytes": peak,
        "audit": {
            **pose_audit,
            "test_gt_used_for_checkpoint_selection": False,
            "test_target_pixels_used_for_pose_optimization": False,
            "test_rgb_render_loss_used_for_pose_optimization": False,
            "test_target_pixels_used_for_render_metric": True,
            "oracle_camera": mode == "oracle_camera",
            "pose_coordinate_convention": "[x,z,yaw_degree], camera-to-world legacy matrix, planar 3DoF",
            "test_time_refinement": False,
        },
    }
    noise_tag = f"t{noise['translation']:g}_y{noise['yaw']:g}"
    write_json(output / f"{mode}_{noise_tag}_seed{seed}.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/E3_protocol_v1.json")
    parser.add_argument("--mode", choices=["estimated_pose", "estimated_camera", "oracle_camera"], default="estimated_pose")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--noise-translation", type=float, default=None)
    parser.add_argument("--noise-yaw", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--renderer-backend", choices=["gsplat", "reference"], default=None)
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--pose-iterations", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config.resolve())
    output = resolve(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    preflight = static_preflight(args.config.resolve(), output)
    if not preflight["status"] == "static_passed":
        print(json.dumps(preflight, indent=2))
        return 2
    if args.smoke:
        try:
            import torch  # noqa: F401
            runtime = "dependency_available; use --mode for runtime smoke"
        except Exception as exc:
            runtime = "blocked_missing_dependency: " + type(exc).__name__ + ": " + str(exc)
        smoke = {"protocol_version": config["protocol_version"], "status": "static_passed", "runtime_status": runtime,
                 "manual_checks_required": preflight["manual_checks_required"]}
        write_json(output / "smoke_result.json", smoke)
        print(json.dumps(smoke, indent=2))
        return 0
    result = run_runtime(config, output, args.mode, args.device, args.test_limit,
                         args.noise_translation, args.noise_yaw, args.seed,
                         args.renderer_backend, False if args.no_lpips else None, args.pose_iterations)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in {"completed", "completed_with_failures"} else 3


if __name__ == "__main__":
    raise SystemExit(main())
