#!/usr/bin/env python3
"""Unified MP3D 3DGS training entry point.

This script supports fixed ground-truth cameras, fixed noisy cameras, and
camera-pose optimization. It is intentionally small and deterministic so the
same code path can be used for smoke tests and later experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import Tensor, nn


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.mp3d_dataset import MP3DDataset  # noqa: E402
from src.gs.gaussian_model import GaussianModel  # noqa: E402
from src.gs.losses import render_loss, psnr  # noqa: E402
from src.gs.renderer import GSPLAT_VERSION, render_gaussians, resolve_backend  # noqa: E402


DEFAULT_CONFIG = REPO_ROOT / "configs" / "smoke_3dgs_cuda2.json"


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_config(path: Path) -> Dict[str, Any]:
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml
        with path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if not isinstance(config, dict):
            raise ValueError("Configuration must contain a mapping")
        return config
    return load_json(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested: str, allow_cpu_fallback: bool) -> torch.device:
    requested_device = torch.device(requested)
    if requested_device.type != "cuda":
        return requested_device
    if not torch.cuda.is_available():
        if allow_cpu_fallback:
            print(f"WARNING: {requested} unavailable; using CPU fallback.")
            return torch.device("cpu")
        raise RuntimeError(f"Requested {requested}, but CUDA is unavailable")
    if requested_device.index is not None and requested_device.index >= torch.cuda.device_count():
        if allow_cpu_fallback:
            print(f"WARNING: {requested} unavailable; using CPU fallback.")
            return torch.device("cpu")
        raise RuntimeError(f"Requested {requested}, only {torch.cuda.device_count()} CUDA devices exist")
    torch.cuda.set_device(requested_device)
    return requested_device


def resolve_path(value: str, base: Path = REPO_ROOT) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def load_target_images(
    dataset: MP3DDataset,
    image_ids: Iterable[int],
    width: int,
    height: int,
    device: torch.device,
) -> Tensor:
    images: List[Tensor] = []
    for image_id in image_ids:
        image = dataset.load_image(int(image_id))
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        if image.size != (width, height):
            tensor = F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
        images.append(tensor.squeeze(0).permute(1, 2, 0))
    return torch.stack(images, dim=0).to(device=device)


def load_poses(dataset: MP3DDataset, image_ids: Iterable[int], device: torch.device) -> Tensor:
    return torch.tensor(
        [dataset.pose(int(image_id)) for image_id in image_ids],
        dtype=torch.float32,
        device=device,
    )


def make_noisy_poses(
    poses: Tensor,
    seed: int,
    translation_std: float,
    yaw_std_degree: float,
) -> Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.zeros_like(poses, device="cpu")
    noise[:, 0:2] = torch.randn((poses.shape[0], 2), generator=generator) * translation_std
    noise[:, 2] = torch.randn((poses.shape[0],), generator=generator) * yaw_std_degree
    return poses + noise.to(device=poses.device, dtype=poses.dtype)


def select_train_ids(config: Dict[str, Any]) -> List[int]:
    split_path = resolve_path(config["dataset_root"]) / "split.json"
    split = load_json(split_path)
    train_ids = [int(value) for value in split[config["train_split"]]]
    limit = config.get("num_train_cameras")
    if limit is not None:
        if int(limit) < 1 or int(limit) > len(train_ids):
            raise ValueError(f"num_train_cameras must be in [1, {len(train_ids)}]")
        train_ids = train_ids[: int(limit)]
    return train_ids


def build_camera_poses(
    config: Dict[str, Any],
    gt_poses: Tensor,
    seed: int,
) -> Tuple[Tensor, Optional[nn.Parameter]]:
    mode = config["camera_mode"]
    fixed_pose_file = config.get("fixed_pose_file")
    if fixed_pose_file:
        noise_path = resolve_path(fixed_pose_file)
        with np.load(noise_path) as data:
            required = {"gt_pose", "noisy_pose", "image_ids", "seed", "sigma_translation", "sigma_yaw"}
            missing = required.difference(data.files)
            if missing:
                raise ValueError(f"Fixed pose file is missing fields: {sorted(missing)}")
            expected_ids = np.asarray(config["_train_image_ids"], dtype=np.int64)
            if not np.array_equal(data["image_ids"], expected_ids):
                raise ValueError("Fixed pose file image_ids do not match the train split")
            if not np.allclose(data["gt_pose"], gt_poses.detach().cpu().numpy(), rtol=0.0, atol=2e-5):
                raise ValueError("Fixed pose file GT poses do not match the current dataset")
            noisy = torch.as_tensor(data["noisy_pose"], dtype=gt_poses.dtype, device=gt_poses.device)
            if not torch.isfinite(noisy).all():
                raise ValueError("Fixed pose file contains non-finite noisy poses")
        if mode == "fixed_noisy":
            return noisy, None
        if mode == "optimize_pose":
            return noisy, nn.Parameter(noisy.detach().clone())
        if mode != "fixed_gt":
            raise ValueError(f"Unknown camera_mode: {mode}")
    noisy = make_noisy_poses(
        gt_poses,
        seed=seed,
        translation_std=float(config["fixed_noisy_translation_std"]),
        yaw_std_degree=float(config["fixed_noisy_yaw_std_degree"]),
    )
    if mode == "fixed_gt":
        return gt_poses, None
    if mode == "fixed_noisy":
        return noisy, None
    if mode == "optimize_pose":
        return noisy, nn.Parameter(noisy.detach().clone())
    raise ValueError(f"Unknown camera_mode: {mode}")


def finite_or_raise(name: str, value: Tensor) -> None:
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"{name} contains NaN or Inf")


def checkpoint_payload(
    iteration: int,
    config: Dict[str, Any],
    model: GaussianModel,
    optimizer: torch.optim.Optimizer,
    pose_parameter: Optional[nn.Parameter],
    train_image_ids: List[int],
    gt_poses: Tensor,
    initial_poses: Tensor,
    backend: str,
    device: torch.device,
    sampler_state: Dict[str, Any],
    training_seconds: float,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "iteration": iteration,
        "config": config,
        "model_state": model.state_dict(),
        "color_mode": model.color_mode,
        "optimizer_state": optimizer.state_dict(),
        "train_image_ids": train_image_ids,
        "gt_poses": gt_poses.detach().cpu(),
        "initial_poses": initial_poses.detach().cpu(),
        "backend": backend,
        "device": str(device),
        "seed": int(config["seed"]),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "sampler_state": sampler_state,
        "training_seconds": training_seconds,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "gsplat_version": GSPLAT_VERSION,
    }
    if pose_parameter is not None:
        payload["pose_parameter"] = pose_parameter.detach().cpu()
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return payload


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def append_log(path: Path, record: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def train(
    config: Dict[str, Any], resume_path: Optional[Path] = None,
    stop_at: Optional[int] = None,
) -> Dict[str, Any]:
    set_seed(int(config["seed"]))
    device = resolve_device(config["device"], bool(config.get("allow_cpu_fallback", False)))
    backend = resolve_backend(config.get("renderer_backend", "auto"), device)
    dataset = MP3DDataset(resolve_path(config["dataset_root"]))
    train_image_ids = select_train_ids(config)
    config = dict(config)
    config["_train_image_ids"] = train_image_ids
    gt_poses = load_poses(dataset, train_image_ids, device)
    targets = load_target_images(
        dataset,
        train_image_ids,
        int(config["render_width"]),
        int(config["render_height"]),
        device,
    )

    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path else None
    if checkpoint is not None:
        for key in config:
            if key not in {"iterations", "output_dir", "checkpoint_every", "log_every"}:
                if checkpoint["config"].get(key) != config[key]:
                    raise ValueError(f"Resume configuration changed: {key}")
        if checkpoint["train_image_ids"] != train_image_ids:
            raise ValueError("Resume train split changed")
        if not torch.equal(checkpoint["gt_poses"].cpu(), gt_poses.cpu()):
            raise ValueError("Resume GT poses changed")
    initialization_poses = gt_poses
    model = GaussianModel.from_checkpoint(checkpoint, device) if checkpoint else GaussianModel.initialize(
        initialization_poses,
        num_gaussians=int(config["num_gaussians"]),
        seed=int(config["seed"]),
        color_mode=config["color_mode"],
        device=device,
        dtype=torch.float32,
    ).to(device)
    initial_poses, pose_parameter = build_camera_poses(
        config, gt_poses, seed=int(config["seed"]) + 1
    )

    learning_rates = config.get("learning_rates", {})
    parameters: List[Dict[str, Any]] = [
        {"params": [parameter], "lr": float(learning_rates.get(name, config["learning_rate_gaussian"])), "name": name}
        for name, parameter in model.named_parameters()
    ]
    if pose_parameter is not None:
        parameters.append({"params": [pose_parameter], "lr": float(config["learning_rate_pose"])})
    optimizer = torch.optim.Adam(parameters)

    start_iteration = 0
    previous_training_seconds = 0.0
    sampler = torch.Generator(device="cpu").manual_seed(int(config["seed"]) + 7)
    permutation = torch.empty(0, dtype=torch.long)
    cursor = 0
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if pose_parameter is not None and "pose_parameter" in checkpoint:
            pose_parameter.data.copy_(checkpoint["pose_parameter"].to(device=device))
        start_iteration = int(checkpoint["iteration"])
        initial_poses = checkpoint["initial_poses"].to(device)
        previous_training_seconds = float(checkpoint.get("training_seconds", 0.0))
        sampler_state = checkpoint.get("sampler_state")
        if sampler_state is not None:
            sampler.set_state(sampler_state["generator"].cpu())
            permutation = sampler_state["permutation"].cpu()
            cursor = int(sampler_state["cursor"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
            np.random.set_state(checkpoint["numpy_rng_state"])
            random.setstate(checkpoint["python_rng_state"])
        if "cuda_rng_state_all" in checkpoint and device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        print(f"Resumed checkpoint: {resume_path} at iteration {start_iteration}")

    if config["camera_mode"] == "fixed_gt":
        if pose_parameter is not None or initial_poses.requires_grad or not torch.equal(initial_poses, gt_poses):
            raise AssertionError("fixed_gt requires frozen, unchanged GT poses")

    output_dir = resolve_path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / config.get("checkpoint_subdir", "")
    log_dir = output_dir / config.get("log_subdir", "")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train_log.jsonl"
    if resume_path is None and log_path.exists() and log_path.stat().st_size:
        raise FileExistsError(f"Existing training log requires --resume: {log_path}")
    if resume_path is not None and log_path.exists():
        rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        if rows and int(rows[-1]["iteration"]) > start_iteration:
            raise ValueError("Log is newer than checkpoint; use a separate output directory")
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    checkpoint_every = int(config["checkpoint_every"])
    total_iterations = min(int(config["iterations"]), stop_at) if stop_at is not None else int(config["iterations"])
    if total_iterations < start_iteration:
        raise ValueError("Requested stop iteration precedes checkpoint")
    batch_size = int(config.get("batch_size", len(train_image_ids)))
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"Training: backend={backend}, gsplat={GSPLAT_VERSION}, device={device}, "
        f"cameras={len(train_image_ids)}, gaussians={model.num_gaussians}, mode={config['camera_mode']}"
    )
    training_started = time.perf_counter()
    for iteration in range(start_iteration + 1, total_iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        current_poses = pose_parameter if pose_parameter is not None else initial_poses
        if cursor >= len(permutation):
            permutation = torch.randperm(len(train_image_ids), generator=sampler)
            cursor = 0
        indices = permutation[cursor : cursor + batch_size].to(device)
        cursor += len(indices)
        rendered = render_gaussians(
            model.render_tensors(),
            current_poses[indices],
            width=int(config["render_width"]),
            height=int(config["render_height"]),
            backend=backend,
            background=float(config.get("background", 0.03)),
        )
        total_loss, components = render_loss(
            rendered,
            targets[indices],
            lambda_dssim=float(config["lambda_dssim"]),
        )
        finite_or_raise("rendered", rendered)
        finite_or_raise("loss", total_loss)
        total_loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                raise AssertionError(f"Missing Gaussian gradient: {name}")
            finite_or_raise(f"gradient:{name}", parameter.grad)
        if pose_parameter is not None and pose_parameter.grad is not None:
            finite_or_raise("gradient:pose", pose_parameter.grad)
        optimizer.step()
        for name, parameter in model.named_parameters():
            finite_or_raise(f"parameter:{name}", parameter)
        if config["camera_mode"] == "fixed_gt" and not torch.equal(initial_poses, gt_poses):
            raise AssertionError("Frozen GT cameras were modified")

        with torch.no_grad():
            metric_psnr = psnr(rendered.detach(), targets[indices]).item()
        record: Dict[str, Any] = {
            "iteration": iteration,
            "total_loss": float(total_loss.detach().cpu()),
            "L1": float(components["l1"].detach().cpu()),
            "DSSIM": float(components["dssim"].detach().cpu()),
            "PSNR": float(metric_psnr),
            "gaussian_count": model.num_gaussians,
            "camera_mode": config["camera_mode"],
            "renderer_backend": backend,
            "device": str(device),
            "image_ids": [train_image_ids[index] for index in indices.cpu().tolist()],
        }
        if device.type == "cuda":
            record["cuda_peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))
        append_log(log_path, record)

        if iteration == 1 or iteration % max(1, checkpoint_every) == 0 or iteration == total_iterations:
            payload = checkpoint_payload(
                iteration,
                config,
                model,
                optimizer,
                pose_parameter,
                train_image_ids,
                gt_poses,
                initial_poses,
                backend,
                device,
                {"generator": sampler.get_state(), "permutation": permutation, "cursor": cursor},
                previous_training_seconds + time.perf_counter() - training_started,
            )
            save_checkpoint(checkpoint_dir / f"checkpoint_{iteration:06d}.pt", payload)
            save_checkpoint(checkpoint_dir / "checkpoint_latest.pt", payload)

        if iteration == 1 or iteration == total_iterations or iteration % int(config.get("log_every", 10)) == 0:
            print(
                f"iteration={iteration} total_loss={record['total_loss']:.6f} "
                f"L1={record['L1']:.6f} DSSIM={record['DSSIM']:.6f} PSNR={record['PSNR']:.3f}"
            )

    latest = checkpoint_dir / "checkpoint_latest.pt"
    return {
        "output_dir": str(output_dir),
        "checkpoint": str(latest),
        "log": str(log_path),
        "device": str(device),
        "backend": backend,
        "iterations": total_iterations,
        "num_train_cameras": len(train_image_ids),
        "num_gaussians": model.num_gaussians,
        "training_seconds": previous_training_seconds + time.perf_counter() - training_started,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--camera-mode", choices=["fixed_gt", "fixed_noisy", "optimize_pose"], default=None)
    parser.add_argument("--stop-at", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config.resolve())
    if args.iterations is not None:
        config["iterations"] = args.iterations
    if args.camera_mode is not None:
        config["camera_mode"] = args.camera_mode
    result = train(config, resume_path=args.resume.resolve() if args.resume else None, stop_at=args.stop_at)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
