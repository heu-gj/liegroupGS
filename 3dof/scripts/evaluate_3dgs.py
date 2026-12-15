#!/usr/bin/env python3
"""Evaluate saved Gaussians with GT MP3D cameras and pretrained LPIPS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

import numpy as np
from PIL import Image
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_3dgs import (  # noqa: E402
    load_json,
    load_poses,
    load_target_images,
    resolve_device,
    resolve_path,
)
from src.data.mp3d_dataset import MP3DDataset  # noqa: E402
from src.gs.gaussian_model import GaussianModel  # noqa: E402
from src.gs.losses import render_loss, psnr, ssim  # noqa: E402
from src.gs.renderer import render_gaussians, resolve_backend  # noqa: E402


def save_image(path: Path, image: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (image.detach().cpu().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def evaluate(
    checkpoint_path: Path,
    split_name: str = "test",
    device_override: str | None = None,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    checkpoint_path = checkpoint_path.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config: Dict[str, Any] = dict(checkpoint["config"])
    if device_override is not None:
        config["device"] = device_override
    device = resolve_device(config["device"], bool(config.get("allow_cpu_fallback", False)))
    backend = resolve_backend(config.get("renderer_backend", "auto"), device)

    dataset = MP3DDataset(resolve_path(config["dataset_root"]))
    split = load_json(resolve_path(config["dataset_root"]) / "split.json")
    image_ids = [int(value) for value in split[split_name]]
    poses = load_poses(dataset, image_ids, device)
    targets = load_target_images(dataset, image_ids, int(config["render_width"]), int(config["render_height"]), device)

    if poses.requires_grad:
        raise AssertionError("Evaluation cameras must be frozen GT")
    model = GaussianModel.from_checkpoint(checkpoint, device).eval()
    import lpips
    lpips_net = config.get("lpips_net", "vgg")
    perceptual = lpips.LPIPS(net=lpips_net, version="0.1", verbose=False).to(device).eval()
    perceptual.requires_grad_(False)
    output_dir = resolve_path(config["output_dir"])
    render_dir = output_dir / "renders" / split_name
    records = []

    with torch.no_grad():
        for index, image_id in enumerate(image_ids):
            prediction = render_gaussians(
                model.render_tensors(), poses[index : index + 1],
                width=int(config["render_width"]), height=int(config["render_height"]),
                backend=backend, background=float(config.get("background", 0.03)),
            )
            if not torch.isfinite(prediction).all():
                raise FloatingPointError(f"Non-finite render for image {image_id}")
            prediction = prediction.clamp(0, 1)
            target = targets[index : index + 1]
            total, components = render_loss(prediction, target, float(config["lambda_dssim"]))
            perceptual_distance = perceptual(
                prediction.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2), normalize=True
            ).mean()
            record = {
                "image_id": image_id, "PSNR": float(psnr(prediction, target)),
                "SSIM": float(ssim(prediction, target)), "LPIPS": float(perceptual_distance),
                "total_loss": float(total), "L1": float(components["l1"]),
                "DSSIM": float(components["dssim"]),
            }
            if not all(np.isfinite(value) for value in record.values()):
                raise FloatingPointError(f"Non-finite evaluation metric for image {image_id}")
            records.append(record)
            save_image(render_dir / f"{image_id:05d}.png", prediction[0])
            save_image(render_dir / f"{image_id:05d}_gt.png", target[0])

    metrics = {
        key: float(np.mean([record[key] for record in records]))
        for key in ("PSNR", "SSIM", "LPIPS", "total_loss", "L1", "DSSIM")
    }
    metrics.update({
        "status": "completed", "checkpoint": str(checkpoint_path),
        "split": split_name, "num_cameras": len(image_ids),
        "camera_mode": "fixed_gt", "pose_source": "pose_test.txt",
        "gaussian_count": model.num_gaussians, "seed": int(config["seed"]),
        "final_iteration": int(checkpoint["iteration"]),
        "training_seconds": float(checkpoint.get("training_seconds", 0.0)),
        "gpu": checkpoint.get("gpu"), "device": str(device),
        "renderer_backend": backend, "gsplat_version": checkpoint.get("gsplat_version"),
        "metric_protocol": {
            "aggregation": "arithmetic mean of per-image metrics",
            "prediction_range": "clamp to [0,1]",
            "SSIM": "11x11 Gaussian window, sigma=1.5, zero padding, data_range=1",
            "LPIPS": f"{lpips_net}, v0.1, pretrained backbone and calibration, normalize=True",
        },
        "per_image": records,
    })
    output = output_path or (output_dir / "metrics.json" if split_name == "test" else output_dir / f"metrics_{split_name}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items() if key != "per_image"}, indent=2))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.split, args.device, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
