#!/usr/bin/env python3
"""Run E1 fixed-noisy-pose 3DGS training and compare it with E0."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_3dgs import evaluate
from scripts.train_3dgs import (
    load_config, load_json, load_poses, load_target_images, resolve_device,
    resolve_path, set_seed, train,
)
from src.data.mp3d_dataset import MP3DDataset
from src.gs.gaussian_model import GaussianModel
from src.gs.losses import render_loss
from src.gs.renderer import render_gaussians


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def validate_noise(config: dict) -> dict:
    dataset_root = resolve_path(config["dataset_root"])
    split = load_json(dataset_root / "split.json")
    dataset = MP3DDataset(dataset_root)
    train_ids = np.asarray(split["train"], dtype=np.int64)
    noise_path = resolve_path(config["fixed_pose_file"])
    with np.load(noise_path) as data:
        required = {"gt_pose", "noise", "noisy_pose", "image_ids", "seed", "sigma_translation", "sigma_yaw"}
        if not required.issubset(data.files):
            raise ValueError(f"Missing noise fields: {sorted(required.difference(data.files))}")
        gt_pose = np.asarray(data["gt_pose"], dtype=np.float64)
        noise = np.asarray(data["noise"], dtype=np.float64)
        noisy_pose = np.asarray(data["noisy_pose"], dtype=np.float64)
        image_ids = np.asarray(data["image_ids"], dtype=np.int64)
        seed = int(data["seed"])
        sigma_translation = float(data["sigma_translation"])
        sigma_yaw = float(data["sigma_yaw"])
    expected_gt = np.asarray([dataset.pose(int(image_id)) for image_id in train_ids], dtype=np.float64)
    if not np.array_equal(image_ids, train_ids):
        raise ValueError("Noise image_ids do not match the fixed train split")
    if not np.allclose(gt_pose, expected_gt, rtol=0.0, atol=1e-12):
        raise ValueError("Noise gt_pose does not match pose_test.txt")
    if not np.allclose(noisy_pose[:, :2], gt_pose[:, :2] + noise[:, :2], rtol=0.0, atol=1e-12):
        raise ValueError("Noisy translation is inconsistent with gt_pose + noise")
    if not np.allclose(noisy_pose[:, 2], np.mod(gt_pose[:, 2] + noise[:, 2], 360.0), rtol=0.0, atol=1e-12):
        raise ValueError("Noisy yaw is inconsistent with periodic wrap")
    if seed != 0 or sigma_translation != 0.05 or sigma_yaw != 5.0:
        raise ValueError("E1 requires noise_t005_r5_seed0.npz")
    return {
        "noise_file": str(noise_path), "noise_sha256": hashlib.sha256(noise_path.read_bytes()).hexdigest(),
        "count": int(len(image_ids)), "seed": seed,
        "sigma_translation": sigma_translation, "sigma_yaw": sigma_yaw,
        "translation_rmse_euclidean": float(np.sqrt(np.mean(np.sum(noise[:, :2] ** 2, axis=1)))),
        "translation_mae_euclidean": float(np.mean(np.linalg.norm(noise[:, :2], axis=1))),
        "yaw_rmse_degree": float(np.sqrt(np.mean(noise[:, 2] ** 2))),
        "yaw_mae_degree": float(np.mean(np.abs(noise[:, 2]))),
    }


def probe(config: dict, checkpoint: Path | None, label: str) -> float:
    device = resolve_device(config["device"], False)
    dataset_root = resolve_path(config["dataset_root"])
    dataset = MP3DDataset(dataset_root)
    train_ids = load_json(dataset_root / "split.json")["train"]
    gt_poses = load_poses(dataset, train_ids, device)
    with np.load(resolve_path(config["fixed_pose_file"])) as data:
        noisy_poses = torch.as_tensor(data["noisy_pose"], dtype=torch.float32, device=device)
    selected = np.linspace(0, len(train_ids) - 1, int(config["smoke_probe_cameras"]), dtype=int)
    targets = load_target_images(dataset, [train_ids[i] for i in selected], 128, 128, device)
    if checkpoint is None:
        model = GaussianModel.initialize(gt_poses, int(config["num_gaussians"]), int(config["seed"]), config["color_mode"], device=device)
    else:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["backend"] != "gsplat" or "pose_parameter" in saved:
            raise AssertionError("E1 checkpoint must contain fixed cameras and gsplat")
        model = GaussianModel.from_checkpoint(saved, device)
    losses = []
    with torch.no_grad():
        for index, pose_index in enumerate(selected):
            rendered = render_gaussians(
                model.render_tensors(), noisy_poses[int(pose_index)], 128, 128,
                backend="gsplat", background=float(config["background"]),
            )
            if not torch.isfinite(rendered).all() or float(rendered.std()) <= 1e-6:
                raise AssertionError("E1 probe render is non-finite or blank")
            loss, _ = render_loss(rendered, targets[index : index + 1], float(config["lambda_dssim"]))
            losses.append(float(loss))
    return float(np.mean(losses))


def write_report(config: dict, metrics: dict, noise_stats: dict, smoke: dict) -> None:
    e0 = json.loads((ROOT / "outputs/E0_GT_POSE/metrics.json").read_text(encoding="utf-8"))
    report = ROOT / "results/E1_FIXED_NOISY.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    psnr_drop = float(e0["PSNR"] - metrics["PSNR"])
    ssim_drop = float(e0["SSIM"] - metrics["SSIM"])
    lpips_change = float(metrics["LPIPS"] - e0["LPIPS"])
    report.write_text(
        "# E1_FIXED_NOISY_3DGS\n\n"
        "Status: completed.\n\n"
        "E1 changes only the fixed train camera pose from E0 GT pose to the saved noisy pose. "
        "Gaussian initialization uses the same GT-pose seeded initialization as E0; optimizer, "
        "fixed Gaussian population, render loss, split, seed, resolution and total iterations are unchanged.\n\n"
        f"- Configuration: `configs/E1_fixed_noisy.yaml`\n"
        f"- Seed: `{config['seed']}`\n"
        f"- GPU: `{metrics.get('gpu')}`\n"
        f"- Renderer: `gsplat {metrics.get('gsplat_version')}`\n"
        f"- Train/val/test: `400/50/50`\n"
        f"- Camera: fixed noisy train pose; GT val/test pose\n"
        f"- Noise file: `{config['fixed_pose_file']}`\n"
        f"- Noise translation RMSE/MAE: `{noise_stats['translation_rmse_euclidean']:.9f}` / `{noise_stats['translation_mae_euclidean']:.9f}` m\n"
        f"- Noise yaw RMSE/MAE: `{noise_stats['yaw_rmse_degree']:.9f}` / `{noise_stats['yaw_mae_degree']:.9f}` deg\n"
        f"- Gaussian count: `{metrics['gaussian_count']}`\n"
        f"- Final iteration: `{metrics['final_iteration']}`\n"
        f"- Training time: `{metrics['training_seconds']:.3f}` s\n\n"
        "## Smoke\n\n"
        f"- Initial probe loss: `{smoke['initial_probe_loss']:.9f}`\n"
        f"- 500-iteration probe loss: `{smoke['final_probe_loss']:.9f}`\n"
        f"- Passed: `{smoke['passed']}`\n\n"
        "## Test Metrics\n\n"
        "Metrics are arithmetic means over 50 test images rendered with GT test cameras.\n\n"
        "| Metric | E0 GT-Pose | E1 Fixed-Noisy | E1 - E0 |\n"
        "|---|---:|---:|---:|\n"
        f"| PSNR (dB) | {e0['PSNR']:.6f} | {metrics['PSNR']:.6f} | {-psnr_drop:.6f} |\n"
        f"| SSIM | {e0['SSIM']:.6f} | {metrics['SSIM']:.6f} | {-ssim_drop:.6f} |\n"
        f"| LPIPS | {e0['LPIPS']:.6f} | {metrics['LPIPS']:.6f} | {lpips_change:.6f} |\n\n"
        "The performance difference above is the measured effect of fixed train-pose noise under the matched E0/E1 setup.\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/E1_fixed_noisy.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    if config["seed"] != 0 or config["device"] != "cuda:0" or config["camera_mode"] != "fixed_noisy":
        raise ValueError("E1 configuration does not match the requested experiment")
    output = resolve_path(config["output_dir"])
    for subdir in ("checkpoints", "renders", "logs"):
        (output / subdir).mkdir(parents=True, exist_ok=True)
    noise_stats = validate_noise(config)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    write_json(output / "logs" / "noise_stats.json", noise_stats)
    checkpoint = output / "checkpoints" / "checkpoint_latest.pt"
    smoke_path = output / "logs" / "smoke.json"
    baseline_path = output / "logs" / "initial_probe.json"
    if not baseline_path.exists():
        write_json(baseline_path, {"mean_loss": probe(config, None, "initial")})
    if not smoke_path.exists():
        train(config, checkpoint if checkpoint.exists() else None, stop_at=int(config["smoke_iterations"]))
        final_loss = probe(config, checkpoint, "smoke")
        initial_loss = load_json(baseline_path)["mean_loss"]
        rows = [json.loads(line) for line in (output / "logs" / "train_log.jsonl").read_text().splitlines()]
        smoke = {
            "initial_probe_loss": initial_loss, "final_probe_loss": final_loss,
            "iterations": int(config["smoke_iterations"]),
            "passed": bool(final_loss < initial_loss),
        }
        write_json(smoke_path, smoke)
    smoke = load_json(smoke_path)
    if not smoke["passed"]:
        raise RuntimeError(f"E1 smoke failed: {smoke}")
    print(f"E1 smoke passed: {smoke}", flush=True)
    train(config, checkpoint)
    metrics = evaluate(checkpoint, "test")
    metrics["noise_stats"] = noise_stats
    metrics["smoke"] = smoke
    metrics["configuration"] = config
    write_json(output / "metrics.json", metrics)
    write_report(config, metrics, noise_stats, smoke)
    print(json.dumps({key: value for key, value in metrics.items() if key != "per_image"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
