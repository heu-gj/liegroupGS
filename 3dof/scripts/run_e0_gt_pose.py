#!/usr/bin/env python3
"""Run E0's validation, 500-step smoke, continuation, GT evaluation and record."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_3dgs import evaluate, save_image
from scripts.test_renderer_gradient import run_test as test_renderer_gradient
from scripts.train_3dgs import (
    load_config, load_json, load_poses, load_target_images, resolve_device,
    resolve_path, set_seed, train,
)
from src.data.mp3d_dataset import MP3DDataset
from src.gs.gaussian_model import GaussianModel
from src.gs.losses import render_loss
from src.gs.renderer import GSPLAT_VERSION, render_gaussians


def write_json(path: Path, values: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def validate_data(config: dict) -> dict:
    root = resolve_path(config["dataset_root"])
    metadata = load_json(root / "metadata.json")
    split = load_json(root / "split.json")
    dataset = MP3DDataset(root)
    source_path = Path(metadata["source"]["pose_file"])
    if source_path.name != "pose_test.txt":
        raise ValueError("E0 requires pose_test.txt")
    raw_poses = np.loadtxt(source_path)
    if raw_poses.shape != (30000, 3) or not np.isfinite(raw_poses).all():
        raise ValueError("Invalid raw pose_test.txt")
    frames = metadata["frames"]
    expected_ids = [1 + 60 * index for index in range(500)]
    if [int(frame["image_id"]) for frame in frames] != expected_ids or len(dataset) != 500:
        raise ValueError("MP3D-dev500 sampling or order changed")
    counts = {}
    all_ids = []
    for name in ("train", "val", "test"):
        ids = [int(value) for value in split[name]]
        expected = [
            image_id for index, image_id in enumerate(expected_ids)
            if ("test" if index % 10 == 0 else "val" if index % 10 == 5 else "train") == name
        ]
        if ids != expected or len(ids) != config["expected_split_counts"][name]:
            raise ValueError(f"Invalid {name} split")
        counts[name] = len(ids)
        all_ids.extend(ids)
    if len(set(all_ids)) != 500:
        raise ValueError("Overlapping splits")
    for frame in frames:
        image_id = int(frame["image_id"])
        if not np.allclose(dataset.pose(image_id), raw_poses[image_id - 1], rtol=0, atol=1e-12):
            raise ValueError(f"Metadata does not match pose_test row {image_id}")
        if not dataset.image_path(image_id).is_file():
            raise FileNotFoundError(dataset.image_path(image_id))
        if frame["split"] not in counts or image_id not in split[frame["split"]]:
            raise ValueError(f"Metadata split mismatch: {image_id}")
    if metadata["camera"] != dataset.camera_metadata():
        raise ValueError("Camera metadata changed")
    return {
        "split_counts": counts, "GT_pose_checks": "all 500 frames match pose_test.txt",
        "sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (root / "metadata.json", root / "split.json", source_path)
        },
    }


@torch.no_grad()
def probe(config: dict, checkpoint: Path | None, label: str) -> float:
    device = resolve_device(config["device"], False)
    dataset = MP3DDataset(resolve_path(config["dataset_root"]))
    ids = load_json(resolve_path(config["dataset_root"]) / "split.json")["train"]
    all_poses = load_poses(dataset, ids, device)
    selected = np.linspace(0, len(ids) - 1, int(config["smoke_probe_cameras"]), dtype=int)
    selected_ids = [ids[index] for index in selected]
    targets = load_target_images(dataset, selected_ids, 128, 128, device)
    set_seed(int(config["seed"]))
    if checkpoint is None:
        model = GaussianModel.initialize(
            all_poses, int(config["num_gaussians"]), int(config["seed"]),
            config["color_mode"], device=device,
        )
    else:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["backend"] != "gsplat" or "pose_parameter" in saved:
            raise AssertionError("E0 checkpoint must contain only Gaussians and frozen GT poses")
        if not torch.equal(saved["gt_poses"], saved["initial_poses"]):
            raise AssertionError("Checkpoint GT poses were modified")
        model = GaussianModel.from_checkpoint(saved, device)
    losses = []
    for index, pose_index in enumerate(selected):
        rendered = render_gaussians(
            model.render_tensors(), all_poses[int(pose_index)], 128, 128,
            backend="gsplat", background=float(config["background"]),
        )
        if not torch.isfinite(rendered).all() or float(rendered.std()) <= 1e-6:
            raise AssertionError("Probe render is non-finite or blank")
        loss, _ = render_loss(rendered, targets[index : index + 1], float(config["lambda_dssim"]))
        losses.append(float(loss))
        if index < 4:
            save_image(resolve_path(config["output_dir"]) / "renders" / label / f"{selected_ids[index]:05d}.png", rendered[0])
    return float(np.mean(losses))


def write_report(config: dict, metrics: dict, status: str) -> None:
    report = ROOT / "results" / "E0_GT_POSE.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    def value(key: str) -> str:
        result = metrics.get(key)
        return "N/A (not run)" if result is None else str(result)

    text = (
        "# E0_GT_POSE_3DGS\n\n"
        f"Status: {status}\n\n"
        "Configuration: `configs/E0_gt_pose.yaml` (resolved copy: `outputs/E0_GT_POSE/config.json`).\n\n"
        "MP3D-dev500: train 400 / val 50 / test 50. All cameras use frozen GT `pose_test.txt`.\n\n"
        f"- Seed: {config['seed']}\n"
        f"- Device: {config['device']}\n"
        f"- GPU: {value('gpu')}\n"
        f"- Renderer: gsplat {GSPLAT_VERSION}; CPU fallback disabled\n"
        f"- Resolution: {config['render_width']} x {config['render_height']}\n"
        f"- Gaussian count: {value('gaussian_count')} (configured: {config['num_gaussians']})\n"
        "- Population: fixed; no densification, pruning or opacity reset\n"
        "- Appearance: RGB; anisotropic seeded camera-volume initialization\n"
        "- Loss: 0.8 L1 + 0.2 DSSIM; DSSIM=(1-SSIM)/2\n"
        "- SSIM: Gaussian 11x11, sigma=1.5, zero padding, data range 1\n"
        "- Batch: 1 camera; seeded permutation through all 400 train views each epoch\n"
        f"- Schedule: {config['smoke_iterations']} smoke, continue to {config['iterations']} total iterations\n"
        f"- Final iteration: {value('final_iteration')}\n"
        f"- Training time (seconds): {value('training_seconds')}\n\n"
        "## Test Metrics\n\n"
        "GT test cameras; arithmetic mean of per-image metrics after clamping renders to [0,1].\n\n"
        f"- PSNR: {value('PSNR')}\n"
        f"- SSIM: {value('SSIM')}\n"
        f"- LPIPS: {value('LPIPS')} (pretrained VGG, v0.1)\n\n"
        "Configuration and data fingerprints are saved under `outputs/E0_GT_POSE/`.\n"
    )
    if metrics.get("blocker"):
        text += f"\nExecution blocker: {metrics['blocker']}\n"
    report.write_text(text, encoding="utf-8")


def run(config: dict, preflight_only: bool = False) -> dict:
    if config["camera_mode"] != "fixed_gt" or config["allow_cpu_fallback"] or config["renderer_backend"] != "gsplat":
        raise ValueError("E0 requires fixed_gt and real gsplat with no fallback")
    if config["seed"] != 0 or config["device"] != "cuda:0" or config["num_train_cameras"] != 400:
        raise ValueError("E0 requires seed=0, cuda:0, all 400 training cameras")
    output = resolve_path(config["output_dir"])
    for subdir in ("checkpoints", "renders", "logs"):
        (output / subdir).mkdir(parents=True, exist_ok=True)
    data_info = validate_data(config)
    # Verify pretrained metric weights are available before committing GPU time.
    import lpips
    metric = lpips.LPIPS(net=config["lpips_net"], version=config["lpips_version"], verbose=False).eval()
    del metric
    write_json(output / "config.json", config)
    write_json(output / "logs" / "preflight.json", data_info)
    if preflight_only:
        return {"status": "preflight_passed", **data_info}
    device = resolve_device(config["device"], False)
    torch.cuda.reset_peak_memory_stats(device)
    gradient_result = asdict(test_renderer_gradient("gsplat", device))
    for key in ("camera_gradients", "finite_difference_gradients"):
        gradient_result[key] = gradient_result[key].tolist()
    write_json(output / "logs" / "renderer_gradient.json", gradient_result)
    smoke_path = output / "logs" / "smoke.json"
    checkpoint = output / "checkpoints" / "checkpoint_latest.pt"
    baseline_path = output / "logs" / "initial_probe.json"
    if baseline_path.exists():
        initial_loss = load_json(baseline_path)["mean_loss"]
    else:
        initial_loss = probe(config, None, "initial")
        write_json(baseline_path, {"mean_loss": initial_loss})
    if not smoke_path.exists():
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved["iteration"] > config["smoke_iterations"]:
                raise ValueError("Cannot establish smoke gate from a later checkpoint")
        train(config, checkpoint if checkpoint.exists() else None, stop_at=int(config["smoke_iterations"]))
        final_loss = probe(config, checkpoint, "smoke")
        rows = [json.loads(line) for line in (output / "logs" / "train_log.jsonl").read_text().splitlines()]
        covered_ids = {image_id for row in rows for image_id in row["image_ids"]}
        smoke = {
            "initial_probe_loss": initial_loss, "final_probe_loss": final_loss,
            "iterations": int(config["smoke_iterations"]),
            "covered_train_cameras": len(covered_ids),
            "passed": final_loss < initial_loss and len(covered_ids) == 400,
        }
        write_json(smoke_path, smoke)
    smoke = load_json(smoke_path)
    if not smoke["passed"]:
        raise RuntimeError(f"Smoke gate failed: {smoke}")
    print(f"Smoke passed: {smoke}", flush=True)
    training_result = train(config, checkpoint)
    evaluate(checkpoint, "val")
    metrics = evaluate(checkpoint, "test")
    metrics["smoke"] = smoke
    metrics["peak_cuda_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))
    metrics["configuration"] = config
    write_json(output / "metrics.json", metrics)
    write_report(config, metrics, "completed")
    return {**training_result, **{key: value for key, value in metrics.items() if key != "per_image"}}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "E0_gt_pose.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    result = run(config, args.preflight_only)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
