#!/usr/bin/env python3
"""Short real-RGB PO-3DGS calibration using validation-only selection."""

from __future__ import annotations

import argparse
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

from scripts.evaluate_3dgs import evaluate
from scripts.run_e2_po3dgs import make_model, pose_metrics, validate_inputs, run_iterations
from scripts.train_3dgs import load_config, load_target_images, resolve_device, resolve_path, set_seed


OUT = ROOT / "outputs/E2_PO_3DGS/diagnostics/E2_4"


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def hash_model(model) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def finite_training(result: dict) -> bool:
    return bool(result["logs"] and all(
        np.isfinite([
            row["render_loss"], row["L1"], row["DSSIM"], row["PSNR"],
            row["translation_rmse"], row["yaw_rmse_degree"], row["pose_gradient_norm"],
        ]).all()
        for row in result["logs"]
    ))


def candidate_key(candidate: dict):
    validation = candidate["validation_metrics"]
    return (
        validation["total_loss"],
        validation["LPIPS"],
        validation["DSSIM"],
        -validation["PSNR"],
    )


def run_candidate(base_config: dict, candidate: dict, gt: torch.Tensor, initial: torch.Tensor, targets: torch.Tensor, device: torch.device) -> dict:
    name = str(candidate["name"])
    candidate_dir = OUT / "candidates" / name
    checkpoint_path = candidate_dir / "checkpoints/checkpoint_latest.pt"
    result_path = candidate_dir / "result.json"
    if result_path.is_file() and checkpoint_path.is_file():
        return json.loads(result_path.read_text(encoding="utf-8"))

    config = dict(base_config)
    config["output_dir"] = str(candidate_dir)
    config["translation_lr"] = float(candidate["translation_lr"])
    config["yaw_lr"] = float(candidate["yaw_lr"])
    config["lr_search_selected"] = {"source": "E2.4 fixed candidate", **candidate}

    set_seed(int(config["seed"]))
    model = make_model(gt, config, device)
    initial_model_hash = hash_model(model)
    initial_pose_metrics = pose_metrics(initial, gt)
    started = time.perf_counter()
    run = run_iterations(
        config, gt, initial, targets, device,
        int(config["iterations"]), int(config["stage_a_iterations"]),
        float(candidate["translation_lr"]), float(candidate["yaw_lr"]),
        model=model, output_dir=candidate_dir, save_checkpoints=True,
    )
    checkpoint = candidate_dir / "checkpoints/checkpoint_latest.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Candidate checkpoint was not written: {checkpoint}")
    validation_path = candidate_dir / "metrics_val.json"
    validation = evaluate(checkpoint, "val", output_path=validation_path)
    final_pose_metrics = pose_metrics(run["optimized_pose"], gt)
    logs = run["logs"]
    train_log = candidate_dir / "logs/train_log.jsonl"
    train_log.parent.mkdir(parents=True, exist_ok=True)
    train_log.write_text("\n".join(json.dumps(row, sort_keys=True) for row in logs) + "\n", encoding="utf-8")
    result = {
        "status": "completed",
        "candidate": candidate,
        "protocol": {
            "train_cameras": 400,
            "validation_cameras": 50,
            "test_used_for_selection": False,
            "iterations": int(config["iterations"]),
            "stage_a_iterations": int(config["stage_a_iterations"]),
            "loss": "0.8*L1 + 0.2*DSSIM",
            "gaussian_count": model.num_gaussians,
            "gaussian_initialization_hash": initial_model_hash,
            "initial_pose_source": str(resolve_path(config["initial_pose_file"])),
        },
        "initial_pose_metrics_train": initial_pose_metrics,
        "final_pose_metrics_train": final_pose_metrics,
        "validation_metrics": {key: validation[key] for key in ("PSNR", "SSIM", "LPIPS", "total_loss", "L1", "DSSIM")},
        "training": {
            "finite": finite_training(run),
            "seconds": float(time.perf_counter() - started),
            "last_train_record": logs[-1],
            "checkpoint": str(checkpoint),
            "train_log": str(train_log),
            "validation_metrics_path": str(validation_path),
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        },
    }
    write_json(result_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/E2_4_rgb_calibration.yaml")
    args = parser.parse_args()
    base_config = load_config(args.config)
    if base_config["seed"] != 0 or base_config["camera_mode"] != "optimize_pose_delta":
        raise ValueError("E2.4 requires seed=0 and optimize_pose_delta")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "config.json", base_config)
    write_json(OUT / "execution_status.json", {
        "status": "starting",
        "historical_outputs_modified": False,
        "deep_lie_started": False,
    })

    try:
        device = resolve_device(base_config["device"], False)
    except Exception as error:
        write_json(OUT / "execution_status.json", {
            "status": "blocked_before_cuda_execution",
            "reason": str(error),
            "historical_outputs_modified": False,
            "deep_lie_started": False,
        })
        raise
    dataset, image_ids, gt_cpu, initial_cpu, noise_stats = validate_inputs({
        **base_config,
        "output_dir": str(OUT),
        "checkpoint_subdir": "checkpoints",
        "log_subdir": "logs",
    })
    gt = gt_cpu.to(device=device, dtype=torch.float32)
    initial = initial_cpu.to(device=device, dtype=torch.float32)
    targets = load_target_images(dataset, image_ids, int(base_config["render_width"]), int(base_config["render_height"]), device)

    candidates = []
    for candidate in base_config["candidates"]:
        candidates.append(run_candidate(base_config, candidate, gt, initial, targets, device))
        print(json.dumps({
            "candidate": candidate["name"],
            "validation": candidates[-1]["validation_metrics"],
            "train_pose_initial": candidates[-1]["initial_pose_metrics_train"],
            "train_pose_final": candidates[-1]["final_pose_metrics_train"],
            "finite": candidates[-1]["training"]["finite"],
        }, indent=2), flush=True)

    valid = [result for result in candidates if result["status"] == "completed" and result["training"]["finite"]]
    if not valid:
        raise RuntimeError("No finite E2.4 candidate completed")
    selected = min(valid, key=candidate_key)
    summary = {
        "status": "completed_short_validation_search",
        "selection": {
            "split": "val",
            "primary_metric": "total_loss",
            "tie_break": ["LPIPS", "DSSIM", "PSNR"],
            "selected_candidate": selected["candidate"],
            "selected_validation_metrics": selected["validation_metrics"],
        },
        "protocol": {
            "image_ids": image_ids,
            "train_count": len(image_ids),
            "validation_count": 50,
            "test_used": False,
            "noise_stats": noise_stats,
            "same_seed_and_initialization": len({result["protocol"]["gaussian_initialization_hash"] for result in candidates}) == 1,
            "initial_gaussian_hashes": {result["candidate"]["name"]: result["protocol"]["gaussian_initialization_hash"] for result in candidates},
        },
        "candidates": candidates,
        "recommendation": {
            "worth_full_e2_retraining": False,
            "use_as_deep_lie_fair_baseline": False,
            "reason": "This is a short RGB calibration only; a full run is not justified until the validation winner is confirmed with a separate calibration protocol and the pose/objective mismatch is explicitly reported.",
        },
        "historical_outputs_modified": False,
        "deep_lie_started": False,
    }
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "execution_status.json", {
        "status": "completed_short_validation_search",
        "selected_candidate": selected["candidate"],
        "historical_outputs_modified": False,
        "deep_lie_started": False,
    })
    print(json.dumps({
        "status": summary["status"],
        "selected": summary["selection"],
        "worth_full_e2_retraining": summary["recommendation"]["worth_full_e2_retraining"],
        "use_as_deep_lie_fair_baseline": summary["recommendation"]["use_as_deep_lie_fair_baseline"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
