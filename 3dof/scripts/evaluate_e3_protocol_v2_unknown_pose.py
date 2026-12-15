#!/usr/bin/env python3
"""Step 15D: E3_protocol_v2_unknown_pose.

No test GT pose is read before direct Pose Encoder + D_psi prediction. Formal
runtime is GPU-only and uses gsplat; CPU reference rendering is deliberately
rejected for this protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def paths(config: dict[str, Any]) -> dict[str, Path]:
    return {key: resolve(config[key]) for key in (
        "dataset_root", "core_protocol", "checkpoint", "interface", "decoder_checkpoint"
    )}


def audit_protocol(config_path: Path, output: Path) -> dict[str, Any]:
    config = read_json(config_path)
    p = paths(config)
    checks = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check("protocol_name", config.get("protocol_version") == "E3_protocol_v2_unknown_pose", str(config.get("protocol_version")))
    check("independent_output", "E3_protocol_v2_unknown_pose" in str(resolve(config["output_dir"])), str(resolve(config["output_dir"])))
    for name, path in p.items():
        check(f"path_exists:{name}", path.exists(), str(path))

    if p["dataset_root"].exists() and p["core_protocol"].exists():
        split = read_json(p["dataset_root"] / "split.json")
        core = read_json(p["core_protocol"])
        train = set(map(int, core["train_ids"]))
        val = set(map(int, core["val_ids"]))
        test = set(map(int, core["test_ids"]))
        check("split_disjoint", not (train & val or train & test or val & test), f"{len(train)}/{len(val)}/{len(test)}")
        check("expected_counts", (len(train), len(val), len(test)) == tuple(config["expected_counts"]), f"actual={(len(train),len(val),len(test))}")
        check("test_not_train", not (test & train), "test IDs excluded from train")
    else:
        check("split_disjoint", False, "split or core protocol unavailable")

    interface_meta = {}
    decoder_equal = False
    interface_shapes = {}
    try:
        import torch
        from src.pose_encoder import ContinuousPoseDecoder, LegacySingleSceneBackbone
        interface = torch.load(p["interface"], map_location="cpu", weights_only=False)
        decoder = torch.load(p["decoder_checkpoint"], map_location="cpu", weights_only=False)
        interface_meta = {k: v for k, v in interface.items() if not isinstance(v, dict)}
        encoder = LegacySingleSceneBackbone()
        encoder.load_state_dict(interface["encoder_state_dict"])
        dpsi = ContinuousPoseDecoder()
        dpsi.load_state_dict(interface["pose_decoder_state_dict"])
        decoder_equal = all(torch.equal(interface["pose_decoder_state_dict"][k], decoder["model"][k]) for k in decoder["model"])
        x = torch.zeros(1, 3, 128, 128)
        with torch.no_grad():
            loc, view = encoder(x)
            decoded = dpsi(torch.cat((loc, view), dim=-1))
        interface_shapes = {"location": list(loc.shape), "view": list(view.shape), "concat": [1, int(loc.shape[-1] + view.shape[-1])], "decoder_output": list(decoded.shape)}
        check("interface_encoder_loads", True, str(interface.get("encoder_architecture")))
        check("interface_decoder_loads", True, str(interface.get("pose_decoder_architecture")))
        check("code_dim_192", interface.get("code_dim") == 192 and interface_shapes["concat"] == [1, 192], str(interface_shapes))
        check("decoder_matches_interface", decoder_equal, f"interface_step={interface.get('pose_decoder_checkpoint_step')}, checkpoint_step={decoder.get('step')}")
        check("physical_pose_readout_shape", interface_shapes["decoder_output"] == [1, 4], str(interface_shapes))
    except Exception as exc:
        check("interface_loads", False, type(exc).__name__ + ": " + str(exc))

    source = (ROOT / "scripts/evaluate_e3_protocol_v2_unknown_pose.py").read_text(encoding="utf-8")
    direct_block = source.rsplit("def direct_unknown_pose(encoder", 1)[-1].split("def pose_metrics", 1)[0]
    check("direct_path_uses_dpsi", "decode_pose" in direct_block and "dpsi" in direct_block, "direct path calls frozen decoder and decode_pose")
    check("direct_path_has_no_gt_initialization", "make_noisy" not in direct_block and "gt_poses" not in direct_block, "no GT/noisy initialization in direct path")
    check("no_test_time_refinement", config.get("test_time_rgb_refinement") is False and "render_loss" not in direct_block, "test RGB render refinement disabled")
    check("formal_gsplat_only", config.get("renderer_backend") == "gsplat" and "backend=\"gsplat\"" in source, "formal renderer contract")

    protected = {}
    for name, path in {
        "historical_e3_checkpoint": p["checkpoint"],
        "step12_interface": p["interface"],
        "step12_decoder": p["decoder_checkpoint"],
        "historical_e3_summary": ROOT / "outputs/LiePoseGS/step13/core_v1/summary.json",
        "e3_protocol_v1_config": ROOT / "configs/E3_protocol_v1.json",
    }.items():
        if path.exists():
            protected[str(path.relative_to(ROOT))] = sha256(path)
    check("protected_fingerprints", len(protected) >= 4, f"count={len(protected)}")

    result = {
        "protocol_version": config["protocol_version"],
        "status": "audit_passed" if all(row["passed"] for row in checks) else "audit_failed",
        "checks": checks,
        "interface_metadata": interface_meta,
        "interface_shapes": interface_shapes,
        "decoder_interface_equal": decoder_equal,
        "protected_sha256": protected,
        "gpu_required": True,
        "manual_checks_required": [
            "Run with CUDA_VISIBLE_DEVICES matching the configured physical GPU.",
            "Confirm torch.cuda.is_available() and gsplat CUDA backend before formal smoke.",
            "Inspect runtime audit fields to verify GT is loaded only after direct prediction for modes A/B.",
        ],
    }
    write_json(output / "protocol_audit.json", result)
    return result


def gpu_gate(config: dict[str, Any]) -> dict[str, Any]:
    import torch
    visible = __import__("os").environ.get("CUDA_VISIBLE_DEVICES")
    expected = str(config.get("physical_gpu", 3))
    passed = visible == expected and torch.cuda.is_available() and torch.cuda.device_count() >= 1
    detail = {"CUDA_VISIBLE_DEVICES": visible, "expected_physical_gpu": expected, "cuda_available": bool(torch.cuda.is_available()), "device_count": int(torch.cuda.device_count())}
    if passed:
        detail["device_name"] = torch.cuda.get_device_name(0)
    return {"passed": passed, "detail": detail}


def direct_unknown_pose(encoder, dpsi, images, torch):
    with torch.no_grad():
        normalized = images.permute(0, 3, 1, 2) * 2.0 - 1.0
        location, view = encoder(normalized)
        physical = dpsi(torch.cat((location, view), dim=-1))
        from src.pose_encoder import decode_pose
        predicted = decode_pose(physical)
    return predicted, {"location_shape": list(location.shape), "view_shape": list(view.shape), "concat_dim": int(location.shape[-1] + view.shape[-1]), "decoder_output_shape": list(physical.shape)}


def pose_metrics(predicted, gt, torch):
    translation = torch.linalg.vector_norm(predicted[:, :2] - gt[:, :2], dim=-1)
    yaw = torch.remainder(predicted[:, 2] - gt[:, 2] + 180.0, 360.0) - 180.0
    return {
        "translation_rmse_m": float(torch.sqrt(torch.mean(translation.square())).cpu()),
        "translation_mae_m": float(torch.mean(translation).cpu()),
        "rotation_geodesic_rmse_degree": float(torch.sqrt(torch.mean(yaw.square())).cpu()),
        "rotation_geodesic_mae_degree": float(torch.mean(yaw.abs()).cpu()),
    }


def render_metrics(model, poses, targets, image_ids, config, device, perceptual):
    import numpy as np
    from src.gs.losses import psnr, ssim
    from src.gs.renderer import render_gaussians
    rows = []
    with device["torch"].no_grad():
        for idx, image_id in enumerate(image_ids):
            pred = render_gaussians(model.render_tensors(), poses[idx:idx + 1], config["width"], config["height"], backend="gsplat", background=config["background"]).clamp(0, 1)
            row = {"image_id": int(image_id), "PSNR": float(psnr(pred, targets[idx:idx + 1])), "SSIM": float(ssim(pred, targets[idx:idx + 1]))}
            if perceptual is not None:
                row["LPIPS"] = float(perceptual(pred.permute(0, 3, 1, 2), targets[idx:idx + 1].permute(0, 3, 1, 2), normalize=True).mean())
            rows.append(row)
    keys = ["PSNR", "SSIM"] + (["LPIPS"] if perceptual is not None else [])
    return {"mean": {key: float(np.mean([row[key] for row in rows])) for key in keys}, "per_image": rows}


def camera_sensitivity(model, pose, config, torch):
    from src.gs.losses import l1_loss
    from src.gs.renderer import render_gaussians
    perturbations = {"x_plus_0.05m": [0.05, 0.0, 0.0], "z_plus_0.05m": [0.0, 0.05, 0.0], "yaw_plus_5deg": [0.0, 0.0, 5.0]}
    base = pose.detach().clone()
    with torch.no_grad():
        base_render = render_gaussians(model.render_tensors(), base, config["width"], config["height"], backend="gsplat", background=config["background"])
        rows = []
        for name, delta in perturbations.items():
            shifted = base + base.new_tensor([delta])
            shifted_render = render_gaussians(model.render_tensors(), shifted, config["width"], config["height"], backend="gsplat", background=config["background"])
            difference = float((base_render - shifted_render).abs().mean())
            rows.append({"perturbation": name, "mean_abs_render_difference": difference, "changed": difference > 1e-8})
    return {"passed": all(row["changed"] for row in rows), "rows": rows, "renderer_backend": "gsplat", "camera_pose_source": "direct_unknown_pose_prediction"}


def runtime_smoke(config, output, mode, seed, test_limit_override=None):
    import torch
    from scripts.train_3dgs import load_poses, load_target_images
    from src.data.mp3d_dataset import MP3DDataset
    from src.gs.gaussian_model import GaussianModel
    from src.gs.lie_constraints import FrozenPoseConstraints
    from src.pose_encoder import ContinuousPoseDecoder, LegacySingleSceneBackbone
    import lpips

    gate = gpu_gate(config)
    if not gate["passed"]:
        sensitivity = {"protocol_version": config["protocol_version"], "status": "blocked_gpu_unavailable",
                       "passed": False, "gpu_gate": gate,
                       "reason": "Formal camera sensitivity requires the configured physical GPU and gsplat CUDA; CPU reference is not accepted."}
        write_json(output / "render_camera_sensitivity.json", sensitivity)
        result = {"protocol_version": config["protocol_version"], "status": "blocked_gpu_unavailable", "gpu_gate": gate, "mode": mode, "training_started": False, "render_camera_sensitivity": sensitivity}
        write_json(output / "smoke_summary.json", result)
        return result
    torch_device = torch.device("cuda:0")
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(torch_device)
    p = paths(config)
    dataset = MP3DDataset(p["dataset_root"])
    split = read_json(p["dataset_root"] / "split.json")
    limit = int(config["test_limit"] if test_limit_override is None else test_limit_override)
    image_ids = [int(x) for x in split["test"][:limit]]
    images = load_target_images(dataset, image_ids, config["width"], config["height"], torch_device)
    interface = torch.load(p["interface"], map_location="cpu", weights_only=False)
    encoder = LegacySingleSceneBackbone().to(torch_device).eval()
    encoder.load_state_dict(interface["encoder_state_dict"])
    dpsi = ContinuousPoseDecoder().to(torch_device).eval()
    dpsi.load_state_dict(interface["pose_decoder_state_dict"])
    for parameter in list(encoder.parameters()) + list(dpsi.parameters()):
        parameter.requires_grad_(False)
    predicted, interface_runtime = direct_unknown_pose(encoder, dpsi, images, torch)

    checkpoint = torch.load(p["checkpoint"], map_location=torch_device, weights_only=False)
    model = GaussianModel.from_checkpoint(checkpoint, torch_device).eval()
    perceptual = lpips.LPIPS(net=config["lpips_net"], version="0.1", verbose=False).to(torch_device).eval().requires_grad_(False)
    gt = load_poses(dataset, image_ids, torch_device)
    pose = None if mode == "oracle_camera" else pose_metrics(predicted, gt, torch)
    sensitivity = camera_sensitivity(model, predicted[:1], config, torch)
    write_json(output / "render_camera_sensitivity.json", sensitivity)
    render = None
    if mode in ("estimated_camera_unknown_pose", "oracle_camera"):
        camera = predicted if mode == "estimated_camera_unknown_pose" else gt
        render = render_metrics(model, camera, images, image_ids, config, {"torch": torch}, perceptual)
    runtime_seconds = time.perf_counter() - started if "started" in locals() else None
    peak_memory = int(torch.cuda.max_memory_allocated(torch_device)) if torch.cuda.is_available() else None
    result = {
        "protocol_version": config["protocol_version"], "status": "completed", "mode": mode,
        "image_ids": image_ids, "sample_count": len(image_ids), "seed": seed, "pose_metrics": pose, "render_metrics": render,
        "runtime_seconds": runtime_seconds, "peak_cuda_memory_bytes": peak_memory,
        "interface_runtime": interface_runtime, "gpu_gate": gate,
        "audit": {"test_gt_used_for_initialization": False, "test_gt_used_in_objective": False,
                   "test_gt_used_for_checkpoint_selection": False, "test_rgb_used_for_pose_readout": True,
                   "test_target_pixels_used_for_pose_optimization": False, "oracle_camera": mode == "oracle_camera",
                   "test_time_rgb_refinement": False, "training_started": False},
        "camera_sensitivity_passed": sensitivity["passed"],
    }
    output_name = "smoke_summary.json" if test_limit_override is None else f"full_{mode}_summary.json"
    write_json(output / output_name, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/E3_protocol_v2_unknown_pose.json")
    parser.add_argument("--mode", choices=["direct_unknown_pose", "estimated_camera_unknown_pose", "oracle_camera"], default="direct_unknown_pose")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true", help="run the selected mode on the full test split")
    parser.add_argument("--full-all", action="store_true", help="run all three modes on the full test split")
    args = parser.parse_args()
    config = read_json(args.config.resolve())
    output = resolve(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    audit = audit_protocol(args.config.resolve(), output)
    if not audit["status"] == "audit_passed":
        print(json.dumps(audit, indent=2))
        return 2
    if args.audit_only:
        print(json.dumps(audit, indent=2))
        return 0
    if args.smoke:
        result = runtime_smoke(config, output, args.mode, 0)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] in {"completed", "blocked_gpu_unavailable"} else 3
    if args.full or args.full_all:
        modes = ["direct_unknown_pose", "estimated_camera_unknown_pose", "oracle_camera"] if args.full_all else [args.mode]
        results = {}
        split = read_json(paths(config)["dataset_root"] / "split.json")
        for mode in modes:
            results[mode] = runtime_smoke(config, output, mode, 0, test_limit_override=len(split["test"]))
            if results[mode]["status"] != "completed":
                break
        overall = {"protocol_version": config["protocol_version"], "status": "completed" if all(v.get("status") == "completed" for v in results.values()) and len(results) == len(modes) else "blocked_or_failed", "modes": results, "test_count": len(split["test"]), "training_started": False}
        write_json(output / "full_summary.json", overall)
        print(json.dumps(overall, indent=2))
        return 0 if overall["status"] == "completed" else 3
    raise SystemExit("Use --audit-only, --smoke, --full, or --full-all.")


if __name__ == "__main__":
    main()
