#!/usr/bin/env python3
"""Step 15C: isolated strict-trajectory E4 experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_e2_po3dgs import pose_metrics
from scripts.run_step13_lieposegs import (
    evaluate_render, gradient_checks, train_run, write,
)
from scripts.train_3dgs import load_poses, load_target_images
from src.data.deep_lie_pretrain_a import sha256
from src.data.mp3d_dataset import MP3DDataset
from src.gs.gaussian_model import GaussianModel
from src.gs.trajectory_lie_constraints import TrajectoryFrozenPoseConstraints


def read_json(path):
    return json.loads(Path(path).read_text())


def strict_trajectory_graph(metadata, train_ids):
    train_ids = set(map(int, train_ids))
    rows = []
    for first, second in zip(metadata["frames"], metadata["frames"][1:]):
        if int(first["image_id"]) in train_ids and int(second["image_id"]) in train_ids:
            rows.append({"image_ids": [int(first["image_id"]), int(second["image_id"])],
                         "sample_indices": [int(first["sample_index"]), int(second["sample_index"])]})
    return rows


def build_index_graph(edges, train_ids):
    index = {int(image_id): i for i, image_id in enumerate(train_ids)}
    return torch.tensor([[index[e["image_ids"][0]], index[e["image_ids"][1]]] for e in edges], dtype=torch.long)


def edge_sampling_counts(seed, edges, iterations):
    generator = torch.Generator().manual_seed(seed + 1300)
    values = [int(torch.randint(len(edges), (1,), generator=generator)) for _ in range(iterations)]
    counts = Counter(values)
    return {"iterations": iterations, "unique_edges_sampled": len(counts),
            "min_samples_per_edge": min(counts.values()), "max_samples_per_edge": max(counts.values()),
            "mean_samples_per_edge": float(np.mean(list(counts.values()))),
            "all_edges_sampled": len(counts) == len(edges),
            "counts": {str(i): int(counts.get(i, 0)) for i in range(len(edges))}}


def audit_relative_geometry(constraints, poses, edges, device):
    with torch.no_grad():
        delta_world, yaw, relative, expected = constraints.relative_world_delta(poses, edges)
        local_world_error = (delta_world - expected).abs().max()
        source = poses[edges[:, 0]]
        target = poses[edges[:, 1]]
        source_c2w = __import__("src.cameras.planar_camera", fromlist=["pose_to_c2w"]).pose_to_c2w(source[:, 0], source[:, 1], source[:, 2])
        target_c2w = __import__("src.cameras.planar_camera", fromlist=["pose_to_c2w"]).pose_to_c2w(target[:, 0], target[:, 1], target[:, 2])
        recovered = source_c2w @ relative
    return {"device": str(device), "finite": bool(torch.isfinite(relative).all()),
            "local_to_world_max_abs": float(local_world_error),
            "roundtrip_max_abs": float((recovered - target_c2w).abs().max()),
            "yaw_range": [float(yaw.min()), float(yaw.max())],
            "relative_y_range_max_abs": float(relative[:, 1, 3].abs().max())}


def fairness_audit(core_protocol, config, output, train_ids):
    split = read_json(ROOT / config["dataset_root"] / "split.json")
    train_set, val_set, test_set = set(train_ids), set(core_protocol["val_ids"]), set(core_protocol["test_ids"])
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError("Split overlap")
    manifest = read_json(ROOT / config["manifest"])
    if sha256(ROOT / config["manifest"]) != config["expected_manifest_sha256"]:
        raise ValueError("Manifest hash changed")
    dataset = MP3DDataset(ROOT / config["dataset_root"])
    train_hash = {sha256(dataset.image_path(i)) for i in train_set}
    holdout_hash = {sha256(dataset.image_path(i)) for i in val_set | test_set}
    if train_hash & holdout_hash:
        raise ValueError("Image hash leakage")
    if not train_set <= set(split["train"]):
        raise ValueError("Trajectory E4 train node outside dev500 train split")
    return {"train_count": len(train_set), "val_count": len(val_set), "test_count": len(test_set),
            "train_val_test_ids_disjoint": True, "train_holdout_hashes_disjoint": True,
            "manifest_sha256": sha256(ROOT / config["manifest"]), "manifest_record_count": len(manifest["records"]),
            "test_used_for_selection": False, "GT_optimizer_targets": False,
            "note": "Test images and labels are loaded only after common lambda selection is frozen."}


def make_config(core, formal):
    base = read_json(core / "config.json")
    result = dict(base)
    result.update({k: v for k, v in formal.items() if k in {
        "output_dir", "iterations", "warmup", "pose_lr_decay_end", "lambda_loc", "lambda_view",
        "lambda_prior", "gaussian_learning_rates", "lambda_dssim", "background", "batch_size",
        "num_gaussians", "width", "height", "validation_every", "checkpoint_every", "log_every"
    }})
    result["output_dir"] = formal["output_dir"]
    return result


def run_evaluation(path, dataset, config, protocol, train_gt, train_images, val_poses, val_images, test_poses, test_images, device, perceptual):
    best = torch.load(path / "best_val.pt", map_location=device, weights_only=False)
    model = GaussianModel.from_checkpoint(best, device).eval()
    metrics = {"selected_step": best["iteration"],
               "selected_pose": pose_metrics(best["optimized_poses"], train_gt),
               "train_optimized_camera": evaluate_render(model, best["optimized_poses"], train_images, config, perceptual),
               "val_GT_camera": evaluate_render(model, val_poses, val_images, config, perceptual),
               "test_GT_camera": evaluate_render(model, test_poses, test_images, config, perceptual),
               "not_pose_free": True, "test_used_for_selection": False,
               "test_gt_usage": "fixed GT camera rendering diagnostic and pose-error reference only"}
    write(path / "evaluation.json", metrics)
    return metrics


def aggregate(rows, field):
    values = [float(row[field]) for row in rows]
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}


def main(args):
    formal = read_json(args.config)
    core = ROOT / formal["core_output"]
    output = ROOT / formal["output_dir"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty {output}")
    output.mkdir(parents=True)
    device = torch.device(args.device)
    if os_environ("CUDA_VISIBLE_DEVICES") != "3" or os_environ("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Physical GPU 3 must be exposed as cuda:0")

    core_protocol = read_json(core / "data_protocol.json")
    core_config = read_json(core / "config.json")
    metadata = read_json(ROOT / formal["dataset_root"] / "metadata.json")
    train_ids = [int(x) for x in core_protocol["train_ids"]]
    val_ids = [int(x) for x in core_protocol["val_ids"]]
    test_ids = [int(x) for x in core_protocol["test_ids"]]
    trajectory_edges = strict_trajectory_graph(metadata, train_ids)
    edge_tensor_cpu = build_index_graph(trajectory_edges, train_ids)
    covered = set(edge_tensor_cpu.flatten().tolist())
    graph_info = {"train_nodes": len(train_ids), "edges": len(trajectory_edges), "covered_nodes": len(covered),
                  "isolated_nodes": len(train_ids) - len(covered), "expected_edges": 148,
                  "expected_covered_nodes": 222, "expected_isolated_nodes": 46,
                  "passed": len(trajectory_edges) == 148 and len(covered) == 222 and len(train_ids) - len(covered) == 46,
                  "cross_holdout_edges": 0, "direction": "increasing original sample_index"}
    if not graph_info["passed"]:
        write(output / "blocked.json", {"reason": "Strict trajectory graph statistics mismatch", "graph": graph_info})
        raise RuntimeError(graph_info)
    write(output / "trajectory_graph.json", {**graph_info, "edges": trajectory_edges,
                                               "index_edges": edge_tensor_cpu.tolist()})
    fairness = fairness_audit(core_protocol, formal, output, train_ids)
    write(output / "fairness_audit.json", fairness)

    config = make_config(core, formal)
    dataset = MP3DDataset(ROOT / formal["dataset_root"])
    train_gt = load_poses(dataset, train_ids, device)
    train_images = load_target_images(dataset, train_ids, formal["width"], formal["height"], device)
    val_poses = load_poses(dataset, val_ids, device)
    val_images = load_target_images(dataset, val_ids, formal["width"], formal["height"], device)
    constraints = TrajectoryFrozenPoseConstraints(ROOT / formal["interface"], ROOT / formal["direct_checkpoint"], device)
    features = constraints.encode_images(train_images)
    edges = edge_tensor_cpu.to(device)
    relative_cpu = audit_relative_geometry(constraints, train_gt.cpu(), edges.cpu(), torch.device("cpu"))
    relative_gpu = audit_relative_geometry(constraints, train_gt, edges, device)
    # Training poses are float32; Step 15B's float64 contract is separately
    # verified. This threshold covers only expected float32 round-off.
    if relative_cpu["local_to_world_max_abs"] > 1e-6 or relative_cpu["roundtrip_max_abs"] > 1e-6:
        raise RuntimeError("T_ij local-to-world conversion failed")
    if relative_gpu["local_to_world_max_abs"] > 1e-6 or relative_gpu["roundtrip_max_abs"] > 1e-6:
        raise RuntimeError("GPU T_ij local-to-world conversion failed")

    # Use the existing gradient audit on the real trajectory motion function.
    initial_probe = train_gt.detach().clone()
    probe_model = GaussianModel.initialize(initial_probe, formal["num_gaussians"], 0, "rgb", device=device)
    audit = gradient_checks(constraints, features, edges, initial_probe, probe_model, train_images, config)
    if not audit["passed"] or not all(not p.requires_grad and p.grad is None for p in constraints.parameters()):
        raise RuntimeError("Trajectory E4 gradient/frozen-parameter preflight failed")
    del probe_model
    write(output / "preflight.json", {"graph": graph_info, "relative_cpu": relative_cpu, "relative_gpu": relative_gpu,
                                       "gradient_audit": audit, "frozen_parameters": True,
                                       "representation_checkpoint": str(ROOT / formal["interface"]),
                                       "pose_encoder_checkpoint": str(ROOT / formal["direct_checkpoint"]),
                                       "cuda_device": str(device), "physical_gpu": 3})

    data = train_gt, train_images, val_poses, val_images
    smoke_dir = output / "smoke"
    smoke = train_run(config, "E4", 0, formal["noise_conditions"][0],
                      {"code": 100.0, "motion": 0.1, "direct": 0.0},
                      [0.003, 0.3], data, constraints, features, edges,
                      smoke_dir, formal["smoke_iterations"], formal["smoke_warmup"], final=False)
    if smoke["nan_or_inf"] or not math.isfinite(smoke["best_val_render_loss"]):
        write(output / "blocked.json", {"reason": "Trajectory E4 smoke test produced nonfinite values", "summary": smoke})
        raise RuntimeError("Trajectory E4 smoke test failed")
    write(output / "smoke_summary.json", {**smoke, "lambda_lie": 0.1, "passed": True,
                                          "unet_or_pose_encoder_updated": False})

    search_root = output / "search"
    search_root.mkdir()
    search_summaries = []
    for noise_index, noise in enumerate(formal["noise_conditions"]):
        for seed in formal["search_seeds"]:
            for lambda_lie in formal["lambda_lie_candidates"]:
                run_dir = search_root / f"noise{noise_index}_seed{seed}_lambda{lambda_lie:g}"
                summary = train_run(config, "E4", seed, noise,
                                    {"code": 100.0, "motion": lambda_lie, "direct": 0.0},
                                    [0.003, 0.3], data, constraints, features, edges,
                                    run_dir, formal["iterations"], formal["warmup"], final=True)
                summary["lambda_lie"] = lambda_lie
                summary["edge_sampling"] = edge_sampling_counts(seed, edge_tensor_cpu, formal["iterations"])
                write(run_dir / "trajectory_summary.json", summary)
                search_summaries.append(summary)
    write(output / "search_summaries.json", search_summaries)
    by_lambda = {}
    for value in formal["lambda_lie_candidates"]:
        rows = [r for r in search_summaries if r["lambda_lie"] == value]
        by_lambda[str(value)] = {"mean_best_val_render_loss": float(np.mean([r["best_val_render_loss"] for r in rows])),
                                 "std_best_val_render_loss": float(np.std([r["best_val_render_loss"] for r in rows], ddof=1)),
                                 "runs": len(rows)}
    selected_lambda = min(formal["lambda_lie_candidates"], key=lambda value: by_lambda[str(value)]["mean_best_val_render_loss"])
    selection = {"selected_lambda_lie": selected_lambda, "rule": formal["selection_rule"],
                 "test_used": False, "candidates": by_lambda}
    write(output / "validation_selection.json", selection)

    # Test data is loaded only after the common validation lambda is frozen.
    test_poses = load_poses(dataset, test_ids, device)
    test_images = load_target_images(dataset, test_ids, formal["width"], formal["height"], device)
    import lpips
    perceptual = lpips.LPIPS(net="vgg", version="0.1", verbose=False).to(device).eval().requires_grad_(False)
    final_records = []
    for noise_index, noise in enumerate(formal["noise_conditions"]):
        for seed in formal["seeds"]:
            run_dir = output / "final_runs" / f"noise{noise_index}_seed{seed}_lambda{selected_lambda:g}"
            if seed in formal["search_seeds"]:
                source = search_root / f"noise{noise_index}_seed{seed}_lambda{selected_lambda:g}"
                run_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source, run_dir)
            else:
                run_dir.parent.mkdir(parents=True, exist_ok=True)
                train_run(config, "E4", seed, noise,
                          {"code": 100.0, "motion": selected_lambda, "direct": 0.0},
                          [0.003, 0.3], data, constraints, features, edges,
                          run_dir, formal["iterations"], formal["warmup"], final=True)
            metrics = run_evaluation(run_dir, dataset, config, core_protocol, train_gt, train_images,
                                     val_poses, val_images, test_poses, test_images, device, perceptual)
            summary = read_json(run_dir / "summary.json")
            final_records.append({"seed": seed, "noise": noise, "pose": metrics["selected_pose"],
                                  "val": metrics["val_GT_camera"]["mean"], "test": metrics["test_GT_camera"]["mean"],
                                  "initial_pose": summary["initial_pose"], "seconds": summary["seconds"],
                                  "peak_allocated_bytes": summary["peak_allocated_bytes"],
                                  "selected_step": metrics["selected_step"],
                                  "edge_sampling": edge_sampling_counts(seed, edge_tensor_cpu, formal["iterations"])})

    groups = []
    for noise in formal["noise_conditions"]:
        subset = [r for r in final_records if r["noise"] == noise]
        group = {"noise": noise, "method": "E4_trajectory", "n_seeds": len(subset), "aggregate": {}}
        for field in ("pose", "val", "test", "initial_pose", "seconds", "peak_allocated_bytes"):
            if isinstance(subset[0][field], dict):
                keys = subset[0][field].keys()
                group["aggregate"][field] = {k: aggregate([{k: r[field][k]} for r in subset], k) for k in keys}
            else:
                group["aggregate"][field] = aggregate([{"value": r[field]} for r in subset], "value")
        groups.append(group)
    write(output / "summary.json", {"status": "completed", "selected_lambda_lie": selected_lambda,
                                     "groups": groups, "runs": final_records, "test_used_for_selection": False,
                                     "protocol": formal["protocol"], "graph": graph_info,
                                     "limitations": ["46 strict-trajectory train nodes are isolated and receive no motion edge loss.",
                                                     "This is noisy-GT initialization pose optimization, not pose-free inference.",
                                                     "Test renders use fixed GT cameras as an oracle-camera diagnostic."]})

    # Paper-facing comparison table: preserve existing E0/E1/E2/E3 results and add trajectory E4.
    rows = []
    for label, path in (("E0", ROOT / "outputs/E0_GT_POSE/metrics.json"),
                        ("E1", ROOT / "outputs/E1_FIXED_NOISY/metrics.json")):
        if path.exists():
            d = read_json(path)
            rows.append({"method": label, "source": str(path), "PSNR": d.get("PSNR"), "SSIM": d.get("SSIM"), "LPIPS": d.get("LPIPS")})
    final_eval = ROOT / "outputs/LiePoseGS/step13/final_evaluation/summary.json"
    if final_eval.exists():
        d = read_json(final_eval)
        for method in ("E2", "E3"):
            for noise in formal["noise_conditions"]:
                g = next(x for x in d["groups"] if x["method"] == method and x["noise"] == noise)
                rows.append({"method": method, "noise_translation": noise["translation"], "noise_yaw": noise["yaw"],
                             "translation_rmse": g["aggregate"]["pose"]["translation_rmse"]["mean"],
                             "yaw_rmse_degree": g["aggregate"]["pose"]["yaw_rmse_degree"]["mean"],
                             "PSNR": g["aggregate"]["test"]["PSNR"]["mean"], "SSIM": g["aggregate"]["test"]["SSIM"]["mean"],
                             "LPIPS": g["aggregate"]["test"]["LPIPS"]["mean"]})
    for g in groups:
        rows.append({"method": "E4_trajectory", "noise_translation": g["noise"]["translation"], "noise_yaw": g["noise"]["yaw"],
                     "translation_rmse": g["aggregate"]["pose"]["translation_rmse"]["mean"],
                     "yaw_rmse_degree": g["aggregate"]["pose"]["yaw_rmse_degree"]["mean"],
                     "PSNR": g["aggregate"]["test"]["PSNR"]["mean"], "SSIM": g["aggregate"]["test"]["SSIM"]["mean"],
                     "LPIPS": g["aggregate"]["test"]["LPIPS"]["mean"]})
    if rows:
        fields = sorted({k for row in rows for k in row})
        with (ROOT / "results/main_pilot_table_trajectory_v1.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    report = ROOT / "results/E4_LIEPOSE_GS_trajectory_v1.md"
    report.write_text("# E4 LiePose-GS trajectory v1\n\n" +
                      f"- Strict trajectory edges: {len(trajectory_edges)}\n- Covered nodes: {len(covered)}/{len(train_ids)}\n"
                      f"- Selected lambda_lie: {selected_lambda}\n- Selection: validation only; test used for final reporting only\n"
                      "- Motion interface: T_ij local translation rotated back to world X-Z before A-adapt M_loc\n"
                      "- Protocol: noisy-GT initialization pose optimization, not pose-free\n"
                      "- Test rendering: fixed GT-camera oracle diagnostic, not GT-free inference\n\n"
                      "See `outputs/E4_LIEPOSE_GS/trajectory_v1/summary.json` for complete metrics and checkpoints.\n")
    write(output / "provenance.json", {"core_output": str(core), "legacy_modified": False,
                                       "manifest_sha256": sha256(ROOT / formal["manifest"]),
                                       "selected_lambda_lie": selected_lambda, "test_used_for_selection": False,
                                       "created_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"status": "completed", "selected_lambda_lie": selected_lambda,
                      "output": str(output), "final_runs": len(final_records), "groups": groups}, indent=2))


def os_environ(key):
    import os
    return os.environ.get(key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step15c_trajectory_e4.json")
    parser.add_argument("--device", default="cuda:0")
    main(parser.parse_args())
