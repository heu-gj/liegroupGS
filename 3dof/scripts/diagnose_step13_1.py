#!/usr/bin/env python3
"""Audit Step 13 motion constraints without changing the formal experiments."""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_e2_po3dgs import make_batch_generator, select_batch
from scripts.run_step13_lieposegs import gaussian_optimizer, loss_terms, write
from scripts.train_3dgs import load_poses, load_target_images
from src.data.deep_lie_pretrain_a import sha256
from src.data.mp3d_dataset import MP3DDataset
from src.gs.gaussian_model import GaussianModel
from src.gs.lie_constraints import FrozenPoseConstraints
from src.gs.losses import render_loss
from src.gs.renderer import render_gaussians


def read_json(path):
    return json.loads(Path(path).read_text())


def mean_std(values):
    values = [float(x) for x in values]
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def aggregate_pairs(summary):
    rows = []
    for group in summary["groups"]:
        for run in group["runs"]:
            rows.append({"method": group["method"], "noise": group["noise"], **run})
    paired = []
    keys = [
        ("pose", "translation_rmse"), ("pose", "translation_mae"),
        ("pose", "yaw_rmse_degree"), ("pose", "yaw_mae_degree"),
        ("test", "PSNR"), ("test", "SSIM"), ("test", "LPIPS"),
    ]
    for noise in sorted({tuple(sorted(r["noise"].items())) for r in rows}):
        condition = dict(noise)
        by_seed = {}
        for row in rows:
            if row["noise"] == condition:
                by_seed.setdefault(row["seed"], {})[row["method"]] = row
        for seed, methods in sorted(by_seed.items()):
            if not all(m in methods for m in ("E2", "E3", "E4", "DirectPose")):
                continue
            item = {"noise": condition, "seed": seed}
            for section, key in keys:
                for method, baseline in (("E3_vs_E2", ("E3", "E2")),
                                         ("E4_vs_E3", ("E4", "E3")),
                                         ("DirectPose_vs_E3", ("DirectPose", "E3"))):
                    item[f"{method}_{section}_{key}"] = methods[baseline[0]][section][key] - methods[baseline[1]][section][key]
            paired.append(item)
    return paired


def fairness(root, summary):
    config = read_json(root / "config.json")
    rows = []
    for noise_index, noise in enumerate(config["noise_conditions"]):
        for seed in config["seeds"]:
            protocols = [read_json(root / "experiments" / f"noise{noise_index}_seed{seed}_{m}" / "protocol.json")
                         for m in config["methods"]]
            rows.append({
                "noise": noise, "seed": seed,
                "same_initial_gaussians": len({p["initial_gaussian_sha256"] for p in protocols}) == 1,
                "same_initial_poses": all(p["initial_poses"] == protocols[0]["initial_poses"] for p in protocols),
                "same_pose_lrs": all(p["pose_lrs"] == protocols[0]["pose_lrs"] for p in protocols),
                "same_iterations": all(p["iterations"] == protocols[0]["iterations"] for p in protocols),
                "same_train_size": len({len(p["initial_poses"]) for p in protocols}) == 1,
                "GT_optimizer_targets_all_false": all(p["GT_optimizer_targets"] is False for p in protocols),
            })
    return rows


def graph_audit(root, config):
    graph = read_json(root / "rgb_pair_graph.json")
    edges = [tuple(e["indices"]) for e in graph["selected_edges"]]
    edge_set = set(tuple(sorted(e)) for e in edges)
    degrees = Counter(i for e in edges for i in e)
    dataset = MP3DDataset(ROOT / config["dataset_root"])
    train_ids = graph["train_ids"]
    poses = [dataset.pose(i) for i in train_ids]
    edge_delta = []
    for a, b in edges:
        pa, pb = np.asarray(poses[a], dtype=np.float64), np.asarray(poses[b], dtype=np.float64)
        dyaw = (pb[2] - pa[2] + 180.0) % 360.0 - 180.0
        edge_delta.append({"translation_magnitude": float(np.linalg.norm(pb[:2] - pa[:2])),
                           "yaw_abs_degree": abs(float(dyaw)), "dx": float(pb[0] - pa[0]), "dz": float(pb[1] - pa[1])})
    qualities = graph["selected_edges"]
    stored_covered = int(graph.get("covered_train_images", -1))
    actual_covered = len(degrees)
    return {
        "selected_edges": len(edges),
        "unique_undirected_edges": len(edge_set),
        "self_edges": sum(a == b for a, b in edges),
        "covered_images": len(degrees),
        "uncovered_images": len(train_ids) - len(degrees),
        "stored_covered_images": stored_covered,
        "stored_vs_actual_coverage_mismatch": stored_covered != actual_covered,
        "degree": {"min": min(degrees.values()), "max": max(degrees.values()),
                   "mean": float(np.mean(list(degrees.values()))), "histogram": dict(sorted(Counter(degrees.values()).items()))},
        "quality": {k: mean_std([e[k] for e in qualities]) for k in ("inliers", "inlier_ratio", "median_pixel_displacement")},
        "posthoc_pose_delta_audit_not_used_for_training": {
            "translation_magnitude": mean_std([e["translation_magnitude"] for e in edge_delta]),
            "yaw_abs_degree": mean_std([e["yaw_abs_degree"] for e in edge_delta]),
            "near_zero_translation_count": sum(e["translation_magnitude"] < 1e-4 for e in edge_delta),
            "large_yaw_over_90_count": sum(e["yaw_abs_degree"] > 90.0 for e in edge_delta),
        },
        "evidence_limitations": graph["limitations"],
    }


def sample_audit(root, config):
    result = []
    n_edges = len(read_json(root / "rgb_pair_graph.json")["selected_edges"])
    iterations = config["iterations"]
    for noise_index, noise in enumerate(config["noise_conditions"]):
        for seed in config["seeds"]:
            generator, permutation, cursor = make_batch_generator(seed)
            edge_generator = torch.Generator().manual_seed(seed + 1300)
            counts = Counter()
            for _ in range(iterations):
                permutation, _, cursor = select_batch(generator, permutation, cursor, len(permutation), config["batch_size"])
                counts[int(torch.randint(n_edges, (1,), generator=edge_generator))] += 1
            values = [counts[i] for i in range(n_edges)]
            result.append({"noise": noise, "seed": seed, "iterations": iterations,
                           "unique_edges_sampled": sum(x > 0 for x in values),
                           "min_samples_per_edge": min(values), "max_samples_per_edge": max(values),
                           "mean_samples_per_edge": float(np.mean(values)),
                           "sample_count_histogram": dict(sorted(Counter(values).items()))})
    return result


def log_audit(root, config):
    out = []
    for noise_index, noise in enumerate(config["noise_conditions"]):
        for seed in config["seeds"]:
            for method in config["methods"]:
                d = read_json(root / "experiments" / f"noise{noise_index}_seed{seed}_{method}" / "summary.json")
                logs = d["logs"]
                rows = [r for r in logs if method == "E4" and "motion" in r["terms"]]
                motion = [r["terms"]["motion"] for r in rows]
                loc = [r["terms"]["motion_location"] for r in rows]
                view = [r["terms"]["motion_view"] for r in rows]
                render = [r["render_loss"] for r in rows]
                code = [r["terms"].get("code", 0.0) for r in rows]
                out.append({"noise": noise, "seed": seed, "method": method,
                            "logged_rows": len(rows), "motion": mean_std(motion) if motion else None,
                            "motion_location": mean_std(loc) if loc else None,
                            "motion_view": mean_std(view) if view else None,
                            "render_loss": mean_std(render) if render else None,
                            "code_loss": mean_std(code) if code else None,
                            "last_terms": logs[-1]["terms"], "seconds": d["seconds"],
                            "peak_allocated_bytes": d["peak_allocated_bytes"]})
    return out


def checkpoint_gradient_audit(root, config, device):
    graph = read_json(root / "rgb_pair_graph.json")
    edges = torch.tensor([e["indices"] for e in graph["selected_edges"]], device=device, dtype=torch.long)
    data_root = ROOT / config["dataset_root"]
    dataset = MP3DDataset(data_root)
    train_ids = graph["train_ids"]
    images = load_target_images(dataset, train_ids, 128, 128, device)
    constraints = FrozenPoseConstraints(ROOT / config["interface"], ROOT / config["direct_checkpoint"], device)
    features = constraints.encode_images(images)
    run = root / "experiments" / "noise0_seed0_E4"
    payload = torch.load(run / "best_val.pt", map_location=device, weights_only=False)
    model = GaussianModel.from_checkpoint(payload, device)
    poses = payload["optimized_poses"].detach().clone().requires_grad_(True)
    initial = payload["initial_poses"].to(device)
    protocol = payload["protocol"]
    weights = protocol["weights"]
    noise = protocol["noise"]
    config_runtime = payload["config"]
    generator, permutation, cursor = make_batch_generator(protocol["seed"])
    edge_generator = torch.Generator().manual_seed(protocol["seed"] + 1300)
    selected_step = 5000
    chosen = None; edge = None
    for step in range(1, selected_step + 1):
        permutation, chosen, cursor = select_batch(generator, permutation, cursor, len(poses), config_runtime["batch_size"])
        chosen = chosen.to(device)
        edge_id = int(torch.randint(len(edges), (1,), generator=edge_generator))
        edge = edges[edge_id:edge_id + 1]
    active = torch.unique(torch.cat((chosen, edge.flatten())))
    targets = images[active]
    rendered = render_gaussians(model.render_tensors(), poses[active], 128, 128, backend="gsplat", background=config_runtime["background"])
    render_value = render_loss(rendered, targets, config_runtime["lambda_dssim"])[0]
    extra_e3, terms_e3 = loss_terms("E3", constraints, poses, initial, active, edge, features, noise, config_runtime, {"code": weights["code"], "motion": 0.0, "direct": 0.0})
    extra_e4, terms_e4 = loss_terms("E4", constraints, poses, initial, active, edge, features, noise, config_runtime, weights)
    gradients = {}
    for label, value in (("render", render_value), ("E3_extra", extra_e3), ("motion_only", terms_e4["motion"] * weights["motion"]), ("E4_extra", extra_e4)):
        grad = torch.autograd.grad(value, poses, retain_graph=True)[0]
        gradients[label] = {"l2_by_axis": grad[active].square().sum(0).sqrt().detach().cpu().tolist(),
                            "l1_by_axis": grad[active].abs().sum(0).detach().cpu().tolist(),
                            "nonzero_endpoint_count": int((grad[edge.flatten()].abs().sum(-1) > 1e-12).sum())}
    render_grad = torch.autograd.grad(render_value, poses, retain_graph=True)[0][edge.flatten()]
    motion_grad = torch.autograd.grad(terms_e4["motion"] * weights["motion"], poses, retain_graph=True)[0][edge.flatten()]
    cos = F_cosine(render_grad, motion_grad)
    step_info = {
        "selected_step_replayed": selected_step, "chosen_batch_indices": chosen.tolist(), "edge_indices": edge.tolist(),
        "active_indices": active.tolist(), "render_loss": float(render_value.detach()),
        "terms_E3": {k: float(v.detach()) for k, v in terms_e3.items()},
        "terms_E4": {k: float(v.detach()) for k, v in terms_e4.items()},
        "gradients": gradients, "render_motion_gradient_cosine_per_endpoint": cos,
        "negative_cosine_fraction": float(sum(x < 0 for x in cos) / max(1, len(cos))),
        "note": "Fixed E4 best-validation checkpoint and identical replayed batch; no parameter update committed.",
    }
    # Isolate the camera update: restore the checkpoint Adam state, update only
    # the dimensionless pose variable once, and keep Gaussian parameters fixed.
    axis_rates = initial.new_tensor([protocol["pose_lrs"][0], protocol["pose_lrs"][0], protocol["pose_lrs"][1]])
    def one_camera_step(method, method_weights):
        delta = payload["pose_delta_dimensionless"].to(device).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([delta], lr=1.0)
        opt.load_state_dict(copy.deepcopy(payload["optimizer_pose"]))

        def evaluate(value):
            current = initial + value * axis_rates
            prediction = render_gaussians(model.render_tensors(), current[active], 128, 128,
                                          backend="gsplat", background=config_runtime["background"])
            photo = render_loss(prediction, targets, config_runtime["lambda_dssim"])[0]
            extra, terms = loss_terms(method, constraints, current, initial, active, edge, features,
                                      noise, config_runtime, method_weights)
            return photo + extra, photo, extra, current, terms

        before = evaluate(delta)
        before[0].backward()
        opt.step()
        with torch.no_grad():
            after = evaluate(delta)
        return {"before_total": float(before[0].detach()), "after_total": float(after[0].detach()),
                "before_render": float(before[1].detach()), "after_render": float(after[1].detach()),
                "before_extra": float(before[2].detach()), "after_extra": float(after[2].detach()),
                "pose_update_l2_active": float((after[3][active] - before[3][active]).norm()),
                "pose_update_l2_edge_endpoints": float((after[3][edge.flatten()] - before[3][edge.flatten()]).norm()),
                "terms_before": {k: float(v.detach()) for k, v in before[4].items()},
                "terms_after": {k: float(v.detach()) for k, v in after[4].items()}}

    step_info["camera_only_single_step"] = {
        "E3_motion_off": one_camera_step("E3", {"code": weights["code"], "motion": 0.0, "direct": 0.0}),
        "E4_motion_on": one_camera_step("E4", weights),
        "note": "One Adam camera update from the saved E4 checkpoint; Gaussian parameters were held fixed and no checkpoint was modified.",
    }
    return step_info


def F_cosine(a, b):
    denom = a.norm(dim=-1) * b.norm(dim=-1)
    return torch.where(denom > 1e-12, (a * b).sum(-1) / denom, torch.zeros_like(denom)).detach().cpu().tolist()


def main(args):
    root = Path(args.output)
    config = read_json(root / "config.json")
    summary = read_json(root / "summary.json")
    diagnosis = {
        "source_summary": str(root / "summary.json"),
        "formal_summary_status": summary["status"],
        "paired_results": aggregate_pairs(summary),
        "fairness": fairness(root, summary),
        "graph": graph_audit(root, config),
        "edge_sampling": sample_audit(root, config),
        "logs": log_audit(root, config),
        "protected_manifest_sha256": config["expected_manifest_sha256"],
        "manifest_sha256_current": sha256(ROOT / config["manifest"]),
        "test_used_for_selection": summary["protocol"]["test_used_for_tuning"],
    }
    weight_result = root.parent / "diagnosis_v1" / "weight_validation" / "weight_validation_best.json"
    if weight_result.exists():
        diagnosis["motion_weight_validation"] = read_json(weight_result)
    if args.device:
        diagnosis["checkpoint_gradient_audit"] = checkpoint_gradient_audit(root, config, torch.device(args.device))
    out = Path(args.diagnosis)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "diagnosis.json", diagnosis)
    print(json.dumps({"diagnosis": str(out / "diagnosis.json"), "edges": diagnosis["graph"]["selected_edges"],
                      "covered_images": diagnosis["graph"]["covered_images"],
                      "manifest_match": diagnosis["protected_manifest_sha256"] == diagnosis["manifest_sha256_current"],
                      "gradient_audit": "checkpoint_gradient_audit" in diagnosis}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/LiePoseGS/step13/core_v1")
    parser.add_argument("--diagnosis", type=Path, default=ROOT / "outputs/LiePoseGS/step13/diagnosis_v1")
    parser.add_argument("--device", default=None)
    main(parser.parse_args())
