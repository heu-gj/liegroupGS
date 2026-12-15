#!/usr/bin/env python3
"""Fair noisy-camera PO-3DGS comparisons with frozen supervised priors.

GT training poses are used only to synthesize initial noise and report errors.
Pair construction reads RGB pixels only. Test metrics are never used for
selection. All artifacts are isolated from historical experiments.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.mp3d_dataset import MP3DDataset
from src.data.deep_lie_pretrain_a import sha256
from src.gs.gaussian_model import GaussianModel
from src.gs.lie_constraints import FrozenPoseConstraints
from src.gs.losses import render_loss, psnr, ssim
from src.gs.renderer import render_gaussians, GSPLAT_VERSION
from scripts.run_e2_po3dgs import pose_metrics, select_batch, make_batch_generator
from scripts.train_3dgs import load_target_images, load_poses, make_noisy_poses, set_seed


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def atomic_save(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def prepare(config, output):
    source_hash = sha256(ROOT / config["manifest"])
    if source_hash != config["expected_manifest_sha256"]:
        raise ValueError("Audited manifest hash mismatch")
    split = json.loads((ROOT / config["dataset_root"] / "split.json").read_text())
    manifest = json.loads((ROOT / config["manifest"]).read_text())
    pool = {r["image_id"]: r for r in manifest["records"]}
    train_ids = [i for i in split["train"] if i in pool]
    val_receipt = json.loads((ROOT / config["eligible_val_manifest"]).read_text())
    val_ids = [r["image_id"] for r in val_receipt["records"]]
    if not set(val_ids) <= set(split["val"]):
        raise ValueError("Validation membership changed")
    if set(train_ids) & set(split["val"] + split["test"]):
        raise ValueError("Holdout ID in common train set")
    dataset = MP3DDataset(ROOT / config["dataset_root"])
    for i in train_ids:
        if tuple(dataset.pose(i)) != tuple(pool[i][k] for k in ("x", "z", "yaw_degree")):
            raise ValueError("Manifest pose differs from GS metadata")
    train_hash = {sha256(dataset.image_path(i)) for i in train_ids}
    train_pose = {tuple(dataset.pose(i)) for i in train_ids}
    for i in split["val"] + split["test"]:
        if sha256(dataset.image_path(i)) in train_hash or tuple(dataset.pose(i)) in train_pose:
            raise ValueError(f"Train/holdout full-pose or byte-image overlap: {i}")
    receipt = {
        "train_ids": train_ids, "val_ids": val_ids, "test_ids": split["test"],
        "counts": {"train": len(train_ids), "val": len(val_ids), "test": len(split["test"])},
        "excluded_original_train_ids": [i for i in split["train"] if i not in pool],
        "train_membership_rule": config["train_eligibility"],
        "pretraining_image_overlap": len(train_ids), "pretraining_labeled_images": len(pool),
        "legacy_test_overlap": "none by audited manifest membership",
        "same_scene_only": True, "test_used_for_tuning": False,
        "GT_camera_use": "train: noise generation and metrics only; val/test: fixed GT rendering explicitly reported",
        "manifest_sha256": source_hash,
    }
    write(output / "data_protocol.json", receipt)
    return dataset, receipt


def build_rgb_edges(dataset, ids, config, output):
    """SIFT mutual-ratio matches and homography inliers; never accesses pose()."""
    path = output / "rgb_pair_graph.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["train_ids"] != ids or saved["thresholds"] != config["pairing"]:
            raise ValueError("Existing pair graph provenance differs")
        return saved
    cfg = config["pairing"]
    cv2.setRNGSeed(1301)
    sift = cv2.SIFT_create(nfeatures=700, contrastThreshold=0.025)
    features = []
    for i in ids:
        image = np.array(dataset.load_image(i))
        keys, desc = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
        points = np.array([k.pt for k in keys], dtype=np.float32).reshape(-1, 2)
        features.append((points, desc))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    candidates = []
    tested = 0
    for a in range(len(ids)):
        pa, da = features[a]
        if da is None or len(da) < cfg["minimum_mutual_matches"]:
            continue
        for b in range(a + 1, len(ids)):
            pb, db = features[b]
            if db is None or len(db) < cfg["minimum_mutual_matches"]:
                continue
            tested += 1
            forward = {m.queryIdx: m.trainIdx for pair in matcher.knnMatch(da, db, k=2)
                       if len(pair) == 2 for m, n in [pair] if m.distance < cfg["ratio"] * n.distance}
            if len(forward) < cfg["minimum_mutual_matches"]:
                continue
            reverse = {m.queryIdx: m.trainIdx for pair in matcher.knnMatch(db, da, k=2)
                       if len(pair) == 2 for m, n in [pair] if m.distance < cfg["ratio"] * n.distance}
            mutual = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
            if len(mutual) < cfg["minimum_mutual_matches"]:
                continue
            source = np.array([pa[i] for i, _ in mutual])
            target = np.array([pb[j] for _, j in mutual])
            _, mask = cv2.findHomography(source, target, cv2.RANSAC, cfg["homography_reprojection_px"], maxIters=2000, confidence=0.999)
            if mask is None:
                continue
            mask = mask.ravel().astype(bool)
            n = int(mask.sum())
            if n < cfg["minimum_inliers"] or n / len(mutual) < cfg["minimum_inlier_ratio"]:
                continue
            coverage = [float(cv2.contourArea(cv2.convexHull(p[mask])) / (128 * 128)) for p in (source, target)]
            if min(coverage) < cfg["minimum_coverage"]:
                continue
            candidates.append({"indices": [a, b], "image_ids": [ids[a], ids[b]], "mutual_matches": len(mutual),
                               "inliers": n, "inlier_ratio": n / len(mutual), "coverage": coverage,
                               "median_pixel_displacement": float(np.median(np.linalg.norm(source[mask] - target[mask], axis=-1)))})
        if a % 40 == 0:
            print(json.dumps({"matching_row": a, "verified_edges_so_far": len(candidates)}), flush=True)
    degree = defaultdict(int)
    edges = []
    for row in sorted(candidates, key=lambda r: (-r["inliers"], -min(r["coverage"]))):
        a, b = row["indices"]
        if degree[a] >= cfg["max_edges_per_image"] or degree[b] >= cfg["max_edges_per_image"]:
            continue
        edges.append(row)
        degree[a] += 1; degree[b] += 1
    saved = {"train_ids": ids, "thresholds": cfg, "tested_rgb_pairs": tested,
             "verified_candidates": len(candidates), "selected_edges": edges,
             "covered_train_images": len(degree), "GT_used_for_pair_selection": False,
             "evidence": "mutual SIFT descriptor ratio plus RANSAC homography and spatial inlier coverage",
             "limitations": "Pixel-geometry overlap evidence, not timestamp/odometry or metrically verified relative motion; repetitive textures may remain. Homography accepts pure rotations and planar overlaps."}
    write(path, saved)
    return saved


def gaussian_optimizer(model, config):
    return torch.optim.Adam([{"params": [p], "lr": config["gaussian_learning_rates"][n], "name": n}
                             for n, p in model.named_parameters()])


@torch.no_grad()
def evaluate_render(model, poses, targets, config, perceptual=None, examples=None):
    rows = []
    for i in range(len(poses)):
        prediction = render_gaussians(model.render_tensors(), poses[i:i + 1], config["width"], config["height"],
                                      backend="gsplat", background=config["background"]).clamp(0, 1)
        total, _ = render_loss(prediction, targets[i:i + 1], config["lambda_dssim"])
        row = {"render_loss": float(total), "PSNR": float(psnr(prediction, targets[i:i + 1])),
               "SSIM": float(ssim(prediction, targets[i:i + 1]))}
        if perceptual is not None:
            row["LPIPS"] = float(perceptual(prediction.permute(0, 3, 1, 2), targets[i:i + 1].permute(0, 3, 1, 2), normalize=True).mean())
        if examples is not None and i < 4:
            image = torch.cat((targets[i], prediction[0]), dim=1)
            Image.fromarray((image.cpu().numpy() * 255).round().astype(np.uint8)).save(examples / f"view_{i:02d}_target_render.png")
        rows.append(row)
    return {"mean": {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, "per_image": rows}


def loss_terms(method, constraints, poses, initial, active, edges, features, noise, config, weights):
    location, view, direct = features
    zero = poses.new_zeros(())
    code = constraints.code_loss(poses[active], location[active], view[active]) if method in ("E3", "E4") else zero
    prior = constraints.prior_loss(poses[active], initial[active], noise["translation"], noise["yaw"]) if method != "E2" else zero
    direct_loss = constraints.direct_loss(poses[active], direct[active]) if method == "DirectPose" else zero
    motion, components = constraints.motion_loss(poses, location, view, edges) if method == "E4" else (zero, {"location": zero, "view": zero})
    extra = weights["code"] * code + config["lambda_prior"] * prior + weights["motion"] * motion + weights["direct"] * direct_loss
    return extra, {"code": code, "prior": prior, "motion": motion, "motion_location": components["location"], "motion_view": components["view"], "direct": direct_loss}


def train_run(config, method, seed, noise, weights, rates, data, constraints, features, edges, run_dir, iterations, warmup, final=False):
    run_dir.mkdir(parents=True, exist_ok=False)
    train_gt, train_images, val_poses, val_images = data
    set_seed(seed)
    initial = make_noisy_poses(train_gt, seed, noise["translation"], noise["yaw"])
    model = GaussianModel.initialize(initial, config["num_gaussians"], seed, "rgb", device=initial.device)
    init_digest = hashlib.sha256(b"".join(p.detach().cpu().contiguous().numpy().tobytes() for p in model.parameters())).hexdigest()
    delta = nn.Parameter(torch.zeros_like(initial))
    opt_g = gaussian_optimizer(model, config)
    opt_p = torch.optim.Adam([{"params": [delta], "lr": 1.0}])
    # Separate per-axis rates are applied to physical gradients through a
    # dimensionless delta variable, matching all methods exactly.
    axis_rates = initial.new_tensor([rates[0], rates[0], rates[1]])
    generator, permutation, cursor = make_batch_generator(seed)
    edge_generator = torch.Generator().manual_seed(seed + 1300)
    logs = []
    best_loss = float("inf")
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    protocol = {"method": method, "seed": seed, "noise": noise, "weights": weights, "pose_lrs": rates,
                "iterations": iterations, "warmup": warmup, "initial_gaussian_sha256": init_digest,
                "initial_pose_metrics": pose_metrics(initial, train_gt), "initial_poses": initial.cpu().tolist(),
                "coordinate_units": "world X/Z meters, yaw degree", "GT_optimizer_targets": False}
    write(run_dir / "protocol.json", protocol)

    def payload(step, poses):
        return {"iteration": step, "model_state": model.state_dict(), "color_mode": "rgb", "pose_delta_dimensionless": delta.detach(),
                "optimized_poses": poses.detach(), "initial_poses": initial, "initial_gaussian_sha256": init_digest,
                "optimizer_gaussian": opt_g.state_dict(), "optimizer_pose": opt_p.state_dict(),
                "sampler_generator": generator.get_state(), "sampler_permutation": permutation, "sampler_cursor": cursor,
                "edge_generator": edge_generator.get_state(), "config": config, "protocol": protocol,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "python_numpy_rng_note": "unused during updates after deterministic initialization",
                "training_seconds": time.perf_counter() - started}

    with (run_dir / "train.jsonl").open("x") as logfile:
        for step in range(1, iterations + 1):
            tick = time.perf_counter()
            decay = config["pose_lr_decay_end"] ** (max(0, step - warmup) / max(1, iterations - warmup))
            opt_p.param_groups[0]["lr"] = decay
            delta.requires_grad_(step > warmup)
            opt_g.zero_grad(set_to_none=True); opt_p.zero_grad(set_to_none=True)
            permutation, chosen, cursor = select_batch(generator, permutation, cursor, len(initial), config["batch_size"])
            chosen = chosen.to(initial.device)
            edge_id = int(torch.randint(len(edges), (1,), generator=edge_generator))
            edge = edges[edge_id:edge_id + 1]
            active = torch.unique(torch.cat((chosen, edge.flatten())))
            poses = initial + delta * axis_rates
            rendered = render_gaussians(model.render_tensors(), poses[chosen], config["width"], config["height"], backend="gsplat", background=config["background"])
            render, _ = render_loss(rendered, train_images[chosen], config["lambda_dssim"])
            if step > warmup:
                extra, terms = loss_terms(method, constraints, poses, initial, active, edge, features, noise, config, weights)
            else:
                extra, terms = poses.new_zeros(()), {}
            total = render + extra
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite {method} loss at {step}")
            # Monitor the actual physical-camera force of each objective,
            # not just its scalar loss magnitude.
            gradients = {}
            if step > warmup and (step % config["log_every"] == 0 or step == warmup + 1):
                for label, loss in (("render", render), ("extra", extra)):
                    if loss.requires_grad:
                        grad = torch.autograd.grad(loss, poses, retain_graph=True)[0]
                        gradients[label] = grad.abs().sum(0).detach().cpu().tolist()
            total.backward()
            for name, p in model.named_parameters():
                if p.grad is None or not torch.isfinite(p.grad).all():
                    raise FloatingPointError(f"Invalid Gaussian gradient {name}")
            if step > warmup and (delta.grad is None or not torch.isfinite(delta.grad).all()):
                raise FloatingPointError("Invalid physical pose gradient")
            opt_g.step()
            if step > warmup:
                opt_p.step()
            if step % config["log_every"] == 0 or step in (1, warmup + 1, iterations):
                record = {"step": step, "render_loss": float(render.detach()), "total_loss": float(total.detach()),
                          "terms": {k: float(v.detach()) for k, v in terms.items()}, "physical_gradient_L1_by_axis": gradients,
                          "seconds_step_including_metrics": time.perf_counter() - tick,
                          "pose_lr_multiplier": decay,
                          "pose_metrics": pose_metrics((initial + delta * axis_rates).detach(), train_gt)}
                logs.append(record)
                logfile.write(json.dumps(record, allow_nan=False) + "\n"); logfile.flush()
            if step == iterations or (final and step % config["validation_every"] == 0):
                evaluation = evaluate_render(model, val_poses, val_images, config)
                with torch.no_grad():
                    current = initial + delta * axis_rates
                if evaluation["mean"]["render_loss"] < best_loss:
                    best_loss = evaluation["mean"]["render_loss"]
                    atomic_save(run_dir / "best_val.pt", payload(step, current))
                    write(run_dir / "best_val_metrics.json", evaluation)
                if final:
                    atomic_save(run_dir / "latest.pt", payload(step, current))
                    if step % config["checkpoint_every"] == 0:
                        atomic_save(run_dir / f"checkpoint_{step:06d}.pt", payload(step, current))
                print(json.dumps({"run": str(run_dir), "step": step, "val": evaluation["mean"],
                                  "pose": pose_metrics(current, train_gt)}), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    current = (initial + delta * axis_rates).detach()
    if final:
        atomic_save(run_dir / "final.pt", payload(iterations, current))
    summary = {"method": method, "seed": seed, "noise": noise, "weights": weights, "pose_lrs": rates,
               "iterations": iterations, "seconds": seconds, "initial_gaussian_sha256": init_digest,
               "initial_pose": protocol["initial_pose_metrics"], "final_pose": pose_metrics(current, train_gt),
               "best_val_render_loss": best_loss, "final_val": evaluation["mean"],
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "out_of_representation_domain_fraction": float(((current[:, :2] < 0) | (current[:, :2] > 2)).float().mean()),
               "nan_or_inf": False, "test_used_for_selection": False, "logs": logs}
    write(run_dir / "summary.json", summary)
    return summary


def gradient_checks(constraints, features, edges, poses, model, targets, config):
    # A geometric pair and two interior pose probes, with detached RGB code
    # targets, exercise actual code and motion losses. Both endpoints learn.
    pair = edges[:1]
    a, b = pair[0].tolist()
    p = poses.detach().clone().double()
    p[a] = p.new_tensor([0.373, 0.913, 37.3])
    p[b] = p.new_tensor([0.417, 0.951, 42.7])
    constraints = constraints.double()
    location, view, direct = [x.double() for x in features]
    active = pair.flatten()
    tests = {}
    for name in ("code", "motion", "direct", "prior"):
        def fn(value):
            if name == "code":
                return constraints.code_loss(value[active], location[active], view[active])
            if name == "motion":
                return constraints.motion_loss(value, location, view, pair)[0]
            if name == "direct":
                return constraints.direct_loss(value[active], direct[active])
            return constraints.prior_loss(value[active], poses[active].double(), 0.05, 5)
        value = p.clone().requires_grad_(True)
        loss = fn(value)
        grad = torch.autograd.grad(loss, value)[0]
        rows = []
        for index in (a, b):
            for axis in range(3):
                for eps in ((1e-4, 1e-5, 1e-6) if axis < 2 else (0.01, 0.001, 0.0001)):
                    plus, minus = p.clone(), p.clone()
                    plus[index, axis] += eps; minus[index, axis] -= eps
                    fd = (fn(plus) - fn(minus)) / (2 * eps)
                    ag = grad[index, axis]
                    err = float((ag - fd).abs())
                    rows.append({"endpoint": index, "axis": axis, "epsilon": eps, "autograd": float(ag),
                                 "finite_difference": float(fd), "absolute_error": err,
                                 "relative_error": err / max(abs(float(ag)), abs(float(fd)), 1e-12),
                                 "sign_agreement": bool(ag * fd >= 0),
                                 "pass": err <= 1e-7 + 1e-3 * max(abs(float(ag)), abs(float(fd)))})
        tests[name] = {"gradients": grad[active].detach().cpu().tolist(), "finite_difference": rows,
                       "both_endpoints_nonzero": bool((grad[active].abs().sum(-1) > 1e-12).all()),
                       "passed": all(r["pass"] for r in rows)}
    constraints.float()
    tests["direction_knot_limitation"] = "At exact direction-bin knots (e.g. dx=dz), derivatives are one-sided; central finite differences average both branches and are not an interior gradcheck."
    # gsplat has float32 kernels: preserve its real render path and report
    # epsilon-dependent differences, allowing a numerical absolute floor.
    base = poses[:1].detach().clone().requires_grad_(True)
    def render_fn(v):
        pred = render_gaussians(model.render_tensors(), v, config["width"], config["height"], backend="gsplat", background=config["background"])
        return render_loss(pred, targets[:1], config["lambda_dssim"])[0]
    grad = torch.autograd.grad(render_fn(base), base)[0]
    rows = []
    for axis in range(3):
        for eps in ((0.001, 0.0003, 0.0001) if axis < 2 else (0.1, 0.03, 0.01)):
            plus, minus = base.detach().clone(), base.detach().clone()
            plus[0, axis] += eps; minus[0, axis] -= eps
            fd = (render_fn(plus) - render_fn(minus)) / (2 * eps)
            ag = grad[0, axis]; err = abs(float(ag - fd))
            rows.append({"axis": axis, "epsilon": eps, "autograd": float(ag), "finite_difference": float(fd),
                         "absolute_error": err, "relative_error": err / max(abs(float(ag)), abs(float(fd)), 1e-8),
                         "pass": err < 1e-4 + 0.1 * max(abs(float(ag)), abs(float(fd)))})
    tests["render"] = {"finite_difference": rows, "passed": all(any(r["pass"] for r in rows if r["axis"] == axis) for axis in range(3))}
    tests["frozen_parameters"] = all(not p.requires_grad and p.grad is None for p in constraints.parameters())
    tests["passed"] = all(tests[k]["passed"] for k in ("code", "motion", "direct", "prior", "render")) and tests["frozen_parameters"]
    return tests


def save_curves(output, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for run in runs:
        if run["seed"] != 0 or run["noise"]["translation"] != 0.05:
            continue
        steps = [r["step"] for r in run["logs"]]
        for ax, key in zip(axes, ("render_loss", "translation_rmse", "yaw_rmse_degree")):
            values = [r[key] if key == "render_loss" else r["pose_metrics"][key] for r in run["logs"]]
            ax.plot(steps, values, label=run["method"])
            ax.set_title(key); ax.set_xlabel("iteration"); ax.legend()
    fig.savefig(output / "training_curves.png", dpi=150)
    plt.close(fig)


def main(args):
    config = json.loads(args.config.read_text())
    output = ROOT / config["output_dir"] / "core_v1"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").exists() and json.loads((output / "config.json").read_text()) != config:
        raise ValueError("Frozen Step13 configuration differs")
    write(output / "config.json", config)
    provenance_path = output / "provenance.json"
    if not provenance_path.exists():
        protected = [*ROOT.joinpath("legacy").rglob("*.py"),
                     ROOT / config["manifest"], ROOT / config["dataset_root"] / "metadata.json",
                     ROOT / config["dataset_root"] / "split.json", ROOT / config["interface"], ROOT / config["direct_checkpoint"]]
        for name in ("step11B/formal_A_v1", "step11B_A_adapt/formal_A_adapt_full_v1"):
            folder = ROOT / "outputs/DeepLie_Pretrain" / name
            protected.extend(folder / n for n in ("checkpoint_final.pt", "checkpoint_best_val.pt", "config.json"))
        write(provenance_path, {"protected_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in protected},
                                "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (
                                    Path(__file__), ROOT / "src/gs/lie_constraints.py", ROOT / "configs/step13_lieposegs.json")},
                                "created_utc": datetime.now(timezone.utc).isoformat()})
    provenance = json.loads(provenance_path.read_text())
    for path, digest in provenance["protected_sha256"].items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f"Protected artifact changed: {path}")
    dataset, protocol = prepare(config, output)
    graph = build_rgb_edges(dataset, protocol["train_ids"], config, output)
    print(json.dumps({"counts": protocol["counts"], "verified_rgb_edges": len(graph["selected_edges"]),
                      "covered_cameras": graph["covered_train_images"]}), flush=True)
    if not graph["selected_edges"]:
        write(output / "blocked.json", {"reason": "No reliable RGB-geometric training pairs for E4", "formal_experiments_started": False})
        raise RuntimeError("E4 cannot be claimed without verified training image associations")
    if args.phase == "prepare":
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Physical GPU 3 must be exposed as cuda:0")
    torch.cuda.init(); torch.set_num_threads(4)
    device = torch.device("cuda:0")
    constraints = FrozenPoseConstraints(ROOT / config["interface"], ROOT / config["direct_checkpoint"], device)
    train_ids, val_ids = protocol["train_ids"], protocol["val_ids"]
    train_poses = load_poses(dataset, train_ids, device)
    targets = load_target_images(dataset, train_ids, 128, 128, device)
    val_poses = load_poses(dataset, val_ids, device)
    val_targets = load_target_images(dataset, val_ids, 128, 128, device)
    features = constraints.encode_images(targets)
    edges = torch.tensor([r["indices"] for r in graph["selected_edges"]], device=device, dtype=torch.long)
    initial = make_noisy_poses(train_poses, 0, 0.05, 5)
    probe_model = GaussianModel.initialize(initial, config["num_gaussians"], 0, "rgb", device=device)
    audits = gradient_checks(constraints, features, edges, initial, probe_model, targets, config)
    audit_path = output / "gradient_audit.json"
    if audit_path.exists() and not json.loads(audit_path.read_text()).get("passed", False):
        archive = output / "gradient_audit_direction_knot_probe.json"
        if not archive.exists():
            archive.write_bytes(audit_path.read_bytes())
    write(audit_path, audits)
    if not audits["passed"]:
        raise ValueError("Gradient preflight failed; no formal comparisons launched")
    del probe_model
    data = train_poses, targets, val_poses, val_targets
    if not (output / "smoke_result.json").exists():
        smoke = train_run(config, "E4", 0, config["noise_conditions"][0], {"code": 10., "motion": 10., "direct": 0.},
                          config["lr_candidates"][0], data, constraints, features, edges, output / "smoke_E4", 120, 20)
        write(output / "smoke_result.json", smoke)
    if args.phase == "preflight":
        return
    selection_path = output / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
    else:
        search = []
        for i, rates in enumerate(config["lr_candidates"]):
            search.append(train_run(config, "E2", 0, config["noise_conditions"][0], {"code": 0., "motion": 0., "direct": 0.}, rates,
                          data, constraints, features, edges, output / "search" / f"E2_lr_{i}", config["search_iterations"], config["search_warmup"]))
        rates = min(search, key=lambda r: r["best_val_render_loss"])["pose_lrs"]
        selected = {}
        for method, field in (("E3", "code"), ("DirectPose", "direct"), ("E4", "motion")):
            trials = []
            for i, weight in enumerate(config[field + "_weight_candidates"]):
                weights = {"code": selected.get("E3", {}).get("code", 0.) if method == "E4" else 0., "motion": 0., "direct": 0.}
                weights[field] = weight
                trial = train_run(config, method, 0, config["noise_conditions"][0], weights, rates, data,
                                  constraints, features, edges, output / "search" / f"{method}_{i}", config["search_iterations"], config["search_warmup"])
                trials.append(trial); search.append(trial)
            selected[method] = min(trials, key=lambda r: r["best_val_render_loss"])["weights"]
        selected["E2"] = {"code": 0., "motion": 0., "direct": 0.}
        selection = {"pose_lrs": rates, "weights": selected, "selection_metric": "eligible val fixed-GT render loss only",
                     "test_used": False, "trials": [{k: v for k, v in r.items() if k != "logs"} for r in search]}
        write(selection_path, selection)
    runs = []
    # Hyperparameters above are frozen before any test images are read/rendered.
    import lpips
    perceptual = lpips.LPIPS(net="vgg", version="0.1", verbose=False).to(device).eval().requires_grad_(False)
    test_ids = protocol["test_ids"]
    test_poses = load_poses(dataset, test_ids, device)
    test_targets = load_target_images(dataset, test_ids, 128, 128, device)
    for noise_id, noise in enumerate(config["noise_conditions"]):
        for seed in config["seeds"]:
            for method in config["methods"]:
                directory = output / "experiments" / f"noise{noise_id}_seed{seed}_{method}"
                if (directory / "evaluation.json").exists():
                    run = json.loads((directory / "summary.json").read_text())
                else:
                    if directory.exists():
                        archive = directory.with_name(directory.name + "_interrupted_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
                        shutil.move(str(directory), str(archive))
                        write(archive / "archive_note.json", {"reason": "previous Step 13 process was interrupted before evaluation", "preserved": True})
                    run = train_run(config, method, seed, noise, selection["weights"][method], selection["pose_lrs"],
                                    data, constraints, features, edges, directory, config["iterations"], config["warmup"], final=True)
                    best = torch.load(directory / "best_val.pt", map_location=device, weights_only=False)
                    restored = GaussianModel.from_checkpoint(best, device).eval()
                    examples = directory / "renders"; examples.mkdir()
                    metrics = {"selected_step": best["iteration"], "selected_pose": pose_metrics(best["optimized_poses"], train_poses),
                               "train_optimized_camera": evaluate_render(restored, best["optimized_poses"], targets, config, perceptual),
                               "val_GT_camera": evaluate_render(restored, val_poses, val_targets, config, perceptual, examples),
                               "test_GT_camera": evaluate_render(restored, test_poses, test_targets, config, perceptual),
                               "not_pose_free": True, "test_used_for_selection": False}
                    write(directory / "evaluation.json", metrics)
                runs.append(run)
                save_curves(output, runs)
                write(output / "progress.json", {"completed": len(runs), "required": len(config["noise_conditions"]) * len(config["seeds"]) * len(config["methods"])})
    groups = []
    for noise_id, noise in enumerate(config["noise_conditions"]):
        for method in config["methods"]:
            records = []
            for seed in config["seeds"]:
                directory = output / "experiments" / f"noise{noise_id}_seed{seed}_{method}"
                ev = json.loads((directory / "evaluation.json").read_text())
                run = json.loads((directory / "summary.json").read_text())
                records.append({"seed": seed, "pose": ev["selected_pose"], "test": ev["test_GT_camera"]["mean"],
                                "val": ev["val_GT_camera"]["mean"], "initial_pose": run["initial_pose"],
                                "seconds": run["seconds"], "selected_step": ev["selected_step"]})
            aggregate = {}
            for field in ("pose", "test", "val", "initial_pose"):
                aggregate[field] = {k: {"mean": float(np.mean([r[field][k] for r in records])),
                                       "std": float(np.std([r[field][k] for r in records], ddof=1))} for k in records[0][field]}
            groups.append({"method": method, "noise": noise, "aggregate": aggregate, "runs": records})
    write(output / "summary.json", {"status": "completed", "protocol": protocol, "selection": selection,
                                     "groups": groups, "gsplat_version": GSPLAT_VERSION,
                                     "limits": [config["protocol"], config["supervision"], graph["limitations"]]})
    for path, digest in provenance["protected_sha256"].items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f"Protected artifact changed during training: {path}")
    print(json.dumps({"status": "completed", "groups": groups}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step13_lieposegs.json")
    parser.add_argument("--phase", choices=("prepare", "preflight", "all"), default="all")
    main(parser.parse_args())
