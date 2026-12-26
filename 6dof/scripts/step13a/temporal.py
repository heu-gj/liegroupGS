"""Calibrate on TRAIN and refine independent GS-CPR sequences without TEST PGT."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from preflight import HORIZONS, SCENES, file_record
from train_prior import train_poses
from src.cameras.se3 import inverse, pose_errors, se3_exp, se3_log
from src.se3_deeplie_v1.representation import PoseRepresentation, relative_left

KINDS = {"B2": "SE3", "B3": "D0", "B4": "D1"}
SCALE = (0.05, 0.05, 0.05, math.radians(5), math.radians(5), math.radians(5))
LEARNING_RATE = 0.02
FORMAL_STEPS = 300
SMOKE_STEPS = 100
NOISE_SEED = 13401


def edges(ids, device):
    index = {frame: i for i, frame in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError("Duplicate frames in a sequence")
    result = {}
    for k in HORIZONS:
        result[k] = torch.tensor([(i, index[frame + k]) for frame, i in index.items()
                                  if frame + k in index], dtype=torch.long, device=device).reshape(-1, 2)
    return result


def unary(poses, observation):
    error = se3_log(inverse(observation) @ poses) / poses.new_tensor(SCALE)
    norm = torch.linalg.vector_norm(error, dim=-1)
    return torch.where(norm <= 1, 0.5 * norm.square(), norm - 0.5).sum()


class MotionFactors:
    def __init__(self, initial, ids, priors):
        self.rows = edges(ids, initial.device)
        self.priors = priors
        self.reference = {
            k: relative_left(initial[row[:, 0]], initial[row[:, 1]]).detach()
            for k, row in self.rows.items()
            if len(row)
        }

    def horizon_losses(self, poses, kind):
        if kind == "SE3":
            output = {}
            for k, reference in self.reference.items():
                i, j = self.rows[k].unbind(-1)
                error = se3_log(inverse(reference) @ relative_left(poses[i], poses[j]))
                output[k] = (error / poses.new_tensor(SCALE)).square().sum(dim=-1).mean()
            return output
        model, rms = self.priors[kind]
        z = model(poses)
        output = {}
        for k, reference in self.reference.items():
            i, j = self.rows[k].unbind(-1)
            residual = z[j] - model.action(reference, z[i])
            output[k] = residual.square().sum(dim=-1).mean() / (rms ** 2 + 1e-8)
        return output

    def loss(self, poses, kind):
        parts = list(self.horizon_losses(poses, kind).values())
        return torch.stack(parts).mean() if parts else poses.sum() * 0


def frozen_priors(root, device):
    receipt = json.loads((root / "prior_summary.json").read_text())
    result = {}
    for kind in ("D0", "D1"):
        path = root / kind / "step5000.pt"
        if file_record(path) != receipt["models"][kind]["checkpoint"]:
            raise ValueError(f"Prior file SHA-256 differs: {path}")
        package = torch.load(path, map_location=device, weights_only=True)
        model = PoseRepresentation("C", **receipt["normalizer"]).to(device)
        model.load_state_dict(package["model"], strict=True)
        model.eval().requires_grad_(False)
        result[kind] = (model, float(package["summary"]["rms"]))
    return result


def perturb(poses, noise_scale, generator):
    offset = torch.randn((len(poses), 6), dtype=poses.dtype, generator=generator)
    target = poses.new_tensor([SCALE[0], SCALE[3]]) * noise_scale
    offset[:, :3] *= (target[0].cpu() / offset[:, :3].square().sum(-1).mean().sqrt())
    offset[:, 3:] *= (target[1].cpu() / offset[:, 3:].square().sum(-1).mean().sqrt())
    return poses @ se3_exp(offset.to(poses.device))


def grad_stats(gradient):
    return {"total": float(gradient.norm()), "translation": float(gradient[:, :3].norm()),
            "rotation": float(gradient[:, 3:].norm())}


def calibrate(upstream, scene, priors, device):
    real, frames, sequences = train_poses(upstream, scene)
    generator = torch.Generator().manual_seed(NOISE_SEED + SCENES.index(scene))
    records = defaultdict(list)
    for seq in sorted(set(sequences)):
        indices = [i for i, owner in enumerate(sequences) if owner == seq]
        real_poses = real[indices].to(device)
        initial = perturb(real_poses, 1., generator)
        observation = perturb(real_poses, 0.5, generator)
        control = perturb(observation, 0.25, generator)
        delta = torch.zeros((len(indices), 6), device=device, requires_grad=True)
        poses = control @ se3_exp(delta)
        factors = MotionFactors(initial, [frames[i] for i in indices], priors)
        base_grad = torch.autograd.grad(unary(poses, observation), delta, retain_graph=True)[0]
        for kind in KINDS.values():
            terms = factors.horizon_losses(poses, kind)
            total = torch.stack(list(terms.values())).mean()
            grad = torch.autograd.grad(total, delta, retain_graph=True)[0]
            if not torch.isfinite(grad).all() or not grad.norm() > 0 or not base_grad.norm() > 0:
                raise ValueError(f"Invalid TRAIN calibration for {scene}/{seq}/{kind}")
            cosine = torch.sum(base_grad * grad) / (base_grad.norm() * grad.norm())
            records[kind].append({"sequence_id": seq, "frames": len(indices),
                                  "unary": grad_stats(base_grad), "unweighted": grad_stats(grad),
                                  "gradient_cosine": float(cosine),
                                  "by_horizon": {k: grad_stats(torch.autograd.grad(
                                      loss / len(terms), delta, retain_graph=True
                                  )[0]) for k, loss in terms.items()}})
    for kind, values in records.items():
        unary_median = float(np.median([row["unary"]["total"] for row in values]))
        motion_median = float(np.median([row["unweighted"]["total"] for row in values]))
        weight = 0.10 * unary_median / motion_median
        records[kind] = {"lambda": weight, "median_unary": unary_median,
                         "median_weighted": weight * motion_median, "sequences": values}
    return {"scene": scene, "split": "TRAIN", "source_noise_seed": NOISE_SEED + SCENES.index(scene),
            "noise_scales_coarse_unary_calibration": [1, 0.5, 0.25], "gradient_ratio": 0.1,
            "weights": dict(records)}


def finite_difference(unary_poses, factors, kind):
    device = unary_poses.device
    x = torch.zeros((len(unary_poses), 6), dtype=unary_poses.dtype, device=device, requires_grad=True)
    value = factors.loss(unary_poses @ se3_exp(x), kind)
    gradient = torch.autograd.grad(value, x)[0]
    if not torch.isfinite(gradient).all() or not gradient.norm() > 0:
        raise ValueError(f"Nonfinite or zero pose gradient for {kind}")
    # Choose the direction before differencing and scale the step for FP32 evaluation.
    direction = gradient / gradient.norm()
    spacing = 1e-3
    with torch.no_grad():
        positive = factors.loss(unary_poses @ se3_exp(spacing * direction), kind)
        negative = factors.loss(unary_poses @ se3_exp(-spacing * direction), kind)
        fd = (positive - negative) / (2 * spacing)
    analytical = gradient.norm()
    error = float((fd - analytical).abs() / analytical.clamp_min(1e-12))
    if error > 0.03:
        raise ValueError(f"Pose finite difference mismatch for {kind}: {error:.3g}")
    return {"autograd": float(analytical), "finite_difference": float(fd),
            "relative_error": error, "central_difference_step": spacing}


def optimize(obs, factors, kind, weight, steps):
    x = torch.nn.Parameter(obs.new_zeros((len(obs), 6)))
    opt = torch.optim.Adam([x], lr=LEARNING_RATE)
    scale = obs.new_tensor(SCALE)
    started = time.perf_counter()
    logs = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        poses = obs @ se3_exp(x * scale)
        u, m = unary(poses, obs), factors.loss(poses, kind)
        loss = u + weight * m
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite objective for {kind} step {step + 1}")
        loss.backward()
        if not torch.isfinite(x.grad).all() or (step == 0 and not x.grad.norm() > 0):
            raise ValueError(f"Invalid pose gradient for {kind} step {step + 1}")
        opt.step()
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == steps:
            logs.append({"step": step + 1, "objective": float(loss.detach()), "unary": float(u.detach()),
                         "temporal": float(m.detach()), "gradient": float(x.grad.norm())})
    with torch.no_grad():
        poses = obs @ se3_exp(x * scale)
        correction = se3_log(inverse(obs) @ poses)
        summary = {"steps": steps, "seconds": time.perf_counter() - started,
                   "horizon_losses": {k: float(v) for k, v in factors.horizon_losses(poses, kind).items()},
                   "final_unary": float(unary(poses, obs)),
                   "final_objective": float(unary(poses, obs) + weight * factors.loss(poses, kind)),
                   "max_correction_m": float(correction[:, :3].norm(dim=-1).max()),
                   "max_correction_deg": math.degrees(float(correction[:, 3:].norm(dim=-1).max())),
                   **{f"relative_to_B1_{key}": value for key, value in pose_errors(poses, obs).items()}}
    return poses.detach(), summary, logs


def refine(frame_report, priors, calibration, device, steps, out):
    batches = defaultdict(list)
    with frame_report.open() as file:
        for line in file:
            row = json.loads(line)
            batches[row["sequence_id"]].append(row)
    if not batches:
        raise ValueError("No GS-CPR observations")
    out.mkdir(parents=True, exist_ok=False)
    all_records = []
    edge_manifest = []
    for name, rows in sorted(batches.items()):
        rows = sorted(rows, key=lambda row: row["frame_id"])
        ids = [row["frame_id"] for row in rows]
        coarse = torch.tensor([row["dfnet_c2w"] for row in rows], device=device)
        unary_pose = torch.tensor([row["gscpr_c2w"] for row in rows], device=device)
        factors = MotionFactors(coarse, ids, priors)
        if not factors.reference:
            raise ValueError(f"No temporal factors for {name}")
        outputs = {"B0": coarse.cpu().numpy(), "B1": unary_pose.cpu().numpy()}
        for method, kind in KINDS.items():
            weight = calibration["weights"][kind]["lambda"]
            check = finite_difference(unary_pose, factors, kind)
            result, summary, log = optimize(unary_pose, factors, kind, weight, steps)
            outputs[method] = result.cpu().numpy()
            all_records.append({"sequence_id": name, "method": method, "weight": weight,
                                "finite_difference_check": check, **summary})
            (out / f"{name}_{method}_optimization.json").write_text(
                json.dumps(log, indent=2, allow_nan=False) + "\n"
            )
        for k, rows_ix in factors.rows.items():
            for i, j in rows_ix.tolist():
                edge_manifest.append({"sequence_id": name, "k": k,
                                      "frame_i": ids[i], "frame_j": ids[j]})
        np.savez_compressed(out / f"{name}.npz", image_name=[item["image_name"] for item in rows],
                            frame_id=ids, **outputs)
    with (out / "temporal_edge_manifest.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(edge_manifest[0]))
        writer.writeheader()
        writer.writerows(edge_manifest)
    (out / "sequence_optimization_metrics.json").write_text(
        json.dumps(all_records, indent=2, allow_nan=False) + "\n"
    )
    if any(p.requires_grad or p.grad is not None for model, _ in priors.values()
           for p in model.parameters()):
        raise ValueError("A prior was unfrozen or accumulated a gradient")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--prior-out", type=Path, required=True)
    parser.add_argument("--frame-report", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    priors = frozen_priors(args.prior_out, device)
    receipt = json.loads((args.prior_out / "prior_summary.json").read_text())
    if receipt["scene"] != args.scene:
        raise ValueError("The frozen priors must match the experiment scene")
    hashes = {kind: receipt["models"][kind]["checkpoint"]["sha256"] for kind in priors}
    if args.calibration.exists():
        calibration = json.loads(args.calibration.read_text())
        if (calibration["scene"] != args.scene or calibration["split"] != "TRAIN"
                or calibration["prior_sha256"] != hashes
                or set(calibration["weights"]) != set(KINDS.values())
                or not all(math.isfinite(row["lambda"]) and row["lambda"] > 0
                           for row in calibration["weights"].values())):
            raise ValueError("Locked TRAIN calibration does not match the frozen inputs")
    else:
        calibration = calibrate(args.upstream, args.scene, priors, device)
        calibration["prior_sha256"] = hashes
        args.calibration.parent.mkdir(parents=True, exist_ok=True)
        args.calibration.write_text(json.dumps(calibration, indent=2, allow_nan=False) + "\n")
    refine(args.frame_report, priors, calibration, device,
           SMOKE_STEPS if args.smoke else FORMAL_STEPS, args.output)


if __name__ == "__main__":
    main()
