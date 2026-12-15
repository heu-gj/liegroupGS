#!/usr/bin/env python3
"""Audit A-v1 rank, finite differences, and periodic/grid boundary behavior."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_deep_lie_pretrain_A import checked_config
from src.lie.pretrain_a import DeepLiePretrainA
from src.lie.pretrain_a_adapt import DeepLiePretrainAAdapt
from src.lie.differentiable_lie import circular_generator_interpolation


def load(path, config, adapted=False):
    model = (DeepLiePretrainAAdapt if adapted else DeepLiePretrainA)(config, "cuda:0")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


def target_from_pose(pose, config):
    spacing = pose.new_tensor([config["x_location_length"], config["y_location_length"]])
    qloc = pose[:, :2] / spacing
    qang = pose[:, 2] / (180.0 / config["grid_num"])
    gl = torch.round(qloc).long().clamp(0, config["x_location_num"])
    ga = torch.round(qang).long().clamp(0, 2 * config["grid_num"])
    return {"grid_loc": gl, "rest_loc": qloc - gl.to(qloc.dtype),
            "grid_angle": ga, "rest_angle": qang - ga.to(qang.dtype)}


def encode(model, pose, config):
    rep = model.representation
    loc, view = rep.normalized_codes()
    br, bl, _ = rep.build_generators()
    return torch.cat(model.code_pair(target_from_pose(pose, config), loc, view, br, bl), dim=-1)


def jacobian(model, pose, config):
    point = pose.detach().clone().requires_grad_(True)
    output = encode(model, point, config)
    columns = []
    for index in range(output.shape[-1]):
        columns.append(torch.autograd.grad(output[:, index].sum(), point,
                                           retain_graph=index < output.shape[-1] - 1)[0])
    # [output,N,3] -> [N,output,3]. The previous audit omitted this permute.
    value = torch.stack(columns, dim=0).permute(1, 0, 2)
    singular = torch.linalg.svdvals(value * value.new_tensor([0.01, 0.01, 1.0]))
    return output, value, singular


def finite_difference(model, pose, config, axis, eps):
    plus, minus = pose.clone(), pose.clone()
    plus[:, axis] += eps
    minus[:, axis] -= eps
    return (encode(model, plus, config) - encode(model, minus, config)) / (2.0 * eps)


def audit_model(model, config):
    spacing = config["x_location_length"]
    points = {
        "interior_fixed_direction": [0.37, 0.91, 37.0],
        "interior_second_direction": [0.41, 1.23, 121.0],
        "location_grid_left": [5.5 * spacing - 1e-6, 0.37, 37.0],
        "location_grid_right": [5.5 * spacing + 1e-6, 0.37, 37.0],
        "yaw_grid_left": [0.0, 0.0, 5.0 - 1e-4],
        "yaw_grid_right": [0.0, 0.0, 5.0 + 1e-4],
        "yaw_358": [0.0, 0.0, 358.0], "yaw_359": [0.0, 0.0, 359.0],
        "yaw_0": [0.0, 0.0, 0.0], "yaw_1": [0.0, 0.0, 1.0],
        "yaw_2": [0.0, 0.0, 2.0], "yaw_360": [0.0, 0.0, 360.0],
    }
    result = {}
    for name, values in points.items():
        pose = torch.tensor([values], dtype=torch.float32, device="cuda:0")
        output, jac, singular = jacobian(model, pose, config)
        axes = {}
        for axis, axis_name in enumerate(("x", "z", "yaw_degree")):
            records = []
            for eps in (1e-1, 1e-2, 1e-3, 1e-4):
                fd = finite_difference(model, pose, config, axis, eps)[0]
                ag = jac[0, :, axis]
                abs_error = float(torch.linalg.vector_norm(ag - fd))
                scale = max(float(torch.linalg.vector_norm(fd)), 1e-8)
                records.append({"epsilon": eps, "absolute_error_l2": abs_error,
                                "relative_error": abs_error / scale,
                                "sign_agreement_fraction": float(((ag * fd) >= 0).float().mean())})
            axes[axis_name] = {"autograd_l2": float(torch.linalg.vector_norm(jac[0, :, axis])),
                               "finite_difference": records}
        result[name] = {"pose": values, "output_grad_fn": type(output.grad_fn).__name__,
                        "jacobian_shape": list(jac.shape),
                        "scaled_singular_values": singular[0].detach().cpu().tolist(),
                        "relative_smallest_to_largest": float(singular[0, -1] / singular[0, 0].clamp_min(1e-20)),
                        "axes": axes}
    return result


def boundary_outputs(model, config):
    def out(p):
        return encode(model, torch.tensor([p], dtype=torch.float32, device="cuda:0"), config).detach()
    yaw = {str(a): out([0.0, 0.0, a]) for a in (358.0, 359.0, 0.0, 1.0, 2.0, 360.0)}
    loc = {"left": out([5.5 * config["x_location_length"] - 1e-6, 0.37, 37.0]),
           "exact": out([5.5 * config["x_location_length"], 0.37, 37.0]),
           "right": out([5.5 * config["x_location_length"] + 1e-6, 0.37, 37.0])}
    key = lambda value: str(float(value))
    return {"yaw_l2": {f"{a}_to_{b}": float(torch.linalg.vector_norm(yaw[key(a)] - yaw[key(b)]))
                        for a, b in ((358, 359), (359, 0), (0, 1), (1, 2), (2, 360))},
            "yaw_0_to_360": float(torch.linalg.vector_norm(yaw[key(0)] - yaw[key(360)])),
            "location_l2": {"left_to_exact": float(torch.linalg.vector_norm(loc["left"] - loc["exact"])),
                             "exact_to_right": float(torch.linalg.vector_norm(loc["exact"] - loc["right"]))}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--adapt-checkpoint-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = checked_config(ROOT / "configs/deep_lie_pretrain_A.json")
    results = {"device": "cuda:0", "checkpoints": {}, "adapt_smoke": {}}
    for name in ("checkpoint_best_val.pt", "checkpoint_final.pt"):
        path = args.checkpoint_dir / name
        original = load(path, config, adapted=False)
        adapted_path = (args.adapt_checkpoint_dir or args.checkpoint_dir) / name
        adapted = load(adapted_path, config, adapted=True)
        results["checkpoints"][name] = {"original": audit_model(original, config),
                                         "original_boundaries": boundary_outputs(original, config),
                                         "adapted": audit_model(adapted, config),
                                         "adapted_boundaries": boundary_outputs(adapted, config)}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "defect_diagnosis.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "completed", "path": str(path)}))


if __name__ == "__main__":
    main()
