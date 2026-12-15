#!/usr/bin/env python3
"""Compare smoke objective and decoder against methods extracted from legacy."""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_lie_gradient import legacy_block, legacy_construct
from scripts.run_deep_lie_smoke import (
    DeepLieSmokeModel, audit_data, load_train_images, make_batch, neighbor_table,
    read_json, set_seed,
)


def extracted_legacy(model, config, device):
    source = ROOT / "legacy/mentor_py/py/New_perspective_synthesis_diff_simulated_data_gpu.py"
    tree = ast.parse(source.read_text())
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "decoder_model")
    names = {"forward", "decoder", "ins_norm", "get_grid_code_rot", "get_grid_code_loc", "get_M_rot", "get_M_loc", "motion_model", "dx_to_theta_id_dr"}
    original.body = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]

    class RetargetDevice(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str) and node.value.startswith("cuda:"):
                return ast.copy_location(ast.Constant(value=str(device)), node)
            return node

    module = ast.fix_missing_locations(RetargetDevice().visit(ast.Module(body=[original], type_ignores=[])))
    scope = {"torch": torch, "nn": nn, "F": F, "np": np, "math": math, "gc": gc,
             "construct_antisym_matrix": legacy_construct, "block_diagonal": legacy_block}
    exec(compile(module, str(source), "exec"), scope)
    reference = scope["decoder_model"]()
    for name, value in config.items():
        setattr(reference, name, value)
    reference.hidden_dim = config["num_block"] * config["block_size"]
    reference.xy_scale = np.array([config["x_location_length"], config["y_location_length"]])
    reference.use_diffusion = False
    for name, parameter in model.named_parameters():
        if name.startswith("representation."):
            setattr(reference, name.split(".", 1)[1], parameter)
    for name, parameter in model.named_parameters(recurse=False):
        setattr(reference, name, parameter)
    for name, child in model.named_children():
        if name != "representation":
            setattr(reference, name, child)
    return reference


def reference_inputs(batch, device):
    values = [batch["image0"], batch["image1"], torch.zeros(batch["image0"].shape[0], device=device, dtype=torch.long)]
    order = [("target0", "grid_angle"), ("target0", "rest_angle"),
             ("target1", "grid_angle"), ("target1", "rest_angle"),
             ("add_target0", "grid_angle"), ("add_target0", "rest_angle"),
             ("add_target1", "grid_angle"), ("add_target1", "rest_angle"),
             ("target0", "grid_loc"), ("target1", "grid_loc"),
             ("target0", "rest_loc"), ("target1", "rest_loc"),
             ("add_target0", "grid_loc"), ("add_target1", "grid_loc"),
             ("add_target0", "rest_loc"), ("add_target1", "rest_loc")]
    values.extend(torch.as_tensor(batch[target][field], device=device) for target, field in order)
    return values


def run(device):
    config = read_json(ROOT / "configs/deep_lie_smoke.json")
    set_seed(config)
    data = audit_data(config)
    assert data["train_usable"]
    images, poses, train_ids = load_train_images(config, data)
    neighbors = neighbor_table(config, train_ids)
    batch = make_batch(images, poses, config, np.random.default_rng(1608), device, neighbors)
    model = DeepLieSmokeModel(config, device)
    reference = extracted_legacy(model, config, device)
    actual = model(batch)
    actual["total"].backward()
    grads = {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    original = reference(reference_inputs(batch, device))
    original[-1].backward()
    names = ("rot_loc", "rot_view", "recon", "b_rotation", "image0", "image1", "total")
    comparisons = {}
    for name, value in zip(names, original):
        error = float((actual[name].detach() - value.detach()).abs().max())
        # Legacy motion runs on CPU, then returns to CUDA. Device-local motion
        # can differ at float32 roundoff; decoder normalization amplifies it.
        atol = 5e-6 if name.startswith("image") else 1e-6
        matches = torch.allclose(actual[name].detach(), value.detach(), atol=atol, rtol=1e-5)
        comparisons[name] = {"max_absolute_error": error, "absolute_tolerance": atol, "relative_tolerance": 1e-5, "passes": matches}
        assert matches, (name, error)
    grad_comparisons = {}
    for name, parameter in model.named_parameters():
        error = float((parameter.grad - grads[name]).abs().max())
        matches = torch.allclose(parameter.grad, grads[name], atol=1e-5, rtol=1e-4)
        relative_l2 = float((parameter.grad - grads[name]).norm() / parameter.grad.norm().clamp_min(1e-12))
        grad_comparisons[name] = {"max_absolute_error": error, "relative_l2_error": relative_l2, "reference_norm": float(parameter.grad.norm()), "passes": matches}
    yaw_comparisons = {}
    with torch.no_grad():
        _, view = model.representation.normalized_codes()
        angles = np.array([358., 359., 0., 1., 2., 360.]) / (180 / config["grid_num"])
        for branch in ("nearest", 0, 1):
            grid = np.rint(angles) if branch == "nearest" else np.floor(angles) + branch
            grid = np.clip(grid, 0, 2 * config["grid_num"])
            index = torch.as_tensor(grid, device=device, dtype=torch.long)
            rest = torch.as_tensor(angles - grid, device=device, dtype=torch.float32)
            actual_yaw = model.representation.get_grid_code_rot(view, index, rest)
            original_yaw = reference.get_grid_code_rot(view, index, rest)
            error = float((actual_yaw - original_yaw).abs().max())
            assert torch.allclose(actual_yaw, original_yaw, atol=1e-6, rtol=1e-5)
            yaw_comparisons[str(branch)] = {"max_absolute_error": error, "passes": True}
    return {"device": str(device), "status": "passed" if all(row["passes"] for row in grad_comparisons.values()) else "gradient_comparison_failed", "legacy_changes": "only CUDA string literals redirected in an in-memory AST; source files unchanged",
            "loss_and_decoder": comparisons, "parameter_gradients": grad_comparisons,
            "legacy_yaw_code_by_quantization_branch": yaw_comparisons,
            "synthetic_pairs": config["synthetic_pair_count"], "train_pool": len(train_ids), "pair_anchors": len(neighbors)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(torch.device(args.device)), indent=2))
