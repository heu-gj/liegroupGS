#!/usr/bin/env python3
"""Actual-data A/legacy numerical, gradient-path and initialization contracts."""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.deep_lie_single_scene import extract_definitions  # noqa: E402
from src.data.deep_lie_pretrain_a import SOURCE, LegacyBatchA, load_adapter, write_json  # noqa: E402
from src.lie.pretrain_a import DeepLiePretrainA, assert_a_only  # noqa: E402


def seed(config):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != config["cublas_workspace_config"]:
        raise ValueError("Deterministic cuBLAS configuration differs")
    torch.use_deterministic_algorithms(config["deterministic_algorithms"], warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(config["seed_python"])
    np.random.seed(config["seed_numpy"])
    torch.manual_seed(config["seed_torch"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed_torch"])


def original_class(names, device, constructor=False, native_motion=False):
    tree = ast.parse(SOURCE.read_text())
    definition = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "decoder_model")
    if constructor:
        initializer = next(n for n in definition.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        prefix = []
        for node in initializer.body:
            prefix.append(node)
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "h10_conv_transpose" for t in node.targets):
                break
        else:
            raise ValueError("Decoder-only initialization boundary not found")
        initializer.body = prefix
        definition.body = [initializer]
    else:
        definition.body = [n for n in definition.body if isinstance(n, ast.FunctionDef) and n.name in names]

    class DeviceOnly(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str) and (node.value.startswith("cuda:") or (native_motion and node.value == "cpu")):
                return ast.copy_location(ast.Constant(value=str(device)), node)
            return node

    scope = {"torch": torch, "nn": nn, "np": np, "F": F, "math": math, "gc": gc,
             "SummaryWriter": lambda path: None,
             "dataloader": lambda *args, **kwargs: SimpleNamespace(get_num_ins=lambda: 1)}
    extract_definitions(SOURCE.parent / "utils_new_data.py", {"construct_antisym_matrix", "block_diagonal"}, scope)
    module = ast.fix_missing_locations(DeviceOnly().visit(ast.Module(body=[definition], type_ignores=[])))
    exec(compile(module, str(SOURCE), "exec"), scope)
    return scope["decoder_model"]


def legacy_reference(model, config, device, native_motion=False):
    methods = {"forward", "decoder", "ins_norm", "get_grid_code_rot", "get_grid_code_loc",
               "get_M_rot", "get_M_loc", "motion_model", "dx_to_theta_id_dr"}
    reference = original_class(methods, device, native_motion=native_motion)()
    for name, value in config.items():
        setattr(reference, name, value)
    reference.hidden_dim = config["num_block"] * config["block_size"]
    reference.xy_scale = np.array([config["x_location_length"], config["y_location_length"]])
    reference.use_diffusion = False
    for name, parameter in model.representation.named_parameters():
        setattr(reference, name, parameter)
    for name, parameter in model.named_parameters(recurse=False):
        setattr(reference, name, parameter)
    for name, child in model.named_children():
        if name != "representation":
            setattr(reference, name, child)
    return reference


def reference_inputs(batch):
    values = [batch["image0"], batch["image1"], torch.zeros(
        batch["image0"].shape[0], device=batch["image0"].device, dtype=torch.long)]
    order = [("target0", "grid_angle"), ("target0", "rest_angle"), ("target1", "grid_angle"), ("target1", "rest_angle"),
             ("add_target0", "grid_angle"), ("add_target0", "rest_angle"), ("add_target1", "grid_angle"), ("add_target1", "rest_angle"),
             ("target0", "grid_loc"), ("target1", "grid_loc"), ("target0", "rest_loc"), ("target1", "rest_loc"),
             ("add_target0", "grid_loc"), ("add_target1", "grid_loc"), ("add_target0", "rest_loc"), ("add_target1", "rest_loc")]
    values.extend(batch[target][field] for target, field in order)
    return values


def gradient_paths(model, losses):
    parameters = dict(model.named_parameters())
    expected = {
        "recon": set(parameters) - {"representation.T_loc_M"},
        "rot_loc": {"representation.v_location", "representation.B_loc_M"},
        "rot_view": {"representation.v_view", "representation.B_rot_M"},
        "b_rotation": {"representation.B_loc_M", "representation.T_loc_M"},
    }
    report = {}
    for loss_name, active in expected.items():
        grads = torch.autograd.grad(losses[loss_name], tuple(parameters.values()), retain_graph=True, allow_unused=True)
        reached = {name for name, grad in zip(parameters, grads) if grad is not None}
        if reached != active:
            raise AssertionError(f"Unexpected {loss_name} parameter graph: {reached ^ active}")
        norms = {}
        for name, grad in zip(parameters, grads):
            if grad is not None:
                if not torch.isfinite(grad).all():
                    raise FloatingPointError(name)
                norms[name] = float(grad.norm())
        critical = {name for name in reached if name.startswith("representation.") or name.endswith(".weight")}
        if not all(norms[name] > 0 for name in critical):
            raise AssertionError(f"Zero critical gradient in {loss_name}: {norms}")
        report[loss_name] = {"active_parameters": sorted(reached), "gradient_l2": norms,
                             "inactive_parameters_have_none_gradient": True,
                             "zero_gradient_parameters": [name for name, value in norms.items() if value == 0]}
    return report


def contracts(config, device, adapter=None):
    if device.type == "cpu":
        torch.set_num_threads(4)
    seed(config)
    calls = []

    def prohibit_refiner(frame, event, arg):
        if event == "call" and frame.f_code.co_name == "__init__":
            instance = frame.f_locals.get("self")
            if type(instance).__name__ in {"SimpleUNet", "SimpleDiffusionRefinement"}:
                calls.append(type(instance).__name__)
                raise AssertionError("Refinement network constructor was called")

    previous_profile = sys.getprofile()
    sys.setprofile(prohibit_refiner)
    try:
        model = DeepLiePretrainA(config, device)
        model_torch_rng, model_numpy_rng = torch.get_rng_state(), np.random.get_state()
        seed(config)
        flags = {**config, "epoch": 120000, "update_step": 2, "update_step_sz": 0.01,
                 "checkpoint_dir": "unused", "sample_dir": "unused", "print_iter": 50, "data_path": "unused"}
        initialized = original_class(set(), "cpu", constructor=True)(SimpleNamespace(**flags))
        for name, value in model.state_dict().items():
            if not torch.equal(value.cpu(), initialized.state_dict()[name.removeprefix("representation.")]):
                raise AssertionError(f"Legacy initialization differs: {name}")
        if not torch.equal(model_torch_rng, torch.get_rng_state()):
            raise AssertionError("Initialization torch RNG differs")
        other_rng = np.random.get_state()
        if not (model_numpy_rng[0] == other_rng[0] and np.array_equal(model_numpy_rng[1], other_rng[1])
                and model_numpy_rng[2:] == other_rng[2:]):
            raise AssertionError("Initialization NumPy RNG differs")
        del initialized
        adapter = adapter or load_adapter(config)
        batch, ids = LegacyBatchA(config, adapter, device)()
        original = legacy_reference(model, config, device, native_motion=device.type == "cuda")
        losses = model(batch)
        source_device_outputs = {}
        if device.type == "cuda":
            with torch.no_grad():
                raw_reference = legacy_reference(model, config, device)
                raw_values = raw_reference(reference_inputs(batch))
                for name, value in zip(("rot_loc", "rot_view", "recon", "b_rotation", "image0", "image1", "total"), raw_values):
                    source_device_outputs[name] = float((losses[name].detach() - value).abs().max())
                    if not torch.allclose(losses[name].detach(), value, atol=5e-6 if name.startswith("image") else 1e-6, rtol=1e-5):
                        raise AssertionError(f"Legacy CPU-intermediate forward differs: {name}")
                del raw_values, raw_reference
        paths = gradient_paths(model, losses)
        losses["total"].backward()
        grads = {name: value.grad.detach().cpu().clone() for name, value in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        comparison = original(reference_inputs(batch))
        comparison[-1].backward()
        values = {}
        for name, value in zip(("rot_loc", "rot_view", "recon", "b_rotation", "image0", "image1", "total"), comparison):
            error = float((losses[name].detach() - value.detach()).abs().max())
            atol = 5e-6 if name.startswith("image") else 1e-6
            matches = torch.allclose(losses[name].detach(), value.detach(), atol=atol, rtol=1e-5)
            values[name] = {"max_abs_error": error, "atol": atol, "rtol": 1e-5, "passed": matches}
        grad_comparisons = {}
        for name, parameter in model.named_parameters():
            actual, reference = grads[name], parameter.grad.detach().cpu()
            grad_comparisons[name] = {
                "max_abs_error": float((actual - reference).abs().max()),
                "relative_l2_error": float((actual - reference).norm() / reference.norm().clamp_min(1e-12)),
                "passed": torch.allclose(actual, reference, atol=1e-5, rtol=1e-4),
            }
        if not all(row["passed"] for row in values.values()) or not all(row["passed"] for row in grad_comparisons.values()):
            raise AssertionError(f"Legacy numerical mismatch: {json.dumps({'values': values, 'gradients': grad_comparisons})}")
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], betas=(config["beta1"], config["beta2"]))
        inspection = assert_a_only(model, optimizer)
        return {"status": "passed", "device": str(device), "initialization_matches_legacy": True,
                "retained_initialization_rng_matches_legacy_prefix": True,
                "unet_constructor_calls": calls, "inspection": inspection,
                "full_train_pool": len(adapter.tables["train"]), "selected_train_image_ids": ids,
                "real_pairs": config["nimg_per_ins"] // 2, "auxiliary_pairs": config["synthetic_pair_count"],
                "loss_comparisons": values, "gradient_comparisons": grad_comparisons,
                "gradient_paths": paths, "original_cpu_intermediate_forward_max_errors": source_device_outputs,
                "legacy_changes": "In-memory AST device strings only; GPU gradient reference retargets CPU intermediates to the same GPU; original CPU-intermediate forward is checked separately; constructor stops before the refinement branch"}
    finally:
        sys.setprofile(previous_profile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deep_lie_pretrain_A.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    result = contracts(config, torch.device(args.device))
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))
