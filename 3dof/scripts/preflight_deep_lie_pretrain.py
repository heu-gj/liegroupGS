#!/usr/bin/env python3
"""Step 11B preparation and gated prechecks. Never starts long training."""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
import traceback
from types import SimpleNamespace

# Set before importing torch/creating a CUDA context. Deterministic bilinear
# backward alone is insufficient if later GEMMs use an unconfigured cuBLAS.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.deep_lie_single_scene import SingleSceneAdapter, neighbor_table  # noqa: E402
from scripts.run_deep_lie_smoke import (  # noqa: E402
    DeepLieSmokeModel, finite_tensor,
)
from scripts.test_deep_lie_smoke import extracted_legacy, reference_inputs  # noqa: E402
from scripts.verify_deep_lie_single_scene import verify  # noqa: E402

SOURCE = ROOT / "legacy/mentor_py/py/New_perspective_synthesis_diff_simulated_data_gpu.py"
OUTPUT = ROOT / "outputs/DeepLie_Pretrain/step11B"
LAYOUT = ROOT / "data/processed/deep_lie_single_scene"


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def legacy_defaults():
    result = {}
    for node in ast.parse(SOURCE.read_text()).body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if not (isinstance(call.func, ast.Attribute) and call.func.attr == "add_argument"):
            continue
        defaults = [keyword.value for keyword in call.keywords if keyword.arg == "default"]
        if defaults:
            result[ast.literal_eval(call.args[0])[2:]] = eval(
                compile(ast.Expression(defaults[0]), str(SOURCE), "eval"),
                {"__builtins__": {}, "np": np},
            )
    return result


def get_adapter(width=128, height=128):
    dev = ROOT / "data/processed/mp3d_dev500"
    split = json.loads((dev / "split.json").read_text())
    frames = {int(row["image_id"]): row for row in json.loads((dev / "metadata.json").read_text())["frames"]}
    ids = set(map(int, split["val"] + split["test"]))
    poses = {tuple(frames[index][field] for field in ("x", "z", "yaw_degree")) for index in ids}
    return SingleSceneAdapter(LAYOUT, ids, poses, width=width, height=height)


def create_config():
    defaults = legacy_defaults()
    tree = ast.parse(SOURCE.read_text())
    model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "decoder_model")
    training = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "train")
    constants = {target.id: ast.literal_eval(node.value)
                 for node in training.body if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                 for target in node.targets if isinstance(target, ast.Name)}
    scheduler = next(node for node in ast.walk(training) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == "StepLR")
    scheduler_args = {keyword.arg: ast.literal_eval(keyword.value) for keyword in scheduler.keywords}
    clipping = next(node for node in ast.walk(training) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute) and node.func.attr == "clip_grad_norm_")
    clip_norm = next(ast.literal_eval(keyword.value) for keyword in clipping.keywords if keyword.arg == "max_norm")
    aliases = {"image_width": "im_w", "image_height": "im_h", "learning_rate": "lr"}
    config = dict(defaults)
    config.update({name: defaults[source] for name, source in aliases.items()})
    config.update({
        "seed_torch": 2345, "seed_numpy": 1608, "seed_python": 1608,
        "steps": defaults["epoch"], "real_pair_count": defaults["nimg_per_ins"] // 2,
        "synthetic_pair_count": constants["bsz"], "scheduler_step_size": scheduler_args["step_size"],
        "scheduler_gamma": scheduler_args["gamma"], "gradient_clip_norm": clip_norm,
        "diffusion_enable_after_zero_based_count": constants["diffusion_start_iter"],
        "first_diffusion_optimizer_step_one_based": constants["diffusion_start_iter"] + 2,
        "train": True, "training_started": False, "training_authorized_by_precheck": False,
        "data_path": str(LAYOUT), "output_dir": str(OUTPUT),
        "checkpoint_dir": str(OUTPUT / "checkpoints"), "sample_dir": str(OUTPUT / "samples"),
        "train_manifest": str(OUTPUT / "train_manifest.json"),
        "legacy_defaults": defaults,
        "budget_semantics": "120000 stochastic optimizer updates, not 120000 dataset sweeps",
        "physical_gpu": 3, "device": "cuda:0",
        "deterministic_algorithms": True,
        "cublas_workspace_config": ":4096:8",
        "initialization_note": "Reproduce legacy NumPy parameter draws and CPU PyTorch generator/layer initialization in the original order, before moving the model to the requested device.",
    })
    assert config["steps"] == 120000 and config["real_pair_count"] == 25
    assert config["lr"] == 1e-4 and config["beta1"] == 0.9
    assert [config[name] for name in ("recons_weight", "rot_reg_weight", "B_reg_weight", "diffusion_weight")] == [0.01, 100.0, 0.8, 0.1]
    return config


def source_hashes():
    paths = [*ROOT.joinpath("legacy").rglob("*.py"), SOURCE,
             ROOT / "src/lie/deep_lie.py", ROOT / "src/data/deep_lie_single_scene.py",
             ROOT / "scripts/run_deep_lie_smoke.py", ROOT / "scripts/verify_deep_lie_single_scene.py",
             ROOT / "scripts/test_deep_lie_pretrain.py",
             ROOT / "scripts/test_deep_lie_smoke.py", Path(__file__),
             ROOT / "scripts/audit_lie_gradient.py",
             ROOT / "configs/deep_lie_smoke.json"]
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def prepare():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing Step 11B preparation: {OUTPUT}")
    config = create_config()
    audit = verify(LAYOUT)
    if audit["status"] != "passed":
        raise RuntimeError(f"Single-scene data audit failed: {audit['status']}")
    counts = audit["counts"]["filtered_train"]
    if (counts["records"], counts["anchors"], counts["directed_pairs"]) != (19843, 12673, 61316):
        raise ValueError(f"Training pool changed: {counts}")
    adapter = get_adapter()
    neighbors = neighbor_table(adapter.tables["train"])
    manifest = {
        "schema_version": 1, "purpose": "Step 11B train-only preflight snapshot",
        "long_training_gate": "A successful full-size physical-GPU-3 precheck is required",
        "scene_id": "single_scene_user_confirmed", "instance_index": 0,
        "scene_evidence": "User confirmation; Habitat asset handle remains unknown",
        "group_directory_semantics": "layout_placeholder has no Habitat instance meaning",
        "counts": counts, "records": [],
    }
    raw = ROOT / "data/raw/mp3d/data/output"
    for key, (filename, pose) in adapter.tables["train"].items():
        manifest["records"].append({
            "image_id": int(Path(filename).stem), "image_path": str((raw / filename).resolve()),
            "image_sha256": sha256(raw / filename), "source_key": list(key),
            "x": pose[0], "z": pose[1], "yaw_degree": pose[2], "split": "train",
            "scene_id": manifest["scene_id"], "instance_index": 0,
            "neighbor_ids": [int(Path(adapter.tables["train"][other][0]).stem) for other in neighbors[key]],
        })
    seed(config)
    batch_started = time.perf_counter()
    batch, batch_ids = legacy_batch(config, adapter, torch.device("cpu"))
    batch_read = {
        "status": "passed", "device": "cpu", "full_train_pool": len(adapter.tables["train"]),
        "real_pairs": config["real_pair_count"], "auxiliary_pairs": config["synthetic_pair_count"],
        "image_shapes": [list(batch[name].shape) for name in ("image0", "image1")],
        "selected_train_image_ids": batch_ids, "read_and_quantize_seconds": time.perf_counter() - batch_started,
        "image_pose_key_match": True, "is_gpu_precheck": False, "optimizer_step_performed": False,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "train_manifest.json", manifest)
    config["train_manifest_sha256"] = sha256(OUTPUT / "train_manifest.json")
    write_json(OUTPUT / "config.json", config)
    write_json(OUTPUT / "data_audit.json", audit)
    write_json(OUTPUT / "cpu_full_batch_read.json", batch_read)
    protected = [*raw.glob("*.txt"), raw / "train_meta.json", raw / "test_meta.json",
                 ROOT / "data/processed/mp3d_dev500/metadata.json",
                 ROOT / "data/processed/mp3d_dev500/split.json",
                 ROOT / "data/manifests/deep_lie_train_audit_v1.json"]
    write_json(OUTPUT / "provenance.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.executable,
        "python_version": platform.python_version(), "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda, "numpy": np.__version__,
        "code_sha256": source_hashes(),
        "data_source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in protected},
        "manifest_sha256": config["train_manifest_sha256"],
        "diffusion_definition": "0.1 * (MSE(pred0, target0.detach()-base0.detach()) + MSE(pred1, target1.detach()-base1.detach()))",
        "total_objective": "0.01 * reconstruction + 100.0 * (rotation_location + rotation_view) + 0.8 * B_rotation + diffusion",
        "reconstruction_definition": "Sum over both real-pair endpoints of 0.5 * sum(mean_batch((decoded_image - image)^2))",
        "rotation_definition": "For each location/view system: 0.5 * sum(mean_batch((M(delta) * code0 - code1)^2)), summed separately over real pairs and 3000 auxiliary pairs",
        "B_rotation_definition": "36 / 720 * sum(mean_over_720((R[dtheta] * B[theta] - B[(theta+dtheta)%144])^2)); theta=0..143, dtheta=1..5; R=I+a*T+0.5*a^2*T^2",
        "diffusion_training_signal": "Original UNet receives the randomly noised detached base image, detached base conditioning image, t in [0,999], and learned latent condition. Its output is supervised against image residual, not against the returned Gaussian noise.",
        "diffusion_gradient_paths": "No gradient through base or target image; gradients through refiner and the instance/view/location condition codes",
        "legacy_checkpoint_limitation": "Legacy saves model and count only; it cannot exactly restore optimizer/scheduler/RNG",
        "yaw_limitation": "Raw yaw deltas and independent 0/360 codes remain unchanged; no global periodic continuity guarantee",
        "evaluation_limitation": "Single-scene image split, not unseen-scene or spatially independent evaluation",
        "training_started": False,
    })
    return {"status": "prepared_not_trained", "counts": counts, "manifest_sha256": config["train_manifest_sha256"]}


def check_snapshot():
    config = json.loads((OUTPUT / "config.json").read_text())
    provenance = json.loads((OUTPUT / "provenance.json").read_text())
    if {name: value for name, value in config.items() if name != "train_manifest_sha256"} != create_config():
        raise ValueError("Prepared config differs from the audited legacy-default configuration")
    if sha256(OUTPUT / "train_manifest.json") != config["train_manifest_sha256"]:
        raise ValueError("Prepared manifest hash changed")
    for category in ("code_sha256", "data_source_sha256"):
        for path, expected in provenance[category].items():
            if sha256(ROOT / path) != expected:
                raise ValueError(f"Provenance changed; do not reuse this snapshot: {path}")
    return config


def diffusion_type():
    tree = ast.parse(SOURCE.read_text())
    definitions = [node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name in ("SimpleDiffusionRefinement", "SimpleUNet")]
    scope = {"torch": torch, "nn": nn, "F": F, "math": math}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(SOURCE), "exec"), scope)
    return scope["SimpleDiffusionRefinement"]


class FullObjective(DeepLieSmokeModel):
    """Existing Lie/decoder extraction plus the unchanged legacy diffusion network."""

    def __init__(self, config, device):
        torch_state = torch.get_rng_state()
        super().__init__(config, torch.device("cpu"))
        # Allocate with the existing extraction, then replay the original mixed
        # NumPy/CPU-torch initialization order instead of the smoke RNG sequence.
        torch.set_rng_state(torch_state)
        with torch.no_grad():
            for parameter in (self.v_instance, self.representation.v_location, self.representation.v_view):
                parameter.copy_(torch.tensor(np.random.normal(scale=0.001, size=tuple(parameter.shape)), dtype=torch.float32))
            for parameter in (self.representation.B_rot_M, self.representation.B_loc_M, self.representation.T_loc_M):
                parameter.copy_(torch.randn_like(parameter) * 0.001)
            for name in ("gamma2", "beta2", "gamma4", "beta4", "gamma6", "beta6", "gamma8", "beta8"):
                parameter = getattr(self, name)
                parameter.copy_(torch.tensor(np.random.normal(scale=0.001, size=tuple(parameter.shape)), dtype=torch.float32))
            for name in ("h1_dense", "h2_conv_transpose", "h4_conv_transpose", "h6_conv_transpose", "h8_conv_transpose", "h10_conv_transpose"):
                getattr(self, name).reset_parameters()
        self.diffusion_refiner = diffusion_type()(SimpleNamespace(**config))
        self.diffusion_weight = config["diffusion_weight"]
        self.use_diffusion = True  # Exercise every term in prechecks, not the warmup schedule.
        self.to(device)

    def forward(self, batch):
        losses = super().forward(batch)
        diffusion = losses["total"].new_zeros(())
        if self.use_diffusion:
            instance = self.v_instance / self.v_instance.norm(dim=-1, keepdim=True)
            terms = []
            for index in (0, 1):
                view, loc = self.code_pair(batch[f"target{index}"])
                condition = torch.cat((instance.expand(view.shape[0], -1), view, loc), dim=-1)
                base = losses[f"image{index}"].detach()
                residual = batch[f"image{index}"].detach() - base
                predicted, _ = self.diffusion_refiner(base, condition)
                terms.append(F.mse_loss(predicted, residual))
                with torch.no_grad():
                    losses[f"image{index}"] = base + predicted
            diffusion = self.diffusion_weight * sum(terms)
        losses["diffusion"] = diffusion
        losses["total"] = losses["total"] + diffusion
        finite_tensor(losses["total"], "full_objective.total")
        return losses


def legacy_batch(config, adapter, device):
    """Execute the original train-loop batch prefix, with only CUDA literals retargeted."""
    tree = ast.parse(SOURCE.read_text())
    model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "decoder_model")
    train = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == "train")
    loop = next(node for node in train.body if isinstance(node, ast.For))
    prefix = []
    for node in loop.body:
        prefix.append(node)
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.ListComp)
                and any(isinstance(target, ast.Name) and target.id == "input_date" for target in node.targets)):
            break
    else:
        raise ValueError("Cannot locate the original batch-construction boundary")
    prefix.insert(0, ast.Assign(targets=[ast.Name(id="bsz", ctx=ast.Store())],
                                value=ast.Constant(value=config["synthetic_pair_count"])))
    prefix.append(ast.Return(value=ast.Name(id="input_date", ctx=ast.Load())))
    function = ast.FunctionDef(name="build_batch", args=ast.arguments(
        posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=prefix, decorator_list=[])
    methods = [node for node in model.body if isinstance(node, ast.FunctionDef)
               and node.name in ("quantize_angle", "quantize_loc")]
    wrapper = ast.ClassDef(name="BatchBuilder", bases=[], keywords=[], body=methods + [function], decorator_list=[])

    class DeviceOnly(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str) and node.value.startswith("cuda:"):
                return ast.copy_location(ast.Constant(value=str(device)), node)
            return node

    module = ast.fix_missing_locations(DeviceOnly().visit(ast.Module(body=[wrapper], type_ignores=[])))
    scope = {"np": np, "torch": torch}
    exec(compile(module, str(SOURCE), "exec"), scope)

    class ReaderFacade:
        def get_item(self, index, num_pair, mode, use_all=False):
            if index != 0 or mode != "train" or use_all:
                raise ValueError("Only filtered single-scene train pairing is allowed")
            images, poses = adapter.get_item(num_pair, mode="train")
            by_pose = {tuple(value[1]): (key, value[0]) for key, value in adapter.tables["train"].items()}
            self.image_ids = []
            for image, pose in zip(images, poses):
                key, filename = by_pose[tuple(pose)]
                expected, expected_pose = adapter.read_record(key)
                if not np.array_equal(image, expected) or not np.array_equal(pose, expected_pose):
                    raise ValueError("Training image/pose/key correspondence failed")
                self.image_ids.append(int(Path(filename).stem))
            return images, poses

    builder = scope["BatchBuilder"]()
    for name, value in config.items():
        setattr(builder, name, value)
    builder.npair_per_ins = config["real_pair_count"]
    builder.nimg_per_ins = 2 * config["real_pair_count"]
    builder.xy_scale = np.array([config["x_location_length"], config["y_location_length"]])
    builder.data_loader = ReaderFacade()
    values = builder.build_batch()
    targets = [{}, {}, {}, {}]
    order = [(0, "grid_angle"), (0, "rest_angle"), (1, "grid_angle"), (1, "rest_angle"),
             (2, "grid_angle"), (2, "rest_angle"), (3, "grid_angle"), (3, "rest_angle"),
             (0, "grid_loc"), (1, "grid_loc"), (0, "rest_loc"), (1, "rest_loc"),
             (2, "grid_loc"), (3, "grid_loc"), (2, "rest_loc"), (3, "rest_loc")]
    for (index, name), tensor in zip(order, values[3:]):
        targets[index][name] = tensor.cpu().numpy()
    return {"image0": values[0], "image1": values[1], "target0": targets[0], "target1": targets[1],
            "add_target0": targets[2], "add_target1": targets[3]}, builder.data_loader.image_ids


def seed(config):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != config["cublas_workspace_config"]:
        raise ValueError("CUBLAS_WORKSPACE_CONFIG differs from the frozen deterministic configuration")
    torch.use_deterministic_algorithms(config["deterministic_algorithms"], warn_only=False)
    random.seed(config["seed_python"])
    np.random.seed(config["seed_numpy"])
    torch.manual_seed(config["seed_torch"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed_torch"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def optimizer_for(model, config):
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], betas=(config["beta1"], 0.999))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config["scheduler_step_size"], config["scheduler_gamma"])
    return optimizer, scheduler


def compare_state(left, right):
    """Exact recursive comparison with bounded diagnostics, including device policy."""
    differences = []
    max_abs = 0.0

    def different(path, reason):
        differences.append({"path": path, "reason": reason})

    def compare(a, b, path):
        nonlocal max_abs
        if type(a) is not type(b):
            different(path, "type")
        elif torch.is_tensor(a):
            if a.device != b.device or a.dtype != b.dtype or a.shape != b.shape:
                different(path, "tensor_metadata")
            if a.shape == b.shape and a.dtype == b.dtype:
                ac, bc = a.detach().cpu(), b.detach().cpu()
                if not torch.equal(ac, bc):
                    error = float((ac.double() - bc.double()).abs().max())
                    max_abs = max(max_abs, error) if math.isfinite(error) else float("inf")
                    different(path, "tensor_value")
        elif isinstance(a, np.ndarray):
            if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
                different(path, "numpy_array")
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                different(path, "dictionary_keys")
            for key in a.keys() & b.keys():
                compare(a[key], b[key], f"{path}.{key}")
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                different(path, "sequence_length")
            for index, (aa, bb) in enumerate(zip(a, b)):
                compare(aa, bb, f"{path}[{index}]")
        elif a != b:
            different(path, "value")

    compare(left, right, "state")
    return {"exact": not differences, "difference_count": len(differences),
            "max_abs_tensor_error": max_abs if math.isfinite(max_abs) else None,
            "first_differences": differences[:20]}


def determinism_settings():
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }


def one_update(model, optimizer, scheduler, batch, config):
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    losses = model(batch)
    losses["total"].backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            raise ValueError(f"Missing enabled-branch gradient: {name}")
        finite_tensor(parameter.grad, name + ".grad")
    grad = float(nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"], error_if_nonfinite=True))
    optimizer.step()
    scheduler.step()
    updates = {name: float((value.detach() - before[name]).norm()) for name, value in model.named_parameters()}
    for name, value in model.named_parameters():
        finite_tensor(value, name)
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    return {"loss": {name: float(value.detach()) for name, value in losses.items() if value.ndim == 0},
            "gradient_norm_pre_clip": grad, "parameter_update_l2": updates,
            "learning_rate": scheduler.get_last_lr()[0], "step_seconds": time.perf_counter() - started}


def precheck(cpu_contract=False):
    config = check_snapshot()
    run = OUTPUT / (("cpu_contract_" if cpu_contract else "gpu_precheck_")
                    + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run.mkdir()
    result = {"status": "not_started", "formal_training_started": False,
              "is_required_full_gpu_precheck": not cpu_contract, "physical_gpu": 3 if not cpu_contract else None,
              "torch": torch.__version__, "runtime_cuda": torch.version.cuda,
              "manifest_sha256": config["train_manifest_sha256"]}
    try:
        if cpu_contract:
            device = torch.device("cpu")
            config.update(real_pair_count=2, nimg_per_ins=4, synthetic_pair_count=32)
            torch.set_num_threads(4)
        else:
            if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
                raise ValueError("Use CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3")
            device = torch.device("cuda:0")
            torch.cuda.init()
            if torch.cuda.device_count() != 1:
                raise RuntimeError("Expected exactly one visible GPU")
            torch.ones(1, device=device)
            result["gpu_name"] = torch.cuda.get_device_name(device)
            torch.cuda.reset_peak_memory_stats(device)
        seed(config)
        result["determinism"] = determinism_settings()
        adapter = get_adapter()
        manifest = json.loads((OUTPUT / "train_manifest.json").read_text())
        actual = {int(Path(file).stem): (list(key), list(pose)) for key, (file, pose) in adapter.tables["train"].items()}
        expected = {row["image_id"]: (row["source_key"], [row["x"], row["z"], row["yaw_degree"]]) for row in manifest["records"]}
        if actual != expected:
            raise ValueError("Adapter pool differs from prepared manifest")
        neighbors = neighbor_table(adapter.tables["train"])
        manifest_by_id = {row["image_id"]: row for row in manifest["records"]}
        for key, (filename, _) in adapter.tables["train"].items():
            row = manifest_by_id[int(Path(filename).stem)]
            expected_neighbors = [int(Path(adapter.tables["train"][other][0]).stem) for other in neighbors[key]]
            if row["neighbor_ids"] != expected_neighbors or sha256(row["image_path"]) != row["image_sha256"]:
                raise ValueError(f"Manifest neighbor or image hash changed: {filename}")
        model = FullObjective(config, device).to(device)
        batch, ids = legacy_batch(config, adapter, device)
        if model.v_instance.shape != (1, 768):
            raise ValueError("Invalid single-scene instance code")
        result.update(device=str(device), selected_train_image_ids=ids,
                      full_train_pool=len(actual), real_pairs=config["real_pair_count"],
                      auxiliary_pairs=config["synthetic_pair_count"], diffusion_enabled=True)
        if cpu_contract:
            model.eval()
            state = rng_state()
            actual_losses = model(batch)
            actual_losses["total"].backward()
            gradients = {name: value.grad.clone() for name, value in model.named_parameters()}
            model.zero_grad(set_to_none=True)
            reference = extracted_legacy(model, config, device)
            reference.use_diffusion = True
            reference.diffusion_weight = config["diffusion_weight"]
            reference.diffusion_refiner.eval()
            restore_rng(state)
            original = reference(reference_inputs(batch, device))
            original[-1].backward()
            parity = {}
            for name, value in zip(("rot_loc", "rot_view", "recon", "b_rotation", "image0", "image1", "total"), original):
                parity[name] = float((actual_losses[name].detach() - value.detach()).abs().max())
                if not torch.allclose(actual_losses[name].detach(), value.detach(), atol=1e-6, rtol=1e-5):
                    raise ValueError(f"Original full objective differs: {name}: {parity[name]}")
            errors = {name: float((value.grad - gradients[name]).abs().max()) for name, value in model.named_parameters()}
            if any(not torch.allclose(value.grad, gradients[name], atol=1e-5, rtol=1e-4)
                   for name, value in model.named_parameters()):
                raise ValueError(f"Full-objective parameter gradient comparison failed: {errors}")
            result.update(original_full_objective_max_abs_errors=parity,
                          original_parameter_gradient_max_abs_error=max(errors.values()))
            del actual_losses, original, reference, gradients
            restore_rng(state)
        model.train()
        optimizer, scheduler = optimizer_for(model, config)
        first = one_update(model, optimizer, scheduler, batch, config)
        result["first_update"] = first
        if not all(first["parameter_update_l2"]["representation." + name] > 0
                   for name in ("v_location", "v_view", "B_loc_M", "B_rot_M", "T_loc_M")):
            raise ValueError("Representation parameter did not update")
        checkpoint = run / "precheck_step_000001.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "step": 1, "rng": rng_state(),
                    "config": config, "use_diffusion": model.use_diffusion,
                    "determinism": determinism_settings(),
                    "manifest_sha256": config["train_manifest_sha256"],
                    "purpose": "Precheck only; not a formally pretrained model"}, checkpoint)
        result["checkpoint"] = str(checkpoint)
        # Keep CPU Adam step counters and RNG byte tensors on CPU. The model
        # and optimizer loaders move weights/moments onto their parameter device.
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
        restored = FullObjective(config, device).to(device)
        restored.load_state_dict(loaded["model"])
        restored.use_diffusion = loaded["use_diffusion"]
        restored.train(model.training)
        restored_optimizer, restored_scheduler = optimizer_for(restored, config)
        restored_optimizer.load_state_dict(loaded["optimizer"])
        restored_scheduler.load_state_dict(loaded["scheduler"])
        restoration = {
            "model": compare_state(model.state_dict(), restored.state_dict()),
            "optimizer": compare_state(optimizer.state_dict(), restored_optimizer.state_dict()),
            "scheduler": compare_state(scheduler.state_dict(), restored_scheduler.state_dict()),
            "determinism": compare_state(determinism_settings(), loaded["determinism"]),
        }
        restore_rng(loaded["rng"])
        restoration["rng"] = compare_state(rng_state(), loaded["rng"])
        result["checkpoint_restoration"] = restoration
        if not all(row["exact"] for row in restoration.values()):
            raise ValueError("Checkpoint restoration state differs; see checkpoint_restoration")
        second = one_update(model, optimizer, scheduler, batch, config)
        restore_rng(loaded["rng"])
        repeated = one_update(restored, restored_optimizer, restored_scheduler, batch, config)
        comparison = {
            "model": compare_state(model.state_dict(), restored.state_dict()),
            "optimizer": compare_state(optimizer.state_dict(), restored_optimizer.state_dict()),
            "scheduler": compare_state(scheduler.state_dict(), restored_scheduler.state_dict()),
            "loss": compare_state(second["loss"], repeated["loss"]),
            "parameter_updates": compare_state(second["parameter_update_l2"], repeated["parameter_update_l2"]),
        }
        result.update(next_step_comparison=comparison, repeated_next_step=second,
                      restored_next_step=repeated)
        if not all(row["exact"] for row in comparison.values()):
            raise ValueError("Restored next optimizer step differs; see next_step_comparison")
        result.update(status="passed", first_update=first, repeated_next_step=second,
                      checkpoint=str(checkpoint), checkpoint_reload_and_next_step_exact=True,
                      all_enabled_parameter_gradients_finite=True)
        if device.type == "cuda":
            result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            result["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    except Exception as error:
        result.update(status="blocked_or_failed", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
    finally:
        if result.get("device", "").startswith("cuda"):
            result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            result["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    write_json(run / "result.json", result)
    print(json.dumps({"result_path": str(run / "result.json"), **result}, indent=2, allow_nan=False))
    return result["status"] == "passed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare-only", action="store_true")
    actions.add_argument("--gpu-precheck", action="store_true")
    actions.add_argument("--cpu-contract-test", action="store_true")
    args = parser.parse_args()
    OUTPUT = args.output_dir.resolve()
    if args.prepare_only:
        print(json.dumps(prepare(), indent=2))
    else:
        sys.exit(0 if precheck(cpu_contract=args.cpu_contract_test) else 1)
