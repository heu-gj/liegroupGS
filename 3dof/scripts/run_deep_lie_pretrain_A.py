#!/usr/bin/env python3
"""Prepare the audited A manifest and run only a bounded 100-300 step GPU smoke."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.deep_lie_pretrain_a import (  # noqa: E402
    SOURCE, LegacyBatchA, ensure_manifest, load_adapter, sha256, write_json,
)
from src.lie.pretrain_a import DeepLiePretrainA, assert_a_only  # noqa: E402
from scripts.test_deep_lie_pretrain_A import contracts, seed  # noqa: E402
from scripts.verify_deep_lie_single_scene import verify  # noqa: E402


def checked_config(path):
    config = json.loads(path.read_text())
    if config["stage"] != "step11B-0_smoke_only" or not 100 <= config["smoke_iterations"] <= 300:
        raise ValueError("This entry permits only 100-300 smoke iterations; no full-training mode")
    tree = ast.parse(SOURCE.read_text())
    defaults = {}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Attribute) and call.func.attr == "add_argument":
                default = next((k.value for k in call.keywords if k.arg == "default"), None)
                if default is not None:
                    defaults[ast.literal_eval(call.args[0])[2:]] = eval(
                        compile(ast.Expression(default), str(SOURCE), "eval"), {"__builtins__": {}, "np": np})
    matched = ("num_block", "block_size", "grid_num", "grid_angle", "num_B_loc", "num_B_dtheta",
               "x_location_num", "x_location_length", "y_location_num", "y_location_length",
               "im_w", "im_h", "channel", "nins_per_batch", "nimg_per_ins", "lr", "beta1",
               "recons_weight", "rot_reg_weight", "B_reg_weight")
    for name in matched:
        if config[name] != defaults[name]:
            raise ValueError(f"Configuration changes the audited legacy default: {name}")
    model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "decoder_model")
    training = next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "train")
    bsz = next(ast.literal_eval(n.value) for n in training.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "bsz" for t in n.targets))
    scheduler = next(n for n in ast.walk(training) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute) and n.func.attr == "StepLR")
    scheduler_args = {k.arg: ast.literal_eval(k.value) for k in scheduler.keywords}
    clipping = next(n for n in ast.walk(training) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and n.func.attr == "clip_grad_norm_")
    clip = next(ast.literal_eval(k.value) for k in clipping.keywords if k.arg == "max_norm")
    if (bsz, scheduler_args["step_size"], scheduler_args["gamma"], clip, defaults["epoch"]) != (
            config["synthetic_pair_count"], config["scheduler_step_size"], config["scheduler_gamma"],
            config["gradient_clip_norm"], config["legacy_budget_reference_only"]["loop_iterations"]):
        raise ValueError("Batch, optimizer schedule or source-budget reference differs")
    adam = next(n for n in ast.walk(training) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == "Adam")
    betas = next(k.value for k in adam.keywords if k.arg == "betas")
    if ast.literal_eval(betas.elts[1]) != config["beta2"]:
        raise ValueError("Adam beta2 differs")
    if any("diffusion" in key or "unet" in key for key in config):
        raise ValueError("A config must not contain refinement-branch controls")
    return config


def protected_hashes(config):
    raw = ROOT / "data/raw/mp3d/data/output"
    dev = ROOT / config["dev_root"]
    paths = [*ROOT.joinpath("legacy").rglob("*.py"),
             *(raw / name for name in ("pose.txt", "pose_test.txt", "train_meta.json", "test_meta.json")),
             dev / "metadata.json", dev / "split.json", ROOT / "data/manifests/deep_lie_train_audit_v1.json"]
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def code_hashes(config_path):
    paths = [Path(__file__), ROOT / "src/lie/pretrain_a.py", ROOT / "src/lie/deep_lie.py",
             ROOT / "src/data/deep_lie_pretrain_a.py", ROOT / "src/data/deep_lie_single_scene.py",
             ROOT / "scripts/test_deep_lie_pretrain_A.py", ROOT / "scripts/verify_deep_lie_single_scene.py", config_path]
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def prepare(config, config_path):
    output = ROOT / config["output_dir"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Will not overwrite existing preparation: {output}")
    before = protected_hashes(config)
    audit = verify(ROOT / config["layout_root"])
    if audit["status"] != "passed":
        raise ValueError("Full single-scene data audit failed")
    adapter = load_adapter(config)
    manifest, digest = ensure_manifest(adapter, config, create=True)
    if protected_hashes(config) != before:
        raise ValueError("Protected file changed during preparation")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    write_json(output / "data_audit.json", audit)
    write_json(output / "manifest_receipt.json", {
        "path": str(ROOT / config["manifest_path"]), "sha256": digest, "counts": manifest["counts"],
        "filters": manifest["filters"], "isolated_candidates": manifest["isolated_candidates"],
    })
    write_json(output / "provenance.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.executable,
        "python_version": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "code_sha256": code_hashes(config_path), "protected_sha256": before,
        "manifest_sha256": digest,
        "objective": "0.01*reconstruction + 100*(location_motion+view_motion) + 0.8*B_rotation",
        "reconstruction": "Two endpoints: 0.5*sum(mean_batch((decoded-target)^2)) each; normalized RGB [-1,1]",
        "motion": "0.5*sum(mean_batch((M(delta)*code0-code1)^2)), real plus auxiliary pairs in each system",
        "B_rotation": "36/720*sum(mean_over_720((R[dtheta]*B[theta]-B[(theta+dtheta)%144])^2)); R=I+aT+a^2*T^2/2",
        "removed": ["Diffusion U-Net", "refinement condition projections", "diffusion objective and optimizer parameters"],
        "preserved": ["original retained-parameter initialization order", "original origin retry/rejection sampler",
                      "original auxiliary pose distributions and quantization", "original decoder/loss weights/reductions"],
        "adaptations": ["audited single-scene train-only filtering", "device-local equivalent Lie algebra operations",
                        "strict deterministic execution", "complete optimizer/scheduler/RNG checkpoints",
                        "100-300 updates only; no original diffusion activation schedule"],
        "yaw_limitation": "Independent yaw endpoint codes; no global periodic-continuity repair",
        "gradient_limitation": "Residuals are locally differentiable; grid and direction switches are not globally smooth",
        "formal_pretraining_started": False,
    })
    return {"status": "prepared", "manifest_sha256": digest, "counts": manifest["counts"]}


def validate_preparation(config, config_path):
    output = ROOT / config["output_dir"]
    if json.loads((output / "config.json").read_text()) != config:
        raise ValueError("Frozen A config changed")
    provenance = json.loads((output / "provenance.json").read_text())
    if provenance["code_sha256"] != code_hashes(config_path) or provenance["protected_sha256"] != protected_hashes(config):
        raise ValueError("Code or protected data changed after preparation")
    adapter = load_adapter(config)
    manifest, digest = ensure_manifest(adapter, config)
    if digest != provenance["manifest_sha256"]:
        raise ValueError("Frozen manifest hash changed")
    return adapter, manifest, digest


def state_checksum(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def state_equal(first, second):
    if type(first) is not type(second):
        return False
    if torch.is_tensor(first):
        return first.dtype == second.dtype and first.device == second.device and torch.equal(first, second)
    if isinstance(first, np.ndarray):
        return first.dtype == second.dtype and np.array_equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(state_equal(first[key], second[key]) for key in first)
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(state_equal(a, b) for a, b in zip(first, second))
    return first == second


def optimizers(model, config):
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], betas=(config["beta1"], config["beta2"]))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config["scheduler_step_size"], config["scheduler_gamma"])
    assert_a_only(model, optimizer)
    return optimizer, scheduler


def update(model, optimizer, scheduler, batch, config):
    torch.cuda.synchronize()
    start = time.perf_counter()
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    losses = model(batch)
    losses["total"].backward()
    norms = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"Missing or nonfinite gradient: {name}")
        norms[name] = float(parameter.grad.norm())
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"], error_if_nonfinite=True))
    optimizer.step()
    scheduler.step()
    changes = {}
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(name)
        changes[name] = float((parameter.detach() - before[name]).norm())
    torch.cuda.synchronize()
    return {"loss": {name: float(value.detach()) for name, value in losses.items() if value.ndim == 0},
            "gradient_norm_pre_clip": norm, "parameter_gradient_norms": norms,
            "parameter_update_l2": changes, "learning_rate": scheduler.get_last_lr()[0],
            "forward_backward_step_seconds": time.perf_counter() - start}


def checkpoint(path, model, optimizer, scheduler, step, config, digest, config_path):
    if path.exists():
        raise FileExistsError(path)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "step": step, "rng": rng_state(), "config": config, "manifest_sha256": digest,
                "code_sha256": code_hashes(config_path),
                "purpose": "A smoke checkpoint, not an accepted pretrained representation"}, path)


def check_resume(path, model, optimizer, scheduler, sampler, config):
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    restored = DeepLiePretrainA(config, "cuda:0")
    restored.load_state_dict(loaded["model"])
    ropt, rsch = optimizers(restored, config)
    ropt.load_state_dict(loaded["optimizer"])
    rsch.load_state_dict(loaded["scheduler"])
    restore_rng(loaded["rng"])
    initial = {"model": state_equal(model.state_dict(), restored.state_dict()),
               "optimizer": state_equal(optimizer.state_dict(), ropt.state_dict()),
               "scheduler": state_equal(scheduler.state_dict(), rsch.state_dict()),
               "rng": state_equal(rng_state(), loaded["rng"])}
    if not all(initial.values()):
        raise AssertionError(f"Initial checkpoint reload failed: {initial}")
    batch, ids = sampler()
    after = update(model, optimizer, scheduler, batch, config)
    after_rng = rng_state()
    restore_rng(loaded["rng"])
    repeated_batch, repeated_ids = sampler()
    repeated = update(restored, ropt, rsch, repeated_batch, config)
    next_step = {"batch": state_equal(batch, repeated_batch) and ids == repeated_ids,
                 "model": state_equal(model.state_dict(), restored.state_dict()),
                 "optimizer": state_equal(optimizer.state_dict(), ropt.state_dict()),
                 "scheduler": state_equal(scheduler.state_dict(), rsch.state_dict()),
                 "loss": after["loss"] == repeated["loss"], "rng": state_equal(after_rng, rng_state())}
    if not all(next_step.values()):
        raise AssertionError(f"Restored next actual sampled update differs: {next_step}")
    return {"initial_reload": initial, "next_sampled_update": next_step,
            "probe_only_updates": 2, "checkpoint_step": loaded["step"],
            "next_batch_train_image_ids": ids, "next_loss": after["loss"]}


def plot_logs(logs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for axis, name in zip(axes.flat, ("total", "recon", "rot_loc", "rot_view", "b_rotation")):
        axis.plot([row["step"] for row in logs], [row["loss"][name] for row in logs], linewidth=1)
        axis.set_title(name)
        axis.set_xlabel("Smoke update")
    axes.flat[-1].plot([row["step"] for row in logs], [row["step_seconds"] for row in logs], linewidth=1)
    axes.flat[-1].set_title("Step seconds, including data")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def smoke(config, config_path):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Select physical GPU 3 with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3")
    torch.cuda.init()
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one visible GPU")
    device = torch.device("cuda:0")
    adapter, manifest, digest = validate_preparation(config, config_path)
    output = ROOT / config["output_dir"] / "smoke_cuda"
    output.mkdir(exist_ok=False)
    started = time.perf_counter()
    result = {"status": "failed", "full_pretraining_started": False, "pose_encoder_trained": False,
              "joint_3dgs_trained": False, "device": str(device), "physical_gpu": 3,
              "gpu_name": torch.cuda.get_device_name(device), "manifest_sha256": digest,
              "counts": manifest["counts"], "configured_iterations": config["smoke_iterations"]}
    logs = []
    try:
        contract = contracts(config, device, adapter)
        write_json(output / "legacy_contracts.json", contract)
        seed(config)
        model = DeepLiePretrainA(config, device)
        optimizer, scheduler = optimizers(model, config)
        inspection = assert_a_only(model, optimizer)
        sampler = LegacyBatchA(config, adapter, device)
        initial = {name: value.detach().cpu().clone() for name, value in model.named_parameters()}
        initial_checksum = state_checksum(model)
        torch.cuda.reset_peak_memory_stats(device)
        loop_start = time.perf_counter()
        with (output / "train_log.jsonl").open("x", encoding="utf-8") as handle:
            for step in range(1, config["smoke_iterations"] + 1):
                step_start = time.perf_counter()
                batch, ids = sampler()
                batch_seconds = time.perf_counter() - step_start
                record = update(model, optimizer, scheduler, batch, config)
                record.update(step=step, train_image_ids=ids, batch_seconds=batch_seconds,
                              step_seconds=time.perf_counter() - step_start,
                              elapsed_seconds=time.perf_counter() - loop_start,
                              cuda_allocated_bytes=torch.cuda.memory_allocated(device),
                              cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
                record["weighted_loss"] = {
                    "reconstruction": config["recons_weight"] * record["loss"]["recon"],
                    "location_motion": config["rot_reg_weight"] * record["loss"]["rot_loc"],
                    "view_motion": config["rot_reg_weight"] * record["loss"]["rot_view"],
                    "B_rotation": config["B_reg_weight"] * record["loss"]["b_rotation"],
                }
                logs.append(record)
                handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                handle.flush()
                if step == 1 or step % config["log_every"] == 0:
                    print(json.dumps({key: record[key] for key in ("step", "loss", "gradient_norm_pre_clip", "step_seconds")}), flush=True)
                if step % config["checkpoint_every"] == 0 or step == config["smoke_iterations"]:
                    checkpoint(output / f"checkpoint_{step:06d}.pt", model, optimizer, scheduler, step, config, digest, config_path)
        updates = {name: {"l2": float((value.detach().cpu() - initial[name]).norm()),
                          "max_abs": float((value.detach().cpu() - initial[name]).abs().max())}
                   for name, value in model.named_parameters()}
        critical = [name for name in updates if name.startswith("representation.") or name.endswith(".weight")]
        if not all(updates[name]["l2"] > 0 for name in critical):
            raise AssertionError(f"Retained critical parameter did not update: {updates}")
        final_checksum = state_checksum(model)
        final_checkpoint = output / f"checkpoint_{config['smoke_iterations']:06d}.pt"
        write_json(output / "parameter_updates.json", updates)
        resume = check_resume(final_checkpoint, model, optimizer, scheduler, sampler, config)
        write_json(output / "checkpoint_validation.json", resume)
        plot_logs(logs, output / "loss_curves.png")
        validate_preparation(config, config_path)
        assert_a_only(model, optimizer)
        result.update(status="passed", iterations_completed=len(logs),
                      initial_loss=logs[0]["loss"], final_loss=logs[-1]["loss"],
                      initial_weighted_loss=logs[0]["weighted_loss"], final_weighted_loss=logs[-1]["weighted_loss"],
                      initial_parameter_checksum=initial_checksum, final_parameter_checksum=final_checksum,
                      parameter_updates=updates, inspection=inspection, unet_constructor_calls=contract["unet_constructor_calls"],
                      diffusion_loss_computed=False, checkpoint=str(final_checkpoint), checkpoint_validation=resume,
                      finite_loss_and_gradients=True, retained_parameters_updated=True,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      step_seconds_mean=float(np.mean([row["step_seconds"] for row in logs])),
                      step_seconds_median=float(np.median([row["step_seconds"] for row in logs])),
                      update_seconds_median=float(np.median([row["forward_backward_step_seconds"] for row in logs])),
                      unique_train_images_seen=len({image for row in logs for image in row["train_image_ids"]}),
                      protected_files_unchanged=True, legacy_numerical_contract_passed=True,
                      accepted_representation_quality=False,
                      next_stage="May prepare Step 11B-A full pretraining; do not treat smoke as learned pose quality")
    except Exception as error:
        import traceback
        result.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
                      iterations_completed=len(logs))
        raise
    finally:
        result["total_seconds"] = time.perf_counter() - started
        write_json(output / "summary.json", result)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deep_lie_pretrain_A.json")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare-only", action="store_true")
    actions.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = checked_config(args.config)
    if args.prepare_only:
        print(json.dumps(prepare(config, args.config), indent=2))
    else:
        smoke(config, args.config)
