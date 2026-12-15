#!/usr/bin/env python3
"""Train-only A representation, fixed validation, exact resume and quality audits."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.deep_lie_pretrain_a import LegacyBatchA, sha256, write_json, ensure_manifest
from src.data.deep_lie_single_scene import key_from_pose, neighbor_table
from src.lie.pretrain_a import DeepLiePretrainA, assert_a_only
from scripts.run_deep_lie_pretrain_A import (
    checked_config, validate_preparation, protected_hashes, code_hashes,
    update, optimizers, rng_state, restore_rng, state_equal, state_checksum,
)
from scripts.test_deep_lie_pretrain_A import seed


@contextmanager
def preserved_rng():
    saved = rng_state()
    try:
        yield
    finally:
        restore_rng(saved)


def to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_cpu(v) for v in value]
    return value


def on_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: on_device(v, device) for k, v in value.items()}
    return value


def targets(poses, config, branch=0):
    spacing = poses.new_tensor([config["x_location_length"], config["y_location_length"]])
    location = poses[:, :2] / spacing
    angle = poses[:, 2] / (180.0 / config["grid_num"])
    gl = (torch.floor(location) + branch).clamp(0, config["x_location_num"])
    ga = (torch.floor(angle) + branch).clamp(0, 2 * config["grid_num"])
    return {"grid_loc": gl.long(), "rest_loc": location - gl,
            "grid_angle": ga.long(), "rest_angle": angle - ga}


def validation_data(adapter, manifest, config, output):
    dev = ROOT / config["dev_root"]
    split = json.loads((dev / "split.json").read_text())
    frames = {int(r["image_id"]): r for r in json.loads((dev / "metadata.json").read_text())["frames"]}
    train = manifest["records"]
    test_table = adapter.source_tables["test"]
    forbidden_ids = {int(Path(f).stem) for f, _ in test_table.values()}
    forbidden_ids |= set(split["test"])
    forbidden_poses = {tuple(p) for _, p in test_table.values()}
    forbidden_hashes = {sha256(adapter.scene_path / f) for f, _ in test_table.values()}
    for i in split["test"]:
        forbidden_poses.add(tuple(frames[i][k] for k in ("x", "z", "yaw_degree")))
        forbidden_hashes.add(sha256(adapter.scene_path / f"{i}.jpg"))
    train_ids = {r["image_id"] for r in train}
    train_poses = {tuple(r[k] for k in ("x", "z", "yaw_degree")) for r in train}
    train_hashes = {r["image_sha256"] for r in train}
    rows, excluded, images, poses = [], [], [], []
    for index in split["val"]:
        pose = tuple(frames[index][k] for k in ("x", "z", "yaw_degree"))
        path = adapter.scene_path / f"{index}.jpg"
        digest = sha256(path)
        reasons = []
        if index in forbidden_ids:
            reasons.append("test_id")
        if pose in forbidden_poses:
            reasons.append("test_exact_pose")
        if digest in forbidden_hashes:
            reasons.append("test_image_hash")
        if index in train_ids or pose in train_poses or digest in train_hashes:
            raise ValueError(f"Validation/training leakage: {index}")
        if reasons:
            excluded.append({"image_id": index, "reasons": reasons})
            continue
        image = adapter.scope["load_rgb"](str(path), config["im_w"], config["im_h"])
        rows.append({"image_id": index, "image_sha256": digest, "pose": pose})
        images.append(torch.from_numpy(image).permute(2, 0, 1))
        poses.append(pose)
    if not rows:
        raise ValueError("No test-isolated validation records")
    keys = {key_from_pose(row["pose"]): row for row in rows}
    pairs = sum(map(len, neighbor_table(keys).values()))
    receipt = {"source": "Existing dev500 val (no split reassignment)", "original_val_images": len(split["val"]),
               "eligible_val_images": len(rows), "excluded": excluded, "records": rows,
               "real_original_rule_motion_pairs": pairs,
               "motion_policy": "Independent fixed synthetic pose pairs; no invented image neighbors",
               "never_backpropagate": True, "scene_independence": False}
    path = output / "validation_manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(receipt)):
            raise ValueError("Validation membership changed on resume")
    else:
        write_json(path, receipt)
    return torch.stack(images), torch.tensor(poses, dtype=torch.float32), receipt


def make_fixed_batches(config, formal, adapter, output, resume):
    path = output / "fixed_batches.pt"
    if resume:
        return torch.load(path, map_location="cpu", weights_only=False)
    with preserved_rng():
        local = {**config, "seed_numpy": formal["fixed_diagnostic_seed"], "seed_torch": formal["fixed_diagnostic_seed"]}
        seed(local)
        diagnostic, ids = LegacyBatchA(config, adapter, "cpu")()
        local["seed_numpy"] = formal["fixed_validation_motion_seed"]
        local["seed_torch"] = formal["fixed_validation_motion_seed"]
        seed(local)
        validation, _ = LegacyBatchA(config, adapter, "cpu")()
        # Only auxiliary targets from this independent random draw are used for
        # motion validation. No held-out image is ever sampled into train batches.
        fixed = {"diagnostic": diagnostic, "diagnostic_ids": ids,
                 "motion_target0": validation["add_target0"], "motion_target1": validation["add_target1"]}
    torch.save(to_cpu(fixed), path)
    return fixed


@torch.no_grad()
def evaluate(model, diagnostic, motion0, motion1, val_images, val_poses, config):
    was_training = model.training
    model.eval()
    location, view = model.representation.normalized_codes()
    br, bl, _ = model.representation.build_generators()
    instance = model.v_instance / model.v_instance.norm(dim=-1, keepdim=True)
    errors = []
    for branch in (0, 1):
        squared_sum = 0.0
        for start in range(0, len(val_images), 16):
            p = val_poses[start:start + 16]
            vv, ll = model.code_pair(targets(p, config, branch), location, view, br, bl)
            prediction = model.decoder(torch.cat((instance.expand(len(p), -1), vv, ll), -1))
            squared_sum += float((prediction - val_images[start:start + 16]).square().sum())
        errors.append(squared_sum / val_images.numel())
    fixed = model(diagnostic)
    vv0, ll0 = model.code_pair(motion0, location, view, br, bl)
    vv1, ll1 = model.code_pair(motion1, location, view, br, bl)
    loc, yaw = model.motion_losses(motion0, motion1, vv0, ll0, vv1, ll1, br, bl)
    mse = float(np.mean(errors))
    result = {"validation_mse_normalized_rgb": mse, "validation_psnr_rgb_0_1": -10 * math.log10(max(mse / 4, 1e-12)),
              "validation_branch_mse": errors, "validation_aux_motion_loc": float(loc), "validation_aux_motion_view": float(yaw),
              "fixed_train": {k: float(v) for k, v in fixed.items() if v.ndim == 0}}
    if not all(math.isfinite(v) for v in (mse, float(loc), float(yaw))):
        raise FloatingPointError("Nonfinite independent validation")
    model.train(was_training)
    return result


def matrix_effect(model, diagnostic, config):
    loss = model(diagnostic)
    parameters = (model.representation.B_loc_M, model.representation.T_loc_M)
    b_grads = torch.autograd.grad(config["B_reg_weight"] * loss["b_rotation"], parameters, retain_graph=True)
    full_grads = torch.autograd.grad(loss["total"], parameters)
    total = float(loss["total"].detach())
    return {"raw_B_loss": float(loss["b_rotation"].detach()),
            "weighted_B_loss": config["B_reg_weight"] * float(loss["b_rotation"].detach()),
            "weighted_B_fraction_of_total": config["B_reg_weight"] * float(loss["b_rotation"].detach()) / max(abs(total), 1e-12),
            "B_loc_B_term_gradient_norm": float(b_grads[0].norm()),
            "B_loc_full_gradient_norm": float(full_grads[0].norm()),
            "T_loc_B_term_gradient_norm": float(b_grads[1].norm()),
            "T_loc_full_gradient_norm": float(full_grads[1].norm()),
            "interpretation": "Nonzero B gradients prove an active constraint, not causal benefit. No weight changes or causal claim without an ablation."}


def representation_quality(model, config, train_poses):
    rep = model.representation
    device = next(model.parameters()).device

    def encode(p):
        loc, view = rep.normalized_codes()
        br, bl, _ = rep.build_generators()
        vv, ll = model.code_pair(targets(p, config), loc, view, br, bl)
        return torch.cat((ll, vv), -1)

    with torch.no_grad():
        codes = encode(train_poses)
        loc, view = rep.normalized_codes()
        spectra = {}
        for name, value in (("location_grid", loc.reshape(-1, rep.hidden_dim)), ("view_grid", view),
                            ("sampled_pose_codes", codes)):
            centered = value - value.mean(0)
            sv = torch.linalg.svdvals(centered)
            probs = sv.square() / sv.square().sum().clamp_min(1e-30)
            entropy_rank = torch.exp(-(probs * probs.clamp_min(1e-30).log()).sum())
            pair_distances = torch.linalg.vector_norm(value - value.roll(1, 0), dim=-1)
            spectra[name] = {"centered_variance_sum": float(centered.square().mean(0).sum()),
                             "effective_rank": float(entropy_rank), "largest_singular_values": sv[:12].cpu().tolist(),
                             "different_sample_distance_median": float(pair_distances.median()),
                             "different_sample_distance_min": float(pair_distances.min()),
                             "near_identical_consecutive_fraction": float((pair_distances < 1e-5).float().mean())}
    probes = train_poses[:32].detach().clone().requires_grad_(True)
    output = encode(probes)
    jac_columns = []
    # Sum code dimensions separately: per-sample independence yields each full
    # [192,3] Jacobian without accidentally cancelling code components.
    for index in range(output.shape[-1]):
        jac_columns.append(torch.autograd.grad(output[:, index].sum(), probes, retain_graph=index < output.shape[-1] - 1)[0])
    jac = torch.stack(jac_columns, dim=1)
    scaled = jac * jac.new_tensor([0.01, 0.01, 1.0])
    singular = torch.linalg.svdvals(scaled)
    relative_min = singular[:, -1] / singular[:, 0].clamp_min(1e-20)
    derivatives = torch.linalg.vector_norm(jac, dim=1)
    finite = bool(torch.isfinite(jac).all())
    sensitivity = {"finite": finite, "units": "x/z per meter; yaw per degree",
                   "median_derivative_norm_x_z_yaw": derivatives.median(dim=0).values.detach().cpu().tolist(),
                   "minimum_derivative_norm_x_z_yaw": derivatives.min(dim=0).values.detach().cpu().tolist(),
                   "rank3_fraction_at_relative_threshold_1e_4": float((relative_min > 1e-4).float().mean()),
                   "median_relative_smallest_singular_value": float(relative_min.median()),
                   "scaled_jacobian_units": "1cm x, 1cm z, 1 degree yaw",
                   "minimum_scaled_singular_value": float(singular[:, -1].min())}
    with torch.no_grad():
        base = train_poses[:1].clone()
        angles = base.repeat(6, 1)
        angles[:, 2] = angles.new_tensor([358., 359., 0., 1., 2., 360.])
        yaw_codes = encode(angles)
        yaw = {"angle_degrees": angles[:, 2].cpu().tolist(),
               "adjacent_code_l2": torch.linalg.vector_norm(yaw_codes[1:] - yaw_codes[:-1], dim=-1).cpu().tolist(),
               "zero_vs_360_l2": float((yaw_codes[2] - yaw_codes[5]).norm()), "periodicity_fixed": False}
        boundary = base.repeat(3, 1)
        boundary[:, 0] = boundary.new_tensor([0.999999, 1.0, 1.000001])
        bc = encode(boundary)
        grid = {"x_values": boundary[:, 0].cpu().tolist(), "left_to_exact_l2": float((bc[0] - bc[1]).norm()),
                "exact_to_right_l2": float((bc[1] - bc[2]).norm()), "global_continuity_guaranteed": False}
    collapse = (spectra["location_grid"]["centered_variance_sum"] < 1e-6
                or spectra["view_grid"]["centered_variance_sum"] < 1e-6)
    return {"spectra": spectra, "local_pose_sensitivity": sensitivity, "yaw_boundary": yaw,
            "location_grid_boundary": grid, "constant_code_collapse_detected": collapse,
            "rank_deficiency_detected": sensitivity["rank3_fraction_at_relative_threshold_1e_4"] < 0.9,
            "note": "No decoder/pose encoder or new loss is trained in these read-only audits."}


def atomic_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def restore_checkpoint(path, config, manifest_hash, provenance_hash):
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    if loaded["manifest_sha256"] != manifest_hash or loaded["provenance_sha256"] != provenance_hash:
        raise ValueError("Resume data/code provenance differs")
    model = DeepLiePretrainA(config, "cuda:0")
    model.load_state_dict(loaded["model"])
    optimizer, scheduler = optimizers(model, config)
    optimizer.load_state_dict(loaded["optimizer"])
    scheduler.load_state_dict(loaded["scheduler"])
    restore_rng(loaded["rng"])
    return model, optimizer, scheduler, loaded


def exact_resume_probe(path, model, optimizer, scheduler, sampler, config, digest, provenance_hash):
    restored, ropt, rsch, loaded = restore_checkpoint(path, config, digest, provenance_hash)
    if not (state_equal(model.state_dict(), restored.state_dict()) and state_equal(optimizer.state_dict(), ropt.state_dict())
            and state_equal(scheduler.state_dict(), rsch.state_dict())):
        raise ValueError("Checkpoint initial reload differs")
    saved_rng = loaded["rng"]
    restore_rng(saved_rng)
    batch, ids = sampler()
    first = update(model, optimizer, scheduler, batch, config)
    first_rng = rng_state()
    restore_rng(saved_rng)
    other_batch, other_ids = sampler()
    second = update(restored, ropt, rsch, other_batch, config)
    exact = (ids == other_ids and state_equal(batch, other_batch) and first["loss"] == second["loss"]
             and state_equal(model.state_dict(), restored.state_dict())
             and state_equal(optimizer.state_dict(), ropt.state_dict())
             and state_equal(scheduler.state_dict(), rsch.state_dict()) and state_equal(first_rng, rng_state()))
    if not exact:
        raise ValueError("Restored next independently sampled optimizer update differs")
    # Reload from disk for rollback instead of reusing ``loaded``.  Optimizer
    # state tensors can be shared by ``load_state_dict``; reusing them here
    # would let the probe mutate the snapshot it is meant to validate.
    rollback_model, rollback_opt, rollback_sch, _ = restore_checkpoint(
        path, config, digest, provenance_hash
    )
    model.load_state_dict(rollback_model.state_dict())
    optimizer.load_state_dict(rollback_opt.state_dict())
    scheduler.load_state_dict(rollback_sch.state_dict())
    restore_rng(saved_rng)
    return {"passed": True, "checkpoint_step": loaded["step"], "next_sampled_batch_and_update_exact": True,
            "probe_updates_committed_to_training": 0}


def curves(evaluations, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 3, figsize=(13, 6), constrained_layout=True)
    for ax, name in zip(axes.flat, ("recon", "rot_loc", "rot_view", "b_rotation", "total")):
        ax.plot([r["step"] for r in evaluations], [r["fixed_train"][name] for r in evaluations])
        ax.set_title("Fixed train " + name)
        ax.set_xlabel("Update")
    axes.flat[-1].plot([r["step"] for r in evaluations], [r["validation_psnr_rgb_0_1"] for r in evaluations])
    axes.flat[-1].set_title("Independent val PSNR")
    axes.flat[-1].set_xlabel("Update")
    figure.savefig(output / "loss_curves.png", dpi=150)
    plt.close(figure)


def run(args):
    args.config = args.config.resolve()
    formal = json.loads(args.config.read_text())
    base_path = ROOT / formal["base_config"]
    config = checked_config(base_path)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError("Select physical GPU 3, remapped to cuda:0")
    torch.cuda.init()
    torch.set_num_threads(formal["cpu_threads"])
    adapter, manifest, digest = validate_preparation(config, base_path)
    if digest != formal["expected_manifest_sha256"]:
        raise ValueError("Formal manifest hash differs")
    output = ROOT / formal["output_dir"]
    seed(config)
    if args.resume:
        if not output.is_dir():
            raise FileNotFoundError(output)
    else:
        output.mkdir(exist_ok=False)
        write_json(output / "config.json", {"formal": formal, "model": config})
        shutil.copyfile(ROOT / config["manifest_path"], output / "train_manifest.json")
        write_json(output / "provenance.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": digest,
            "protected_sha256": protected_hashes(config),
            "code_sha256": {**code_hashes(base_path), str(Path(__file__).relative_to(ROOT)): sha256(__file__),
                            str(args.config.relative_to(ROOT)): sha256(args.config)},
            "unet_instantiated": False, "original_loss_weights_changed": False,
            "original_sampling_changed": False, "budget_reference": formal["budget_reason"],
            "test_used_for_selection": False})
    provenance = json.loads((output / "provenance.json").read_text())
    for key in ("code_sha256", "protected_sha256"):
        if any(sha256(ROOT / path) != value for path, value in provenance[key].items()):
            raise ValueError("Code/protected data changed since run started")
    provenance_hash = sha256(output / "provenance.json")
    val_images, val_poses, val_receipt = validation_data(adapter, manifest, config, output)
    fixed = make_fixed_batches(config, formal, adapter, output, args.resume)
    diagnostic = on_device(fixed["diagnostic"], "cuda:0")
    motion0, motion1 = [on_device(fixed[k], "cuda:0") for k in ("motion_target0", "motion_target1")]
    val_images, val_poses = val_images.cuda(), val_poses.cuda()
    # Fresh legacy initialization must not depend on audit or fixed-batch draws.
    seed(config)
    initial = DeepLiePretrainA(config, "cuda:0")
    initial_parameters = to_cpu(dict(initial.named_parameters()))
    sampler = LegacyBatchA(config, adapter, "cuda:0")
    if args.resume:
        model, optimizer, scheduler, loaded = restore_checkpoint(args.resume, config, digest, provenance_hash)
        control = loaded["control"]
        start_step = loaded["step"]
        evaluations = loaded["evaluations"]
        elapsed_before = loaded["elapsed_training_seconds"]
        del initial
    else:
        model = initial
        optimizer, scheduler = optimizers(model, config)
        start_step, elapsed_before = 0, 0.0
        control = {"best_mse": float("inf"), "significant_mse": float("inf"), "best_step": 0,
                   "stale_evaluations": 0}
        evaluations = []
    assert_a_only(model, optimizer)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    train_log = output / f"train_log_from_{start_step:06d}_{stamp}.jsonl"
    evaluation_log = output / f"validation_from_{start_step:06d}_{stamp}.jsonl"
    began = time.perf_counter()
    stop_reason = "iteration_limit"
    final_step = start_step
    resume_checks = []
    torch.cuda.reset_peak_memory_stats()

    def save(path, step):
        atomic_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "rng": rng_state(), "step": step, "control": control,
            "evaluations": evaluations, "elapsed_training_seconds": elapsed_before + time.perf_counter() - began,
            "config": {"formal": formal, "model": config}, "manifest_sha256": digest,
            "provenance_sha256": provenance_hash, "purpose": "Formal A representation checkpoint"})

    try:
        with train_log.open("x") as log, evaluation_log.open("x") as vlog:
            for step in range(start_step, formal["max_updates"] + 1):
                if step > start_step:
                    tick = time.perf_counter()
                    batch, ids = sampler()
                    row = update(model, optimizer, scheduler, batch, config)
                    row.update(step=step, image_ids=ids, seconds_including_data=time.perf_counter() - tick,
                               elapsed_training_seconds=elapsed_before + time.perf_counter() - began)
                    row["weighted_loss"] = {"recon": 0.01 * row["loss"]["recon"],
                        "rot_loc": 100 * row["loss"]["rot_loc"], "rot_view": 100 * row["loss"]["rot_view"],
                        "B": 0.8 * row["loss"]["b_rotation"]}
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    final_step = step
                    if step % formal["log_every"] == 0:
                        print(json.dumps({"step": step, "loss": row["loss"]["total"], "lr": row["learning_rate"],
                                          "elapsed_seconds": row["elapsed_training_seconds"]}), flush=True)
                already_evaluated = bool(evaluations and evaluations[-1]["step"] == step)
                if (step == 0 or step % formal["validation_every"] == 0) and not already_evaluated:
                    with preserved_rng():
                        ev = evaluate(model, diagnostic, motion0, motion1, val_images, val_poses, config)
                        ev["B_effect"] = matrix_effect(model, diagnostic, config)
                    ev.update(step=step, learning_rate=scheduler.get_last_lr()[0])
                    evaluations.append(ev)
                    vlog.write(json.dumps(ev, allow_nan=False) + "\n")
                    vlog.flush()
                    score = ev["validation_mse_normalized_rgb"]
                    improvement = score < control["best_mse"]
                    significant = score < control["significant_mse"] * (1 - formal["minimum_relative_validation_improvement"])
                    if improvement:
                        control.update(best_mse=score, best_step=step)
                    if significant:
                        control.update(significant_mse=score, stale_evaluations=0)
                    else:
                        control["stale_evaluations"] += 1
                    save(output / "checkpoint_latest.pt", step)
                    if improvement:
                        save(output / "checkpoint_best_val.pt", step)
                    if step % formal["checkpoint_every"] == 0:
                        save(output / f"checkpoint_{step:06d}.pt", step)
                    resume_check_path = output / f"resume_check_{step:06d}.json"
                    if step in (0, 1000) and not resume_check_path.exists():
                        probe = exact_resume_probe(output / "checkpoint_latest.pt", model, optimizer, scheduler,
                                                   sampler, config, digest, provenance_hash)
                        resume_checks.append(probe)
                        write_json(resume_check_path, probe)
                    curves(evaluations, output)
                    print(json.dumps({"validation_step": step, "val_psnr": ev["validation_psnr_rgb_0_1"],
                                      "val_mse": score, "fixed_loss": ev["fixed_train"]["total"],
                                      "best_step": control["best_step"], "stale": control["stale_evaluations"]}), flush=True)
                    if step >= formal["minimum_updates_before_early_stop"] and control["stale_evaluations"] >= formal["early_stop_patience"]:
                        stop_reason = "validation_early_stop"
                        break
                if elapsed_before + time.perf_counter() - began >= formal["maximum_training_seconds"]:
                    stop_reason = "resource_time_limit"
                    break
        save(output / "checkpoint_final.pt", final_step)
        final_resume = exact_resume_probe(output / "checkpoint_final.pt", model, optimizer, scheduler,
                                         sampler, config, digest, provenance_hash)
        write_json(output / "checkpoint_final_validation.json", final_resume)
        # Evaluate final and selected checkpoint separately, without updating either.
        poses = torch.tensor([[r[k] for k in ("x", "z", "yaw_degree")]
                              for r in manifest["records"][::max(1, len(manifest["records"]) // 512)]], device="cuda:0")
        with preserved_rng():
            final_quality = representation_quality(model, config, poses)
            final_validation = evaluate(model, diagnostic, motion0, motion1, val_images, val_poses, config)
            best, _, _, best_loaded = restore_checkpoint(output / "checkpoint_best_val.pt", config, digest, provenance_hash)
            best_quality = representation_quality(best, config, poses)
            best_validation = evaluate(best, diagnostic, motion0, motion1, val_images, val_poses, config)
        changed = {name: float((p.detach().cpu() - initial_parameters[name]).norm()) for name, p in model.named_parameters()}
        if not all(math.isfinite(v) and v > 0 for v in changed.values()):
            raise ValueError("Unchanged or nonfinite model parameter group")
        if protected_hashes(config) != provenance["protected_sha256"]:
            raise ValueError("Protected sources changed during formal training")
        ensure_manifest(adapter, config)
        summary = {"status": "completed", "stop_reason": stop_reason, "steps": final_step,
                   "selected_step": best_loaded["step"], "elapsed_seconds": elapsed_before + time.perf_counter() - began,
                   "manifest_sha256": digest, "counts": manifest["counts"], "validation": val_receipt,
                   "initial_fixed_metrics": evaluations[0], "final_fixed_metrics": final_validation,
                   "selected_fixed_metrics": best_validation, "final_quality": final_quality, "selected_quality": best_quality,
                   "parameter_update_l2": changed, "nan_or_inf_detected": False,
                   "checkpoint_resume_validation": final_resume, "selected_checkpoint": str(output / "checkpoint_best_val.pt"),
                   "final_checkpoint": str(output / "checkpoint_final.pt"),
                   "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                   "B_effect_history": [{"step": r["step"], **r["B_effect"]} for r in evaluations],
                   "step12_ready": not best_quality["constant_code_collapse_detected"] and not best_quality["rank_deficiency_detected"],
                   "step12_gate": "No constant-code collapse, valid local rank and independent validation; yaw/grid limits must be retained. Not permission for 3DGS integration.",
                   "pose_encoder_trained": False, "joint_3dgs_trained": False, "unet_instances": 0}
        write_json(output / "summary.json", summary)
        print(json.dumps({"status": summary["status"], "steps": final_step, "stop_reason": stop_reason,
                          "selected_step": best_loaded["step"], "step12_ready": summary["step12_ready"]}), flush=True)
    except Exception as error:
        write_json(output / f"failure_{stamp}.json", {"step": final_step, "error": str(error), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deep_lie_pretrain_A_full.json")
    parser.add_argument("--resume", type=Path)
    run(parser.parse_args())
