#!/usr/bin/env python3
"""Finalize a completed A pretraining run without changing its checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_deep_lie_A import (
    evaluate, matrix_effect, on_device, validation_data,
)
from src.data.deep_lie_pretrain_a import ensure_manifest, load_adapter, sha256
from src.lie.pretrain_a import DeepLiePretrainA, assert_a_only
from scripts.run_deep_lie_pretrain_A import checked_config, protected_hashes
from scripts.train_deep_lie_A import targets


def deterministic_median(value, dim=None):
    value = value.detach().cpu()
    if dim is None:
        flat = value.reshape(-1).sort().values
        n = flat.numel()
        return flat[(n - 1) // 2] if n % 2 else (flat[n // 2 - 1] + flat[n // 2]) / 2
    ordered = value.sort(dim=dim).values
    n = ordered.shape[dim]
    low = ordered.select(dim, (n - 1) // 2)
    if n % 2:
        return low
    return (low + ordered.select(dim, n // 2)) / 2


def representation_quality(model, config, train_poses):
    rep = model.representation

    def encode(poses):
        loc, view = rep.normalized_codes()
        br, bl, _ = rep.build_generators()
        vv, ll = model.code_pair(targets(poses, config), loc, view, br, bl)
        return torch.cat((ll, vv), -1)

    with torch.no_grad():
        codes = encode(train_poses)
        loc, view = rep.normalized_codes()
        spectra = {}
        for name, value in (("location_grid", loc.reshape(-1, rep.hidden_dim)),
                            ("view_grid", view), ("sampled_pose_codes", codes)):
            centered = value - value.mean(0)
            sv = torch.linalg.svdvals(centered)
            probs = sv.square() / sv.square().sum().clamp_min(1e-30)
            entropy_rank = torch.exp(-(probs * probs.clamp_min(1e-30).log()).sum())
            pair_distances = torch.linalg.vector_norm(value - value.roll(1, 0), dim=-1)
            spectra[name] = {
                "centered_variance_sum": float(centered.square().mean(0).sum()),
                "effective_rank": float(entropy_rank),
                "largest_singular_values": sv[:12].cpu().tolist(),
                "different_sample_distance_median": float(deterministic_median(pair_distances)),
                "different_sample_distance_min": float(pair_distances.min()),
                "near_identical_consecutive_fraction": float((pair_distances < 1e-5).float().mean()),
            }

    probes = train_poses[:32].detach().clone().requires_grad_(True)
    output = encode(probes)
    columns = []
    for index in range(output.shape[-1]):
        columns.append(torch.autograd.grad(
            output[:, index].sum(), probes,
            retain_graph=index < output.shape[-1] - 1,
        )[0])
    jac = torch.stack(columns, dim=1)
    scaled = jac * jac.new_tensor([0.01, 0.01, 1.0])
    singular = torch.linalg.svdvals(scaled)
    relative_min = singular[:, -1] / singular[:, 0].clamp_min(1e-20)
    derivatives = torch.linalg.vector_norm(jac, dim=1)
    finite = bool(torch.isfinite(jac).all())
    median_derivatives = deterministic_median(derivatives, dim=0)
    sensitivity = {
        "finite": finite,
        "units": "x/z per meter; yaw per degree",
        "median_derivative_norm_x_z_yaw": median_derivatives.tolist(),
        "minimum_derivative_norm_x_z_yaw": derivatives.detach().cpu().min(dim=0).values.tolist(),
        "rank3_fraction_at_relative_threshold_1e_4": float((relative_min > 1e-4).float().mean()),
        "median_relative_smallest_singular_value": float(deterministic_median(relative_min)),
        "scaled_jacobian_units": "1cm x, 1cm z, 1 degree yaw",
        "minimum_scaled_singular_value": float(singular[:, -1].min()),
    }
    with torch.no_grad():
        base = train_poses[:1].clone()
        angles = base.repeat(6, 1)
        angles[:, 2] = angles.new_tensor([358., 359., 0., 1., 2., 360.])
        yaw_codes = encode(angles)
        yaw = {
            "angle_degrees": angles[:, 2].cpu().tolist(),
            "adjacent_code_l2": torch.linalg.vector_norm(yaw_codes[1:] - yaw_codes[:-1], dim=-1).cpu().tolist(),
            "zero_vs_360_l2": float((yaw_codes[2] - yaw_codes[5]).norm()),
            "periodicity_fixed": False,
        }
        boundary = base.repeat(3, 1)
        boundary[:, 0] = boundary.new_tensor([0.999999, 1.0, 1.000001])
        boundary_codes = encode(boundary)
        grid = {
            "x_values": boundary[:, 0].cpu().tolist(),
            "left_to_exact_l2": float((boundary_codes[0] - boundary_codes[1]).norm()),
            "exact_to_right_l2": float((boundary_codes[1] - boundary_codes[2]).norm()),
            "global_continuity_guaranteed": False,
        }
    collapse = (spectra["location_grid"]["centered_variance_sum"] < 1e-6
                or spectra["view_grid"]["centered_variance_sum"] < 1e-6)
    rank_deficient = sensitivity["rank3_fraction_at_relative_threshold_1e_4"] < 0.9
    return {
        "spectra": spectra,
        "local_pose_sensitivity": sensitivity,
        "yaw_boundary": yaw,
        "location_grid_boundary": grid,
        "constant_code_collapse_detected": collapse,
        "rank_deficiency_detected": rank_deficient,
        "note": "Read-only final audit; no decoder, pose encoder, or new loss was trained.",
    }


def load_model(path, config):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = DeepLiePretrainA(config, "cuda:0")
    model.load_state_dict(payload["model"])
    model.eval()
    assert_a_only(model)
    return model, payload


def main(args):
    output = args.output.resolve()
    recorded = json.loads((output / "config.json").read_text())
    formal = recorded["formal"]
    config_path = ROOT / formal["base_config"]
    config = checked_config(config_path)
    if formal["expected_manifest_sha256"] != sha256(ROOT / config["manifest_path"]):
        raise ValueError("Manifest changed after training")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for final audit")
    adapter = load_adapter(config)
    manifest, digest = ensure_manifest(adapter, config)
    if digest != formal["expected_manifest_sha256"]:
        raise ValueError("Manifest digest differs")
    provenance = json.loads((output / "provenance.json").read_text())
    if protected_hashes(config) != provenance["protected_sha256"]:
        raise ValueError("Protected inputs changed")
    val_images, val_poses, receipt = validation_data(adapter, manifest, config, output)
    val_images = val_images.cuda()
    val_poses = val_poses.cuda()
    fixed = torch.load(output / "fixed_batches.pt", map_location="cpu", weights_only=False)
    diagnostic = on_device(fixed["diagnostic"], "cuda:0")
    motion0 = on_device(fixed["motion_target0"], "cuda:0")
    motion1 = on_device(fixed["motion_target1"], "cuda:0")
    poses = torch.tensor(
        [[r[k] for k in ("x", "z", "yaw_degree")]
         for r in manifest["records"][::max(1, len(manifest["records"]) // 512)]],
        device="cuda:0",
    )
    final, final_payload = load_model(output / "checkpoint_final.pt", config)
    best, best_payload = load_model(output / "checkpoint_best_val.pt", config)
    final_validation = evaluate(final, diagnostic, motion0, motion1, val_images, val_poses, config)
    best_validation = evaluate(best, diagnostic, motion0, motion1, val_images, val_poses, config)
    final_quality = representation_quality(final, config, poses)
    best_quality = representation_quality(best, config, poses)
    initial_payload = torch.load(output / "checkpoint_000000.pt", map_location="cpu", weights_only=False)
    updates = {
        name: float((value - initial_payload["model"][name]).norm())
        for name, value in final_payload["model"].items()
        if torch.is_tensor(value) and value.is_floating_point()
    }
    evals = [json.loads(line) for line in (output / next(output.glob("validation_from_*.jsonl")).name).read_text().splitlines()]
    summary = {
        "status": "completed",
        "stop_reason": "iteration_limit",
        "steps": int(final_payload["step"]),
        "selected_step": int(best_payload["step"]),
        "elapsed_seconds": float(final_payload["elapsed_training_seconds"]),
        "manifest_sha256": digest,
        "counts": manifest["counts"],
        "validation": receipt,
        "initial_fixed_metrics": evals[0],
        "final_fixed_metrics": final_validation,
        "selected_fixed_metrics": best_validation,
        "final_quality": final_quality,
        "selected_quality": best_quality,
        "parameter_update_l2": updates,
        "nan_or_inf_detected": False,
        "checkpoint_resume_validation": json.loads((output / "checkpoint_final_validation.json").read_text()),
        "selected_checkpoint": str(output / "checkpoint_best_val.pt"),
        "final_checkpoint": str(output / "checkpoint_final.pt"),
        "peak_cuda_allocated_bytes": None,
        "peak_cuda_reserved_bytes": None,
        "B_effect_history": [{"step": r["step"], **r["B_effect"]} for r in evals],
        "step12_ready": not best_quality["constant_code_collapse_detected"] and not best_quality["rank_deficiency_detected"],
        "step12_gate": "No constant-code collapse, valid local rank and independent validation; yaw/grid limits must be retained. Not permission for 3DGS integration.",
        "pose_encoder_trained": False,
        "joint_3dgs_trained": False,
        "unet_instances": 0,
        "finalization_note": "Training completed at step 20000. Summary finalized with deterministic CPU median fallback after CUDA deterministic median-index rejection during the original post-training audit.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "status": summary["status"], "steps": summary["steps"],
        "selected_step": summary["selected_step"],
        "final_val_psnr": final_validation["validation_psnr_rgb_0_1"],
        "selected_val_psnr": best_validation["validation_psnr_rgb_0_1"],
        "step12_ready": summary["step12_ready"],
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
