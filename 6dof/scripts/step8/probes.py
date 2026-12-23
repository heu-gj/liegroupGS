"""Frozen forward and pose-tangent probes for Step8."""
from itertools import combinations

import numpy as np
import torch

from run_po3dgs_6dof import GaussianModel, render_gaussians, render_loss, update_pose
from src.cameras.se3 import inverse, se3_log, rotation_geodesic, translation_error
from step6C3_2_c2_paired_baseline_v1.shared import require
from step7a_constraints import latent_loss

COMPONENTS = {"all": slice(None), "translation": slice(0, 3), "rotation": slice(3, 6)}


def rms(tensor):
    return float(tensor.square().mean().sqrt())


def correlations(a, b):
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def cosine(a, b):
    a, b = a.flatten(), b.flatten()
    denom = float(a.norm() * b.norm())
    return float(torch.dot(a, b)) / denom if denom > 0 else None


@torch.no_grad()
def latent_scale(model, poses):
    z = model(poses)
    return rms((z - z.mean(0)).norm(dim=-1))


@torch.no_grad()
def probe_edges(model, scale, edges, stages, metadata):
    gt = stages["gt"]
    zg = inverse(gt[edges.i]) @ gt[edges.j]
    # Group by relative GT motion size in units of the Step7 physical loss scales.
    motion = se3_log(zg)
    trans = motion[:, :3].norm(dim=-1) / .05
    rot = motion[:, 3:].norm(dim=-1) / (torch.pi / 36)
    observed_error = se3_log(edges.z_inverse @ zg)
    trans_error = observed_error[:, :3].norm(dim=-1).tolist()
    rot_error = torch.rad2deg(observed_error[:, 3:].norm(dim=-1)).tolist()
    conditions = (
        ("gt_endpoints_gt_motion", gt, zg),
        ("gt_endpoints_rgbd_motion", gt, edges.z),
        *((f"{stage}_endpoints_rgbd_motion", poses, edges.z)
          for stage, poses in stages.items() if stage != "gt"),
    )
    rows = []
    responses = {}
    for name, poses, right in conditions:
        ti, tj = poses[edges.i], poses[edges.j]
        # Same conjugation, encoder and action as step7a_constraints.latent_loss.
        vector = model(tj) - model.action(ti @ right @ inverse(ti), model(ti))
        residual = vector.norm(dim=-1)
        denominator = (scale ** 2 + 1e-8) ** .5
        expected = latent_loss(ti, tj, right, model, scale)
        require(torch.allclose(residual.square().mean() / denominator ** 2, expected, rtol=1e-5),
                "Step7 latent loss parity failed")
        if name == "gt_endpoints_gt_motion":
            responses["gt_vector"] = vector
            responses["gt_residual"] = residual
        if name == "gt_endpoints_rgbd_motion":
            responses["rgbd_minus_gt_vector"] = (vector - responses["gt_vector"]).norm(dim=-1)
        for i, (raw, t, r) in enumerate(zip(residual.tolist(), trans.tolist(), rot.tolist())):
            category = ("translation" if t > 2 * r else "rotation" if r > 2 * t else "coupled")
            row = {**metadata[i], "condition": name, "motion_category": category,
                   "gt_translation_scaled": t, "gt_rotation_scaled": r,
                   "raw_l2": raw, "normalized_l2": raw / denominator,
                   "normalized_sq": (raw / denominator) ** 2,
                   "rgbd_translation_error_tangent_m": trans_error[i], "rgbd_rotation_error_deg": rot_error[i]}
            if name == "gt_endpoints_rgbd_motion":
                delta_vector = float(responses["rgbd_minus_gt_vector"][i])
                row.update(rgbd_added_raw_l2=raw - float(responses["gt_residual"][i]),
                           observation_response_raw_l2=delta_vector,
                           observation_response_normalized_l2=delta_vector / denominator)
            rows.append(row)
    return rows


def photo_gradients(state, noisy, data, intrinsic, cfg):
    init = GaussianModel(state["xyz"], state["color"].sigmoid(), state["log_scale"].exp())
    init.load_state_dict(state, strict=True)
    init.requires_grad_(False)
    values = init.values()
    output = []
    for i in range(len(noisy)):
        tangent = noisy.new_zeros((6,), requires_grad=True)
        camera = update_pose(noisy[i], tangent)
        rendered = render_gaussians(values, camera, intrinsic, cfg["width"], cfg["height"])[0]
        photo, _ = render_loss(rendered, data[i:i + 1], cfg["loss_dssim_weight"])
        grad, = torch.autograd.grad(photo, tangent)
        require(torch.isfinite(grad).all().item(), f"Nonfinite photo gradient at camera {i}")
        output.append(grad)
    return torch.stack(output)


def auxiliary_gradients(noisy, edges, priors):
    gradients = {}
    for name in ("geo", "C1", "C2"):
        if name != "geo" and name not in priors:
            continue
        tangent = noisy.new_zeros((len(noisy), 6), requires_grad=True)
        pose = update_pose(noisy, tangent)
        loss = edges.geo(pose) if name == "geo" else edges.latent(pose, *priors[name])
        grad, = torch.autograd.grad(loss, tangent)
        require(torch.isfinite(grad).all().item(), f"Nonfinite {name} gradient")
        gradients[name] = grad
    return gradients


def gradient_tables(photo, gradients, weight, indices, frames, calibration_norm):
    components, alignments = [], []
    scopes = []
    if photo is not None:
        # Each image affects only its camera block. Aggregate the actual mean objective.
        scopes.extend([
            ("calibration_8_camera_mean", indices, photo[indices] / len(indices)),
            ("full_210_camera_mean", slice(None), photo / len(photo)),
        ])
        scopes.extend(("calibration_single_camera", [i], photo[[i]]) for i in indices)
    else:
        scopes.append(("full_210_camera_aux_only", slice(None), None))
    for scope, selection, g_photo in scopes:
        camera = frames[selection[0]]["frame_id"] if scope == "calibration_single_camera" else None
        vectors = {name: grad[selection] for name, grad in gradients.items()}
        if g_photo is not None:
            vectors = {"photo": g_photo, **vectors}
        for component, sl in COMPONENTS.items():
            reference = float(g_photo[:, sl].norm()) if g_photo is not None else 0.
            for name, vector in vectors.items():
                norm = float(vector[:, sl].norm())
                weighted = norm * weight.get(name, 1.)
                components.append({"scope": scope, "frame_id": camera, "component": component,
                                   "term": name, "norm": norm, "weight": weight.get(name, 1.),
                                   "weighted_norm": weighted,
                                   "weighted_ratio_to_photo_component": weighted / reference if reference else None,
                                   "weighted_ratio_to_calibration_photo_full_norm":
                                     weighted / calibration_norm if component == "all" else None})
            for first, second in combinations(vectors, 2):
                similarity = cosine(vectors[first][:, sl], vectors[second][:, sl])
                alignments.append({"scope": scope, "frame_id": camera, "component": component,
                                   "first": first, "second": second, "cosine": similarity,
                                   "negative": similarity < 0 if similarity is not None else None,
                                   "weighted_dot": float((vectors[first][:, sl] * vectors[second][:, sl]).sum())
                                     * weight.get(first, 1.) * weight.get(second, 1.)})
    # This scope reproduces Step7's calibration numerator on all camera blocks
    # and its median norm of one photo image in the denominator.
    for name, grad in gradients.items():
        for component, sl in COMPONENTS.items():
            norm = float(grad[:, sl].norm())
            components.append({"scope": "step7_calibration_reference", "component": component,
                               "term": name, "norm": norm, "weight": weight[name],
                               "weighted_norm": norm * weight[name],
                               "weighted_ratio_to_calibration_photo_full_norm":
                                   norm * weight[name] / calibration_norm if component == "all" else None})
    return components, alignments


@torch.no_grad()
def correction_tables(noisy, gt, selected, frames, stage):
    target = se3_log(inverse(noisy) @ gt)
    correction = {method: se3_log(inverse(noisy) @ pose) for method, pose in selected.items()}
    initial_t = translation_error(noisy, gt)
    initial_r = torch.rad2deg(rotation_geodesic(noisy[:, :3, :3], gt[:, :3, :3]))
    rows = []
    for method, poses in selected.items():
        final_t = translation_error(poses, gt)
        final_r = torch.rad2deg(rotation_geodesic(poses[:, :3, :3], gt[:, :3, :3]))
        magnitude_t = translation_error(poses, noisy)
        magnitude_r = torch.rad2deg(rotation_geodesic(poses[:, :3, :3], noisy[:, :3, :3]))
        for i, frame in enumerate(frames):
            row = {"stage": stage, "method": method, "frame_id": frame["frame_id"], "trajectory": frame["trajectory_id"],
                   "correction_translation_m": float(magnitude_t[i]), "correction_rotation_deg": float(magnitude_r[i]),
                   "initial_translation_error_m": float(initial_t[i]), "initial_rotation_error_deg": float(initial_r[i]),
                   "final_translation_error_m": float(final_t[i]), "final_rotation_error_deg": float(final_r[i]),
                   "translation_gain_m": float(initial_t[i] - final_t[i]),
                   "rotation_gain_deg": float(initial_r[i] - final_r[i])}
            for key, sl in COMPONENTS.items():
                if key == "all":
                    continue
                a, b = correction[method][i, sl], target[i, sl]
                row[f"{key}_direction_cosine_to_gt"] = cosine(a, b)
                row[f"{key}_signed_progress_to_gt"] = float(a @ b / b.square().sum()) if b.norm() > 1e-9 else None
                if len(correction) == 2:
                    row[f"{key}_c1_c2_direction_cosine"] = cosine(
                        correction["C1"][i, sl], correction["C2"][i, sl])
            rows.append(row)
    return rows
