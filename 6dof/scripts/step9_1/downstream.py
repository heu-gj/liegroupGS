"""Frozen RGB-D constraints and independent validation-camera optimization."""
import hashlib
import json
import time
from collections import Counter

import cv2
import numpy as np
import torch

from common import sha, write_json
from run_po3dgs_6dof import atomic_save, evaluate, render_gaussians, render_loss, retract_pose, state_digest
from src.cameras.se3 import pose_errors, update_pose
from step7a_constraints import Observations, PoseConstraints
from step9_prepare import measure_edges
from priors import MLPPrior


class PairedObservations(Observations):
    def latent(self, poses, model, rms):
        return self.latent_at_observed_endpoints(poses[self.i], poses[self.j], model, rms)

    def latent_at_observed_endpoints(self, ti, tj, model, rms):
        if isinstance(model, MLPPrior):
            residual = model(tj) - model.predict(model(ti), self.z)
            return residual.square().sum(dim=-1).mean() / (rms ** 2 + 1e-8)
        return super().latent_at_observed_endpoints(ti, tj, model, rms)


class PairedConstraints(PoseConstraints):
    def description(self):
        values = super().description()
        if self.model is None:
            values["latent"] = None
        elif isinstance(self.model, MLPPrior):
            values["latent"] = "Mean squared L2 of z_j - h(z_i, Log(Z_ij)) / (TRAIN latent RMS squared + 1e-8)"
        return values


def observation_set(dataset, graph, digest, source, device):
    obs = PairedObservations.__new__(PairedObservations)
    obs.set_edges(dataset, device, graph["edges"], digest, source, graph["candidates"])
    return obs


def observation_receipt(dataset, graph, path, split):
    by_trajectory = Counter(edge["trajectory_id"] for edge in graph["edges"])
    ids = {edge[key] for edge in graph["edges"] for key in ("frame_i", "frame_j")}
    return dict(path=str(path), sha256=sha(path), edges=len(graph["edges"]), candidates=graph["candidates"],
                edge_ids=[edge["edge_id"] for edge in graph["edges"]], quality=graph["quality"],
                connected_components=graph[f"connected_components_by_{split}_trajectory"],
                cameras_with_edges=len(ids), unconstrained_frame_ids=[f["frame_id"] for f in dataset.frames
                                                                       if f["frame_id"] not in ids],
                tracks_without_edges=sorted({f["trajectory_id"] for f in dataset.frames} - set(by_trajectory)),
                GT_used=False)


def prepare_val_graph(dataset, reference, path):
    allowed = ("frame_id", "trajectory_id", "trajectory_frame", "split", "rgb", "depth")
    index = [{key: frame[key] for key in allowed} for frame in dataset.frames]
    meta = dict(K=dataset.K.tolist(), width=dataset.width, height=dataset.height, frames=index)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    graph, attempts = measure_edges(dataset.root, meta, reference, "val")
    if not graph["edges"]:
        raise ValueError(f"No valid VAL RGB-D observations in {dataset.root}")
    write_json(path, dict(graph, attempts=attempts))
    return graph


def fit_validation_poses(gaussians, initial, images, observations, geo_weight, k, cfg, schedule, *, resume_path=None, pose_constraints=None):
    """Estimate poses from images, noisy cameras, and relative measurements, with a frozen map."""
    pose = initial.detach().clone()
    delta = torch.nn.Parameter(torch.zeros(len(images), 6, device=images.device))
    optimizer = torch.optim.Adam([delta], lr=1.)
    gaussians.eval().requires_grad_(False)
    map_before = state_digest(gaussians.state_dict())
    values = gaussians.values()
    identity = dict(map=map_before, initial=state_digest({"camera": initial}), geo_weight=geo_weight,
                    edge_sha=observations.provenance["manifest_sha256"],
                    schedule=hashlib.sha256(schedule.tobytes()).hexdigest())
    if pose_constraints is not None:
        identity["objective"] = pose_constraints.description()
        identity["prior_sha256"] = state_digest(pose_constraints.model.state_dict())
    log = []
    start, elapsed = 0, 0.
    clock = time.monotonic()
    if resume_path is not None and resume_path.exists():
        progress = torch.load(resume_path, map_location=images.device, weights_only=True)
        if progress["identity"] != identity:
            raise ValueError("VAL optimization identity changed on resume")
        log, elapsed = progress["log"], progress["seconds"]
        start = len(log)
        pose.copy_(progress["pose"])
        optimizer.load_state_dict(progress["optimizer"])
    for step, i in enumerate(schedule[start:], start + 1):
        optimizer.zero_grad(set_to_none=True)
        updated = update_pose(pose, delta)
        pred = render_gaussians(values, updated[i], k, cfg["width"], cfg["height"])[0]
        photo, _ = render_loss(pred, images[i:i+1], cfg["loss_dssim_weight"])
        geo = observations.geo(updated)
        loss = photo + geo_weight * geo
        prior_log = {}
        if pose_constraints is not None:
            latent = observations.latent(updated, pose_constraints.model, pose_constraints.latent_rms)
            loss = loss + pose_constraints.latent_weight * latent
            prior_log["latent"] = float(latent)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite VAL pose loss at step {step}")
        loss.backward()
        if delta.grad is None or not torch.isfinite(delta.grad).all():
            raise ValueError(f"Invalid VAL pose gradient at step {step}")
        log.append(dict(step=step, val_index=int(i), photo=float(photo), geo=float(geo), total=float(loss),
                        pose_grad_l2=float(delta.grad.norm()), **prior_log))
        optimizer.step()
        retract_pose(pose, initial, delta, cfg)
        if resume_path is not None and (step % 50 == 0 or step == len(schedule)):
            atomic_save(resume_path, dict(identity=identity, pose=pose, optimizer=optimizer.state_dict(), log=log,
                                          seconds=elapsed + time.monotonic() - clock))
    if not torch.isfinite(pose).all() or state_digest(gaussians.state_dict()) != map_before:
        raise ValueError("VAL pose fit changed the map or produced a nonfinite pose")
    return pose, log


def validation_report(gaussians, estimated, initial, reference, dataset, images, metric, k, cfg, output, *, example_root=None):
    """This scoring entry point is the only consumer of VAL GT after noise generation."""
    ids = [frame["frame_id"] for frame in dataset.frames]
    renderings = {}
    for name, cameras in (("gt_camera", reference), ("estimated_camera", estimated)):
        examples = example_root / name if example_root is not None else None
        results = evaluate(gaussians, images, cameras, k, cfg, metric=metric, ids=ids, example_dir=examples)
        renderings[name] = dict(results, camera_mode=name)
    per_trajectory = {}
    for track in sorted({f["trajectory_id"] for f in dataset.frames}):
        indices = [i for i, f in enumerate(dataset.frames) if f["trajectory_id"] == track]
        per_trajectory[track] = dict(noisy=pose_errors(initial[indices], reference[indices]),
                                     estimated=pose_errors(estimated[indices], reference[indices]))
    result = dict(pose_initial=pose_errors(initial, reference), pose_estimated=pose_errors(estimated, reference),
                  pose_by_trajectory=per_trajectory, rendering=renderings)
    write_json(output, result)
    return result


def write_log(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
