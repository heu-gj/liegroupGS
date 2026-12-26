"""Score complete trajectories and direct or recursive latent endpoints on held-out VAL."""
from collections import defaultdict

import numpy as np
import torch

from graph import Factors
from src.cameras.se3 import inverse, rotation_geodesic
from src.se3_deeplie_v1.representation import relative_right
from priors import propagate_mlp


def rigid_align(estimated, reference):
    x, y = estimated[:, :3, 3], reference[:, :3, 3]
    xc, yc = x.mean(0), y.mean(0)
    u, _, vt = torch.linalg.svd((x-xc).T @ (y-yc))
    parity = torch.linalg.det(vt.T @ u.T)
    r = vt.T @ torch.diag(torch.stack([parity.new_tensor(1), parity.new_tensor(1), parity])) @ u.T
    transform = torch.eye(4, dtype=estimated.dtype)
    transform[:3,:3], transform[:3,3] = r, yc - r @ xc
    return transform @ estimated


def squared_error(estimate, ref):
    return ((estimate[:, :3, 3] - ref[:, :3, 3]).square().sum(-1),
            torch.rad2deg(rotation_geodesic(estimate[:, :3, :3], ref[:, :3, :3])).square())


def collect_pose(pred, reference, tracks):
    buffers = defaultdict(list)
    individual = []
    for track, indices in tracks.items():
        est, gt = pred[indices], reference[indices]
        items = {("ATE", 0): squared_error(rigid_align(est, gt), gt),
                 ("unaligned_ATE", 0): squared_error(est, gt)}
        for k in (1,2,3,5):
            items["RPE",k] = squared_error(inverse(est[:-k]) @ est[k:], inverse(gt[:-k]) @ gt[k:])
        for (metric, k), data in items.items():
            buffers[metric,k].append(data)
            individual.append(pose_row(track, metric, k, [data]))
    pooled = [pose_row("ALL", n, k, data) for (n,k), data in buffers.items()]
    return individual + pooled


def pose_row(track, name, offset, chunks):
    t, r = (torch.cat(sets) for sets in zip(*chunks))
    return dict(track=track, metric=name, offset=offset, samples=len(t),
                translation_rmse_m=float(t.mean().sqrt()), rotation_rmse_deg=float(r.mean().sqrt()))


def add_endpoint(rows, track, kind, source, offset, errors, scale):
    if len(errors):
        rows.append(dict(track=track, kind=kind, source=source, offset=offset, samples=len(errors),
                         latent_L2_RMSE=float(errors.square().mean().sqrt()),
                         normalized_latent_L2_RMSE=float(errors.square().mean().sqrt()/scale)))


@torch.no_grad()
def prediction_eval(ids, gt, tracks, edges, priors, history):
    """GT is introduced only here for held-out prediction targets and metrics."""
    lookup = {i: j for j,i in enumerate(ids)}
    adjacent = {(e["frame_i"],e["frame_j"]):e for e in edges if e["temporal_offset"]==1}
    rows, path_rows = [], []
    for track, indices in tracks.items():
        allow = {ids[i]: j for j,i in enumerate(indices)}
        selected = [e for e in edges if e["trajectory_id"] == track and e["temporal_offset"] in (2,3)]
        exact = gt[indices]
        for kind, (model, scale) in priors.items():
            for k in (1,2,3,5,8,10):
                seq = exact[torch.arange(len(exact)-k)[:,None] + torch.arange(k+1)[None,:]]
                z = model(seq[:,0])
                if kind == "C1":
                    pred = history.transport(model, z, history.left_steps(seq))
                else:
                    pred = propagate_mlp(model, z, relative_right(seq[:, :-1], seq[:, 1:]))
                error = (pred - model(seq[:,-1])).norm(dim=-1)
                add_endpoint(rows, track, kind, "reference_motion_recursive_scoring_only", k, error, scale)
            for k in (2,3):
                f = Factors(ids, [e for e in selected if e["temporal_offset"]==k])
                v = f.residual(gt, kind, priors).norm(dim=-1) * np.sqrt(scale**2+1e-8)
                add_endpoint(rows, track, kind, "direct_RGBD_reference_endpoint_scoring_only", k, v, scale)
        track_ids = [ids[i] for i in indices]
        for edge in selected:
            k = edge["temporal_offset"]
            i, j = (allow[edge[key]] for key in ("frame_i","frame_j"))
            if j-i != k:
                raise ValueError("Motion graph end does not match its offset")
            chain = [adjacent.get(pair) for pair in zip(track_ids[i:j],track_ids[i+1:j+1])]
            if any(e is None for e in chain):
                continue
            z = torch.tensor([e["T_ij_obs"] for e in chain], dtype=torch.double)
            product = torch.eye(4, dtype=torch.double)
            for step in z:
                product = product @ step
            direct = torch.tensor(edge["T_ij_obs"], dtype=torch.double)
            diff = inverse(direct) @ product
            start, end = gt[lookup[edge["frame_i"]]], gt[lookup[edge["frame_j"]]]
            item = dict(track=track, edge_id=edge["edge_id"], offset=k, translation_difference_m=float(diff[:3,3].norm()),
                        rotation_difference_deg=float(torch.rad2deg(rotation_geodesic(direct[:3,:3], product[:3,:3]))))
            for kind, (model, scale) in priors.items():
                z_start = model(start)
                for step in z:
                    if kind == "C1":
                        z_start = model.action(start @ step @ inverse(start), z_start)
                        start = start @ step
                    else:
                        z_start = model.predict(z_start, step)
                item[f"{kind}_normalized_path_endpoint_error"] = float((z_start-model(end)).norm()/scale)
                start = gt[lookup[edge["frame_i"]]]
            path_rows.append(item)
    return rows,path_rows
