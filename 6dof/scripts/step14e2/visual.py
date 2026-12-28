"""E1 E4's visual solver on the high-input E5a volume, in the 160px grid.

Keep the E4 objective, optimiser and schedule. The shared-K starting point
is recomputed from E5a's predicted intrinsics. No E4 output is loaded.
"""

import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from src.cameras.se3 import so3_exp
from step14d.registration import sample_depth
from step14e1.geometry import errors
from step14e1.refine import tensor, radius
from .common import H, HR, R, read, sha, table, write, train_ids


def optimise():
    torch.backends.cuda.matmul.allow_tf32 = False
    tick = time.perf_counter()
    original = read(HR / "E5a_init.json")
    matches = read(HR / "matches.json")
    assert sha(H / "E5a.npz") == original["scene_sha"]
    assert sha(H / "matches.npz") == matches["sha"]
    with np.load(H / "E5a.npz") as z, np.load(H / "matches.npz") as p:
        np.testing.assert_array_equal(z["ids"], train_ids())
        c, d = z["c2w"], z["depth"]
        k = np.broadcast_to(np.median(z["K"], axis=0), z["K"].shape).copy()
        m = p["m"][~p["held"]]
    assert len(m) == matches["fit"]["matches"] and np.min(d) > 0
    # Exclude accidental distant correspondences; the hold-out set is never gated this way.
    pixel, logz, ok, _ = errors(c, d, k, m)
    mask = ok & (pixel < 32.0) & (logz < 0.5)
    m = m[mask]
    n, h, w = d.shape
    assert "A100" in torch.cuda.get_device_name()
    torch.cuda.reset_peak_memory_stats()
    i = tensor(m[:, :2], torch.long)
    uv = tensor(m[:, 2:].reshape(-1, 2, 2))
    z = tensor(sample_depth(m, d))
    base = tensor(c)
    fbase = tensor(k[0, [0, 1], [0, 1]])
    centre = tensor(k[0, :2, 2])
    r0 = radius(base[:, :3, 3])
    t = torch.nn.Parameter(base.new_zeros((n - 1, 3)))
    rot = torch.nn.Parameter(torch.zeros_like(t))
    field = torch.nn.Parameter(base.new_zeros((n, 1, 4, 5)))
    gain = torch.nn.Parameter(base.new_zeros((n,)))
    logf = torch.nn.Parameter(base.new_zeros(()), requires_grad=True)
    params = [
        dict(params=[t], lr=0.004),
        dict(params=[rot], lr=0.002),
        dict(params=[gain], lr=0.003),
        dict(params=[field], lr=0.003),
        dict(params=[logf], lr=0.0018),
    ]
    opt = torch.optim.Adam(params)
    rounds = 650
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=rounds, eta_min=1.0e-5
    )
    # Precompute the four bilinear coefficients per feature. Align corners=False.
    xy = (uv / uv.new_tensor([w, h]) * uv.new_tensor([5, 4]) - 0.5).clamp_min(0)
    xy = torch.minimum(xy, uv.new_tensor([3.99999, 2.99999]))
    x, y = xy.long().unbind(-1)
    a, b = (xy - xy.floor()).unbind(-1)
    ids = (i * 20 + y * 5 + x).unsqueeze(-1) + i.new_tensor([0, 1, 5, 6])
    weights = torch.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), -1)
    per_frame = torch.bincount(i.flatten(), minlength=n).float().clamp_min(10)
    importance = per_frame[i].prod(-1).pow(-0.25)
    importance = importance / importance.mean()

    def current():
        r = torch.cat([base[:1, :3, :3], base[1:, :3, :3] @ so3_exp(rot)], 0)
        pos = torch.cat([base[:1, :3, 3], base[1:, :3, 3] + t], 0)
        pos = pos * (r0 / radius(pos))
        focal = fbase.mean().expand(2) * logf.exp()
        return r, pos, focal

    log = []
    for iteration in range(rounds):
        opt.zero_grad(set_to_none=True)
        r, pos, focal = current()
        bias = (field.flatten()[ids] * weights).sum(-1) + gain[i]
        adj = z * bias.exp()
        ray = torch.cat(((uv - centre) / focal, torch.ones_like(uv[:, :, :1])), -1)
        rr = r[i]
        cc = pos[i]
        world = (rr @ (ray * adj[..., None])[..., None]).squeeze(-1) + cc
        local = (rr.transpose(-1, -2) @ (world.flip(1) - cc)[..., None]).squeeze(-1)
        dz = local[..., 2].clamp_min(0.05)
        diff = local[..., :2] * focal / dz[..., None] + centre - uv
        # Decreasing Cauchy bandwidth, metric in low-resolution pixel equivalents.
        sigma = 1.2 + 4.8 * max(0.0, 1 - iteration / 400)
        squared = diff.square().sum(-1) + (35 * (dz.log() - adj.log())).square()
        data = (importance * torch.log1p(squared / (sigma * sigma)).mean(1)).mean()
        smooth = field.diff(dim=2).square().mean() + field.diff(dim=3).square().mean()
        penalty = (
            0.015 * ((pos - base[:, :3, 3]) / 0.16).square().mean()
            + 0.012 * (rot / 0.08).square().mean()
            + 0.01 * (gain / 0.16).square().mean()
            + 0.02 * (field / 0.10).square().mean()
            + 0.04 * smooth / 0.08**2
            + 0.005 * (logf / 0.3).square()
        )
        loss = data + penalty
        loss.backward()
        if iteration % 50 == 0:
            assert torch.isfinite(loss)
        opt.step()
        scheduler.step()
        if iteration % 50 == 0 or iteration == rounds - 1:
            log.append(
                dict(
                    step=iteration + 1,
                    loss=float(loss.detach()),
                    data=float(data.detach()),
                    reg=float(penalty.detach()),
                    fx=float(focal[0].detach()),
                    sigma=sigma,
                )
            )
            print("S5", log[-1], flush=True)
    with torch.no_grad():
        r, pos, focal = current()
        camera = c.copy()
        camera[:, :3, :3] = r.cpu().numpy()
        camera[:, :3, 3] = pos.cpu().numpy()
        camera[0] = c[0]
        assert abs(float(radius(pos) / r0) - 1) < 1e-5
        intr = k.copy()
        intr[:, [0, 1], [0, 1]] = focal.cpu().numpy()
        correction = (
            F.interpolate(field, (h, w), mode="bilinear", align_corners=False)[:, 0]
            + gain[:, None, None]
        )
        depth = d * correction.exp().cpu().numpy()
        assert np.isfinite(depth).all() and np.isfinite(camera).all()
        post = errors(camera, depth, intr, m)
        torch.cuda.synchronize()
        details = dict(
            method="S5",
            source="E5a",
            shared_f=True,
            known_k=False,
            solver_steps=rounds,
            train_pair_matches=int(mask.sum()),
            candidate_matches=len(mask),
            cameras=int(np.unique(m[:, :2]).size),
            fit_px_start=np.percentile(pixel[mask], [50, 90]).tolist(),
            fit_px_end=np.percentile(post[0][post[2]], [50, 90]).tolist(),
            fx_start=k[0, 0, 0],
            fx_end=intr[0, 0, 0],
            fy_end=intr[0, 1, 1],
            depth_ratio=np.percentile(depth / d, [5, 50, 95]).tolist(),
            shift_rms=float((pos - base[:, :3, 3]).square().sum(1).mean().sqrt()),
            rotation_rms_deg=float(rot.square().sum(1).mean().sqrt().rad2deg()),
            radius_before=float(r0),
            radius_after=float(radius(pos)),
            anchor=0,
            duration_s=time.perf_counter() - tick,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
        )

    details.update(
        source_sha=original["scene_sha"],
        matches_sha=matches["sha"],
        source_images="E5a joint 640x480 VGGT predictions, 160x120 TRAIN matching and depth grid",
        objective="E4 bilateral Cauchy reprojection + log depth, pose and smooth depth penalties",
        focal_rule="E5a median per-axis predictions, then common focal starting at their arithmetic mean",
        metadata="Duration includes scene I/O and solving, excludes feature extraction reused from E1 and Gaussian sampling.",
        matched_train_pairs=matches["fit"]["pairs"],
        held_pairs=matches["hold"]["pairs"],
        corrected_depth="Per-frame log gain plus 4x5 bilinear log field. The camera index 0 and global RMS radius are fixed.",
        start_focal_scalar=float(fbase.mean()),
        fit_camera_indices=np.unique(m[:, :2]).astype(int).tolist(),
    )
    write(R / "S5_refine.json", details)
    table("S5_refine.csv", log)
    return camera, depth, intr
