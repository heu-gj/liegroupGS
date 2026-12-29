"""Sparse, one-pass multiview depth fusion. All distances are in the E5a gauge."""
import numpy as np


def _mv(matrix, vector):
    return np.einsum("nij,nj->ni", matrix, vector)


def unproject(cams, K, i, y, x, z):
    """Integer array indices -> world points, OpenCV optical-axis depth."""
    uv = np.column_stack([x + 0.5, y + 0.5, np.ones(len(i))])
    rays = _mv(np.linalg.inv(K)[i], uv)
    return _mv(cams[i, :3, :3], rays * z[:, None]) + cams[i, :3, 3]


def project(cams, K, i, xyz):
    p = _mv(cams[i, :3, :3].transpose(0, 2, 1), xyz - cams[i, :3, 3])
    q = _mv(K[i], p)
    return q[:, :2] / np.maximum(q[:, 2:], 1e-9), p[:, 2]


def _observe(cams, K, depth, i, xyz, offset):
    """Target observations at a source point projection, no mixing across tracks."""
    n, h, w = depth.shape
    j = i + offset
    same_track = (j // 15 == i // 15) & (j >= 0) & (j < n)
    j = np.where(same_track, j, i)
    uv, pred = project(cams, K, j, xyz)
    u, v = (uv - 0.5).T
    valid = (same_track & (pred > 0.05) & (pred < 30)
             & (u >= 0) & (u < w-1) & (v >= 0) & (v < h-1))
    u, v = np.where(valid, u, 0.), np.where(valid, v, 0.)
    x, y = u.astype(int), v.astype(int)
    a, b = u-x, v-y
    corners = np.stack([depth[j, y, x], depth[j, y, x+1],
                        depth[j, y+1, x], depth[j, y+1, x+1]], axis=1)
    valid &= (np.isfinite(corners) & (corners > 0.05) & (corners < 30)).all(axis=1)
    corners[~valid] = 1.
    valid &= corners.max(axis=1) <= 1.08 * corners.min(axis=1)
    z = (corners * np.column_stack([(1-a)*(1-b), a*(1-b), (1-a)*b, a*b])).sum(axis=1)
    return valid, j, v, u, z, pred


def fuse(cams, K, depth, i, y, x):
    """Return absolute depths on original rays and number of accepted neighbours."""
    z = depth[i, y, x].astype(np.float64)
    if len(cams) % 15 or len(cams) != len(depth) or len(K) != len(depth):
        raise ValueError("Expected complete 15-view tracks")
    if not (np.isfinite(z) & (z > 0.05) & (z < 30)).all():
        raise ValueError("Invalid source depth")
    xyz = unproject(cams, K, i, y, x, z)
    proposals = [z]
    for offset in (-3, -2, -1, 1, 2, 3):
        ok, j, v, u, obs, pred = _observe(cams, K, depth, i, xyz, offset)
        ok &= np.abs(obs-pred) <= 0.08*pred
        target = unproject(cams, K, j, v, u, obs)
        back_uv, back_z = project(cams, K, i, target)
        cycle = np.linalg.norm(back_uv - np.column_stack([x+.5, y+.5]), axis=1)
        ok &= (cycle <= 2.) & (np.abs(back_z-z) <= .08*z) & (back_z > .05) & (back_z < 30)
        proposals.append(np.where(ok, back_z, np.nan))
    stack = np.stack(proposals)
    count = np.isfinite(stack[1:]).sum(axis=0)
    return np.where(count >= 2, np.nanmedian(stack, axis=0), z), count


def consistency(cams, K, depth, i, before, after):
    """TRAIN diagnostic only. Compare the same source-point/target-view pairs.

    Offsets differ from the fusion offsets. VGGT predictions still share inputs.
    Visibility can change, so also count lost and gained valid projections.
    """
    rows = []
    for offset in (-6, -5, -4, 4, 5, 6):
        pair = []
        for xyz in (before, after):
            valid, _, _, _, obs, pred = _observe(cams, K, depth, i, xyz, offset)
            pair.append(np.where(valid, abs(np.log(obs / np.maximum(pred, 1e-9))), np.nan))
        rows.append(np.column_stack(pair))
    values = np.concatenate(rows)
    a, b = np.isfinite(values).T
    both = values[a & b]
    return dict(common=int(len(both)), lost=int((a & ~b).sum()), gained=int((~a & b).sum()),
                median_abs_log_z_before_after=np.median(both, axis=0).tolist() if len(both) else None,
                p90_abs_log_z_before_after=np.percentile(both, 90, axis=0).tolist() if len(both) else None)


def align_predictions(raw, corrected, reference, scale):
    """Undo the shared VGGT origin, then put only translation in E5a units."""
    if raw.shape != corrected.shape or raw.shape != reference.shape or raw.shape[1:] != (4, 4):
        raise ValueError("Prediction shape mismatch")
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError("Invalid scene scale")
    np.testing.assert_allclose(raw[::15], corrected[::15], atol=1e-7, rtol=0)
    origin = np.linalg.inv(raw[0].astype(np.float64))
    for poses in (raw, corrected):
        mapped = origin @ poses
        mapped[:, :3, 3] *= scale
        if not np.isfinite(mapped).all():
            raise ValueError("Nonfinite camera")
        np.testing.assert_allclose(mapped[:, 3], np.tile([0, 0, 0, 1], (len(raw), 1)), atol=1e-6)
        rot = mapped[:, :3, :3]
        np.testing.assert_allclose(rot.transpose(0, 2, 1) @ rot,
                                   np.broadcast_to(np.eye(3), rot.shape), atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(rot), 1., atol=1e-5)
        if poses is raw:
            np.testing.assert_allclose(mapped, reference, atol=3e-6, rtol=1e-6)
    return mapped
