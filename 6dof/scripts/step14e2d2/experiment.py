"""Shared design for the TRAIN-only initializer and frozen evaluation."""
import hashlib
import numpy as np

from .cloud import unproject, fuse, consistency, project

GROUPS = ("G0", "G1", "G2", "G3", "G4")
NAMES = ("VGGT", "R4 + original cloud", "R4 + rebuilt cloud",
         "R4 + rebuilt and fused cloud", "VGGT + fused cloud")
PROTOCOLS = ("P2_shared", "P2")
CONTRASTS = (("G2", "G1"), ("G3", "G2"), ("G3", "G1"), ("G2", "G0"),
             ("G3", "G0"), ("G4", "G0"), ("G3", "G4"), ("G1", "G0"))


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sample(depth, seed, expected):
    i, y, x = np.mgrid[:len(depth), 2:120:5, 2:160:5].reshape(3, -1)
    z = depth[i, y, x]
    good = np.flatnonzero(np.isfinite(z) & (z > .05) & (z < 30))
    take = np.random.default_rng(seed).choice(good, 24000, replace=False)
    if digest(take) != expected or len(np.unique(i[take])) != len(depth):
        raise ValueError("E5a sample IDs differ")
    return i[take], y[take], x[take]


def initialize(scene, corrected, original_xyz, idx):
    """Hold source IDs, K, RGB, radii, opacity and quaternions fixed across arms."""
    i, y, x = idx
    k = scene["K"].astype(np.float64)
    depth = scene["depth"]
    z = depth[i, y, x].astype(np.float64)
    raw = scene["c2w"].astype(np.float64)
    np.testing.assert_allclose(unproject(raw, k, i, y, x, z), original_xyz,
                               rtol=2e-6, atol=3e-6)
    xyz = {"G0": original_xyz, "G1": original_xyz}
    details, extras = {}, {}
    for cam, single, multi in ((corrected, "G2", "G3"), (raw, "G0", "G4")):
        if single != "G0":
            xyz[single] = unproject(cam, k, i, y, x, z).astype("f")
        new_z, support = fuse(cam, k, depth, i, y, x)
        candidate = unproject(cam, k, i, y, x, new_z).astype("f")
        # Reuse original FP32 rows exactly for unsupported or unchanged depths.
        moved = np.abs(new_z - z) > 1e-7*z
        xyz[multi] = np.where(moved[:, None], candidate, xyz[single])
        changed = np.any(xyz[multi] != xyz[single], axis=1)
        if not changed.any() or (support[changed] < 2).any():
            raise ValueError("Missing or unsupported point changes")
        diag = consistency(cam, k, depth, i, xyz[single], xyz[multi])
        if not diag["common"]:
            raise ValueError("No held-offset visibility")
        details[multi] = dict(support_histogram=np.bincount(support, minlength=7).tolist(),
                              points_changed=int(changed.sum()), held_offsets=diag)
        extras[multi + "_support"] = support
        extras[multi + "_z"] = np.where(moved, new_z, z)
    if np.array_equal(xyz["G1"], xyz["G2"]):
        raise ValueError("Corrected poses have not moved any Gaussian")
    for g in GROUPS:
        c = raw if g in ("G0", "G4") else corrected
        uv, front = project(c, k, i, xyz[g])
        residual = np.linalg.norm(uv - np.column_stack([x+.5, y+.5]), axis=1)
        if xyz[g].shape != (len(i), 3) or not np.isfinite(xyz[g]).all():
            raise ValueError("Malformed point cloud")
        if g != "G1" and (front.min() <= 0 or residual.max() > .01):
            raise ValueError("Source ray mismatch")
        details.setdefault(g, {}).update(xyz_sha=digest(xyz[g]),
            source_behind=int((front <= 0).sum()), source_px_median=float(np.median(residual)),
            source_px_p90=float(np.percentile(residual, 90)))
    return xyz, details, extras


def paired(data):
    """No failures, duplicates or non-paired frames may be dropped."""
    for mode in PROTOCOLS:
        tables = {}
        for g in GROUPS:
            rows = [r for r in data[g] if r["split"] == "val" and r["protocol"] == mode]
            keys = [(r["trajectory"], int(r["frame"])) for r in rows]
            if (len(set(keys)) != 45 or len(keys) != 45 or
                    any(r["status"] != "ok" or r["resolution"] != "160x120" for r in rows)):
                raise ValueError("Expected 45 unique successful views per arm and protocol")
            tables[g] = dict(zip(keys, rows))
        keys = sorted(tables["G0"])
        if any(sorted(t) != keys for t in tables.values()):
            raise ValueError("Unpaired VAL renders")
        tracks = sorted(set(k[0] for k in keys))
        if len(tracks) != 3 or any(sum(k[0] == t for k in keys) != 15 for t in tracks):
            raise ValueError("Expected three complete validation tracks")
        for left, right in CONTRASTS:
            for track in ["all"] + tracks:
                ids = [k for k in keys if track == "all" or k[0] == track]
                out = dict(protocol=mode, contrast=left+"-"+right, trajectory=track, pairs=len(ids))
                for key, sign in (("psnr", 1), ("ssim", 1), ("lpips", -1)):
                    changes = np.array([float(tables[left][k][key]) - float(tables[right][k][key])
                                        for k in ids])
                    if not np.isfinite(changes).all():
                        raise ValueError("Nonfinite metric")
                    out["delta_"+key] = float(changes.mean())
                    out["wins_"+key] = int((changes * sign > 0).sum())
                yield out
