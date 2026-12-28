"""Independent post-seal TRAIN camera diagnostics, without any fitted alignment."""

import numpy as np
from step14a.metrics import checked, errors
from .collect import sealed
from .common import W, OUT, RUNS, require, table, write, digest
from .initialize import reproj
from .registration import reprojection


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def norm(x):
    return np.linalg.norm(x, axis=-1)


def radius(x):
    return rms(norm(x[..., :3, 3]))


def features(reference, predicted):
    # Shape uses a separate intrinsic radius for each trajectory and each estimate.
    local = []
    for seq in (reference, predicted):
        x = np.linalg.inv(seq[:, :1]) @ seq
        r = np.sqrt(np.mean(norm(x[..., :3, 3]) ** 2, axis=1))
        require((r > 1e-9).all(), "Undefined shape for a stationary track")
        local.append((x, x[..., :3, 3] / r[:, None, None]))
    t, r = errors(reference, predicted)
    lt, lr = errors(local[0][0], local[1][0])
    shape = norm(local[0][1] - local[1][1])
    out = dict(
        t_rmse=rms(t),
        rot_rmse=rms(r),
        ate=rms(t),
        local_t=rms(lt),
        local_r=rms(lr),
        shape=rms(shape),
        anchor_t=rms(t[:, 0]),
        anchor_r=rms(r[:, 0]),
        map_radius_ratio=radius(predicted) / radius(reference),
        local_radius_ratio=radius(local[1][0]) / radius(local[0][0]),
    )
    for lag in (1, 10):
        a, b = [np.linalg.inv(x[:, :-lag]) @ x[:, lag:] for x in (reference, predicted)]
        dt, dr = errors(a, b)
        out[f"rpe{lag}_t"] = rms(dt)
        out[f"rpe{lag}_r"] = rms(dr)
        u, v = a[..., :3, 3], b[..., :3, 3]
        valid = (norm(u) > 1e-8) & (norm(v) > 1e-8)
        directions = np.degrees(np.arctan2(norm(np.cross(u, v)), (u * v).sum(axis=-1)))
        name = "direction" if lag == 1 else "direction10"
        out[name + "_deg"] = float(directions[valid].mean()) if valid.any() else None
        out[name + "_pairs"] = int(valid.sum())
    return out


def cloud_shift(cams, K, xyz, sample):
    """Reproject the fixed visual initializer into its own source cameras."""
    idx, y, x = sample.T.astype(int)
    p = cams.reshape(-1, 4, 4)[idx]
    local = p[:, :3, :3].transpose(0, 2, 1) @ (xyz - p[:, :3, 3])[:, :, None]
    uvw = (K[idx] @ local)[:, :, 0]
    good = uvw[:, 2] > 0
    xy = uvw[good, :2] / uvw[good, 2:]
    e = norm(xy - np.stack([x[good] + 0.5, y[good] + 0.5], axis=-1))
    return dict(
        cloud_px=float(np.median(e)),
        cloud_p90_px=float(np.percentile(e, 90)),
        cloud_positive=float(good.mean()),
        cloud_within5=float((e <= 5).sum() / len(idx)),
    )


def intrinsics(K, K_gt, names, ids):
    labels = ("fx", "fy", "cx", "cy")
    rows = []
    stats = {}
    for field, (i, j) in zip(labels, ((0, 0), (1, 1), (0, 2), (1, 2))):
        d = K[:, i, j] - K_gt[i, j]
        stats[field] = dict(
            known=float(K_gt[i, j]),
            mean_prediction=float(np.mean(K[:, i, j])),
            bias_px=float(d.mean()),
            mae_px=float(np.mean(abs(d))),
            rmse_px=rms(d),
        )
        if field.startswith("f"):
            stats[field]["mape_percent"] = float(np.mean(abs(d)) * 100 / K_gt[i, j])
    for n, k in enumerate(K):
        rows.append(
            dict(
                trajectory=names[n // 15],
                frame=ids[n],
                fx_error_px=k[0, 0] - K_gt[0, 0],
                fy_error_px=k[1, 1] - K_gt[1, 1],
                cx_error_px=k[0, 2] - K_gt[0, 2],
                cy_error_px=k[1, 2] - K_gt[1, 2],
            )
        )
    table("intrinsics_errors.csv", rows)
    return stats


def evaluate(gt, K_gt):
    frozen = sealed()
    gt = np.asarray(gt, dtype=np.float64)
    K_gt = np.asarray(K_gt, dtype=np.float64)
    require(
        gt.shape == (210, 4, 4) and K_gt.shape == (3, 3),
        "Expected ordered TRAIN cameras and reference K",
    )
    np.testing.assert_allclose(gt[0], np.eye(4), atol=1e-6)
    gt = gt.reshape(14, 15, 4, 4)
    for track in gt:
        checked(track)
    with np.load(W / "scene.npz") as scene, np.load(W / "vision.npz") as vision:
        K, ids, names = scene["K"], scene["ids"].ravel(), vision["names"].tolist()
        np.testing.assert_array_equal(ids, vision["ids"].ravel())
    with np.load(W / "registration.npz") as z:
        reg = {k: z[k] for k in ("matches", "depths")}
    with np.load(W / "cloud.npz") as z:
        cloud = {
            k: z[k] for k in z.files if k.endswith(("_factors", "_xyz", "_sample"))
        }
    with np.load(W / "endpoints.npz") as z:
        poses = {run: z[run] for run in RUNS}
    summary, tracks, frames, stages = [], [], [], []
    observed = reg["matches"][:, :2].astype(int)
    for run in RUNS:
        group = run[2]
        initial = "F" + run[1:]
        require(digest(poses[run]) == frozen["runs"][run]["c2w"], "Wrong endpoint")
        start, pred = [
            poses[key].astype(float).reshape(14, 15, 4, 4) for key in (initial, run)
        ]
        for track in pred:
            checked(track)
        factors = cloud[group + "_factors"]
        geom = reproj(pred, K, reg, factors)
        sample = cloud_shift(pred, K, cloud[group + "_xyz"], cloud[group + "_sample"])
        t, r = errors(gt, pred)
        move_t, move_r = errors(start, pred)
        row = dict(
            method=run,
            **features(gt, pred),
            reprojection_px=geom["median_px"],
            reprojection_p90_px=geom["p90_px"],
            coverage=geom["covered"] / 210,
            covered_cameras=geom["covered"],
            positive=geom["positive"],
            within5=geom["within5"],
            **sample,
            camera_change_t=rms(move_t),
            camera_change_r=rms(move_r),
        )
        summary.append(row)
        # Fixed and Joint start with precisely the same float32 camera matrices.
        before = next(v for v in summary if v["method"] == initial)
        for stage, source in (("initial", before), ("endpoint", row)):
            stages.append(dict(source, method=run, stage=stage))
        depth = reg["depths"] * factors[observed // 15]
        err, ok = reprojection(pred, K, reg["matches"], depth)
        for i, name in enumerate(names):
            target = observed // 15 == i
            valid = ok & target
            covered = np.unique(observed[valid & (err <= 5)]).size
            tracks.append(
                dict(
                    method=run,
                    trajectory=name,
                    first_frame=ids[15 * i],
                    **features(gt[i : i + 1], pred[i : i + 1]),
                    reprojection_px=(
                        float(np.median(err[valid])) if valid.any() else None
                    ),
                    coverage=covered / 15,
                    positive=int(valid.sum()),
                    directions=int(target.sum()),
                    camera_change_t=rms(move_t[i]),
                    camera_change_r=rms(move_r[i]),
                )
            )
            for j in range(15):
                frames.append(
                    dict(
                        method=run,
                        trajectory=name,
                        frame=ids[15 * i + j],
                        anchor=j == 0,
                        t_error=t[i, j],
                        rot_error=r[i, j],
                        change_t=move_t[i, j],
                        change_r=move_r[i, j],
                    )
                )
    table("pose_metrics.csv", summary)
    table("pose_by_trajectory.csv", tracks)
    table("pose_stages.csv", stages)
    table("pose_frames.csv", frames)
    write(
        OUT / "pose_diagnostics.json",
        dict(
            split="TRAIN only, independent post-seal diagnostics. No fitted pose or scale.",
            units="A assumes 1 scene unit = 1 m. B uses estimated metres. Angles in degrees.",
            t_rmse="Centre RMSE equals unaligned ATE in the first TRAIN camera frame.",
            local="Per-track first-frame relative camera errors, including the first frame.",
            anchor="First camera of every track in the global frame, including reference zero.",
            shape="RMS difference between local centres separately divided by each track's RMS distance from its own first camera.",
            map_radius_ratio="RMS predicted camera distance from global origin / same statistic for reference. Local ratio uses track origins.",
            rpe="Within-track relative transforms, 196 pairs at lag 1 and 70 at lag 10.",
            direction_deg="Mean angle of one-step relative translation vectors in their source cameras. Exclude either norm <= 1e-8. Lag 10 separately.",
            reprojection_px="Median positive-depth symmetric reprojection error of TRAIN visual associations, in pixels. Per-track rows count projections into target cameras.",
            coverage="Fraction of TRAIN cameras with at least one positive-depth correspondence within 5 pixels. This differs from graph connectivity.",
            cloud_px="Median displacement in source images of fixed baseline snapshot samples, positive depth only. Diagnostic of pose vs initial geometry, not trained Gaussian fidelity.",
            intrinsics=intrinsics(K, K_gt, names, ids),
        ),
    )
    return summary
