"""Build S0..S5 from the E5a initialization and sealed predictions only."""

import shutil
import time

import numpy as np
import torch
from step14d.initialize import project
from step14d.registration import sample_depth, points
from step14d.train import GaussianModel
from step14e1.geometry import errors
from step14e1.prepare import STREAM
from .common import (
    H,
    HR,
    W,
    R,
    artifact,
    digest,
    exclusive,
    pose_seal,
    read,
    sha,
    table,
    train_ids,
    write,
)

ORIGINS = {
    "S0": "R0",
    "S1": "C1-R1",
    "S2": "C1-R2",
    "S3": "C1-R3",
    "S4": "C1-R3",
    "S5": "E4 solver on E5a",
}
N = 24000


def sample(original, scene):
    """Replay the original candidate mask and pixel order exactly once."""
    i, y, x = np.mgrid[: len(scene["ids"]), 2:120:5, 2:160:5].reshape(3, -1)
    z = scene["depth"][i, y, x]
    ok = np.isfinite(z) & (z > 0.05) & (z < 30)
    take = np.random.default_rng(STREAM["gaussians"]).choice(
        np.flatnonzero(ok), N, replace=False
    )
    assert digest(take) == original["sample_indices_sha"]
    return take, i[take], y[take], x[take]


def initialise(scene, idx):
    _, i, y, x = idx
    dep, k = scene["depth"], scene["K"]
    xyz = project(k, dep, scene["c2w"], i, y, x)
    sigma = (1.3 * dep[i, y, x] / k[i, 0, 0])[:, None]
    rgb = scene["rgb"][i, y, x] / 255.0
    assert np.isfinite(xyz).all() and np.isfinite(sigma).all() and sigma.min() > 0
    state = GaussianModel(
        *(torch.as_tensor(v, dtype=torch.float32) for v in [xyz, rgb, sigma])
    ).state_dict()
    return state, sigma


def source_projection(cam, k, idx, xyz):
    _, i, y, x = idx
    c = cam[i]
    p = np.einsum("nij,nj->ni", c[:, :3, :3].swapaxes(1, 2), xyz - c[:, :3, 3])
    h = np.einsum("nij,nj->ni", k[i], p)
    pos = h[:, 2] > 1e-6
    uv = h[:, :2] / np.maximum(h[:, 2:], 1e-6)
    px = np.linalg.norm(uv - (np.column_stack((x, y)) + 0.5), axis=-1)
    return px, pos


def measure(scene, cloud_cams, matches, cross):
    """Measure source-cloud consistency on held TRAIN view pairs.

    Virtual points use the exact feature rays and bilinearly sampled depth.
    For S4 the original cloud comes from E5a cameras while the rendering
    cameras are DeepLie-corrected. Also report camera-only diagnostics.
    """
    c, d, k = (scene[key] for key in ["c2w", "depth", "K"])
    z = sample_depth(matches, d)
    src = points(cloud_cams, k, matches, z)
    target = points(c, k, matches, z)
    pose = c[matches[:, :2].astype(int)]
    delta = src[:, ::-1] - pose[..., :3, 3]
    local = np.einsum("...ji,...j->...i", pose[..., :3, :3], delta)
    q = np.einsum("...ij,...j->...i", k[matches[:, :2].astype(int)], local)
    uv = q[..., :2] / np.maximum(q[..., 2:], 1e-6)
    ok = (np.minimum(z, q[..., 2]) > 1e-6).all(axis=1)
    px = np.linalg.norm(uv - matches[:, 2:].reshape(-1, 2, 2), axis=-1).mean(axis=1)
    logz = abs(np.log(np.maximum(q[..., 2], 1e-6) / z)).mean(axis=1)
    # Two complementary distances distinguish duplicate surfaces from changed cameras.
    ghost = np.linalg.norm(src[:, 0] - src[:, 1], axis=-1) / z.mean(axis=1)
    offset = np.linalg.norm(src[:, ::-1] - target, axis=-1).mean(axis=1) / z.mean(
        axis=1
    )
    cam_px, cam_logz, cam_ok, _ = errors(c, d, k, matches)
    if np.array_equal(c, cloud_cams):
        for a, b in [(px, cam_px), (logz, cam_logz), (ok, cam_ok)]:
            np.testing.assert_allclose(a, b, atol=1e-8)
    for key, mask in [
        ("hold", np.ones(len(cross), bool)),
        ("cross_hold", cross),
        ("within_hold", ~cross),
    ]:
        keep = ok & mask
        visible = keep & (px < 5)
        n = int(mask.sum())
        assert n > 0 and keep.any()
        yield dict(
            part=key,
            associations=n,
            positive=int(keep.sum()),
            positive_fraction=float(keep.sum() / n),
            within5=int(visible.sum()),
            within5_fraction=float(visible.sum() / n),
            camera_support=len(np.unique(matches[mask, :2])),
            coverage_cameras=len(np.unique(matches[visible, :2])),
            median_px=float(np.median(px[keep])),
            p90_px=float(np.percentile(px[keep], 90)),
            median_abs_log_z=float(np.median(logz[keep])),
            p90_abs_log_z=float(np.percentile(logz[keep], 90)),
            ghost_relative=float(np.median(ghost[mask])),
            ghost_p90=float(np.percentile(ghost[mask], 90)),
            cloud_target_disagreement=float(np.median(offset[mask])),
            camera_only_median_px=float(np.median(cam_px[mask & cam_ok])),
            camera_only_abs_log_z=float(np.median(cam_logz[mask & cam_ok])),
        )


def check_poses(c):
    assert c.shape == (210, 4, 4) and np.isfinite(c).all()
    np.testing.assert_allclose(c[0], np.eye(4), atol=1e-5)
    np.testing.assert_allclose(c[:, 3], np.tile([0, 0, 0, 1], (len(c), 1)), atol=1e-6)
    r = c[:, :3, :3]
    np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-5)
    assert np.max(abs(r.swapaxes(1, 2) @ r - np.eye(3))) < 1e-5


def prepare_one(name, scene, initial, idx, base_state, meta, match, cross):
    c, d, k = scene["c2w"], scene["depth"], scene["K"]
    take, i, y, x = idx
    check_poses(c)
    assert np.isfinite(k).all() and np.isfinite(d).all() and d.min() > 0
    scene_file, init_file = W / (name + ".npz"), W / (name + "_init.pt")
    cloud_cams = initial["c2w"] if name == "S4" else c
    tick = time.perf_counter()
    state, sigma = initialise(dict(scene, c2w=cloud_cams), idx)
    elapsed = time.perf_counter() - tick
    for arg, v in state.items():
        if (
            name in ("S0", "S4")
            or arg in ("quaternion", "opacity_logit", "color")
            or (arg == "log_scale" and name != "S5")
        ):
            assert torch.equal(v, base_state[arg]), (name, arg)
    if name == "S0":
        shutil.copyfile(H / "E5a.npz", scene_file)
    elif name == "S4":
        shutil.copyfile(W / "S3.npz", scene_file)
    else:
        exclusive(scene_file, **scene)
    if name in ("S0", "S4"):
        shutil.copyfile(H / "E5a_init.pt", init_file)
        assert sha(init_file) == meta["init_sha"]
    else:
        with init_file.open("xb") as fh:
            torch.save(state, fh)
    check = torch.load(init_file, map_location="cpu", weights_only=True)
    for arg, v in state.items():
        assert torch.equal(v, check[arg])
    with np.load(scene_file) as disk:
        for key, value in scene.items():
            np.testing.assert_array_equal(disk[key], value)
    xyz = state["xyz"].numpy().astype(float)
    px, pos = source_projection(c, k, idx, xyz)
    if name != "S4":
        assert pos.all() and px.max() < 0.001
    diag = dict(
        source_median_px=float(np.median(px[pos])),
        source_p90_px=float(np.percentile(px[pos], 90)),
        source_positive_fraction=float(pos.mean()),
        source_within5_fraction=float(((px < 5) & pos).mean()),
        source_max_px=float(np.max(px[pos])),
        sample_pixel_sha=digest(np.stack([i, y, x])),
        cloud_shift_rms=float(
            np.sqrt(np.mean(np.sum((xyz - base_state["xyz"].numpy()) ** 2, axis=1)))
        ),
    )
    result = dict(
        meta,
        key=name,
        origin=ORIGINS[name],
        scene_sha=sha(scene_file),
        init_sha=sha(init_file),
        camera_sha=digest(c),
        depth_sha=digest(d),
        intrinsics_sha=digest(k),
        train_rgb_sha=digest(scene["rgb"]),
        schedule_sha=digest(scene["schedule"]),
        scene=str(scene_file),
        initial=str(init_file),
        K=k.mean(0).tolist(),
        depth_quantiles=np.percentile(d, [0, 10, 50, 90, 100]).tolist(),
        min_sigma=float(sigma.min()),
        max_sigma=float(sigma.max()),
        sigma_clip_fraction=float((np.log(sigma) != np.log(sigma).clip(-8, -1)).mean()),
        eligible=float(((d[i, y, x] > 0.05) & (d[i, y, x] < 30)).mean()),
        sample_indices_sha=digest(take),
        sample_cameras=len(np.unique(i)),
        same_cloud_as_S0=name in ("S0", "S4"),
        duration_s=elapsed,
        parameter_hashes={k: digest(v.numpy()) for k, v in state.items()},
        **diag
    )
    write(R / (name + "_init.json"), result)
    rows = [
        dict(method=name, **diag, **item)
        for item in measure(scene, cloud_cams, match, cross)
    ]
    frames = []
    for j, frame in enumerate(scene["ids"]):
        mask = i == j
        keep = mask & pos
        frames.append(
            dict(
                method=name,
                frame=frame,
                samples=int(mask.sum()),
                positive=int(keep.sum()),
                median_px=np.median(px[keep]) if keep.any() else "",
                within5_fraction=np.mean((px[mask] < 5) & pos[mask]),
            )
        )
    return result, rows, frames


def main():
    seal = pose_seal()
    original = read(HR / "E5a_init.json")
    assert (
        sha(H / "E5a.npz") == original["scene_sha"]
        and sha(H / "E5a_init.pt") == original["init_sha"]
    )
    matches = read(HR / "matches.json")
    assert sha(H / "matches.npz") == matches["sha"]
    for n in ORIGINS:
        for p in [W / (n + ".npz"), W / (n + "_init.pt"), R / (n + "_init.json")]:
            if p.exists():
                raise FileExistsError(p)
    base = dict(np.load(H / "E5a.npz"))
    state = torch.load(H / "E5a_init.pt", map_location="cpu", weights_only=True)
    np.testing.assert_array_equal(base["ids"], train_ids())
    assert digest(base["schedule"]) == STREAM["sha256"] == original["schedule_sha"]
    assert sha(W / "poses.npz") == seal["poses"]["sha256"]
    poses = dict(np.load(W / "poses.npz"))
    np.testing.assert_array_equal(poses["ids"], base["ids"])
    np.testing.assert_allclose(poses["R0"], base["c2w"], atol=1e-10, rtol=0)
    idx = sample(original, base)
    with np.load(H / "matches.npz") as m:
        a = m["m"]
        hold = m["held"]
        key = a[:, 0].astype(int) * 210 + a[:, 1].astype(int)
        assert set(key[hold]).isdisjoint(key[~hold])
        match = a[hold]
        cross = m["cross"][hold]
        assert len(match) == matches["hold"]["matches"]
    for arm in ["C1-R1", "C1-R2", "C1-R3"]:
        check_poses(poses[arm])
        np.testing.assert_allclose(
            poses[arm][::15], base["c2w"][::15], atol=1e-6, rtol=0
        )
    for p in (W / "sample_indices.npz", R / "S5_refine.json", R / "S5_refine.csv"):
        if p.exists():
            raise FileExistsError(p)
    from .visual import optimise

    refined = optimise()
    exclusive(W / "sample_indices.npz", take=idx[0], i=idx[1], y=idx[2], x=idx[3])
    rows = []
    frames = []
    infos = {}
    for name, source in ORIGINS.items():
        scene = base.copy()
        if name == "S5":
            scene["c2w"], scene["depth"], scene["K"] = refined
        elif name != "S0":
            scene["c2w"] = poses[source]
        rec, a, b = prepare_one(name, scene, base, idx, state, original, match, cross)
        rows.extend(a)
        frames.extend(b)
        infos[name] = rec
        print(
            name,
            "source px",
            a[0]["source_median_px"],
            "held px",
            a[0]["median_px"],
            flush=True,
        )
    assert infos["S3"]["scene_sha"] == infos["S4"]["scene_sha"]
    assert infos["S0"]["scene_sha"] == original["scene_sha"]
    for tag in [
        "train_rgb_sha",
        "schedule_sha",
        "sample_indices_sha",
        "sample_pixel_sha",
    ]:
        assert len({v[tag] for v in infos.values()}) == 1
    table("initial_geometry.csv", rows)
    table("initial_source_frames.csv", frames)
    write(
        R / "initialization_audit.json",
        dict(
            original=original,
            pose_manifest=artifact(R / "pose_seal.json"),
            pose_input=seal["poses"],
            matches_sha=matches["sha"],
            hold=matches["hold"],
            fit=matches["fit"],
            disjoint_pairs=True,
            sample_file=artifact(W / "sample_indices.npz"),
            solver=artifact(R / "S5_refine.json"),
            rules=[
                "Samples replay exact E5a stride-5 grid at offset 2. E5a selected index SHA and the full baseline state are checked.",
                "Pixel centres (x+0.5,y+0.5), depth and translations already in the common E5a scene gauge. No second conversion.",
                "Backproject sigma = 1.3 * depth / fx in each axis. RGB clamped to [0.01,0.99] in logit form, opacity 0.5, identity quaternion.",
                "S1–S3 update centres only. Shape changes of individual tracks do not set a new depth scale. S4 reuses S0 Gaussians with S3 cameras. S5 recomputes centres and sizes with the optimized depth and K.",
                "duration_s measures CPU backprojection and Gaussian creation or identical reconstruction for verification. Solver time, disk and diagnostics excluded.",
                "Source residuals use actual 24,000 float32 centres. Held metrics lift independent feature rays via the same point-cloud rule with bilinear depths.",
                "median_px and median_abs_log_z are bidirectional projection and depth errors of the lifted cloud into the other active camera, using pairs with positive depth both ways.",
                "camera_only_* uses active cameras also for lifting. Thus S3 and S4 camera-only metrics coincide.",
                "ghost_relative is a double-surface proxy, the gap between corresponding lifted 3D points divided by mean match depth. cloud_target_disagreement compares those points to the other active camera depth ray.",
                "Coverage counts cameras participating in a held pair whose mean bidirectional residual is below 5 px. Held TRAIN pairs are excluded from fitting, not independent new images.",
            ],
            inputs={n: artifact(R / (n + "_init.json")) for n in ORIGINS},
        ),
    )


if __name__ == "__main__":
    main()
