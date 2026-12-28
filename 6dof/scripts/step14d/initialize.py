"""Sample two color/geometry snapshots exclusively from registered visual baselines."""

import numpy as np
import torch
from .common import W, OUT, METHODS, read, sha, write, digest, require
from .lock import schedule_meta
from .registration import assemble, reprojection
from .train import GaussianModel, config
from step14a.metrics import checked


def artifact(path):
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def reproj(c2w, K, reg, factors):
    m = reg["matches"]
    d = reg["depths"] * factors[m[:, :2].astype(int) // 15]
    e, valid = reprojection(c2w, K, m, d)
    return dict(
        matches=len(m),
        median_px=float(np.median(e[valid])),
        p90_px=float(np.percentile(e[valid], 90)),
        positive=float(valid.mean()),
        within5=float(((e <= 5) & valid).mean()),
        covered=int(len(np.unique(m[:, :2][valid & (e <= 5)]))),
    )


def project(K, depth, pose, idx, y, x):
    pixels = np.stack([x + 0.5, y + 0.5, np.ones(len(idx))], -1)
    z = depth[idx, y, x]
    xyz = np.linalg.solve(K[idx], pixels[:, :, None])[:, :, 0] * z[:, None]
    return (pose[idx, :3, :3] @ xyz[..., None])[..., 0] + pose[idx, :3, 3]


def build():
    require(not (W / "scene.npz").exists(), "Already initialized")
    assert sha(W / "vision.npz") == read(OUT / "input_manifest.json")["sha256"]
    v = dict(np.load(W / "vision.npz"))
    reg = dict(np.load(W / "registration.npz"))
    streams = schedule_meta()
    schedule = np.random.default_rng(streams["images"]).integers(0, 210, size=3000)
    assert digest(schedule) == streams["sha256"]
    K = v["K"].reshape(-1, 3, 3)
    rgb = v["rgb"].reshape(-1, 120, 160, 3)
    poses = {}
    audit = {}
    snapshots = {}
    samples = {}
    for group in "AB":
        anchors = reg["anchors_" + group]
        scale = reg["scale_" + group]
        assert (
            np.all(scale > 0)
            and np.allclose(anchors[0], np.eye(4))
            and abs(scale[0] - 1) < 1e-7
        )
        if group == "B":
            np.testing.assert_allclose(scale, 1, atol=1e-7)
        factors = scale if group == "A" else scale * v["r_scale"]
        for key in METHODS:
            if key[0] != group:
                continue
            c = assemble(v[key].astype(float), anchors, scale)
            for trajectory in c:
                checked(trajectory)
            poses[key] = c.reshape(210, 4, 4)
            audit[key] = dict(
                reprojection=reproj(c, K, reg, factors),
                c2w_sha256=digest(poses[key]),
                centers_span=np.ptp(c[:, :, :3, 3].reshape(-1, 3), axis=0).tolist(),
            )
        d = (v["depth"] * factors[:, None, None, None]).reshape(-1, 120, 160)
        idx, y, x = np.mgrid[0:210, 2:120:5, 2:160:5].reshape(3, -1)
        z = d[idx, y, x]
        ok = np.isfinite(z) & (z > 0.05) & (z < 30)
        take = np.random.default_rng(streams["gaussians"]).choice(
            np.flatnonzero(ok), 24000, replace=False
        )
        idx, y, x = idx[take], y[take], x[take]
        xyz = project(K, d, poses[group + "0"], idx, y, x)
        color = rgb[idx, y, x] / 255.0
        std = np.repeat((1.3 * d[idx, y, x] / K[idx, 0, 0])[:, None], 3, axis=1)
        assert len(np.unique(idx)) == 210 and np.all(np.isfinite(xyz))
        g = GaussianModel(
            *(torch.tensor(a, dtype=torch.float32) for a in (xyz, color, std))
        )
        path = W / f"{group}_gaussians.pt"
        with path.open("xb") as f:
            torch.save(g.state_dict(), f)
        for name, arr in [
            ("xyz", xyz),
            ("scale", std),
            ("rgb", color),
            ("sample", np.stack([idx, y, x], 1)),
            ("factors", factors),
        ]:
            samples[group + "_" + name] = arr
        snapshots[group] = dict(
            **artifact(path),
            source=group + "0",
            count=len(xyz),
            depth_range=[d.min(), d.max()],
            depth_scale=factors.tolist(),
            camera_extra_scale=scale.tolist(),
            stride_valid=float(ok.mean()),
            scale_range=[std.min(), std.max()],
            log_scale_clipped=float(
                (abs(np.log(std) - np.log(std).clip(-8, -1)) > 0).mean()
            ),
            camera_coverage=len(set(idx)),
            sample_sha=digest(take),
            parameters={k: digest(v.numpy()) for k, v in g.state_dict().items()},
        )
    np.savez(
        W / "scene.npz",
        rgb=rgb,
        K=K,
        schedule=schedule,
        **poses,
        ids=v["ids"].flatten(),
    )
    np.savez(W / "cloud.npz", **samples)
    write(
        OUT / "initial_gaussians_manifest.json",
        dict(
            snapshots=snapshots,
            scene=artifact(W / "scene.npz"),
            cloud=artifact(W / "cloud.npz"),
            registration=artifact(W / "registration.npz"),
            schedule=streams,
            trainer=config(),
            initial=audit,
        ),
    )
    print(snapshots)


if __name__ == "__main__":
    build()
