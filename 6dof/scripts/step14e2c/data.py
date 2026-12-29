"""TRAIN-only input preparation and fold-local supervision. No image reader."""

import time
import torch
from src.cameras.se3 import se3_log, se3_exp, inverse
from step14e1.sim3 import fit
from .plan import *


def visual(K, depth, dc=None, pc=None):
    """Eight deployable numbers. No held-out correspondences or reference inputs."""
    n = len(K)
    f = K[:, [0, 1], [0, 1]].reshape(-1, 15, 2)
    change = np.log(f / np.median(f, axis=1, keepdims=True)).reshape(n, 2)
    m = np.median(depth, axis=(1, 2))
    if dc is None:
        conf = np.zeros((n, 3))
    else:
        conf = np.stack(
            [np.log(dc.mean((1, 2))), np.log(pc.mean((1, 2))), np.ones(n)], -1
        )
    return np.c_[change, np.log(f.reshape(n, 2) / 100), np.log(m / 2), conf]


def relative(p):
    x = np.linalg.inv(p[:, :1]) @ p
    x[:, 0] = np.eye(4)
    return x


def radius(x):
    return np.sqrt(np.square(x[..., :3, 3]).sum(-1).mean(-1))


def get_data():
    p = W / "data.npz"
    assert sha(p) == read(R / "data.json")["file"]["sha256"]
    with np.load(p) as z:
        return {k: z[k] for k in ["pose", "gt", "ids", "tracks", "visual"]}


def supervision(data, phase, fold, dimensionless=False):
    lab = folds(phase)
    train = np.arange(14) if fold < 0 else np.flatnonzero(lab != fold)
    test = np.arange(14) if fold < 0 else np.flatnonzero(lab == fold)
    if fold >= 0:
        assert not set(train) & set(test)
    gt = data["gt"].reshape(14, 15, 4, 4)[train]
    x = data["pose"][0].reshape(14, 15, 4, 4)[train]
    y = relative(gt)
    mapping = None
    if dimensionless:
        y[:, :, :3, 3] /= radius(y)[:, None, None]
    else:
        m = fit(x[:, :, :3, 3].reshape(-1, 3), gt[:, :, :3, 3].reshape(-1, 3))
        y[:, :, :3, 3] /= m.scale
        mapping = m.as_dict()
        formed = relative(m.inverse().poses(gt))
        np.testing.assert_allclose(formed, y, atol=1e-10)
    return train, test, y, mapping


def prepare():
    a = read(R / "history.json")
    for p in [
        H / "E5a.npz",
        H / "E2.npz",
        D / "vision.npz",
        H / "Oracle.npz",
        H / "vggt_high160.npz",
        H / "vggt_low.npz",
    ]:
        assert sha(p) == a["files"][str(p)]
    ids = train_ids()
    tracks = np.repeat(sorted(split()["split"]["train"]), 15)
    assert len(np.unique(ids)) == 210
    pose = []
    depth = []
    ks = []
    reliability = []
    timing = []
    for key, cache in [("E5a", "high160"), ("E2", "low")]:
        with np.load(H / (key + ".npz")) as z, np.load(
            H / ("vggt_" + cache + ".npz")
        ) as raw:
            np.testing.assert_array_equal(ids, z["ids"])
            np.testing.assert_array_equal(ids, raw["ids"])
            c, d, k = z["c2w"], z["depth"], z["K"]
            origin = raw["c2w"]
            base = np.linalg.inv(origin[0]) @ origin
            factor = 2 / np.median(raw["depth"][raw["depth"] > 0])
            base[:, :3, 3] *= factor
            np.testing.assert_array_equal(c, base)
            np.testing.assert_array_equal(d, raw["depth"] * factor)
            np.testing.assert_array_equal(k, raw["K"])
            dc, pc = raw["depth_conf"], raw["world_points_conf"]
        pose.append(c)
        depth.append(d)
        ks.append(k)
        tick = time.perf_counter()
        reliability.append(visual(k, d, dc, pc))
        timing.append(time.perf_counter() - tick)
    with np.load(D / "vision.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"].ravel())
        np.testing.assert_array_equal(tracks[::15], z["names"])
        c = relative(z["native"])
        d = z["depth"]
        k = z["K"].reshape(210, 3, 3)
        assert np.all(d > 0)
        factor = 2 / np.median(d, axis=(1, 2, 3))
        c[:, :, :3, 3] *= factor[:, None, None]
        c = (pose[0][::15, None] @ c).reshape(-1, 4, 4)
        d = (d * factor[:, None, None, None]).reshape(210, 120, 160)
        pose.append(c)
        depth.append(d)
        ks.append(k)
        tick = time.perf_counter()
        reliability.append(visual(k, d))
        timing.append(time.perf_counter() - tick)
    with np.load(H / "Oracle.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        gt = z["c2w"]
    data = dict(
        pose=np.stack(pose),
        depth=np.stack(depth),
        K=np.stack(ks),
        ids=ids,
        tracks=tracks,
        gt=gt,
        visual=np.stack(reliability),
    )
    for ar in [*pose, gt]:
        assert np.isfinite(ar).all()
        np.testing.assert_allclose(np.linalg.det(ar[:, :3, :3]), 1, atol=1.0e-5)
        x = relative(ar.reshape(14, 15, 4, 4))
        np.testing.assert_allclose(
            (ar[::15, None] @ x).reshape(ar.shape), ar, atol=1.0e-10
        )
    assert digest(pose[0][:, :3, 3]) == a["shared_centres"]
    records = []
    labels = []
    worst = 0.0
    for phase in ["pilot", "oof", "full"]:
        for fold in np.unique(folds(phase)):
            tr, te, y, m = supervision(data, phase, fold)
            if fold >= 0:
                probe = gt.copy().reshape(14, 15, 4, 4)
                probe[te] = np.nan
                tr2, te2, y2, m2 = supervision(dict(data, gt=probe), phase, fold)
                np.testing.assert_array_equal(y, y2)
                assert m == m2
            records.append(
                dict(
                    phase=phase,
                    fold=int(fold),
                    training=tr.tolist(),
                    test=te.tolist(),
                    mapping=m,
                    targets=digest(y),
                    scale_free=digest(supervision(data, phase, fold, True)[2]),
                )
            )
            for idx, domain in enumerate(DOMAINS):
                x = relative(pose[idx].reshape(14, 15, 4, 4)[tr])
                a0, b = torch.from_numpy(x), torch.from_numpy(y)
                delta = se3_log(torch.linalg.inv(a0) @ b)
                err = (a0 @ se3_exp(delta) - b).abs().max().item()
                worst = max(worst, err)
                assert err < 5e-6
                for f, id_ in enumerate(tr):
                    for j, row in enumerate(delta[f]):
                        n = id_ * 15 + j
                        labels.append(
                            dict(
                                phase=phase,
                                fold=fold,
                                domain=domain,
                                trajectory=tracks[n],
                                frame=ids[n],
                                rho_norm=row[:3].norm().item(),
                                phi_deg=row[3:].norm().rad2deg().item(),
                                max_phi_axis_deg=row[3:].abs().max().rad2deg().item(),
                            )
                        )
    p = W / "data.npz"
    with p.open("xb") as f:
        np.savez(f, **data)
    table("targets.csv", labels)
    write(R / "folds.json", records)
    write(
        R / "data.json",
        dict(
            file=artifact(p),
            folds=sha(R / "folds.json"),
            plan=sha(R / "plan.json"),
            right_log_exp_max=worst,
            features="log fx/fy relative to track median (2), log focal/100 (2), log median depth/2, log mean depth and point confidence, availability bit. Missing confidence in local cache encoded as zeros.",
            feature_seconds=dict(zip(DOMAINS, timing)),
            domain_order=DOMAINS,
            local_depth_factors=factor.tolist(),
            held_gt_nan_invariance=True,
            anchor="high predicted first cameras for each local prediction",
            domains="All numerical scales from predicted depth only. Labels from one training-fold fit of the high volume. No per-track GT fitting.",
        ),
    )
    print("Supervision round trip", worst, "folds", len(records))


if __name__ == "__main__":
    prepare()
