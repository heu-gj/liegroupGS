"""Run only on visual inputs and immutable U deployments. No reference reader."""

import time
import torch
from scipy.spatial.transform import Rotation
from step14cu.inference import load_pose_corrector
from step14a.metrics import checked, errors
from .common import *


def scale(x, s):
    y = x.copy()
    y[..., :3, 3] *= s
    return y


def local(x):
    p = np.linalg.inv(x[:, :1]) @ x
    p[:, 0] = np.eye(4)
    return p


def radius(p):
    return np.sqrt(
        np.mean(np.sum((p[:, :, :3, 3] - p[:, :1, :3, 3]) ** 2, axis=-1), axis=1)
    )


def assemble(x, y, s, c):
    if c == 3:
        assert np.min(radius(y)) > 1e-8
        y = scale(y, (radius(x) / radius(x[:, :1] @ y))[:, None, None])
    out = scale(x[:, :1] @ y, s)
    assert np.array_equal(out[:, 0], scale(x, s)[:, 0])
    return out


def dist(label, p):
    q = local(p)
    rel = np.linalg.inv(q[:, :-1]) @ q[:, 1:]
    t = rel[..., :3, 3]
    size = np.linalg.norm(t, axis=-1)
    unit = t / np.maximum(size[..., None], 1e-12)
    angles = np.degrees(
        Rotation.from_matrix(rel[..., :3, :3].reshape(-1, 3, 3)).magnitude()
    )
    for name, x in [
        ("world_center_norm", np.linalg.norm(p[..., :3, 3], axis=-1)),
        ("local_center_norm", np.linalg.norm(q[..., :3, 3], axis=-1)),
        ("radius_rms", radius(p)),
        ("step_norm", size),
        ("step_deg", angles),
        ("direction_x", unit[..., 0]),
        ("direction_y", unit[..., 1]),
        ("direction_z", unit[..., 2]),
    ]:
        yield dict(
            input=label,
            feature=name,
            n=x.size,
            mean=x.mean(),
            std=x.std(),
            **dict(
                zip(
                    ["min", "q05", "median", "q95", "max"],
                    np.percentile(x, [0, 5, 50, 95, 100]),
                )
            ),
        )


def data():
    info = read(R / "inputs.json")
    for key in ["E5a.npz", "vggt_high160.npz"]:
        assert sha(H / key) == info["files"][key]
    ids = train_ids()
    seq = split()["split"]["train"]
    names = sorted(seq)
    index = {int(i): k for k, i in enumerate(ids)}
    order = np.array([[index[i] for i in seq[n]] for n in names])
    assert order.shape == (14, 15) and len(set(order.ravel())) == 210
    with np.load(H / "vggt_high160.npz") as v, np.load(H / "E5a.npz") as b:
        np.testing.assert_array_equal(v["ids"], ids)
        np.testing.assert_array_equal(b["ids"], ids)
        p = v["c2w"]
        assert (
            digest(p) == info["raw_c2w_sha256"]
            and digest(b["rgb"]) == info["train_rgb_sha256"]
        )
        g = (np.linalg.inv(p[0]) @ p)[order]
        s = info["scale"]
        np.testing.assert_array_equal(scale(g, s), b["c2w"][order])
    assert sha(D / "vision.npz") == read(DR / "input_manifest.json")["sha256"]
    with np.load(D / "vision.npz") as old:
        np.testing.assert_array_equal(old["ids"], ids[order])
        np.testing.assert_array_equal(old["names"], names)
        history = old["native"]
    return g, s, history, order, names


def latency(f, x):
    for _ in range(3):
        f(x, frame="first")
    samples = []
    for _ in range(9):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f(x, frame="first")
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - t))
    return dict(
        ms=float(np.median(samples)),
        min_ms=min(samples),
        max_ms=max(samples),
        repeats=9,
    )


def numerical(p):
    for track in p:
        checked(track)
    r = p[..., :3, :3]
    return dict(
        orthogonal_max=float(abs(r.swapaxes(-1, -2) @ r - np.eye(3)).max()),
        det_max=float(abs(np.linalg.det(r) - 1).max()),
    )


@torch.no_grad()
def run():
    require(not (R / "pose_seal.json").exists(), "Sealed")
    assert "A100" in torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    g, s, h, order, names = data()
    norm = scale(g, s)
    rows = []
    for label, x in [
        ("historical_15", h),
        ("global_raw_C1", g),
        ("normalised_C2", norm),
    ]:
        rows.extend(dist(label, x))
    table("input_distributions.csv", rows)
    print([q for q in rows if q["feature"] == "radius_rms"], flush=True)
    identity = assemble(g, local(g), s, 1)
    err = float(np.max(abs(identity - norm)))
    assert err < 1e-12
    v = np.eye(4)
    v[:3, :3] = Rotation.from_rotvec([0.31, -0.58, 0.44]).as_matrix()
    v[:3, 3] = [0.81, -1.73, 0.68]
    coords = scale(v, 1 / s)
    history = read(CU / "frozen_prediction_manifest.json")
    meta = read(R / "weights.json")
    arrays = {"R0": norm}
    records = []
    checks = {"R0": numerical(norm)}
    costs = {}
    for i, name in enumerate(MODELS, 1):
        cfg = meta["models"][name]
        corr = load_pose_corrector(cfg["checkpoint"], dict(cfg, device="cuda"))
        model = corr._model
        assert not model.training and not any(
            p.requires_grad for p in model.parameters()
        )
        np.testing.assert_allclose(float(model.prior.normalizer.scale), meta["scale"])
        np.testing.assert_allclose(
            model.prior.normalizer.center.cpu().numpy(), meta["center"]
        )
        key = "TRAIN_" + name + ".npz"
        p = Path(history["directory"]) / key
        assert sha(p) == history["files"][key]
        with np.load(p) as old:
            np.testing.assert_array_equal(
                corr.refine_poses(h, frame="first"), np.stack([old[n] for n in names])
            )
        costs[name] = dict(
            whole=latency(corr.refine_poses, g),
            single=latency(corr.refine_poses, g[:1]),
            historical_prediction_sha=sha(p),
            exact_replay=True,
        )
        for c in (1, 2, 3):
            tag = f"C{c}-R{i}"
            x, b = (norm, 1.0) if c == 2 else (g, s)
            y = corr.refine_poses(x, frame="first")
            inp = torch.tensor(local(x), device="cuda", dtype=torch.float32)
            raw, delta = model(inp)
            np.testing.assert_array_equal(raw.cpu().numpy(), y)
            assert not delta.requires_grad and torch.isfinite(delta).all()
            twist = delta.cpu().numpy()
            assert np.max(abs(np.degrees(twist[..., 3:]))) <= 20.0001
            pred = assemble(x, y, b, c)
            test = v if c == 2 else coords
            z = test @ x
            replay = assemble(z, corr.refine_poses(z, frame="first"), b, c)
            eq = float(np.max(abs(replay - v @ pred)))
            assert eq < 1e-5
            np.testing.assert_array_equal(pred[:, 0], norm[:, 0])
            if c == 3:
                np.testing.assert_allclose(radius(pred), radius(norm), rtol=1.0e-9)
            dt, dr = errors(norm, pred)
            checks[tag] = dict(
                **numerical(pred),
                equivariance_max=eq,
                input_sha=digest(x),
                anchors_unchanged=True,
                component_deg_max=float(abs(np.degrees(twist[..., 3:])).max()),
                translation_twist_norm_max=float(
                    np.linalg.norm(twist[..., :3], axis=-1).max()
                ),
                shift_max_scene_units=dt.max(),
                rotation_max_deg=dr.max(),
                radius_ratio_median=np.median(radius(pred) / radius(norm)),
            )
            for a, n in enumerate(names):
                for j, frame in enumerate(train_ids()[order[a]]):
                    records.append(
                        dict(
                            method=tag,
                            trajectory=n,
                            frame=frame,
                            input_radius=radius(x)[a],
                            returned_radius=radius(y)[a],
                            scene_before=radius(norm)[a],
                            scene_after=radius(pred)[a],
                            shift=dt[a, j],
                            rotation=dr[a, j],
                            **dict(
                                zip(
                                    [
                                        "rho_x",
                                        "rho_y",
                                        "rho_z",
                                        "phi_x_rad",
                                        "phi_y_rad",
                                        "phi_z_rad",
                                    ],
                                    twist[a, j],
                                )
                            ),
                        )
                    )
            arrays[tag] = pred
        assert all(p.grad is None for p in model.parameters())
    reverse = np.argsort(order.ravel())
    arrays = {k: arrays[k].reshape(210, 4, 4)[reverse] for k in ARMS}
    np.testing.assert_array_equal(arrays["R0"], np.load(H / "E5a.npz")["c2w"])
    table("transfer_frames.csv", records)
    write(
        R / "compatibility.json",
        dict(
            gpu=torch.cuda.get_device_name(),
            identity_max=err,
            checks=checks,
            costs=costs,
            timing="Median A100 direct API wall ms, CPU conversions, transfers and checks included. Three warm-ups. Shared server. No VGGT.",
            source="OpenCV C2W, anchors are retained, left action for latent motion and right-local pose update. All C1 outputs returned to visual units before applying s once.",
            convention="C2 uses already normalized numbers. C3 enforces per-track first-relative RMS radius equality with the visual input only. No physical calibration.",
        ),
    )
    target = W / "poses.npz"
    exclusive(target, ids=train_ids(), **arrays)
    write(
        R / "pose_seal.json",
        dict(
            poses=artifact(target),
            arrays={k: digest(p) for k, p in arrays.items()},
            ids=digest(train_ids()),
            protocol_sha=sha(R / "protocol.md"),
            frozen_before_gt=True,
        ),
    )
    pose_seal()


if __name__ == "__main__":
    run()
