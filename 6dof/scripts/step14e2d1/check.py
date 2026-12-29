"""Acceptance tests and empirical coverage for A, B and development. No C reference."""

import copy
from scipy.spatial.transform import Rotation
from .objective import *
from .model import apply, prior
from src.cameras.se3 import se3_exp
from step14a.metrics import errors


def quant(x):
    return dict(
        zip(
            ["min", "p10", "median", "p90", "p95", "max"],
            np.percentile(x, [0, 10, 50, 90, 95, 100]).tolist(),
        )
    )


def peak(x):
    return x.abs().max().item()


def geometry():
    inputs = read(R / "sources.json")
    checked(inputs["train"])
    index = list(csv.DictReader((R / "frame_manifest.csv").open()))
    assert sha(R / "frame_manifest.csv") == inputs["frames"]
    groups = []
    maps = {}
    stats = {}
    paths = {}
    common = []
    for name in ["A", "B", "Dev"]:
        rows = [r for r in index if r["dataset"] == name]
        p, g = data(name)
        assert all(
            digest(q) == row["c2w_sha256"] for q, row in zip(p, rows, strict=True)
        )
        with np.load(W / "train.npz") as z:
            np.testing.assert_array_equal(
                [int(r["frame"]) for r in rows], z[name + "_ids"]
            )
        with np.load(checked(inputs["sources"][name]["reference"])) as z:
            np.testing.assert_array_equal(g, z["c2w"])
        m = fit(p[:, :3, 3], g[:, :3, 3])
        maps[name] = m.as_dict()
        x, y, a = transform(p, g, m)
        rel = torch.linalg.inv(x) @ y
        label = se3_log(rel)
        recovered = x @ se3_exp(label)
        test = peak(recovered - y)
        np.testing.assert_allclose(recovered, y, atol=2e-6, rtol=0)
        # The same supervised delta in native visual coordinates.
        src = torch.tensor(p, dtype=torch.double).reshape(-1, 15, 4, 4)
        anchored = src[:, :1] @ torch.cat(
            [torch.cat([y[..., :3, :3], y[..., :3, 3:] * a], -1), y[..., 3:4, :]], -2
        )
        absolute = peak(apply(src, label, a) - anchored)
        assert absolute < 3e-6
        assert torch.equal(src, apply(src, torch.zeros_like(label), a))
        point, ang = errors(g, m.poses(p))
        gt = g.reshape(-1, 15, 4, 4)
        local = np.linalg.inv(gt[:, :1]) @ gt
        pos = local[..., :3, 3]
        v = np.diff(pos, axis=1)
        speed = np.linalg.norm(v, axis=-1)
        turn = (
            np.linalg.norm(
                Rotation.from_matrix(
                    (np.linalg.inv(local[:, :-1]) @ local[:, 1:])[..., :3, :3].reshape(
                        -1, 3, 3
                    )
                ).as_rotvec(),
                axis=1,
            ).reshape(-1, 14)
            * 180
            / np.pi
        )
        denom = speed[:, 1:] * speed[:, :-1]
        good = denom > 1e-10
        alpha = np.degrees(
            np.arccos(
                np.clip((v[:, 1:] * v[:, :-1]).sum(-1)[good] / denom[good], -1, 1)
            )
        )
        for i, t in enumerate(local):
            key = rows[i * 15]["track"]
            paths[key] = t
            groups.append(
                dict(
                    dataset=name,
                    track=key,
                    position_sha=digest(np.round(gt[i], 6)),
                    relative_sha=digest(np.round(t, 6)),
                    path_m=speed[i].sum(),
                    rot_deg=turn[i].sum(),
                    speed_mean_m=speed[i].mean(),
                    speed_sd_m=speed[i].std(),
                    initial_t_mm=1000
                    * np.sqrt(np.square(point[i * 15 : i * 15 + 15]).mean()),
                    initial_r_deg=np.sqrt(np.square(ang[i * 15 : i * 15 + 15]).mean()),
                )
            )
        stats[name] = dict(
            tracks=len(gt),
            frames=len(gt) * 15,
            input_rms=float(a),
            metres_per_input=float(m.scale),
            label_roundtrip=test,
            global_anchored_roundtrip=absolute,
            translation_mm=quant(point * 1000),
            rotation_deg=quant(ang),
            step_m=quant(speed),
            step_deg=quant(turn),
            velocity_change_m=quant(np.linalg.norm(np.diff(v, axis=1), axis=-1)),
            turn_deg=quant(alpha),
            defined_turns=len(alpha),
            rho=quant(label[..., :3].norm(dim=-1).numpy()),
            phi_deg=quant(label[..., 3:].norm(dim=-1).numpy() * 180 / np.pi),
        )
    for i, key in enumerate(paths):
        for other in list(paths)[:i]:
            dt, dr = errors(paths[key], paths[other])
            common.append(
                dict(
                    track=key,
                    other=other,
                    delta_rms_m=np.sqrt(np.mean(dt**2)),
                    delta_rms_deg=np.sqrt(np.mean(dr**2)),
                    same=bool(max(dt) < 1e-5 and max(dr) < 1e-3),
                    near=bool(
                        np.sqrt(np.mean(dt**2)) < 0.05 and np.sqrt(np.mean(dr**2)) < 2
                    ),
                )
            )
    assert not any(x["same"] and x["track"].startswith(("B", "Dev")) for x in common)
    table("coverage.csv", groups)
    table("overlap.csv", common)
    write(
        R / "data.json",
        dict(
            maps=maps,
            stats=stats,
            exact_repeat_pairs=sum(x["same"] for x in common),
            near_repeat_pairs=sum(x["near"] for x in common),
            sources=sha(R / "sources.json"),
            units="RMS visual radius from predicted centres only. Train and development targets in same units as the corresponding input. No observed C labels.",
            raw_order_checked=True,
        ),
    )
    return stats


def latent(net, x):
    z = net.encode(x).reshape(-1, 16)
    eig = torch.linalg.svdvals(z - z.mean(0)).square() / len(z)
    p = eig / eig.sum()
    rank = torch.exp(-torch.special.xlogy(p, p).sum())
    eye = torch.eye(6, dtype=x.dtype, device=x.device) * 1e-5
    jac = (
        net.encode(x.unsqueeze(-3) @ se3_exp(eye))
        - net.encode(x.unsqueeze(-3) @ se3_exp(-eye))
    ) / (2e-5)
    sv = torch.linalg.svdvals(jac)
    ranks = (sv > sv[..., :1] * 1e-6).sum(-1)
    z = net.encode(x[:, :-2])
    a = x[:, 1:-1] @ torch.linalg.inv(x[:, :-2])
    b = x[:, 2:] @ torch.linalg.inv(x[:, 1:-1])
    comp = peak(net.transport(b, net.transport(a, z)) - net.transport(b @ a, z))
    assert comp < 1e-4 and rank > 1 and eig.sum() > 0 and ranks.min() == 6
    return dict(
        variance=eig.sum().item(),
        axis_variance=net.encode(x).flatten(0, 1).var(0, unbiased=False).tolist(),
        effective_rank=rank.item(),
        full_rank_frames=int((ranks == 6).sum()),
        min_singular=sv.min().item(),
        composition_max=comp,
    )


def check():
    torch.backends.cuda.matmul.allow_tf32 = False
    assert sha(R / "protocol.md") == read(R / "plan.json")["protocol"]
    stats = geometry()
    # No injected data: these synthetic transformations are algebra tests only.
    ref = torch.tensor(
        [0.031, -0.052, 0.113, -0.32, 0.128, 0.21], dtype=torch.double, device="cuda"
    )
    base = se3_exp(ref.flip(0))
    u = base @ se3_exp(ref)
    known = peak(se3_log(torch.linalg.inv(base) @ u) - ref)
    eye = torch.eye(6, dtype=ref.dtype, device=ref.device) * 0.01
    sign = peak(se3_log(torch.linalg.inv(base) @ (base @ se3_exp(eye))) - eye)
    assert known < 1e-12 and sign < 1e-12
    # Identical original chart and conjugated left action.
    original = (
        prior(torch.load(checked(D1), map_location="cpu", weights_only=True)["model"])
        .double()
        .cuda()
    )
    q = build(True).double()
    x = torch.cat(
        [
            chart(torch.tensor(data(k)[0], device="cuda").reshape(-1, 15, 4, 4))[0]
            for k in ["A", "B"]
        ]
    )
    t = x.clone()
    t[..., :3, 3] += original.normalizer.center
    ze = peak(original.encode(t) - q.encode(x))
    g = t[:, 1:] @ torch.linalg.inv(t[:, :-1])
    h = x[:, 1:] @ torch.linalg.inv(x[:, :-1])
    action = peak(
        original.action(g, original.encode(t[:, :-1]))
        - q.transport(h, q.encode(x[:, :-1]))
    )
    assert max(ze, action) < 1e-5
    result = dict(
        roundtrip=stats,
        known_six=known,
        axis_sign=sign,
        d1_encode=ze,
        d1_action=action,
        structure=latent(q, x),
        models={},
    )
    streams = {}
    for method, (kind, split) in MODELS.items():
        net = build(kind == "DeepLie")
        streams[method] = digest(
            torch.cat([p.detach().flatten() for p in net.head.parameters()])
            .cpu()
            .numpy()
        )
        ft, loss = prepare(net, split)
        # Poses are transformed independently by domain prior to forming the batch.
        prepared = []
        for k in split:
            c = torch.as_tensor(data(k)[0], device="cuda", dtype=torch.float64).reshape(
                -1, 15, 4, 4
            )
            out, d = net(c)
            assert torch.equal(out, c) and peak(d) == 0
            prepared.append(net.features(chart(c)[0].float()))
        torch.testing.assert_close(ft, torch.cat(prepared), atol=2e-6, rtol=1e-6)
        opt = torch.optim.Adam(net.head.parameters(), lr=0.001)
        norms = []
        for epoch in range(2):
            opt.zero_grad(set_to_none=True)
            values = loss(net.residual(ft))
            assert torch.isfinite(values).all()
            values[0].backward()
            norms.append([p.grad.norm().item() for p in net.head.parameters()])
            assert np.isfinite(norms[-1]).all()
            if epoch == 0:
                opt.step()
        assert min(norms[1]) > 0
        with torch.no_grad():
            out, d = net(c)
            eq = peak(net(base @ c)[0] - base @ out)
            z = c.clone()
            z[..., :3, 3] *= 3.7
            revised = net(z)[0]
            revised[..., :3, 3] /= 3.7
            scale_error = peak(revised - out)
            assert eq < 1e-6 and scale_error < 1e-6
            assert torch.equal(out[:, 0], c[:, 0]) and torch.isfinite(out).all()
        result["models"][method] = dict(
            zero_identity=True,
            post_update_equivariance=eq,
            scale_invariance=scale_error,
            gradients=norms,
            trainable=sum(p.numel() for p in net.head.parameters()),
            frozen=sum(p.numel() for p in net.encoder.parameters()),
            features=list(ft.shape),
        )
    assert len(set(streams.values())) == 1
    result["same_init"] = streams
    result["data_sha"] = sha(R / "data.json")
    result["scripts"] = {
        name: sha(S / name)
        for name in ["model.py", "check.py", "objective.py", "common.py"]
    }
    result["test_isolation"] = isolation()
    write(R / "numerical.json", result)
    print(result["structure"], result["test_isolation"], flush=True)


def isolation():
    # Block all nontraining domains and reproduce unchanged A+B targets and features.
    import step14e2d1.objective as o

    loader = o.data

    def forbid(k):
        assert k in ("A", "B")
        return loader(k)

    model = build(True)
    ref, ob = prepare(model, "AB")
    try:
        o.data = forbid
        again, other = prepare(model, "AB")
        for i, j in [
            (ref, again),
            (ob.x, other.x),
            (ob.y, other.y),
            (ob.gt_inv, other.gt_inv),
        ]:
            assert torch.equal(i, j)
    finally:
        o.data = loader
    with np.load(W / "train.npz") as z:
        assert all(not k.startswith("C") for k in z.files)
    return dict(
        dev_and_test_disabled=True,
        identical_ab_targets=True,
        identical_ab_features=True,
    )


if __name__ == "__main__":
    check()
