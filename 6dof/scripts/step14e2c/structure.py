"""Numerical structure and deployable API audit of every fixed FULL checkpoint."""

import time
from .predict import *
from .network import chart, se3_exp, inverse
from .objective import assemble, compose_delta, divide, robust, so3_log
from .data import get_data


def latent(model, x):
    if model.cfg["kind"] == "G":
        return {}
    y = chart(x.double())

    def enc(u):
        return (
            model.encoder(
                torch.cat([u[..., :3, 3] / model.scale, u[..., :3, :3].flatten(-2)], -1)
            )
            @ model.basis.T
        )

    z = enc(y).reshape(-1, 16)
    p = z - z.mean(0)
    eig = torch.linalg.svdvals(p).square() / len(p)
    prob = eig / eig.sum()
    erank = torch.exp(-(prob * prob.clamp_min(1e-30).log()).sum())
    jac = []
    fd = []
    for ax in torch.eye(6, dtype=torch.double):

        def fun(d):
            return enc(y @ se3_exp(d))

        jac.append(torch.autograd.functional.jvp(fun, torch.zeros_like(ax), ax)[1])
        fd.append((fun(ax * 1e-5) - fun(-ax * 1e-5)) / 2e-5)
    jac = torch.stack(jac, -1)
    err = float((jac - torch.stack(fd, -1)).abs().max())
    sv = torch.linalg.svdvals(jac)
    ranks = (sv > sv[..., :1] * 1.0e-6).sum(-1)
    out = dict(
        variance=float(eig.sum()),
        effective_rank=float(erank),
        min_rank=int(ranks.min()),
        min_singular=float(sv.min()),
        fd_error=err,
        full_rank_frames=int((ranks == 6).sum()),
        noncollapsed=bool(eig.sum() > 1e-4 and erank > 1.05),
    )
    for j, v in enumerate(p.square().mean(0)):
        out[f"var{j}"] = float(v)
    if model.cfg["kind"] == "D":

        def action(g):
            top = torch.cat([g[..., :3, :3], g[..., :3, 3:] / model.scale], -1)
            h = torch.cat([top, g[..., 3:4, :]], -2)
            mat = torch.einsum(
                "ab,...ij->...aibj", torch.eye(4, dtype=g.dtype), h
            ).reshape(*h.shape[:-2], 16, 16)
            Q = model.basis
            return Q @ mat @ Q.T

        a, b, c = y[:, :, 0:13], y[:, :, 1:14], y[:, :, 2:15]
        g = b @ inverse(a)
        h = c @ inverse(b)
        out["composition"] = float((action(h @ g) - action(h) @ action(g)).abs().max())
    assert err < 1e-5
    return out


def time_call(model, x, v):
    for _ in range(3):
        refine(model, x, v)
    ts = []
    for _ in range(12):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        refine(model, x, v)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - tick) * 1.0e3)
    return float(np.median(ts))


def gradients(data, m):
    cfg = CONFIG[m]
    model, o, _ = assemble(data, "full", m, [-1])
    ck = checkpoint("full", m, 1000)
    model.load_state_dict(
        torch.load(ck["path"], map_location="cpu", weights_only=True)["state"]
    )
    delta, _ = model(model.prepare(o.x, o.vis))
    pred = compose_delta(o.x, delta)
    t = robust((pred[:, :, 1:, :3, 3] - o.y[:, :, 1:, :3, 3]) / o.units[0]).mean()
    r = robust(
        so3_log(o.y[:, :, 1:, :3, :3].transpose(-2, -1) @ pred[:, :, 1:, :3, :3])
        / o.units[1]
    ).mean()
    lags = o.components(delta)[2][0]
    pars = [p for p in model.parameters() if p.requires_grad]

    def grad(v):
        g = torch.autograd.grad(v, pars, retain_graph=True, allow_unused=True)
        return torch.cat(
            [(torch.zeros_like(p) if q is None else q).ravel() for q, p in zip(g, pars)]
        )

    keys = ["translation", "rotation"] + ["k" + str(k) for k in LAGS]
    gs = torch.stack([grad(v) for v in [t, r, *lags]])
    norms = gs.norm(dim=1)
    cosine = divide(gs) @ divide(gs).T
    for i, k in enumerate(keys):
        for j, h in enumerate(keys[:i]):
            yield dict(
                method=m,
                term1=h,
                term2=k,
                norm1=float(norms[j]),
                norm2=float(norms[i]),
                cosine=float(cosine[j, i]) if min(norms[j], norms[i]) > 1e-9 else None,
            )


def main():
    assert sha(W / "predictions.npz") == read(R / "prediction_seal.json")["sha256"]
    torch.backends.cuda.matmul.allow_tf32 = False
    x, v = raw()
    x = x[0]
    v = v[0]
    full = read(R / "weights_full.json")
    speed = []
    structure = []
    cost = read(R / "data.json")["feature_seconds"]["high"] * 1.0e3
    transform = se3_exp(
        torch.tensor([0.46, -0.3, 1.1, -0.65, 0.29, 0.85], dtype=torch.double)
    ).numpy()
    archive = {}
    for m in CONFIG:
        f = full[m]
        ck = checkpoint("full", m, 1000)
        model = load(ck["path"], ck["sha256"])
        ms15 = time_call(model, x[:1], v[:1])
        ms210 = time_call(model, x, v)
        info = model.counts()
        speed.append(
            dict(
                method=m,
                ms210=ms210,
                ms15=ms15,
                amortized_ms=ms210 / 210,
                extra_visual_ms=cost if model.cfg["gate"] == 3 else 0,
                train_s=f["train_s"],
                peak_mib=f["peak_mib"],
                **{key: info[key] for key in ["params", "trainable", "frozen"]},
            )
        )
        p, d, g = refine(model, x, v)
        q, r, h = refine(model, transform @ x, v)
        with np.load(W / "predictions.npz") as z:
            np.testing.assert_allclose(
                z["full_" + m + "_1000_high__pose"], p.reshape(210, 4, 4), atol=1.0e-7
            )
        fixed = float(np.max(abs(q - transform @ p)))
        gate = float(np.max(abs(g - h)))
        assert fixed < 1.0e-5 and gate < 1.0e-5
        rot = p[..., :3, :3]
        stats = latent(model.cpu().double(), torch.tensor(x)[None])
        structure.append(
            dict(
                method=m,
                equivariance=fixed,
                gate_equivariance=gate,
                twist_invariance=float(np.max(abs(r - d))),
                det_max=float(abs(np.linalg.det(rot) - 1).max()),
                orthogonal_max=float(abs(rot.swapaxes(-1, -2) @ rot - np.eye(3)).max()),
                **stats,
            )
        )
        archive[m] = dict(**ck, features=CONFIG[m], parameters=info, api_replay=True)
    table("efficiency.csv", speed)
    table("structure.csv", structure)
    data = get_data()
    table(
        "gradient_cosines.csv",
        [
            row
            for m in ["A3", "A4", "F2", "F3", "D3", "D4", "E1", "E2", "E3", "E5"]
            for row in gradients(data, m)
        ],
    )
    write(
        R / "exports.json",
        dict(
            models=archive,
            device=torch.cuda.get_device_name(),
            timing="End-to-end frozen API wall ms including transfers and checks, 3 warm-ups + 12 repeats, median. Single-frame time amortized over 210. Features timed on CPU once, excluding cache reads and VGGT.",
            basis="16x16 fixed D1 gauge stored as a buffer. No decoder. Encoder weight counts exclude buffers.",
            jacobian="Central differences and JVP for all 210 inputs, right tangents, relative singular threshold 1e-6. Gauge buffer originally FP32. Composition tested on all consecutive triples.",
            conflicts="Cosines between unweighted endpoint gradients on the training data only. Joint optimization does not imply a negative gradient cosine at all times.",
        ),
    )


if __name__ == "__main__":
    main()
