"""Post-freeze analysis of the deployed encoders, without any model selection.

Run python -m step14c.latent after step14c.evaluate seals all predictions.
The encoders are evaluated on R0 and on the corresponding frozen output,
in double precision. Only Jacobian probes differentiate the frozen encoder.
Each non-anchor frame is paired with its predecessor. Correlations describe
the observed trajectories, not independent samples or tests of significance.
"""

from itertools import product

import numpy as np
import pandas as pd
import torch

from src.cameras.se3 import inverse, se3_exp
from step14a.metrics import errors
from step14a.train import equivariance
from .fit import reload
from .run import ARMS, OUT, b, read, write

STAGES = ("input", "corrected")
RESIDUALS = ("residual", "context", "gt_reference")
ERRORS = ("translation_mm", "rotation_deg", "motion_mm", "motion_deg")


def derivatives(prior, q):
    """16x6 block at each camera. Locally perturb the pose, holding chart fixed."""

    def enc(dx):
        return prior(q @ se3_exp(dx))

    eye = torch.eye(6, dtype=q.dtype, device=q.device)
    eps = 1e-5
    j = torch.stack(
        [
            torch.autograd.functional.jvp(enc, torch.zeros_like(axis), axis)[1]
            for axis in eye
        ],
        -1,
    )
    with torch.no_grad():
        fd = torch.stack(
            [(enc(eps * axis) - enc(-eps * axis)) / (2 * eps) for axis in eye], -1
        )
        delta = (j - fd).abs().amax((-1, -2))
        sv = torch.linalg.svdvals(j)
        rank = (sv > sv[:, :1] * 1e-6).sum(1)
        if not torch.isfinite(j).all() or delta.max() >= 1e-6:
            raise ValueError("Invalid encoder Jacobian")
        # Average column norm in the RMS sense. Translation and rotation
        # labels express changes per metre and radian, respectively.
        t = j[:, :, :3].square().sum(1).mean(1).sqrt()
        r = j[:, :, 3:].square().sum(1).mean(1).sqrt()
        return dict(
            rank=rank,
            fd_max_abs=delta,
            per_m=t,
            per_rad=r,
            at_50mm=t * 0.05,
            at_5deg=r * np.deg2rad(5),
            **{f"sv{k+1}": sv[:, k] for k in range(6)},
        )


@torch.no_grad()
def transport(model, q, z, ref):
    """Same transport as the deployed head and the k=1 latent supervision."""

    def predict(a, b, v):
        return model._predict(a, b, v, model._body(inverse(a) @ b))

    def incoming(poses):
        pred = predict(poses[:, :-1], poses[:, 1:], z[:, :-1])
        return (pred - z[:, 1:]).norm(dim=-1)

    zj = z[:, model.links]
    residual = (
        predict(q[:, :, None], q[:, model.links], z[:, :, None].expand_as(zj)) - zj
    )
    sq = residual.square().sum(-1).masked_fill(~model.valid[None], 0.0)
    context = (sq.sum(-1) / model.valid.sum(-1)).sqrt()
    incoming_norm = incoming(q)
    # The second slot is +1 for each frame except the last.
    torch.testing.assert_close(sq[:, :-1, 1].sqrt(), incoming_norm)
    return dict(
        residual=incoming_norm.numpy(),
        context=context[:, 1:].numpy(),
        gt_reference=incoming(ref).numpy(),
    )


def analyze(model, poses, gt, names, meta):
    """Return split statistics, channel distributions, per-frame geometry and errors."""
    x = torch.from_numpy(poses).double()
    q = model.chart(x)
    z = model.prior(q)
    nf = len(names) * 15
    if z.shape != (len(names), 15, 16) or not torch.isfinite(z).all():
        raise ValueError("Invalid latent output")
    mat = z.reshape(nf, 16)
    spectrum = torch.linalg.svdvals(mat - mat.mean(0)).square() / nf
    probs = spectrum / spectrum.sum().clamp_min(1e-30)
    effective = float(torch.exp(-(probs * probs.clamp_min(1e-30).log()).sum()))
    dims = pd.DataFrame(
        {
            **meta,
            "channel": np.arange(16),
            "mean": mat.mean(0).numpy(),
            "variance": mat.var(0, unbiased=False).numpy(),
            **{
                f"p{k:02d}": torch.quantile(mat, k / 100, dim=0).numpy()
                for k in (0, 5, 25, 50, 75, 95, 100)
            },
        }
    )
    jac = pd.DataFrame(
        {
            **meta,
            "trajectory": np.repeat(names, 15),
            "frame": np.tile(np.arange(15), len(names)),
            **derivatives(model.prior, q.reshape(nf, 4, 4)),
        }
    )
    summary = dict(
        **meta,
        frames=nf,
        latent_dim=16,
        latent_rms=float(spectrum.sum().sqrt()),
        effective_rank=effective,
        noncollapsed=bool(spectrum.sum() >= 1e-4 and effective > 1.05),
        min_rank=jac["rank"].min(),
        max_fd_abs=jac.fd_max_abs.max(),
        min_singular=jac.sv6.min(),
        max_singular=jac.sv1.max(),
        median_per_m=jac.per_m.median(),
        median_per_rad=jac.per_rad.median(),
        median_at_50mm=jac.at_50mm.median(),
        median_at_5deg=jac.at_5deg.median(),
    )
    if model.method != "B1":
        # Consecutive left actions between triplets of poses.
        g = q[:, 1:] @ inverse(q[:, :-1])
        matrix = model.prior.motion_matrix
        diff = matrix(g[:, 1:] @ g[:, :-1]) - matrix(g[:, 1:]) @ matrix(g[:, :-1])
        summary["composition_max"] = float(diff.abs().max())
        assert summary["composition_max"] < 1e-8
    # Correction equivariance on both diagnostic inputs, without retaining
    # any of these transformed outputs for scoring.
    eq = equivariance(model, x)
    assert eq["passed"]
    summary.update({f"equivariance_{k}": v for k, v in eq.items()})
    ref = model.chart(torch.from_numpy(gt).double())
    signals = transport(model, q, z, ref)
    for key, val in signals.items():
        summary[key + "_rms"] = np.sqrt(np.mean(val**2))

    def local(t):
        return np.linalg.inv(t[:, :-1]) @ t[:, 1:]

    t, r = errors(gt[:, 1:], poses[:, 1:])
    dt, dr = errors(local(gt), local(poses))
    signals.update(
        translation_mm=1000 * t, rotation_deg=r, motion_mm=1000 * dt, motion_deg=dr
    )
    return summary, dims, jac, signals


def correlations(frames):
    """Pearson and rank coefficients, with a trajectory-centered check."""
    columns = list(RESIDUALS) + list(ERRORS)
    for mode in ["input", "corrected", "gain"]:
        data = frames[[f"{k}_{mode}" for k in columns]].copy()
        data.columns = columns
        for name, rows in [
            ("ALL", data),
            ("within", data),
            *data.groupby(frames.trajectory),
        ]:
            rank = rows.rank()
            if name == "within":
                rows = rows - rows.groupby(frames.trajectory).transform("mean")
                rank = rank - rank.groupby(frames.trajectory).transform("mean")
            pearson = rows.corr()
            spearman = rank.corr()
            for signal, error in product(RESIDUALS, ERRORS):
                counts = {}
                if mode == "gain" and name != "within":
                    r_down, e_down = rows[signal] > 0, rows[error] > 0
                    counts = dict(
                        residual_decreased=int(r_down.sum()),
                        error_decreased=int(e_down.sum()),
                        both_decreased=int((r_down & e_down).sum()),
                    )
                yield dict(
                    method=frames.method.iat[0],
                    split=frames.split.iat[0],
                    trajectory=name,
                    n=len(rows),
                    stage=mode,
                    signal=signal,
                    error=error,
                    pearson=pearson.loc[signal, error],
                    spearman=spearman.loc[signal, error],
                    **counts,
                )


def main():
    from .evaluate import frozen_arrays, labels

    arrays = frozen_arrays()
    pilot = read(OUT / "pilot_metrics.json")
    if set(pilot) != set(ARMS) or not all(
        i["passed"] and i["steps"] == 1000 for i in pilot.values()
    ):
        raise ValueError("Incomplete Pilot")
    d1 = b.data()[2]
    stats, channels, jacobians, frames, corr = [], [], [], [], []
    for split in ["TRAIN", "VAL"]:
        truth = labels(arrays, split)
        names = sorted(truth)

        def stack(source):
            assert set(source) == set(names)
            return np.stack([source[k] for k in names]).astype("float64")

        gt = stack(truth)
        for method, info in pilot.items():
            if method[2] not in "MD":
                continue
            m = reload(info, d1).cpu().double()
            assert not m.training and not any(p.requires_grad for p in m.parameters())
            f = pd.DataFrame(
                dict(
                    method=method,
                    split=split,
                    trajectory=np.repeat(names, 14),
                    frame=np.tile(np.arange(1, 15), len(names)),
                )
            )
            for stage, key in zip(STAGES, ["R0", method]):
                poses = stack(arrays[f"{split}_{key}"])
                meta = dict(split=split, method=method, stage=stage)
                s, c, j, signals = analyze(m, poses, gt, names, meta)
                stats.append(s)
                channels.append(c)
                jacobians.append(j)
                for k, v in signals.items():
                    f[f"{k}_{stage}"] = v.ravel()
            for k in (*RESIDUALS, *ERRORS):
                f[k + "_gain"] = f[k + "_input"] - f[k + "_corrected"]
            frames.append(f)
            corr.extend(correlations(f))
    for name, table in [
        ("statistics", pd.DataFrame(stats)),
        ("channels", pd.concat(channels)),
        ("jacobian", pd.concat(jacobians)),
        ("frames", pd.concat(frames)),
        ("error_correlation", pd.DataFrame(corr)),
    ]:
        table.to_csv(OUT / f"latent_{name}.csv", index=False, float_format="%.11g")
    write(
        OUT / "latent_protocol.json",
        dict(
            scope="All 15 frozen M and D variants. Same trained encoder evaluated at R0 input and corresponding output. CPU float64. No G or ScaleOnly encoder.",
            frame="First-camera frame, zero-based indices. All 15 frames for distributions and Jacobians. Correlations use 14 non-anchor destinations per trajectory.",
            rank="Effective rank = exp(entropy of normalized centered covariance eigenvalues). Historical noncollapse check uses centered RMS >= .01 and effective rank > 1.05. Per-channel population variance.",
            derivatives="16x6 derivative of E(Q Exp(dx)) at dx=0, chart fixed. Right-local metres and radians. FD central step 1e-5. Rank cutoff 1e-6 times maximum singular value. Sensitivity per block is RMS of three column norms. at_50mm and at_5deg are local linear estimates.",
            residual="Euclidean latent transport error from predecessor to current frame (k=1), using that stage's own poses as motion input, before any head feature masking.",
            context="RMS of unmasked outgoing residual norms over all valid forward/backward head slots at the same frame, with that stage's own poses.",
            gt_reference="Separate post hoc k=1 latent transport with GT relative motion and predicted embeddings, as in latent supervision. Not observable at inference. Association with motion error can be mechanical.",
            errors="Pointwise position (mm), orientation (degrees), predecessor-to-current RPE (mm, degrees). Gain = input minus corrected for every signal and error.",
            correlation="ALL pools non-anchor frames. within demeans each trajectory's values or pooled ranks before correlation. Separate per-path rows also supplied. Counts in gain rows use strict decreases before centering. Frames are dependent. Coefficients are descriptive, not causal. No cross-encoder comparability of absolute residual scales assumed.",
            dimensions="The current representation conjugates four copies of the 4D homogeneous action by a learned orthogonal basis. Testing fewer or more copies would require redefining the gauge, encoder, decoder, correction input and training the corresponding priors. Full local Jacobian rank does not identify an optimal latent dimension.",
            composition="Max matrix error of consecutive pairs of left actions for D. Equivariance uses eight global rigid transforms per trajectory. Evaluation of corrected poses a second time is diagnostic only and does not enter the score.",
        ),
    )


if __name__ == "__main__":
    main()
