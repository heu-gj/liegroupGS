"""Step14C-U. Reuse Step14C encoder diagnostics on sealed U arrays."""

import numpy as np
import pandas as pd
from step14c.latent import STAGES, RESIDUALS, ERRORS, analyze, correlations
from .fit import reload
from .run import ARMS, OUT, b, read, write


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
            for stage, key in zip(STAGES, ["U0", method]):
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
            scope="All 12 frozen M and D variants. Same trained encoder evaluated at U0 input and corresponding output. CPU float64. G uses no encoder.",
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
