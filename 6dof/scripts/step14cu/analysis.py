"""After sealing. Signed U/R gaps, paired MSE, overcorrection and change by trajectory."""

from .evaluate import METHODS, SPLITS, labels, frozen_arrays, FIELDS
from .run import OUT, RROOT, ARMS, read, sha, write, np, pd
from step14a.metrics import errors

T, R, S, MT, MR, MS = FIELDS


def frame_check():
    arrays = frozen_arrays()
    records = []
    for s in SPLITS:
        gt = labels(arrays, s)
        for n, g in gt.items():
            u = arrays[s + "_U0"][n]
            t0, r0 = errors(g[1:], u[1:])
            for a in ARMS:
                y = arrays[s + "_" + a][n]
                t, r = errors(g[1:], y[1:])
                dt, dr = errors(u[1:], y[1:])
                for j in range(14):
                    records.append(
                        dict(
                            split=s,
                            trajectory=n,
                            method=a,
                            frame=j + 1,
                            pre_mm=t0[j] * 1000,
                            pre_deg=r0[j],
                            post_mm=t[j] * 1000,
                            post_deg=r[j],
                            delta_mm=dt[j] * 1000,
                            delta_deg=dr[j],
                            worse_t=bool(t[j] > t0[j]),
                            worse_r=bool(r[j] > r0[j]),
                            larger_step_t=bool(dt[j] > t0[j]),
                            larger_step_r=bool(dr[j] > r0[j]),
                        )
                    )
    z = pd.DataFrame(records)
    z.to_csv(OUT / "frame_diagnostics.csv", index=False)
    z.groupby(["split", "method"]).agg(
        frames=("frame", "size"),
        worse_t=("worse_t", "sum"),
        worse_r=("worse_r", "sum"),
        update_larger_than_input_error_t=("larger_step_t", "sum"),
        update_larger_than_input_error_r=("larger_step_r", "sum"),
    ).to_csv(OUT / "overcorrection.csv")


def diagnostics():
    def combined(stem):
        grouped = []
        for p, idx in [(OUT, METHODS), (RROOT, ["R" + n[1:] for n in METHODS])]:
            t = pd.read_csv(p / (stem + ".csv"))
            grouped.append(t[t.method.isin(idx)])
        return pd.concat(grouped, ignore_index=True)

    pairs = pd.read_csv(OUT / "paired_comparison.csv")
    rows = []
    dec = (
        combined("scale_decomposition")
        .set_index(["split", "method", "trajectory"])
        .sort_index()
    )
    cols = [T, "removable_rms_mm", "residual_rms_mm"]
    for point in pairs[pairs.metric == T].itertuples():
        spl, a, b = point.split, point.candidate, point.reference
        delta = dec.loc[(spl, b), cols].pow(2) - dec.loc[(spl, a), cols].pow(2)
        for name, (all_, scale, rest) in zip(delta.index, delta.values):
            np.testing.assert_allclose(all_, scale + rest, atol=1e-6)
            rows.append(
                dict(
                    split=spl,
                    group=point.group,
                    candidate=a,
                    reference=b,
                    trajectory=name,
                    gain_mm2=all_,
                    scale_gain_mm2=scale,
                    residual_gain_mm2=rest,
                    scale_percent=100 * scale / all_ if abs(all_) > 1e-7 else None,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "paired_scale_mse.csv", index=False)
    r = combined("per_trajectory_metrics")
    gaps = []
    for s in SPLITS:
        pool = combined(s.lower() + "_pose_metrics").set_index("method")
        for name, g in [
            ("ALL", pool),
            *(
                (n, t.set_index("method"))
                for n, t in r[r.split == s].groupby("trajectory")
            ),
        ]:
            for u in ARMS:
                for metric in FIELDS:
                    base0 = (
                        g.at[u[:-1] + "0", metric] - g.at["R" + u[1:-1] + "0", metric]
                    )
                    raw = g.at["U0", metric] - g.at["R0", metric]
                    gap = g.at[u, metric] - g.at["R" + u[1:], metric]
                    gaps.append(
                        dict(
                            split=s,
                            trajectory=name,
                            method=u,
                            metric=metric,
                            u_error=g.at[u, metric],
                            r_error=g.at["R" + u[1:], metric],
                            u_minus_r=gap,
                            v0_gap=base0,
                            v0_gap_reduction=base0 - gap,
                            initial_gap=raw,
                            initial_gap_reduction=raw - gap,
                            D_over_M_U=(
                                g.at["U-M1-" + u[-2:], metric]
                                - g.at["U-D1-" + u[-2:], metric]
                                if u[2] == "D"
                                else None
                            ),
                            D_over_M_R=(
                                g.at["R-M1-" + u[-2:], metric]
                                - g.at["R-D1-" + u[-2:], metric]
                                if u[2] == "D"
                                else None
                            ),
                        )
                    )
    pd.DataFrame(gaps).to_csv(OUT / "input_gap.csv", index=False)
    val = r[r.split == "VAL"]
    stability = pd.read_csv(OUT / "trajectory_stability.csv")
    for key, d in stability.groupby("metric"):
        y = val.pivot(index="trajectory", columns="method", values=key)
        for n, e in d.groupby("omitted"):
            rms = y.drop(n).pow(2).mean() ** 0.5
            np.testing.assert_allclose(
                rms.loc[e.reference].values - rms.loc[e.candidate].values,
                e.gain,
                atol=1e-10,
            )
    assert len(stability) == len(pairs[pairs.split == "VAL"]) * 3
    for n in ARMS:
        x = pd.read_csv(OUT / f"{n}_smoke.csv")
        y = pd.read_csv(OUT / f"{n}_pilot.csv")
        assert x.equals(y.head(100)) and len(y) == 1000
    print("Paired stability rows", len(stability), "matched gaps", len(gaps))


if __name__ == "__main__":
    frame_check()
    diagnostics()
