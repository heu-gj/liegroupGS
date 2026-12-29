"""Independent test figures. Consume the frozen score CSVs without refitting maps."""

from .plot_style import *
from .plot_training import footprint


def metric(unit):
    trans = unit == "mm"
    base, description, digits, index = (
        ("t_mm", "Translation", 2, "06") if trans else ("r_deg", "Rotation", 3, "07")
    )
    unit_name = "mm" if trans else "°"
    p = Page(
        260,
        f"{description} error on the 14 independent test paths",
        f"All quantities use {unit_name}. Diamonds mark RMSE. Horizontal lines span median to P95. Short ticks show P90.",
    )
    d = final()
    cols = [base + k for k in ("", "_median", "_p90", "_p95")]
    labels = ["RMSE", "Median", "P90", "P95"]
    p.text(12, 49, "Method", 7.3, SLATE, bold=True)
    p.text(114, 49, "Frame distribution", 7.3, SLATE, bold=True)
    ax = p.axis(114, 59, 179, 125)
    grid(ax, "x", 4)
    stripe(ax, 5)
    ax.set_xlim(*limits(d[cols].values, zero=True, pad=0.095))
    x = [355, 405, 452, 501]
    for j, q in enumerate(labels):
        p.text(x[j], 49, q, 7.4, SLATE, "right", True)
    for j, m in enumerate(MODELS):
        y = 59 + (j + 0.5) * 25
        p.text(12, y, m, 7.9, COLORS[m], bold=True)
        p.text(31, y, LABEL[m], 7.4, bold=(m == "R0"))
        q = d.loc[m, cols].astype(float)
        c = COLORS[m]
        ax.plot([q.iloc[1], q.iloc[3]], [j, j], lw=1.3, c=c, marker="|", ms=8, mew=1.05)
        ax.plot(q.iloc[2], j, marker="|", mew=1.3, ms=5, c=c)
        ax.plot(q.iloc[0], j, marker="D", mec="white", mew=0.55, ms=6.2, c=c)
        for l, f in enumerate(q):
            p.text(
                x[l], y, f"{f:.{digits}f}", 7.5, c if not l else DARK, "right", not l
            )
        if j < 4:
            p.line(12, y + 12.5, 107, y + 12.5)
            p.line(310, y + 12.5, 502, y + 12.5)
    p.line(12, 205, 502, 205)
    p.text(12, 218, "Change from VGGT", 7.4, bold=True)
    for j, m in enumerate(LEARNED):
        diff = d.loc[m, base] - d.loc["R0", base]
        p.text(
            121 + 97 * j, 218, f"{m}    {diff:+.{digits}f}", 7.35, COLORS[m], bold=True
        )
    p.note(
        "Lower errors are better. Negative changes indicate improvement. A indicates 14 training paths and A+B indicates 28."
    )
    p.save(index + "_" + description.lower() + "_rmse")


def sample_effect():
    p = Page(
        301,
        "How does adding 14 training trajectories change test accuracy?",
        "Each pair compares the same model with training set A and with A+B. Values below zero favour the larger set.",
    )
    d = final()
    ps = scores("paired_summary").set_index(["candidate", "reference"])
    for first, col, title, digits in [
        (0, "t", "Translation RMSE (mm)", 2),
        (1, "r", "Rotation RMSE (°)", 3),
    ]:
        x = 12 + first * 253
        ckey = "t_mm" if not first else "r_deg"
        p.text(x, 49, title, 8.2, bold=True)
        p.text(x + 30, 66, "Model", 7.05, SLATE, bold=True)
        for j, s in enumerate(["A", "A+B", "Change"]):
            p.text(x + 115 + 54 * j, 66, s, 7.1, SLATE, "right", True)
        vals = []
        for k, (u, v, label) in enumerate(
            [("R3", "R1", "MLP"), ("R4", "R2", "DeepLie")]
        ):
            q = ps.loc[(u, v)]
            vals.append([q["delta_" + ckey], q[col + "_ci_low"], q[col + "_ci_high"]])
            y = 82 + 18 * k
            if k == 0:
                p.fill(x, y - 8, 232, 16)
            p.text(x + 4, y, v + " → " + u, 7.05, COLORS[u], bold=True)
            p.text(x + 43, y, label, 7.05, bold=True)
            for j, r in enumerate([v, u]):
                p.text(
                    x + 115 + 54 * j,
                    y,
                    f"{d.loc[r,ckey]:.{digits}f}",
                    7.5,
                    DARK,
                    "right",
                )
            p.text(
                x + 223, y, f"{vals[k][0]:+.{digits}f}", 7.5, COLORS[u], "right", True
            )
        ax = p.axis(x + 49, 125, 173, 78)
        grid(ax, "x", 4)
        stripe(ax, 2)
        ax.set_xlim(*limits(vals, pad=0.16, zero=True))
        ax.axvline(0, c=DARK, lw=0.75, ls="--")
        p.text(x, 115, "Paired change and 95% interval", 7.3, SLATE, bold=True)
        for k, (v, l, h) in enumerate(vals):
            m = ["R3", "R4"][k]
            c = COLORS[m]
            ax.plot([l, h], [k, k], c=c, lw=1.3, marker="|", mew=1, ms=6)
            ax.plot(v, k, marker=MARKER[m], c=c, ms=5.5, mec="white", mew=0.55)
            p.text(
                x + 4, 125 + 39 * (k + 0.5), ["MLP", "DeepLie"][k], 7.3, c, bold=True
            )
            txt = f"{l:+.{digits}f}   to   {h:+.{digits}f}"
            p.text(x + 4, 229 + k * 13, ["MLP", "DeepLie"][k], 7.2, c, bold=True)
            p.text(x + 59, 229 + k * 13, txt, 7.25)
    p.note(
        "Intervals resample entire 15-frame paths in matched pairs. They describe variation across paths within one scene.",
        43,
    )
    p.note(
        "Each training run uses 1,000 updates. The added paths change the sample count and motion diversity together."
    )
    p.save("08_training_size")


def matched():
    p = Page(
        405,
        "Does explicit group transport improve the matched MLP?",
        "Each line compares two models on one trajectory. Negative differences favour DeepLie. Both use the same 16D latent space.",
    )
    d = scores("paired_trajectory")
    summary = scores("paired_summary")
    p.text(12, 62, "Path", 7.25, SLATE, bold=True)
    for field, unit, digits, offset in [
        ("t_mm", "Translation RMSE (mm)", 2, 0),
        ("r_deg", "Rotation RMSE (°)", 3, 2),
    ]:
        x = 46 + offset * 116
        p.text(x + 104, 48, unit, 8.15, DARK, "center", True)
        subset = pd.concat(
            [
                d[d.candidate.eq(c) & d.reference.eq(r)]
                for c, r in [("R2", "R1"), ("R4", "R3")]
            ]
        )
        f = "delta_" + field
        scale = limits(subset[f], zero=True, pad=0.08)
        for j, (a, b, train) in enumerate([("R2", "R1", "A"), ("R4", "R3", "A+B")]):
            xx = x + j * 116
            p.text(
                xx + 52, 62, f"{train}    {a} − {b}", 7.35, COLORS[a], "center", True
            )
            ax = p.axis(xx, 71, 71, 238)
            grid(ax, "x", 3)
            stripe(ax, 14)
            ax.axvline(0, lw=0.75, c=SLATE)
            ax.set_xlim(*scale)
            arr = d[d.candidate.eq(a) & d.reference.eq(b)].sort_values("trajectory")
            assert arr.trajectory.tolist() == [f"C{k:02d}" for k in range(14)]
            for k, row in enumerate(arr.itertuples()):
                y = 71 + (k + 0.5) * 17
                if j + offset == 0:
                    p.text(12, y, row.trajectory, 7.35)
                v = getattr(row, f)
                c = TEAL if v < 0 else RED if v > 0 else SLATE
                ax.plot([0, v], [k, k], c=c, lw=2.75, solid_capstyle="butt")
                p.text(xx + 107, y, f"{v:+.{digits}f}", 6.7, c, "right")
            q = summary[summary.candidate.eq(a) & summary.reference.eq(b)].iloc[0]
            p.text(xx, 339, f"{q[f]:+.{digits}f}   pooled", 7.25, DARK, bold=True)
            p.text(xx, 353, f"{int(q[field[0]+'_wins'])} of 14 improved", 7.15, TEAL)
    p.note(
        "Each pair of panels uses a common horizontal scale. Pooled differences are computed from frame-level squared errors.",
        42,
    )
    p.note(
        "The two training sets are evaluated on the same 14 test paths. Paths are shown in generation order."
    )
    p.save("09_paired_paths")


def rpe(unit):
    idx, dim, label, digits = (
        ("10", "Translation", "mm", 2) if unit == "mm" else ("11", "Rotation", "°", 3)
    )
    p = Page(
        318,
        f"{dim} error in relative motion across six frame offsets",
        "Only within-path frame pairs contribute. Each offset is scored separately from the same 14 test trajectories.",
    )
    p.key(48)
    d = final()
    keys = [f"rpe{k}_{unit}" for k in LAGS]
    a = p.axis(54, 67, 433, 104)
    for m in MODELS:
        model_line(a, LAGS, d.loc[m, keys].astype(float), m)
    a.set_ylabel(f"Relative pose RMSE ({label})")
    a.set_xticks(LAGS, ["k = 1", "2", "3", "5", "8", "10"])
    a.set_xlim(0.75, 10.25)
    grid(a, "y")
    a.grid(axis="x")
    p.text(12, 200, "Offset", 7.15, SLATE, bold=True)
    positions = np.linspace(118, 495, 6)
    for j, k in enumerate(LAGS):
        p.text(positions[j], 200, f"k = {k}", 7.2, SLATE, "right", True)
    for i, m in enumerate(MODELS):
        y = 215 + i * 13
        if i % 2 == 0:
            p.fill(12, y - 6.3, 490, 12.6)
        p.text(15, y, m, 7.35, COLORS[m], bold=True)
        for j, key in enumerate(keys):
            p.text(positions[j], y, f"{d.loc[m,key]:.{digits}f}", 7.35, DARK, "right")
    p.text(15, 281, "Pairs", 7.05, SLATE, bold=True)
    for j, k in enumerate(LAGS):
        assert d[f"rpe{k}_pairs"].eq((15 - k) * 14).all()
        p.text(positions[j], 281, str((15 - k) * 14), 7.05, SLATE, "right", True)
    p.save(idx + "_" + dim.lower() + "_rpe")


def cosines():
    p = Page(
        407,
        "Alignment between the predicted and required corrections",
        "Negative cosines indicate opposite directions. Histograms exclude fixed first frames and nearly zero vectors.",
    )
    d = scores("pose_frames")
    s = final()
    p.text(12, 50, "Model", 7.4, SLATE, bold=True)
    for j, (key, label) in enumerate(
        [("t", "Camera centre"), ("r", "Local rotation vector")]
    ):
        x = 75 + j * 220
        p.text(x + 95, 50, label, 8.1, DARK, "center", True)
        groups = []
        bins = np.linspace(-1, 1, 21)
        for i, m in enumerate(LEARNED):
            v = d[d.method.eq(m) & ~d.anchor][key + "_cos"].dropna().to_numpy()
            assert len(v) == s.loc[m, key + "_valid"]
            groups.append((v, np.histogram(v, bins)[0]))
        y_top = max(1, max(arr.max() for v, arr in groups)) * 1.12
        for i, m in enumerate(LEARNED):
            v, hist = groups[i]
            y = 62 + 72 * i
            if j == 0:
                p.text(12, y + 17, m, 8.15, COLORS[m], bold=True)
                p.text(12, y + 31, "DeepLie" if m in ("R2", "R4") else "MLP", 7.3)
                p.text(12, y + 43, "A+B" if m in ("R3", "R4") else "A", 7.15, SLATE)
            ax = p.axis(x, y, 187, 44)
            ax.bar(
                bins[:-1] + 0.05,
                hist,
                color=[RED] * 10 + [TEAL] * 10,
                width=0.092,
                lw=0,
            )
            grid(ax, "y", 2)
            ax.axvline(0, c=DARK, lw=0.65)
            ax.set(xlim=(-1, 1), ylim=(0, y_top))
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
            if i < 3:
                ax.set_xticklabels([])
            avg = f"{v.mean():+.3f}" if v.size else "—"
            p.text(
                x,
                y + 61,
                f"Mean  {avg}     Opposite  {(v<0).sum()} / {len(v)}     N/A  {196-len(v)}",
                6.8,
                SLATE,
            )
    p.note(
        "Bars count camera updates. Translation uses globally aligned centres. Rotation uses the SO(3) log at the input camera.",
        43,
    )
    p.note(
        "R0 issues no correction. Each learned model has 196 movable cameras. Undefined cosines are reported as N/A."
    )
    p.save("12_direction_cosines")


def bins():
    p = Page(
        353,
        "Which cameras benefit from pose refinement?",
        "Groups use VGGT error before correction. A positive gain means the average frame error fell in that group.",
    )
    p.key(48, LEARNED)
    d = scores("pose_bins")
    for j, (axis, desc) in enumerate(
        [
            ("translation_mm", "Translation gain (mm)"),
            ("rotation_deg", "Rotation gain (°)"),
        ]
    ):
        x = 12 + 249 * j
        p.text(x, 66, desc, 8.05, bold=True)
        a = p.axis(x + 71, 80, 158, 200)
        grid(a, "x")
        stripe(a, 5)
        a.axvline(0, lw=0.75, c=DARK)
        dz = d[d.axis.eq(axis)]
        a.set_xlim(*limits(dz.gain_mean, pad=0.15, zero=True))
        for k, (_, block) in enumerate(dz.groupby("low", sort=True)):
            z = block.set_index("method").loc[MODELS]
            high = z.iloc[0].high
            low = z.iloc[0].low
            n = int(z.iloc[0].frames)
            bound = f"≥ {low:g}" if not np.isfinite(high) else f"[{low:g}, {high:g})"
            p.text(x, 80 + 40 * (k + 0.5) - 6, bound, 7.3, bold=True)
            p.text(x, 80 + 40 * (k + 0.5) + 6, f"{n} frames", 6.95, SLATE)
            if n == 0:
                a.text(
                    0.5,
                    k,
                    "No frames",
                    fontsize=7,
                    color=SLATE,
                    ha="center",
                    va="center",
                    transform=a.get_yaxis_transform(),
                )
                continue
            for m, off in zip(LEARNED, [-0.30, -0.10, 0.10, 0.30]):
                v = z.loc[m, "gain_mean"]
                a.plot([0, v], [k + off, k + off], lw=1, c=COLORS[m])
                a.plot(v, k + off, marker=MARKER[m], ms=4.6, mew=0.6, c=COLORS[m])
    p.note(
        "The vertical labels give initial error ranges in mm or degrees. Fixed first frames contribute zero gain.",
        43,
    )
    p.note(
        "Bins were defined for diagnosis only. No test frames were excluded from the overall score."
    )
    p.save("13_gain_by_initial_error")


def tracks():
    p = Page(
        567,
        "Predicted and reference camera paths on the independent test set",
        "Top view in world x and z. All methods use the same single scene alignment. Each subplot has its own scale bar.",
    )
    p.key(48, ["GT", "R0", "R3", "R4"], {**LABEL, "GT": "Reference"})
    d = scores("pose_frames")
    for k, path in enumerate(sorted(d.trajectory.unique())):
        x = 12 + 124 * (k % 4)
        y = 63 + 119 * (k // 4)
        p.text(x, y, path, 7.8, bold=True)
        b = d[d.trajectory.eq(path)]
        mm = ["GT", "R0", "R3", "R4"]
        seq = [
            b[b.method.eq("R0" if m == "GT" else m)].sort_values("within") for m in mm
        ]
        coords = [
            t[["gt_x", "gt_z"] if i == 0 else ["x", "z"]].to_numpy()
            for i, t in enumerate(seq)
        ]
        a = p.axis(x, y + 6, 117, 84)
        footprint(a, coords)
        for m, q in zip(mm, coords):
            model_line(
                a,
                *q.T,
                m,
                lw=1.15 if m == "GT" else 1,
                ls={"GT": "-", "R0": (0, (2, 1)), "R3": (0, (4, 1)), "R4": "-"}[m],
                ms=2.6,
                markevery=([0, 7, 14] if m == "GT" else [14]),
                mfc="white",
                mew=0.7,
            )
        for i in (1, 3):
            rmse = np.sqrt(np.mean(seq[i].t_mm ** 2))
            p.text(
                x + 2 + 57 * (i // 2),
                y + 99,
                f"{mm[i]}  {rmse:.1f}",
                6.85,
                COLORS[mm[i]],
                bold=True,
            )
        if k < 12:
            p.line(x, y + 107, x + 117, y + 107)
    p.fill(260, 417, 240, 100)
    p.text(270, 432, "How to read the plotted paths", 8, bold=True)
    for j, s in enumerate(
        [
            "Numbers below each path give 3D position RMSE",
            "in mm for VGGT and DeepLie trained on A+B.",
            "R3 and R4 each train on 28 paths.",
            "The vertical axis y is omitted from this projection.",
            "Distances in x and z share equal scale within a panel.",
        ]
    ):
        p.text(270, 448 + j * 13, s, 7.15, SLATE)
    p.save("14_test_trajectories")
