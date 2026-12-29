"""Figs. 8–16. Primary alignment is fitted on the training tracks of each fold."""

from .plots_style import (
    Plate,
    INK,
    GRAY,
    TEAL,
    BLUE,
    AMBER,
    RED,
    data,
    style,
    grid,
    reference,
    extent,
    row_axes,
    np,
    draw_line,
    method_key,
    LAGS,
    OOF,
    frame,
)

NAMES = {
    "A0": "VGGT",
    "A1": "Historical DeepLie",
    "S5": "Visual solver",
    "A2": "Geometry",
    "A3": "16D MLP",
    "A4": "DeepLie",
    "B1": "Identity",
    "C2": "Dual gates",
    "D1": "Rotation only",
    "D1M": "MLP, rotation only",
    "F1": "Geometry, full design",
    "F2": "MLP, full design",
    "F3": "DeepLie, full design",
    "N2": "MLP, random prior",
    "N3": "DeepLie, random prior",
}
CORE = [
    "A0",
    "A2",
    "A3",
    "A4",
    "B1",
    "C2",
    "D1M",
    "D1",
    "F1",
    "F2",
    "F3",
    "N2",
    "N3",
    "S5",
]


def method_style(m):
    if m in ["A0", "A1", "S5"]:
        return style(m)[:2]
    kind = frame("registry").set_index("method").loc[m, "kind"]
    return dict(G=(AMBER, "^"), M=(BLUE, "s"), D=(TEAL, "D"))[kind]


def row_labels(p, names, start, h, labels=NAMES):
    for j, m in enumerate(names):
        y = start + (j + 0.5) * h
        c, marker = method_style(m)
        p.bg.plot(16, y, c=c, ms=3.8, marker=marker)
        p.text(23, y, m, 7.3, c, strong=True)
        p.text(46, y, labels[m], 7.2)


def strip(ax, vals, base, decimals=2, models=None, c=None, limits=None):
    lo, hi = limits if limits else extent([*vals, base], 0.11)
    ax.set_xlim(lo, hi)
    reference(ax, base)
    for i, (m, v) in enumerate(
        zip(models if models is not None else [None] * len(vals), vals)
    ):
        color, mark = method_style(m) if m else (c, "o")
        ax.plot([base, v], [i, i], c=color, lw=0.85, alpha=0.55)
        ax.plot(v, i, marker=mark, c=color, ms=3.8)
        ax.text(
            1.04,
            i,
            f"{v:.{decimals}f}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=6.85,
            color=INK,
        )


def overall():
    names = CORE
    fold = data().loc[names]
    shared = data(protocol="P2_shared").loc[names]
    full = data(phase="full", protocol="P2_shared").loc[names]
    h, top = 14, 74
    for idx, (key, title, unit, digs) in enumerate(
        [("t_mm", "Translation", "mm", 2), ("r_deg", "Rotation", "°", 3)]
    ):
        p = Plate(
            top + h * len(names) + 71,
            f"{title} RMSE in the global scene",
            f"210 mapping cameras   /   {unit}   /   14-fold held-out predictions and full-data fits at step 1,000",
            "first frame of each path fixed in learned arms",
        )
        axes = row_axes(
            p, len(names), left=143, y=top, height=h, columns=3, gap=41, right=45
        )
        row_labels(p, names, top, h)
        for i, (ax, v, label, note) in enumerate(
            zip(
                axes,
                [fold, shared, full],
                ["Held out", "Held out", "Full fit"],
                ["Fold alignment", "Shared E5a", "Shared E5a"],
            )
        ):
            ax.set_title(label + "\n" + note, fontsize=7.65, pad=7)
            strip(ax, v[key], v.loc["A0", key], digs, models=names)
        a = data().loc["A1", key]
        b = data(protocol="P2_shared").loc["A1", key]
        p.note(
            f"Historical DeepLie A1 is a separate reference ({a:.{digs}f} {unit} with fold alignment and {b:.{digs}f} {unit} with shared alignment).",
            45,
        )
        p.note(
            "Axes are scaled by column. The dashed line marks VGGT. S5 is a visual solver reference. Only N2 and N3 use a random prior."
        )
        p.save(["08_translation_rmse", "09_rotation_rmse"][idx])


def horizons():
    x = data()
    methods = ["A0", "F2", "F3"]
    checks = ["E1", "E2", "E3", "A4", "E5"]
    assert x.loc["F3", [f"rpe{k}_pairs" for k in LAGS]].tolist() == [
        14 * (15 - k) for k in LAGS
    ]
    for d, (key, title, unit, mult, digits) in enumerate(
        [("t", "translation", "mm", 1e3, 2), ("r", "rotation", "°", 1, 3)]
    ):
        y = x[[f"rpe{k}_{key}" for k in LAGS]] * mult
        p = Plate(
            323,
            f"Relative {title} over six motion spans",
            "Errors use pairs within one trajectory. The right panel subtracts the error of the original VGGT input.",
            OOF,
        )
        method_key(
            p, 48, [("A0", "A0   VGGT"), ("F2", "F2   MLP"), ("F3", "F3   DeepLie")]
        )
        for dx in range(2):
            ax = p.ax(46 + dx * 251, 67, 198, 102)
            for method in methods:
                vals = (y.loc[method] - (y.loc["A0"] if dx else 0)).to_numpy(float)
                draw_line(ax, LAGS, vals, method)
            ax.set_xticks(LAGS)
            ax.set(
                xlabel="Span (frames)",
                ylabel=f'{"Change in RMSE" if dx else "RMSE"} ({unit})',
                xlim=(0.6, 10.4),
            )
            grid(ax, "y")
        title = "DeepLie motion loss"
        p.text(13, 211, title, 7.7, strong=True)
        labels = ["One frame", "Short spans", "Six equal", "Normalized", "Hierarchical"]
        for i, k in enumerate(LAGS):
            p.text(170 + 60 * i, 211, f"k = {k}", 7.7, align="center", strong=True)
        p.line(13, 218, 501, 218)
        for j, m in enumerate(checks):
            yy = 226 + 13 * j
            if j % 2 == 0:
                p.panel(12, yy - 6, 490, 12, "#f0f5f8")
            p.text(17, yy, m, 7.2, TEAL, strong=True)
            p.text(41, yy, labels[j], 7.2)
            for i, k in enumerate(LAGS):
                val = y.loc[m, f"rpe{k}_{key}"]
                p.text(170 + 60 * i, yy, f"{val:.{digits}f}", 7.25, align="center")
        p.note(
            f"Table values are absolute RMSE ({unit}) under each motion-loss ablation. A4 is identical to E4. Sample counts range from 196 to 70."
        )
        p.save(["10_translation_rpe", "11_rotation_rpe"][d])


def ablations():
    x = data()
    blocks = [
        (
            "12_identity_terms",
            "Identity preservation and geometric penalties",
            dict(
                A4="No protection",
                U1="Uniform identity",
                B1="Continuous identity",
                B2="Correction magnitude",
                B3="Scale",
                B4="Identity + scale",
                B5="Identity + scale + shape",
            ),
        ),
        (
            "13_adaptive_gates",
            "Gate design and the effect of visual information",
            dict(
                A4="No gates",
                C1="Shared weight",
                C2="Separate weights",
                C3="Separate + identity",
                C4="Separate + identity + scale",
                C5="Separate + visual",
                G2M="MLP, separate weights",
                V1="MLP, separate + visual",
            ),
        ),
        (
            "14_task_heads",
            "Rotation, translation and split prediction heads",
            dict(
                A0="No update",
                A4="Joint head",
                C2="Joint head + gates",
                D1="Rotation only",
                D1M="MLP, rotation only",
                D2="Translation only",
                D3="Split heads",
                D4="Split heads + gates",
            ),
        ),
    ]
    for filename, title, labels in blocks:
        names = list(labels)
        h, top = 18, 72
        p = Plate(
            top + h * len(names) + 58,
            title,
            "14-fold held-out predictions   /   the dashed line shows the original global VGGT reference",
            OOF,
        )
        row_labels(p, names, top, h, labels)
        axes = row_axes(p, len(names), left=155, y=top, height=h, gap=38, right=42)
        for ax, (col, title, digits) in zip(
            axes,
            [
                ("t_mm", "Translation\nRMSE (mm)", 2),
                ("r_deg", "Rotation\nRMSE (°)", 3),
                ("median_px", "Reprojection\nmedian (px)", 3),
            ],
        ):
            ax.set_title(title, fontsize=7.6)
            strip(ax, x.loc[names, col], x.loc["A0", col], digits, models=names)
        p.note(
            "All three metrics favour smaller values. Reprojection is evaluated at 160 × 120 on held-out image pairs."
        )
        p.save(filename)


def radii():
    q = data("radius")
    x = q.pivot(index="trajectory", columns="method", values="ratio").sort_index()
    assert len(x) == 14
    p = Plate(
        281,
        "Change in trajectory radius",
        "Ratio of corrected to original RMS distance from the first camera   /   each row represents one complete path",
        OOF,
    )
    fields = [
        ("A1", "Historical"),
        ("A4", "DeepLie"),
        ("C2", "Dual gates"),
        ("F2", "Full MLP"),
        ("F3", "Full DeepLie"),
    ]
    method_key(p, 49, fields)
    h, top = 11, 73
    axes = row_axes(p, len(x), left=50, y=top, height=h, columns=2, gap=38, right=24)
    for j, (key, row) in enumerate(x.iterrows()):
        p.text(
            12,
            top + (j + 0.5) * h,
            key.replace("traj_", ""),
            7.1,
            RED if key == "traj_015" else GRAY,
        )
    for i, (ax, group) in enumerate(zip(axes, [["A1"], ["A4", "C2", "F2", "F3"]])):
        ax.set_title("Historical transfer" if not i else "Retrained heads")
        ax.set_xlim(*extent(x[group].to_numpy().ravel().tolist() + [1], 0.08, 0.05))
        reference(ax, 1.0)
        for k, m in enumerate(group):
            yy = np.arange(len(x)) + (k - (len(group) - 1) / 2) * 0.21
            col, mark = style(m)[:2]
            ax.scatter(x[m], yy, c=col, marker=mark, s=9, zorder=4)
    p.note(
        "Both panels mark a ratio of one with a dashed line. Columns use different scales to show the complete range."
    )
    p.save("15_radius_ratios")


def decomposition():
    x = data()
    names = ["A1", "A2", "A3", "A4", "B1", "B3", "C2", "F2", "F3"]
    labels = {**NAMES, "B3": "Scale"}
    n = len(names)
    h = 16
    top = 67
    p = Plate(
        top + h * n + 59,
        "Radial and nonradial components of the camera update",
        "Squared update energy pooled over trajectories   /   separate magnitudes in the original E5a units",
        OOF,
    )
    row_labels(p, names, top, h, labels)
    axes = row_axes(p, n, left=144, y=top, height=h, columns=3, gap=39, right=40)
    q = x.loc[names]
    np.testing.assert_allclose(q.radial_fraction + q.nonradial_fraction, 1.0, atol=1e-8)
    a = axes[0]
    a.set_title("Radial share (%)")
    a.set_xlim(0, 100)
    a.set_xticks([0, 50, 100])
    a.barh(np.arange(n), 100 * q.radial_fraction, color=TEAL, height=0.45)
    for i, v in enumerate(q.radial_fraction):
        a.text(
            1.04,
            i,
            f"{100*v:.1f}",
            va="center",
            transform=a.get_yaxis_transform(),
            fontsize=6.9,
        )
    for ax, (key, label, c) in zip(
        axes[1:],
        [
            ("radial_rms_units", "Radial RMS", TEAL),
            ("nonradial_rms_units", "Nonradial RMS", BLUE),
        ],
    ):
        ax.set_title(label)
        xx = q[key]
        if (xx > 0).all():
            ax.set_xscale("log")
            ax.set_xlim(xx.min() * 0.65, xx.max() * 1.6)
            ticks = (
                [0.05, 0.1, 0.3, 1.0] if key == "radial_rms_units" else [0.1, 0.2, 0.4]
            )
            ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
            ax.minorticks_off()
        ax.scatter(xx, np.arange(n), c=c, s=15)
        for i, v in enumerate(xx):
            ax.text(
                1.04,
                i,
                f"{v:.4f}",
                va="center",
                transform=ax.get_yaxis_transform(),
                fontsize=6.85,
            )
    p.note(
        "The radial component is the projection onto the original path after centring on its first camera. RMS axes are logarithmic."
    )
    p.save("16_radial_components")
