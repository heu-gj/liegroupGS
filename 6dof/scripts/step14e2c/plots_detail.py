"""Figs. 17–26. Disjoint tracks, tail diagnostics and real VGGT domains."""

import numpy as np
from .plots_style import (
    Plate,
    INK,
    GRAY,
    GRID,
    PALE,
    TEAL,
    BLUE,
    AMBER,
    RED,
    DARK,
    LR,
    LT,
    data,
    view,
    frame,
    style,
    grid,
    reference,
    extent,
    row_axes,
    draw_line,
    method_key,
    OOF,
)
from .plots_pose import NAMES, row_labels, strip


def selected(m, keep_anchor=True):
    q = view("frames", m)
    assert q.frame.nunique() == len(q) == 210
    assert q.trajectory.nunique() == 14
    if not keep_anchor:
        q = q[q.within > 0]
    assert len(q) == (210 if keep_anchor else 196)
    return q


def plot_points(ax, x, y, q, col):
    tail = q.frame.between(232, 239)
    assert tail.sum() == 8
    ax.scatter(
        x[~tail], y[~tail], s=9, marker="o", ec="none", alpha=0.58, fc=col, zorder=2
    )
    ax.scatter(x[tail], y[tail], s=17, marker="D", ec="white", lw=0.4, fc=RED, zorder=4)
    grid(ax)


def gain_scatter():
    p = Plate(
        361,
        "Which input errors improve after correction?",
        "Horizontal axes show original VGGT error. Positive gain means lower error in that same frame after correction.",
        OOF,
    )
    for j, (orig, gain, unit) in enumerate(
        [("initial_t_mm", "gain_mm", "mm"), ("initial_r_deg", "gain_deg", "°")]
    ):
        panels = []
        for i, m in enumerate(["F2", "F3"]):
            ax = p.ax(49 + 246 * i, 68 + 140 * j, 194, 89)
            q = selected(m)
            c = style(m)[0]
            qx, qy = q[orig], q[gain]
            ax.axhline(0, color=INK, ls=(0, (2, 2)), lw=0.75, zorder=1)
            plot_points(ax, qx, qy, q, c)
            ax.set(xlabel=f"Initial error ({unit})", ylabel=f"Error reduction ({unit})")
            ax.set_title(m + "   " + ("MLP" if not i else "DeepLie"))
            panels.append((ax, qx, qy))
        xl = extent(np.concatenate([v[1] for v in panels]), 0.045, zero=True)
        yl = extent(np.concatenate([v[2] for v in panels]), 0.07, zero=True)
        for ax, _, _ in panels:
            ax.set(xlim=xl, ylim=yl)
    p.note(
        "Red diamonds are frames 232–239, marked after prediction. The other 202 frames include the fourteen unmodified anchors."
    )
    p.save("17_gain_vs_input_error")


def gate_diagnostics():
    gate_data = data("gates")
    for axis, number, name, key, unit, gain in [
        ("t", 18, "Translation", "initial_t_mm", "mm", "gain_mm"),
        ("r", 19, "Rotation", "initial_r_deg", "°", "gain_deg"),
    ]:
        p = Plate(
            400,
            f"{name} gate response to input error and realized gain",
            "Each panel contains all 196 non-anchor cameras. The gate is evaluated from predictions alone.",
            OOF,
        )
        methods = [
            ("C2", "Pose and motion", AMBER),
            ("C5", "With visual features", DARK),
            ("F3", "Full design", TEAL),
        ]
        for i, (m, label, c) in enumerate(methods):
            q = selected(m, False)
            gate = q["g_" + axis]
            stats = gate_data[
                (gate_data.method == m)
                & (gate_data.subset == "all210")
                & (gate_data.axis == axis)
            ].iloc[0]
            for j, (x, measure, what) in enumerate(
                [
                    (key, "gate_spearman_initial", "Initial error"),
                    (gain, "gate_spearman_gain", "Error reduction"),
                ]
            ):
                ax = p.ax(43 + 249 * j, 64 + i * 101, 202, 63)
                y = q[x]
                plot_points(ax, y, gate, q, c)
                if j:
                    reference(ax)
                rho = stats[measure]
                suffix = f"ρ = {rho:+.3f}" if np.isfinite(rho) else "ρ undefined"
                txt = m + "   " + label + "    /    " + suffix
                ax.set_title(txt, fontsize=7.6)
                ax.set_ylabel("Gate weight")
                ax.set_ylim(-0.045, 1.045)
                ax.set_yticks([0, 0.5, 1])
                if i == 2:
                    ax.set_xlabel(f"{what} ({unit})")
        p.note(
            "Spearman correlations are descriptive. Red diamonds identify frames 232–239. A larger gate lets more of the proposed update through.",
            32,
        )
        p.save(f"{number}_{name.lower()}_gate")


def tail():
    q = data("subsets")
    names = ["A0", "A3", "A4", "B1", "C2", "D1", "F2", "F3", "S5"]
    h = 15
    top = 74
    p = Plate(
        top + len(names) * h + 71,
        "Error on the last eight frames of trajectory 015 and all other cameras",
        "Error columns use disjoint subsets. Dashes mark VGGT and each column has its own error scale.",
        OOF,
    )
    axes = row_axes(
        p, len(names), left=123, y=top, height=h, columns=4, gap=37, right=36
    )
    row_labels(p, names, top, h, {**NAMES, "F2": "Full MLP", "F3": "Full DeepLie"})
    for j, (sub, col, unit, digits) in enumerate(
        [
            ("other202", "t_mm", "mm", 1),
            ("last8", "t_mm", "mm", 1),
            ("other202", "r_deg", "°", 2),
            ("last8", "r_deg", "°", 2),
        ]
    ):
        x = q[q.subset == sub].set_index("method", verify_integrity=True)
        ax = axes[j]
        caption = "Other 202" if sub == "other202" else "Last eight"
        ax.set_title(caption + f"\nRMSE ({unit})", fontsize=7.6)
        strip(ax, x.loc[names, col], x.loc["A0", col], digits, models=names)
    p.note(
        "The final eight cameras belong to a single held-out track, trajectory 015. They entered every head without a special frame flag.",
        46,
    )
    p.note(
        "The S5 visual solver is an external reference. The groups differ in composition and are descriptive only."
    )
    p.save("20_normal_and_tail")


TRACKS = [("A0", "VGGT"), ("F2", "MLP"), ("F3", "DeepLie"), ("GT", "Reference")]


def last_track():
    block = {}
    for m, _ in TRACKS[:3]:
        a = selected(m)
        b = a[a.trajectory == "traj_015"]
        np.testing.assert_array_equal(b.frame, np.arange(225, 240))
        block[m] = b
    return block


def frame_axis(ax, rows=4):
    grid(ax, "y", rows)
    ax.set(xlim=(224.65, 239.35), xlabel="Frame ID")
    ax.set_xticks([225, 228, 231, 234, 237, 239])
    ax.axvspan(231.5, 239.4, color=LR, lw=0, zorder=-2)


def trajectory():
    q = last_track()
    p = Plate(
        278,
        "Trajectory 015 in the held-out fold",
        "Two projections of the camera path and progress along the reference start-to-end direction",
        OOF,
    )
    method_key(p, 48, TRACKS)
    for i, (horizontal, vertical, ylabel) in enumerate(
        [("x", "z", "Z (m)"), ("x", "y", "−Y (m)"), ("frame", "progress", "Progress")]
    ):
        ax = p.ax(40 + 164 * i, 70, 135, 126)
        for m, _ in TRACKS:
            ref = m == "GT"
            entry = q["A0" if ref else m]
            pre = "gt_" if ref else ""
            x = entry[(pre if i < 2 else "") + horizontal].to_numpy()
            y = entry[pre + vertical].to_numpy() * (-1 if i == 1 else 1)
            draw_line(ax, x, y, m, ms=2.7, lw=1.15)
            if i < 2:
                ax.scatter(
                    x[0], y[0], fc="white", ec=style(m)[0], s=16, lw=0.8, zorder=3
                )
                ax.scatter(
                    x[-1], y[-1], marker="x", c=style(m)[0], s=19, lw=0.95, zorder=5
                )
        if i < 2:
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xlabel("X (m)")
            grid(ax, n=3)
        else:
            frame_axis(ax, 4)
        ax.set_ylabel(ylabel)
    p.note(
        "Open circles mark the start and crosses mark the end. All methods use the baseline alignment fitted to the other 13 tracks.",
        44,
    )
    p.note(
        "The reference path runs from zero to one on the last axis. Shading identifies frames 232–239 for diagnosis only."
    )
    p.save("21_trajectory_015")


def path_errors():
    q = last_track()
    p = Plate(
        262,
        "Frame-level errors on trajectory 015",
        "Each line follows the same 15 cameras. The first camera remains fixed for every learned arm.",
        OOF,
    )
    method_key(p, 49, TRACKS[:3])
    for i, (key, title, unit) in enumerate(
        [("t_mm", "Centre error", "mm"), ("r_deg", "Rotation error", "°")]
    ):
        ax = p.ax(46 + 249 * i, 68, 201, 123)
        frame_axis(ax)
        for m, entry in q.items():
            draw_line(ax, entry.frame, entry[key], m, ms=3.1)
        ax.set_ylabel(title + f" ({unit})")
        ax.set_ylim(bottom=0)
    p.note(
        "The shaded region was fixed before training. The reference labels of this track do not enter the held-out head fit."
    )
    p.save("22_trajectory_015_errors")


def fold_overview():
    q = data("trajectory")
    keys = ["A0", "F2", "F3"]
    p = Plate(
        357,
        "One held-out estimate for each of the fourteen trajectories",
        "The correction heads see 13 complete training paths per fold. All paths share the global VGGT image context.",
        OOF,
    )
    method_key(p, 49, TRACKS[:3])
    h = 16
    top = 73
    axes = row_axes(p, 14, left=58, y=top, height=h, columns=2, gap=43, right=20)
    for i, (title, key) in enumerate(
        [("Translation RMSE (mm)", "t_mm"), ("Rotation RMSE (°)", "r_deg")]
    ):
        v = (
            q[q.method.isin(keys)]
            .pivot(index="trajectory", columns="method", values=key)
            .sort_index()[keys]
        )
        assert len(v) == 14
        ax = axes[i]
        ax.set_title(title)
        ax.set_xlim(*extent(v.to_numpy(), 0.075, zero=True))
        for j, (traj, row) in enumerate(v.iterrows()):
            if not i:
                p.text(
                    15,
                    top + (j + 0.5) * h,
                    traj.replace("traj_", "Path "),
                    7.1,
                    RED if traj == "traj_015" else INK,
                )
            ax.plot([row.min(), row.max()], [j, j], c=GRID, lw=1.5)
            for k, m in enumerate(keys):
                c, mark = style(m)[:2]
                ax.plot(row[m], j + 0.20 * (k - 1), c=c, marker=mark, ms=3.6, ls="none")
    p.note(
        "A0 is the original VGGT pose. F2 and F3 share a pretrained D1 encoder. Offsets within a row separate overlapping markers."
    )
    p.save("23_held_out_tracks")


def paired_tracks():
    q = data("trajectory")
    paired = frame("paired_summary")
    a = paired[
        (paired.phase == "oof")
        & (paired.step == 1000)
        & (paired.domain == "high")
        & (paired.protocol == "fold_train")
        & (paired.candidate == "F3")
        & (paired.reference == "F2")
    ]
    assert len(a) == 1
    a = a.iloc[0]
    h = 14
    top = 72
    p = Plate(
        380,
        "DeepLie and MLP on the same held-out trajectories",
        "Difference in RMSE equals F3 minus F2. Green favours DeepLie and blue favours the MLP.",
        OOF,
    )
    axes = row_axes(p, 14, left=55, y=top, height=h, columns=2, gap=60, right=58)
    for i, (title, key, axis, digits) in enumerate(
        [("Translation (mm)", "t_mm", "t", 2), ("Rotation (°)", "r_deg", "r", 3)]
    ):
        v = q.pivot(index="trajectory", columns="method", values=key).sort_index()
        delta = v.F3 - v.F2
        ax = axes[i]
        ax.set_title(title)
        reference(ax)
        ax.set_xlim(*extent(delta, 0.09, zero=True))
        ax.barh(
            np.arange(14), delta, height=0.52, color=np.where(delta < 0, TEAL, BLUE)
        )
        for j, (traj, val) in enumerate(delta.items()):
            if not i:
                p.text(
                    12,
                    top + (j + 0.5) * h,
                    traj.replace("traj_", "Path "),
                    7.05,
                    RED if traj == "traj_015" else INK,
                )
            ax.text(
                1.04,
                j,
                f"{val:+.{digits}f}",
                fontsize=6.85,
                va="center",
                transform=ax.get_yaxis_transform(),
            )
        x = 17 + i * 247
        point = a["delta_" + key]
        lo, hi = a[axis + "_ci_low"], a[axis + "_ci_high"]
        p.text(x, 300, f"Pooled difference   {point:+.{digits}f}", 7.7, strong=True)
        p.text(
            x, 314, f"95% interval   [{lo:+.{digits}f}, {hi:+.{digits}f}]", 7.45, GRAY
        )
        p.text(
            x, 327, f'DeepLie wins   {a[axis+"_wins"]} / 14 trajectories', 7.45, TEAL
        )
    p.note(
        "Intervals resample complete paths with replacement 10,000 times. Each resample pools squared errors before taking the root.",
        40,
    )
    p.note(
        "These intervals describe path sensitivity in one scene. Adjacent frames are correlated.",
        29,
    )
    p.save("24_matched_trajectory_differences")


def geometry():
    names = ["A0", "A2", "A3", "A4", "B1", "C2", "C5", "D1", "F1", "F2", "F3", "S5"]
    x = data()
    h = 15
    top = 74
    p = Plate(
        top + len(names) * h + 71,
        "Consistency with held-out image correspondences",
        "13,453 visual matches from 522 image pairs   /   bidirectional errors on the 160 × 120 grid",
        "assembled 14-fold predictions",
    )
    row_labels(
        p,
        names,
        top,
        h,
        {
            **NAMES,
            "C5": "Visual gates",
            "F1": "Full Geometry",
            "F2": "Full MLP",
            "F3": "Full DeepLie",
        },
    )
    axes = row_axes(
        p, len(names), left=118, y=top, height=h, columns=4, gap=35, right=38
    )
    for i, (col, title, digits, mult) in enumerate(
        [
            ("median_px", "Median\n(px)", 3, 1),
            ("p90_px", "90th percentile\n(px)", 2, 1),
            ("within5_fraction", "Below 5 px\n(%)", 1, 100),
            ("median_abs_log_z", "Median |Δ log z|\n(× 1,000)", 2, 1000),
        ]
    ):
        ax = axes[i]
        ax.set_title(title, fontsize=7.4)
        strip(
            ax, x.loc[names, col] * mult, x.loc["A0", col] * mult, digits, models=names
        )
    p.note(
        "Quantiles use matches with positive depths both ways. The fraction below 5 px counts every held match in the denominator.",
        44,
    )
    p.note(
        "Dashes mark VGGT. These projections use the assembled cameras, including cross-track pairs from different correction heads."
    )
    p.save("25_held_geometry")


def mixture():
    rows = [
        ("A0", "Unchanged VGGT"),
        ("M0", "High global only"),
        ("M1", "High + low global"),
        ("M2", "High global + local"),
        ("M3", "All three sources"),
    ]
    domains = ["high", "low", "local"]
    names = ["High global", "Low global", "Local paths"]
    x = {k: data(phase="mix", domain=k) for k in domains}
    p = Plate(
        313,
        "Training on multiple real VGGT error distributions",
        "All versions of a trajectory are withheld together. Each column evaluates one input distribution outside the training fold.",
        "14-fold alignment by input domain",
    )
    for j, (key, lab, unit, digits) in enumerate(
        [("t_mm", "Translation", "mm", 2), ("r_deg", "Rotation", "°", 3)]
    ):
        y = 50 + j * 112
        p.text(12, y, lab + " RMSE (" + unit + ")", 8.1, strong=True)
        for i, title in enumerate(names):
            xx = 178 + i * 111
            p.text(xx + 49, y, title, 7.45, strong=True, align="center")
        for r, (m, label) in enumerate(rows):
            yy = y + 18 + 17 * r
            p.text(14, yy, m, 7.3, TEAL if r else GRAY, strong=True)
            p.text(40, yy, label, 7.2)
            for i, d in enumerate(domains):
                xx = 178 + i * 111
                val = x[d].loc[m, key]
                diff = val - x[d].loc["M0", key]
                p.panel(
                    xx,
                    yy - 7,
                    98,
                    14,
                    PALE if r < 2 else LT if diff < 0 else LR if diff > 0 else PALE,
                )
                p.text(xx + 49, yy, f"{val:.{digits}f}", 7.4, INK, "center", m == "M0")
    p.note(
        "M0 reuses F3. Green indicates lower error than M0 in the same column and red indicates higher error.",
        44,
    )
    p.note(
        "Global inputs use one 210-frame pass. Local inputs come from fourteen separate 15-frame passes of the frozen model."
    )
    p.save("26_mixed_domains")
