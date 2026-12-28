"""Render post-seal Step14E-2A figures from measured TRAIN-only geometry."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from .common import R, FIG, pose_seal

ARMS = ["R0", "C1-R1", "C1-R2", "C1-R3"]
COLORS = ["#526579", "#C07C22", "#256ABD", "#008575", "#192939"]
LABELS = ["VGGT", "Geometry", "MLP", "DeepLie", "Reference"]
MARK = ["o", "^", "s", "D", "o"]
STY = ["-", "--", "-.", "-", ":"]
RULE = "#ccd6df"
INK = "#192939"
DARK = "#243c54"
RED = "#a44239"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7.3,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.3,
    "axes.titleweight": "semibold",
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8c9ead",
    "axes.linewidth": 0.6,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "grid.linewidth": 0.5,
    "grid.color": RULE,
    "legend.fontsize": 7.1,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "axes.axisbelow": True,
    "axes.formatter.useoffset": False,
}
STAMP = (
    "Replica office_2    /    seed 401    /    TRAIN geometry    /    exploratory pilot"
)


def load(stem, mode="P2_shared"):
    df = pd.read_csv(R / ("pose_" + stem + ".csv"))
    if "protocol" in df:
        df = df[df.protocol == mode]
    return df


def finish(fig, name, title, note, legend=None):
    fig.suptitle(
        title + ("\n " if fig.legends or legend is not None else ""),
        fontsize=9.8,
        weight="semibold",
        linespacing=1.55,
    )
    fig.supxlabel(note + "\n" + STAMP, fontsize=6.9, color=DARK)
    if legend is not None:
        handles = [
            Line2D(
                [],
                [],
                color=COLORS[i],
                linewidth=1.25,
                linestyle=STY[i],
                marker=MARK[i],
                markersize=3.0,
                label=LABELS[i],
            )
            for i in legend
        ]
        fig.legend(
            handles=handles,
            ncol=len(handles),
            loc="upper center",
            bbox_to_anchor=(0.5, 1 - 0.165 / fig.get_figheight()),
            columnspacing=1.5,
            handlelength=2.4,
        )
    for item in fig.legends:
        item.set_in_layout(False)
    for ext in ["pdf", "png"]:
        fig.savefig(
            FIG / (name + "." + ext), bbox_inches="tight", pad_inches=0.06, dpi=300
        )
    plt.close(fig)


def camera(ax, rows, projection="xz", enlarge=False):
    layers = []
    for j, method in enumerate([*ARMS, "R0"]):
        for _, a in rows[rows.method == method].groupby("trajectory"):
            pre = "gt_" if j == 4 else ""
            x = a[pre + projection[0]].to_numpy()
            y = a[pre + projection[1]].to_numpy() * (-1 if projection[1] == "y" else 1)
            opts = dict(
                color=COLORS[j],
                linewidth=1.3 if enlarge else 0.90,
                linestyle=STY[j],
                alpha=0.99 if j == 4 else 0.86,
            )
            ax.plot(x, y, **opts)
            if enlarge:
                ax.scatter(x, y, s=6, marker=MARK[j], color=COLORS[j], lw=0, zorder=3)
                ax.scatter(
                    x[-1], y[-1], s=25, marker="x", color=COLORS[j], lw=1.2, zorder=5
                )
            ax.scatter(
                x[0],
                y[0],
                s=12 if enlarge else 6,
                marker="o",
                facecolor="white",
                edgecolor=COLORS[j],
                lw=0.75,
                zorder=4,
            )
            layers.append(np.stack((x, y)))
    xy = np.concatenate(layers, axis=1)
    mid = (xy.max(axis=1) + xy.min(axis=1)) / 2
    width = np.ptp(xy, axis=1).max() * 0.57
    ax.set_xlim(mid[0] - width, mid[0] + width)
    ax.set_ylim(mid[1] - width, mid[1] + width)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(True)


def trajectories(df):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 4.3), layout="constrained")
    for ax, proj, y in zip(axes, ["xz", "xy"], ["Z (m)", "−Y (m)"]):
        camera(ax, df, proj)
        ax.set(xlabel="X (m)", ylabel=y)
    finish(
        fig,
        "03_global_poses",
        "All 210 camera centres under the shared TRAIN alignment",
        "Open circles indicate the first frame of each track. Lines connect observations within one track only.",
        range(5),
    )
    fig, axes = plt.subplots(4, 4, figsize=(7.1, 7.85), layout="constrained")
    names = sorted(df.trajectory.unique())
    for ax, name in zip(axes.flat, names):
        camera(ax, df[df.trajectory == name])
        ax.set_title(name, fontsize=7.7, pad=3)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=6.1)
    for ax in axes.flat[14:]:
        ax.set_axis_off()
    for ax, lines in zip(
        axes.flat[14:],
        [
            [
                "14 TRAIN tracks",
                "15 frames per track",
                "One shared alignment",
                "X–Z projection (m)",
            ],
            [
                "Open circles",
                "mark track starts.",
                "Equal axis scales",
                "within each panel.",
            ],
        ],
    ):
        ax.text(
            0.06,
            0.5,
            "\n".join(lines),
            linespacing=1.65,
            va="center",
            transform=ax.transAxes,
            color=DARK,
        )
    finish(
        fig,
        "04_trajectory_grid",
        "Camera paths by trajectory",
        "All methods retain the initial VGGT anchor for each track. Panel limits vary by track.",
        range(5),
    )
    tail = df[df.trajectory == "traj_015"]
    fig, axes = plt.subplots(
        1, 3, figsize=(7.1, 3.25), layout="constrained", width_ratios=[1, 1, 1.18]
    )
    for ax, proj, y in zip(axes[:2], ["xz", "xy"], ["Z (m)", "−Y (m)"]):
        camera(ax, tail, proj, True)
        ax.set(xlabel="X (m)", ylabel=y)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
    ax = axes[2]
    for i, m in enumerate([*ARMS, "R0"]):
        d = tail[tail.method == m]
        ax.plot(
            d.frame,
            d.progress if i != 4 else d.gt_progress,
            marker=MARK[i],
            ms=2.2,
            lw=1.15,
            color=COLORS[i],
            ls=STY[i],
        )
    shade(ax)
    ax.set_ylabel("Progress along reference chord")
    finish(
        fig,
        "05_traj015_detail",
        "Trajectory 015   /   terminal motion and path reversal",
        "Open circles mark starts and crosses mark ends. Progress projects displacement onto the reference chord.\nThe shaded interval is frames 232–239. No local alignment is fitted.",
        range(5),
    )


def shade(ax):
    ax.set_xlim(224.6, 239.4)
    ax.set_xticks([225, 228, 231, 234, 237, 239])
    ax.set_xlabel("Frame ID")
    ax.axvspan(231.5, 239.4, color="#f7e7dc", zorder=-1)
    ax.grid(axis="y")
    ax.yaxis.set_major_locator(MaxNLocator(5))


def segment_curves(df):
    tail = df[df.trajectory == "traj_015"]
    for n, field, update, y, title in [
        ("06", "t_mm", "update_mm", "mm", "Position"),
        ("07", "r_deg", "update_deg", "degrees", "Rotation"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.5), layout="constrained")
        for i, m in enumerate(ARMS):
            d = tail[tail.method == m]
            for ax, v in zip(axes, [field, update]):
                ax.plot(
                    d.frame,
                    d[v],
                    color=COLORS[i],
                    ms=3,
                    lw=1.2,
                    marker=MARK[i],
                    ls=STY[i],
                )
        for ax, label in zip(axes, ["Error relative to reference", "Change from VGGT"]):
            shade(ax)
            ax.set_ylabel(label + " (" + y + ")")
            ax.set_ylim(bottom=-ax.get_ylim()[1] * 0.035)
        finish(
            fig,
            n + "_traj015_" + field,
            "Trajectory 015   /   " + title + " error and correction",
            "Shading marks the eight prespecified frames. The curves use the shared scene alignment.",
            range(4),
        )
    raw = tail[tail.method == "R0"]
    fig, ax = plt.subplots(1, 1, figsize=(7.1, 2.7), layout="constrained")
    ax.bar(
        raw.frame,
        100 * raw.depth_absrel_shared,
        width=0.68,
        color=[COLORS[0] if i < 232 else RED for i in raw.frame],
    )
    ax.set_ylabel("Depth AbsRel (%)")
    ax.set_xlabel("Frame ID")
    ax.set_xticks(raw.frame)
    ax.grid(axis="y")
    finish(
        fig,
        "07b_traj015_depth",
        "Trajectory 015   /   predicted depth error at 160 × 120",
        "All pose arms reuse exactly the same predicted depth. One global reference scale converts the depth units.\nRed denotes frames 232–239. Every positive reference pixel contributes.",
    )


def paired():
    x = load("pairs")
    x = x[(x.reference == "R0") & x.candidate.isin(ARMS[1:])]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.25), layout="constrained")
    for j, group in enumerate(["other202", "last8"]):
        df = x[x.subset == group].set_index("candidate").loc[ARMS[1:]]
        for i, (key, lab) in enumerate(
            [
                ("t_mm_delta_rmse", "Position (mm)"),
                ("r_deg_delta_rmse", "Rotation (degrees)"),
            ]
        ):
            ax = axes[i, j]
            v = -df[key]
            vals = np.arange(3)
            ax.barh(vals, v, color=COLORS[1:4], height=0.49)
            ax.set_yticks(vals, LABELS[1:4])
            ax.invert_yaxis()
            ax.axvline(0, color=INK, lw=0.65)
            ax.grid(axis="x")
            ax.set_xlabel(lab)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            lo = min(0, v.min())
            hi = max(0, v.max())
            span = max(hi - lo, 1.0e-6)
            ax.set_xlim(lo - span * 0.33, hi + span * 0.33)
            for pos, value in enumerate(v):
                ax.text(
                    value + np.sign(value) * span * 0.025,
                    pos,
                    f"{value:+.2f}",
                    ha="left" if value >= 0 else "right",
                    va="center",
                    fontsize=6.8,
                )
            if i == 0:
                ax.set_title(["Other 202 frames", "Prespecified 8 frames"][j])
    finish(
        fig,
        "08_normal_vs_tail",
        "RMSE reduction relative to global VGGT",
        "Positive means lower error. All models process every frame. Subsets are evaluated only after prediction.",
    )
    x = load("bins")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.4), layout="constrained")
    for ax, field, units in zip(
        axes, ["translation_mm", "rotation_deg"], ["mm", "degrees"]
    ):
        for j, m in enumerate(ARMS[1:], 1):
            d = x[(x.method == m) & (x.axis == field)]
            v = np.arange(len(d))
            ax.bar(
                v + 0.24 * (j - 2),
                d.gain_mean,
                width=0.22,
                color=COLORS[j],
                label=LABELS[j],
            )
        ax.set_xticks(
            v,
            [
                f"[{a:g}," + (f"{b:g})" if np.isfinite(b) else "∞)") + f"\nn={c}"
                for a, b, c in zip(d.low, d.high, d.frames)
            ],
            fontsize=6.55,
        )
        ax.set_xlabel("Initial error (" + units + ")")
        ax.set_ylabel("Mean reduction (" + units + ")")
        ax.axhline(0, color=INK, lw=0.7)
        ax.grid(axis="y")
        ax.yaxis.set_major_locator(MaxNLocator(5))
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.165 / fig.get_figheight()),
    )
    finish(
        fig,
        "09_error_bins",
        "Correction benefit by initial error",
        "Position and rotation use separate bins of the original VGGT errors. Positive means improvement.",
    )
    x = load("frames")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.45), layout="constrained")
    for ax, field, lab in zip(
        axes, ["t_mm", "r_deg"], ["Position error (mm)", "Rotation error (degrees)"]
    ):
        for i, m in enumerate(ARMS):
            v = np.sort(x[x.method == m][field])
            ax.step(
                v,
                100 * np.arange(1, len(v) + 1) / len(v),
                where="post",
                color=COLORS[i],
                ls=STY[i],
                lw=1.35,
            )
        ax.set(xlabel=lab, ylabel="Cumulative share (%)", xscale="log", ylim=(0, 103))
        ax.grid()
    finish(
        fig,
        "10_pose_error_cdf",
        "Distributions of absolute camera errors",
        "All 210 TRAIN cameras under the shared alignment. Horizontal axes are logarithmic.",
        range(4),
    )


def rpe():
    d = load("rpe")
    x = d[d.subset == "all210"]
    for n, v, lab, title in [
        ("11", "rpe_mm", "Translation RPE (mm)", "Translation"),
        ("12", "rpe_deg", "Rotation RPE (degrees)", "Rotation"),
    ]:
        fig, axes = plt.subplots(
            1, 3, figsize=(7.1, 3.15), layout="constrained", sharey=True
        )
        for j, ax in enumerate(axes, 1):
            for i, m in enumerate(["R0"] + [f"C{j}-R{k}" for k in range(1, 4)]):
                row = x[x.method == m]
                ax.plot(
                    row.k,
                    row[v],
                    marker=MARK[i],
                    ms=3.1,
                    color=COLORS[i],
                    ls=STY[i],
                    lw=1.2,
                )
            ax.set_xticks(row.k)
            ax.set_xlabel("Frame lag")
            ax.grid(axis="y")
            ax.set_title(
                ["C1   /   raw", "C2   /   normalized", "C3   /   radius kept"][j - 1]
            )
        axes[0].set_ylabel(lab)
        finish(
            fig,
            n + "_" + v,
            title + " error of relative motion within each track",
            "The six lags use 196, 182, 168, 140, 98 and 70 pairs. No pair crosses a trajectory boundary.",
            range(4),
        )


def radius():
    x = load("radius")
    fig, axes = plt.subplots(
        3, 1, figsize=(7.1, 4.65), layout="constrained", sharex=True, sharey=True
    )
    for j, ax in enumerate(axes, 1):
        ax.axhline(1, color=COLORS[0], ls=":", lw=1.0)
        for i in range(1, 4):
            d = x[x.method == f"C{j}-R{i}"]
            ax.plot(
                np.arange(len(d)) + (i - 2) * 0.15,
                d.ratio,
                ls="none",
                ms=4.4,
                marker=MARK[i],
                color=COLORS[i],
                label=LABELS[i],
            )
        ax.grid(axis="y")
        ax.set_ylabel(f"C{j} ratio")
        ax.yaxis.set_major_locator(MaxNLocator(4))
    axes[-1].set_xticks(range(14), [name[-3:] for name in d.trajectory])
    axes[-1].set_xlabel("TRAIN trajectory")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.165 / fig.get_figheight()),
    )
    finish(
        fig,
        "13_radius_ratios",
        "Change in RMS distance to the first camera of each track",
        "A ratio of one retains the VGGT radius. Each radius includes all 15 camera centres in the track.",
    )
    d = load("geometry")
    fig, axes = plt.subplots(
        1, 3, figsize=(7.1, 4.25), layout="constrained", sharey=True
    )
    ids = ["R0"] + [f"C{j}-R{k}" for j in range(1, 4) for k in range(1, 4)]
    y = np.arange(10)
    for ax, field, title in zip(
        axes,
        ["median_px", "median_abs_log_z", "within5_fraction"],
        ["Reprojection (px)", "Absolute log depth ratio", "Within 5 px (%)"],
    ):
        for n, sub in enumerate(["all", "cross", "within"]):
            a = d[d.held == sub].set_index("method").loc[ids]
            ax.scatter(
                a[field] * (100 if "fraction" in field else 1),
                y + 0.20 * (n - 1),
                color=COLORS[n],
                marker=MARK[n],
                s=12,
                linewidths=0.4,
                label=["All held pairs", "Across tracks", "Within tracks"][n],
            )
        ax.set_yticks(y, ids)
        ax.set_title(title, fontsize=7.8)
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        for k in [0.5, 3.5, 6.5]:
            ax.axhline(k, color=RULE, lw=0.6)
    axes[0].invert_yaxis()
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.165 / fig.get_figheight()),
    )
    finish(
        fig,
        "14_multiview",
        "Geometric consistency across held-out TRAIN image pairs",
        "Left and middle show medians over positive-depth matches. The right panel counts all matches in the denominator.",
    )


def main():
    pose_seal()
    x = load("frames")
    assert len(x) == 2100
    x = x[x.method.isin(ARMS)]
    with plt.rc_context(STYLE):
        trajectories(x)
        segment_curves(x)
        paired()
        rpe()
        radius()


if __name__ == "__main__":
    main()
