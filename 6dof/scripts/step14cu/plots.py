"""Step14C-U paper figures. Run only after all exports are sealed and scored.

V4 is the predefined direct counterpart to the Step14C V4 comparison.
The loss grid and the three validation trajectories are always shown in full.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from step14as.scoring import T, R, S, RT, RR, MT, MR, MS
from step14c.plots import (
    BLACK,
    GREY,
    GREEN,
    GOLD,
    BLUE,
    VIOLET,
    LIGHT,
    C,
    NET,
    SYMBOL,
    STYLE,
    STEPS,
    VARIANTS,
    TITLE,
    header,
)
from .run import ARMS, F, OUT, MAIN, OLD, RROOT

UNIT = "U0 is diagnostic only. One native VGGT unit is treated as one metre."
GAPS = [1, 2, 3, 5, 8, 10]
METRICS = {
    **TITLE,
    MT: TITLE[RT],
    MR: TITLE[RR],
    MS: "Relative shape RMSE",
}
# Direct methods for matched views of the predeclared V4 comparison.
DIRECT = [
    ("U0", "VGGT U0", GREY, "x"),
    ("U-D1-V0", "DeepLie V0", VIOLET, "D"),
    ("U-G1-V4", "Geometry V4", BLUE, "s"),
    ("U-M1-V4", "MLP V4", GOLD, "^"),
    ("U-D1-V4", "DeepLie V4", GREEN, "o"),
]


def read_csv(stem, root=OUT):
    return pd.read_csv(root / f"{stem}.csv")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(F / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.065)
    plt.close(fig)


def grid(table, field, source="U"):
    keys = [f"{source}-{a}1-{v}" for a in C for v in VARIANTS]
    return table.loc[keys, field].to_numpy().reshape(3, 6)


def direct(val):
    fig, axes = plt.subplots(
        1, 3, figsize=(7.12, 2.47), sharey=True, layout="constrained"
    )
    keys, names, colors, _ = zip(*DIRECT)
    for ax, field, fmt in zip(axes, [T, R, S], ["%.2f", "%.3f", "%.4f"]):
        values = val.loc[list(keys), field]
        bars = ax.barh(names, values, color=colors, height=0.58)
        ax.bar_label(bars, fmt=fmt, padding=2, fontsize=6.6)
        ax.set(xlabel=METRICS[field], xlim=(0, 1.45 * values.max()))
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(4))
    axes[0].invert_yaxis()
    fig.supxlabel(UNIT, fontsize=7)
    save(fig, "01_direct_refinement")


def matrix(ax, data, rows, title, signed=False):
    """Draw a vector mesh. Each panel uses its own numerical range."""
    if signed:
        limit = max(np.max(abs(data)), np.finfo(float).eps)
        norm = TwoSlopeNorm(0, -limit, limit)
        colors = [GOLD, "white", GREEN]
    else:
        norm = None
        colors = ["#F1F6F7", "#80C5B9", "#006660"]
    mesh = ax.pcolormesh(
        data,
        cmap=LinearSegmentedColormap.from_list("scores", colors),
        norm=norm,
        edgecolors="white",
        linewidth=0.55,
    )
    for (i, j), z in np.ndenumerate(data):
        shade = mesh.norm(z)
        ink = "white" if (shade > 0.79 or (signed and shade < 0.14)) else BLACK
        text = f"{z:+.2f}" if "mm" in title else f"{z:+.3f}"
        ax.text(
            j + 0.5,
            i + 0.5,
            text if signed else text[1:],
            color=ink,
            ha="center",
            va="center",
            fontsize=6.8,
        )
    ax.set(
        xticks=np.arange(6) + 0.5,
        xticklabels=VARIANTS,
        yticks=np.arange(len(rows)) + 0.5,
        yticklabels=rows,
        title=title,
    )
    ax.axvline(3, color="white", lw=2.25)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def heatmaps(val):
    for fields, name in [
        ((T, MT), "02_position_heatmap"),
        ((R, MR), "03_rotation_heatmap"),
    ]:
        fig, axes = plt.subplots(2, 1, figsize=(4.65, 3.82), layout="constrained")
        for ax, field in zip(axes, fields):
            matrix(ax, grid(val, field), list(NET.values()), METRICS[field])
        fig.supxlabel(
            "VAL    V0–V2 historical loss    V3–V5 balanced loss\nDarker cells indicate higher error within each panel.",
            fontsize=7,
        )
        save(fig, name)


def structure(val):
    fig, axes = plt.subplots(
        1, 3, figsize=(7.12, 2.93), layout="constrained", sharey=True
    )
    for ax, field, title in zip(
        axes, (T, R, S), ("Position gain (mm)", "Rotation gain (deg)", "Shape gain")
    ):
        g, m, d = grid(val, field)
        for offset, delta, label, color, marker in [
            (-0.23, g - m, "MLP vs geometry", GOLD, "^"),
            (0, g - d, "DeepLie vs geometry", GREEN, "o"),
            (0.23, m - d, "DeepLie vs MLP", VIOLET, "s"),
        ]:
            ax.scatter(
                delta,
                np.arange(6) + offset,
                s=17,
                color=color,
                marker=marker,
                edgecolor="white",
                lw=0.35,
                zorder=3,
                label=label,
            )
        ax.axvline(0, color=BLACK, lw=0.8)
        ax.axhline(2.5, color=LIGHT, lw=0.9)
        ax.set(yticks=range(6), yticklabels=VARIANTS, ylim=(5.6, -0.6), xlabel=title)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="x")
    header(fig, axes[0], 3, 0.11)
    fig.supxlabel(
        "Matched U inputs and loss configurations. A positive gain favors the first model.",
        fontsize=7,
    )
    save(fig, "04_structure")


def objectives(val):
    fig, axes = plt.subplots(1, 3, figsize=(7.12, 2.47), layout="constrained")
    for ax, field, title in zip(
        axes, (T, R, S), ("Position gain (mm)", "Rotation gain (deg)", "Shape gain")
    ):
        for i, (a, y) in enumerate(zip(C, grid(val, field))):
            ax.bar(
                np.arange(3) + 0.24 * (i - 1),
                y[:3] - y[3:],
                width=0.225,
                color=C[a],
                label=NET[a],
            )
        ax.axhline(0, color=BLACK, lw=0.75)
        ax.set(xticks=np.arange(3), xticklabels=["1.0", "0.1", "0"], ylabel=title)
        ax.grid(axis="y")
    header(fig, axes[0], 3)
    fig.supxlabel(
        "Correction penalty multiplier    ·    Positive gains favor gradient balancing.",
        fontsize=7,
    )
    save(fig, "05_gradient_balance")

    fig, axes = plt.subplots(
        2, 2, figsize=(7.12, 3.88), layout="constrained", sharex=True, sharey="row"
    )
    for i, k in enumerate((T, R)):
        for j, ax in enumerate(axes[i]):
            for a, y in zip(C, grid(val, k)):
                ax.plot(
                    np.arange(3),
                    y[3 * j : 3 * j + 3],
                    color=C[a],
                    marker=SYMBOL[a],
                    label=NET[a],
                )
            ax.set_xticks(np.arange(3), ["1.0", "0.1", "0"])
            ax.grid(axis="y")
            if not j:
                ax.set_ylabel(METRICS[k])
            if not i:
                ax.set_title(["Historical pose loss", "Balanced pose loss"][j])
    header(fig, axes[0, 0], 3, 0.085)
    fig.supxlabel("Correction penalty multiplier", fontsize=8)
    save(fig, "06_regularization")


def sources(val, r):
    fig, axes = plt.subplots(
        3, 3, figsize=(7.12, 4.85), layout="constrained", sharex=True, sharey="row"
    )
    for i, field in enumerate([T, R, S]):
        uvals, rvals = grid(val, field), grid(r, field, "R")
        for j, a in enumerate(C):
            ax = axes[i, j]
            ax.axvline(2.5, color=LIGHT, lw=1)
            for x, (u, y) in enumerate(zip(uvals[j], rvals[j])):
                ax.plot([x, x], [u, y], color=GREY, lw=0.9)
            ax.scatter(
                np.arange(6),
                uvals[j],
                color=VIOLET,
                marker="s",
                s=15,
                label="U  ·  raw input",
                zorder=3,
            )
            ax.scatter(
                np.arange(6),
                rvals[j],
                color=GREEN,
                marker="o",
                s=15,
                label="R  ·  radius recovery",
                zorder=3,
            )
            ax.set_xticks(np.arange(6), VARIANTS)
            ax.grid(axis="y")
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if not i:
                ax.set_title(NET[a])
            if not j:
                ax.set_ylabel(METRICS[field])
    header(fig, axes[0, 0], 2, 0.07)
    fig.supxlabel(
        "VAL    Each vertical segment joins the same architecture and loss configuration.",
        fontsize=7,
    )
    save(fig, "07_raw_vs_radius")


def projection(val):
    block = (
        read_csv("scale_decomposition")
        .query("split=='VAL' and trajectory=='ALL'")
        .set_index("method")
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(7.12, 2.95), layout="constrained", sharex=True, sharey=True
    )
    for a, ax in zip(C, axes):
        keys = ["U0"] + [f"U-{a}1-{v}" for v in VARIANTS]
        d = block.loc[keys]
        first = d.removable_rms_mm.pow(2) / 1000
        rest = d.residual_rms_mm.pow(2) / 1000
        np.testing.assert_allclose(
            first + rest, val.loc[keys, T].pow(2) / 1000, rtol=1e-6
        )
        ax.barh(
            ["U0", *VARIANTS], first, height=0.61, color=BLUE, label="Scale-removable"
        )
        ax.barh(
            ["U0", *VARIANTS],
            rest,
            left=first,
            height=0.61,
            color=GOLD,
            label="Residual",
        )
        ax.grid(axis="x")
        ax.set(title=NET[a], xlabel="Position MSE (10³ mm²)")
        ax.xaxis.set_major_locator(MaxNLocator(4))
    axes[0].invert_yaxis()
    header(fig, axes[0], 2, 0.11)
    fig.supxlabel(
        "Single-factor projection after freezing, computed per trajectory.\n" + UNIT,
        fontsize=7,
    )
    save(fig, "08_scale_decomposition")


def motion(rpe):
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.82), layout="constrained")
    for ax, k in zip(axes, [RT, RR]):
        for a, label, color, marker in DIRECT:
            rows = rpe[rpe.method == a].sort_values("k")
            assert rows.k.tolist() == GAPS
            ax.plot(
                rows.k,
                rows[k],
                color=color,
                marker=marker,
                lw=1.15,
                ms=3.4,
                ls="--" if a == "U0" else "-",
                label=label,
            )
        ax.grid(axis="y")
        ax.set(xticks=GAPS, xlabel="Frame gap", ylabel=METRICS[k])
    header(fig, axes[0], 5)
    fig.supxlabel("Supervision only at gap 1. " + UNIT, fontsize=7)
    save(fig, "09_rpe")


def trajectories(arrays, gt):
    """Keep native first-camera coordinates. No GT fit or per-path rescaling."""
    assert len(gt) == 3
    fig = plt.figure(figsize=(7.16, 3.22))
    fig.subplots_adjust(left=0.04, right=0.967, bottom=0.22, top=0.795, wspace=0.22)
    for i, name in enumerate(sorted(gt)):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        tracks = [("GT", gt[name], BLACK, "", "--")]
        for key, label, color, marker in DIRECT:
            if key != "U-G1-V4":
                tracks.append(
                    (
                        label,
                        arrays["VAL_" + key][name],
                        color,
                        marker,
                        ":" if key == "U0" else "-",
                    )
                )
        xyz = np.concatenate([p[:, :3, 3] for _, p, *_ in tracks])
        for label, p, color, marker, style in tracks:
            ax.plot(
                *p[:, :3, 3].T,
                label=label,
                color=color,
                ls=style,
                marker=marker,
                ms=2.4,
                markevery=2,
                lw=1.25 if label == "GT" else 1,
                markeredgewidth=0.7,
            )
        mid = 0.5 * (xyz.max(0) + xyz.min(0))
        half = 0.56 * np.ptp(xyz, axis=0).max()
        for v, lim in zip(mid, [ax.set_xlim, ax.set_ylim, ax.set_zlim]):
            lim(v - half, v + half)
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.set_major_locator(MaxNLocator(3))
            axis.labelpad = -4
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=24, azim=-56)
        ax.set_proj_type("ortho")
        ax.tick_params(labelsize=6, pad=-1)
        ax.set(xlabel="x", ylabel="y", zlabel="z", title=name)
    fig.legend(
        *ax.get_legend_handles_labels(), ncol=5, loc="upper center", columnspacing=1.1
    )
    fig.supxlabel(
        "First-camera coordinates (m). Equal axis units per panel. No fitted alignment.\n"
        + UNIT,
        fontsize=7,
    )
    save(fig, "10_trajectories")


def series(ax, v, x, y, markers=False):
    color = [BLUE, GOLD, GREEN][v % 3]
    ax.plot(
        x,
        y,
        lw=1.05,
        label=f"V{v}",
        ls="-" if v < 3 else "--",
        color=color,
        marker=["o", "^", "s"][v % 3] if markers else None,
        markersize=3.1,
        fillstyle="full" if v < 3 else "none",
    )


def training():
    fig, axes = plt.subplots(
        2, 3, figsize=(7.12, 4.0), layout="constrained", sharex=True
    )
    for j, a in enumerate(C):
        for v in range(6):
            log = read_csv(f"U-{a}1-V{v}_pilot")
            assert log.step.tolist() == list(range(1, 1001))
            for ax, field in zip(axes[:, j], ["total", "pre"]):
                series(ax, v, log.step, log[field].rolling(50).mean())
        for ax in axes[:, j]:
            ax.set(yscale="log", xticks=[0, 250, 500, 750, 1000])
            ax.grid(axis="y")
        axes[0, j].set_title(NET[a])
    axes[0, 0].set_ylabel("Weighted loss")
    axes[1, 0].set_ylabel("Gradient norm before clipping")
    header(fig, axes[0, 0], 6, 0.08)
    fig.supxlabel(
        "TRAIN step    ·    50-step means. Loss weights differ across architectures.",
        fontsize=7,
    )
    save(fig, "11_training")


def history(val, r):
    old = read_csv("val_pose_metrics", OLD).set_index("method")
    # Always use the archived U scores for Step14B, checking the independent replay.
    source = [
        ("14B   U V0", old, "U-{}1", GREY, "o"),
        ("14C-U   U V4", val, "U-{}1-V4", VIOLET, "s"),
        ("14C   R V0", r, "R-{}1-V0", BLUE, "^"),
        ("14C   R V4", r, "R-{}1-V4", GREEN, "D"),
    ]
    fig, axes = plt.subplots(
        2, 3, figsize=(7.12, 4.3), layout="constrained", sharex=True
    )
    for ax, field in zip(axes.flat, [T, R, S, MT, MR, MS]):
        archived = old.loc[[f"U-{a}1" for a in C], field]
        np.testing.assert_allclose(archived, grid(val, field)[:, 0], atol=1e-9, rtol=0)
        for j, (label, d, pattern, color, marker) in enumerate(source):
            vals = d.loc[[pattern.format(a) for a in C], field]
            ax.scatter(
                np.arange(3) + 0.14 * (j - 1.5),
                vals,
                color=color,
                marker=marker,
                label=label,
                s=20,
            )
        ax.set(
            xticks=range(3),
            xticklabels=["Geometry", "MLP", "DeepLie"],
            title=METRICS[field],
            xlim=(-0.45, 2.45),
        )
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y")
    header(fig, axes[0, 0], 4, 0.08)
    fig.supxlabel(
        "U uses raw inputs. R uses radius recovery. Compare each input under matched losses.",
        fontsize=7,
    )
    save(fig, "12_history")


def differences(rpe):
    paths = read_csv("per_trajectory_metrics").query("split=='VAL'")
    fig, axes = plt.subplots(2, 2, figsize=(7.12, 4.45), layout="constrained")
    for i, (source, index, fields) in enumerate(
        [(paths, "trajectory", [T, R]), (rpe, "k", [RT, RR])]
    ):
        for ax, field in zip(axes[i], fields):
            table = source.pivot(
                index=index, columns="method", values=field
            ).sort_index()
            assert len(table) == (6 if i else 3)
            delta = np.array(
                [table["U-M1-" + v] - table["U-D1-" + v] for v in VARIANTS]
            ).T
            matrix(
                ax,
                delta,
                table.index,
                METRICS[field].replace(" (", " gain ("),
                signed=True,
            )
            if i:
                ax.set_ylabel("Frame gap")
    fig.supxlabel(
        "MLP error minus DeepLie error. Positive values favor DeepLie. Color scales vary by panel.",
        fontsize=7,
    )
    save(fig, "13_paired_changes")


def probes():
    data = read_csv("gradient_diagnostics")
    fig, axes = plt.subplots(
        2, 3, figsize=(7.12, 4.1), layout="constrained", sharex=True, sharey="row"
    )
    for j, a in enumerate(C):
        for v in range(6):
            rows = data[data.method == f"U-{a}1-V{v}"]
            weighted = rows.pivot(index="step", columns="term", values="weighted").loc[
                STEPS
            ]
            corr = rows[rows.term == "corr"].set_index("step").loc[STEPS, "cos_pose"]
            series(axes[0, j], v, STEPS, weighted.translation / weighted.rotation, True)
            series(axes[1, j], v, STEPS, corr, True)
        axes[0, j].set(title=NET[a], yscale="log")
        axes[0, j].axhline(1, color=GREY, lw=0.7)
        axes[1, j].set_ylim(-1.05, 1.05)
        axes[1, j].axhline(0, color=GREY, lw=0.7)
        for ax in axes[:, j]:
            ax.set_xticks([0, 250, 500, 750, 1000])
            ax.grid(axis="y")
    axes[0, 0].set_ylabel("Weighted T/R gradient ratio")
    axes[1, 0].set_ylabel("Penalty–pose gradient cosine")
    header(fig, axes[0, 0], 6, 0.08)
    fig.supxlabel(
        "Full TRAIN probes by step. Raw cosine is diagnostic for zero-weight penalties V2 and V5.",
        fontsize=7,
    )
    save(fig, "14_gradient_probes")


def direction():
    d = read_csv("motion_direction").query("split=='VAL'")
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 3.05), layout="constrained")
    for j, (a, label, color, marker) in enumerate(DIRECT):
        q = d.query("method==@a and trajectory!='ALL' and k==1").sort_values(
            "trajectory"
        )
        axes[0].plot(
            np.arange(len(q)) + (j - 2) * 0.085,
            q.rms_center_size_ratio,
            color=color,
            marker=marker,
            ls="none",
            label=label,
        )
        gap = d.query("method==@a and trajectory=='ALL'").sort_values("k")
        axes[1].plot(
            gap.k,
            gap.direction_rms_deg,
            marker=marker,
            color=color,
            ls="--" if a == "U0" else "-",
            lw=1.15,
            label=label,
        )
    axes[0].set(
        xticks=range(3),
        xticklabels=q.trajectory,
        ylim=(0, 1.25),
        ylabel="RMS centre distance / reference RMS",
    )
    axes[0].axhline(1, color=BLACK, lw=0.85, ls=":")
    axes[1].set(xticks=GAPS, xlabel="Frame gap", ylabel="Displacement angle RMSE (deg)")
    for ax in axes:
        ax.grid(axis="y")
    header(fig, axes[1], 5, 0.13)
    fig.supxlabel(
        "Post hoc size and direction diagnostics. The dotted line marks unit ratio.\n"
        + UNIT,
        fontsize=7,
    )
    save(fig, "15_size_and_direction")


def main():
    from .evaluate import frozen_arrays, labels

    arrays = frozen_arrays()
    gt = labels(arrays, "VAL")
    val = read_csv("val_pose_metrics").set_index("method")
    radius = read_csv("val_pose_metrics", RROOT).set_index("method")
    assert set(ARMS) == set(MAIN) == {f"U-{a}1-{v}" for a in C for v in VARIANTS}
    assert set(val.index) == {"U0", *MAIN} and val.index.is_unique
    assert radius.index.is_unique
    rpe = read_csv("multihorizon_rpe").query("split=='VAL' and trajectory=='ALL'")
    F.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        direct(val)
        heatmaps(val)
        structure(val)
        objectives(val)
        sources(val, radius)
        projection(val)
        motion(rpe)
        trajectories(arrays, gt)
        training()
        history(val, radius)
        differences(rpe)
        probes()
        direction()


if __name__ == "__main__":
    main()
