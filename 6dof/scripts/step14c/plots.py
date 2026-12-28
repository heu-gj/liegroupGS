"""Step14C. Render only sealed predictions and the complete published summaries.

Run python -m step14c.plots after evaluation and latent analysis. V0 is
the historical training rule. Detail views hold regularization fixed and
compare V0 with V3 (balanced). They never select models by their VAL score.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from step14as.scoring import T, R, S, RT, RR
from .run import ARMS, F, MASKS, OUT, SCALE

BLACK = "#162839"
GREY = "#738391"
BLUE = "#2862A4"
GOLD = "#BB511E"
GREEN = "#00756B"
VIOLET = "#805399"
LIGHT = "#D5DFE6"
C = {"G": BLUE, "M": GOLD, "D": GREEN}
SYMBOL = {"G": "s", "M": "^", "D": "o"}
NET = {"G": "Geometry", "M": "Latent MLP", "D": "DeepLie"}
TITLE = {
    T: "Position RMSE (mm)",
    R: "Rotation RMSE (deg)",
    S: "Shape RMSE",
    RT: "Translation RPE (mm)",
    RR: "Rotation RPE (deg)",
}
VARIANTS = [f"V{i}" for i in range(6)]
V0 = [f"R-{a}1-V0" for a in C]
MASKED = ["R-D1-" + m for m in MASKS] + [V0[2]]
GRID = "VAL  /  V0–V2  Historical pose loss      V3–V5  Balanced pose loss"
STEPS = [0, 100, 250, 500, 750, 1000]
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "font.weight": "normal",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.titlesize": 8,
    "axes.titleweight": "semibold",
    "axes.titlepad": 7,
    "axes.labelsize": 8,
    "axes.labelcolor": BLACK,
    "text.color": BLACK,
    "axes.axisbelow": True,
    "axes.edgecolor": GREY,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.size": 2.7,
    "ytick.major.size": 2.7,
    "grid.color": LIGHT,
    "grid.linewidth": 0.55,
    "grid.alpha": 0.8,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "mathtext.fontset": "dejavusans",
    "axes.formatter.useoffset": False,
    "lines.linewidth": 1.25,
    "lines.markersize": 3.8,
}


def read_csv(name):
    return pd.read_csv(OUT / f"{name}.csv")


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(F / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.065)
    plt.close(fig)


def header(fig, axis, ncol, pad=0.14):
    """Dedicate a top margin to a shared legend for multi-panel figures."""
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 1.0 - pad))
    fig.legend(
        *axis.get_legend_handles_labels(),
        loc="upper center",
        ncol=ncol,
        columnspacing=1.35,
        handletextpad=0.45,
        borderaxespad=0.05,
    )


def factorial(val, field):
    return np.array([[val.at[f"R-{a}1-{v}", field] for v in VARIANTS] for a in C])


def profiles(val):
    for idx, key, file in [(1, T, "position"), (2, R, "rotation")]:
        fig, ax = plt.subplots(figsize=(3.46, 2.5), layout="constrained")
        rows = np.arange(6)
        for j, (a, values) in enumerate(zip(C, factorial(val, key))):
            ax.scatter(
                values,
                rows + 0.21 * (j - 1),
                s=18,
                color=C[a],
                marker=SYMBOL[a],
                label=NET[a],
                zorder=3,
                lw=0.45,
            )
        ax.axvline(val.loc["R0", key], color=GREY, ls="--", lw=1, label="R0")
        ax.axhline(2.5, color=LIGHT, lw=1)
        ax.set_yticks(rows, VARIANTS)
        ax.set_ylim(5.58, -0.58)
        ax.set_xlabel(TITLE[key])
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(6))
        header(fig, ax, 4)
        save(fig, f"{idx:02d}_{file}")


def bar_panels(val, keys, names, colors, fields, stem):
    fig, axes = plt.subplots(
        1,
        len(fields),
        figsize=(7.12, 1.18 + 0.25 * len(keys)),
        layout="constrained",
        sharey=True,
    )
    for ax, k in zip(axes, fields):
        heights = val.loc[keys, k]
        bars = ax.barh(names, heights, color=colors, height=0.57)
        ax.bar_label(
            bars, fmt={T: "%.2f", R: "%.3f", S: "%.4f"}[k], padding=2, fontsize=6.6
        )
        ax.set_xlabel(TITLE[k])
        ax.set_xlim(0, heights.max() * 1.45)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="x")
    axes[0].invert_yaxis()
    save(fig, stem)


def masks(val, paths):
    bar_panels(
        val,
        MASKED,
        ["Mask all", "Latent only", "Residual only", "Both"],
        [GREY, BLUE, GOLD, GREEN],
        [T, R, S],
        "03_latent_mask",
    )
    # Incremental value of enabling the residual under each latent input choice.
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.45), layout="constrained")
    for ax, field, unit in zip(
        axes, [T, R], ["Position gain (mm)", "Rotation gain (deg)"]
    ):
        table = paths.pivot(index="trajectory", columns="method", values=field)
        table.loc["Pooled"] = val[field]
        tick = np.arange(len(table))
        for j, (base, target, name) in enumerate(
            [(0, 2, "Latent masked"), (1, 3, "Latent visible")]
        ):
            ax.barh(
                tick + 0.17 * (2 * j - 1),
                table[MASKED[base]] - table[MASKED[target]],
                height=0.31,
                color=[GOLD, GREEN][j],
                label=name,
            )
        ax.set_yticks(tick, table.index)
        ax.invert_yaxis()
        ax.set_xlabel(unit)
        ax.grid(axis="x")
        ax.axvline(0, color=BLACK, lw=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    header(fig, axes[0], 2)
    fig.supxlabel(
        "Adding the motion residual to the head  /  Positive values indicate lower error",
        fontsize=7,
    )
    save(fig, "04_motion_residual")


def gains(val):
    fig, axes = plt.subplots(1, 3, figsize=(7.12, 2.48), layout="constrained")
    for ax, k, title in zip(
        axes, [T, R, S], ["Position (mm)", "Rotation (deg)", "Shape"]
    ):
        _, mlp, lie = factorial(val, k)
        delta = mlp - lie
        ax.barh(VARIANTS, delta, color=np.where(delta > 0, GREEN, GOLD), height=0.59)
        ax.axvline(0, color=BLACK, lw=0.8)
        ax.grid(axis="x")
        ax.set_xlabel(title)
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(4))
    fig.suptitle(
        "MLP error minus DeepLie error  /  Positive values favor DeepLie", fontsize=8
    )
    save(fig, "05_group_action")

    fig, axes = plt.subplots(1, 3, figsize=(7.12, 2.4), layout="constrained")
    for ax, k, title in zip(
        axes, [T, R, S], ["Position gain (mm)", "Rotation gain (deg)", "Shape gain"]
    ):
        for i, (a, v) in enumerate(zip(C, factorial(val, k))):
            ax.bar(
                np.arange(3) + 0.24 * (i - 1),
                v[:3] - v[3:],
                width=0.225,
                color=C[a],
                label=NET[a],
            )
        ax.axhline(0, color=BLACK, lw=0.75)
        ax.set_xticks(np.arange(3), ["1.0", "0.1", "0"])
        ax.set_ylabel(title)
        ax.grid(axis="y")
    header(fig, axes[0], 3)
    fig.supxlabel(
        "Regularization multiplier  /  Positive gains favor gradient balancing",
        fontsize=7,
    )
    save(fig, "06_gradient_balance")

    fig, axes = plt.subplots(
        2, 2, figsize=(7.12, 3.96), layout="constrained", sharex=True, sharey="row"
    )
    for i, k in enumerate([T, R]):
        for j, ax in enumerate(axes[i]):
            for a, y in zip(C, factorial(val, k)):
                ax.plot(
                    np.arange(3),
                    y[3 * j : 3 * j + 3],
                    color=C[a],
                    marker=SYMBOL[a],
                    label=NET[a],
                )
            ax.set_xticks(np.arange(3), ["1.0", "0.1", "0"])
            ax.grid(axis="y")
            if j == 0:
                ax.set_ylabel(TITLE[k])
            if i == 0:
                ax.set_title(["Historical pose loss", "Balanced pose loss"][j])
    header(fig, axes[0, 0], 3, 0.085)
    fig.supxlabel("Correction regularization multiplier", fontsize=8)
    save(fig, "07_regularization")


def heatmaps(val):
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 3.73), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("teal", ["#F1F6F7", "#80C5B9", "#006660"])
    for ax, k in zip(axes.flat, [T, R, RT, RR]):
        field = {RT: "motion_rmse_mm", RR: "motion_rmse_deg"}.get(k, k)
        mat = factorial(val, field)
        # pcolormesh keeps the cells vectorized in the PDF.
        image = ax.pcolormesh(mat, cmap=cmap, edgecolors="white", linewidth=0.5)
        ax.set_xticks(np.arange(6) + 0.5, VARIANTS)
        ax.set_yticks(np.arange(3) + 0.5, list(NET.values()))
        ax.invert_yaxis()
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for (i, j), v in np.ndenumerate(mat):
            text = f"{v:.1f}" if k in [T, RT] else f"{v:.3f}"
            ax.text(
                j + 0.5,
                i + 0.5,
                text,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if image.norm(v) > 0.72 else BLACK,
            )
        ax.axvline(3, color="white", lw=2.2)
        ax.set_title(TITLE[k])
    fig.supxlabel(
        GRID + "  /  Darker cells indicate higher error within a panel", fontsize=7
    )
    save(fig, "08_factorial")


def gradient_plots():
    d = read_csv("gradient_diagnostics")
    fig, axes = plt.subplots(
        2, 3, figsize=(7.15, 3.97), sharex=True, sharey=True, layout="constrained"
    )
    for j, a in enumerate(C):
        for i, v in enumerate(["V0", "V3"]):
            ax = axes[i, j]
            data = d[d.method == f"R-{a}1-{v}"]
            for t, label, c, m in [
                ("translation", "Translation", BLUE, "o"),
                ("rotation", "Rotation", GOLD, "s"),
            ]:
                sel = data[data.term == t].set_index("step").loc[STEPS]
                ax.plot(STEPS, sel.weighted, marker=m, color=c, label=label)
            ax.set_yscale("log")
            ax.set_xticks([0, 250, 500, 750, 1000])
            ax.grid(axis="y")
            ax.set_title(f"{NET[a]}  /  {v}")
    fig.supylabel("Weighted gradient norm before clipping", fontsize=8)
    fig.supxlabel("TRAIN step", fontsize=8)
    header(fig, axes[0, 0], 2, 0.08)
    save(fig, "09_gradient_norms")

    fig, axes = plt.subplots(
        1, 3, figsize=(7.12, 2.55), sharey=True, layout="constrained"
    )
    data = read_csv("gradient_cosine")
    data = data[(data.left == "corr") & (data.right == "pose")]
    for ax, a in zip(axes, C):
        for v in range(6):
            sub = data[data.method == f"R-{a}1-V{v}"].set_index("step").loc[STEPS]
            ax.plot(
                STEPS,
                sub["cos"],
                ls="-" if v < 3 else "--",
                color=[BLUE, GOLD, GREEN][v % 3],
                marker=["o", "^", "s"][v % 3],
                markersize=3,
                fillstyle="full" if v < 3 else "none",
                label=f"V{v}",
            )
        ax.set(title=NET[a], ylim=(-1.06, 1.06), xticks=[0, 250, 500, 750, 1000])
        ax.axhline(0, color=GREY, lw=0.8)
        ax.grid(axis="y")
    axes[0].set_ylabel("Cosine of raw gradients")
    fig.supxlabel(
        "TRAIN step  /  Correction penalty versus pose loss. V2 and V5 have zero penalty weight.",
        fontsize=7,
    )
    header(fig, axes[0], 6)
    save(fig, "10_gradient_cosine")


def latent_plots():
    stats = (
        read_csv("latent_statistics")
        .query("split=='VAL' and stage=='corrected'")
        .set_index("method")
    )
    jac = read_csv("latent_jacobian").query("split=='VAL' and stage=='corrected'")
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.62), layout="constrained")
    for i, a in enumerate("MD"):
        ranks = stats.loc[[f"R-{a}1-{v}" for v in VARIANTS], "effective_rank"]
        axes[0].scatter(
            np.arange(6) + 0.09 * (2 * i - 1),
            ranks,
            color=C[a],
            marker=SYMBOL[a],
            label=NET[a],
            s=20,
        )
        table = jac[jac.method == f"R-{a}1-V0"]
        assert len(table) == 45
        box = axes[1].boxplot(
            [table[f"sv{k}"] for k in range(1, 7)],
            positions=np.arange(1, 7) + 0.16 * (2 * i - 1),
            widths=0.27,
            manage_ticks=False,
            patch_artist=True,
            medianprops={"color": BLACK},
            flierprops={"marker": "o", "markersize": 2, "markeredgecolor": C[a]},
            whiskerprops={"color": C[a]},
            capprops={"color": C[a]},
        )
        for b in box["boxes"]:
            b.set(facecolor=C[a], edgecolor=C[a], alpha=0.65)
    axes[0].set(
        xticks=range(6),
        xticklabels=VARIANTS,
        ylabel="Latent effective rank",
        xlabel="Loss configuration",
    )
    axes[1].set(
        xticks=range(1, 7),
        ylabel="Singular value",
        xlabel="Encoder Jacobian index  /  V0",
        yscale="log",
    )
    for ax in axes:
        ax.grid(axis="y")
    header(fig, axes[0], 2)
    save(fig, "11_latent_rank")

    frames = read_csv("latent_frames").query("split=='VAL' and method=='R-D1-V0'")
    assert len(frames) == 42
    fig, axes = plt.subplots(2, 2, figsize=(7.12, 4.57), layout="constrained")
    for i, stage in enumerate(["input", "gain"]):
        for j, error in enumerate(["translation_mm", "rotation_deg"]):
            ax = axes[i, j]
            x, y = f"residual_{stage}", f"{error}_{stage}"
            for (_, g), color, marker in zip(
                frames.groupby("trajectory"), C.values(), SYMBOL.values()
            ):
                ax.scatter(
                    g[x],
                    g[y],
                    s=13,
                    color=color,
                    marker=marker,
                    alpha=0.85,
                    label=g.trajectory.iat[0],
                )
            if i:
                ax.axhline(0, lw=0.7, color=GREY)
                ax.axvline(0, lw=0.7, color=GREY)
            ax.grid(True)
            ax.ticklabel_format(
                axis="x", style="sci", scilimits=(-2, 3), useMathText=True
            )
            ax.set_xlabel(["Input latent residual", "Decrease in latent residual"][i])
            ax.set_ylabel(
                [
                    ["Position error (mm)", "Rotation error (deg)"],
                    ["Position gain (mm)", "Rotation gain (deg)"],
                ][i][j]
            )
            rho = frames[x].rank().corr(frames[y].rank())
            ax.set_title(f"Spearman ρ = {rho:+.3f}")
    header(fig, axes[0, 0], 3, 0.08)
    fig.supxlabel(
        "DeepLie V0  /  Adjacent motion, 42 non-anchor frames. Gain equals input error minus output error.",
        fontsize=7,
    )
    save(fig, "12_residual_error")


def scale_plots(val):
    keys = ["R0", SCALE, *V0]
    bar_panels(
        val,
        keys,
        ["R0", "Scale only", "Geometry V0", "MLP V0", "DeepLie V0"],
        [GREY, VIOLET, BLUE, GOLD, GREEN],
        [T, R, S],
        "13_scale_only",
    )
    decomp = (
        read_csv("scale_decomposition")
        .query("split=='VAL' and trajectory=='ALL'")
        .set_index("method")
    )
    labels = ["R0", "Scale only", "MLP V0"] + [f"DeepLie {v}" for v in VARIANTS]
    d = decomp.loc[["R0", SCALE, V0[1]] + [f"R-D1-{v}" for v in VARIANTS]]
    scale = d.removable_rms_mm**2 / 1000
    residual = d.residual_rms_mm**2 / 1000
    np.testing.assert_allclose(
        scale + residual, val.loc[d.index, T] ** 2 / 1000, rtol=1e-6
    )
    fig, ax = plt.subplots(figsize=(4.9, 3.45), layout="constrained")
    ax.barh(labels, scale, color=BLUE, height=0.58, label="Scale-removable")
    ax.barh(labels, residual, left=scale, color=GOLD, height=0.58, label="Residual")
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.set_xlabel("Position MSE (10³ mm²)")
    header(fig, ax, 2, 0.10)
    fig.supxlabel("Post hoc single-factor projection on each trajectory", fontsize=7)
    save(fig, "14_scale_decomposition")


def trajectories(arrays, gt):
    assert len(gt) == 3
    fig = plt.figure(figsize=(7.16, 3.12))
    fig.subplots_adjust(left=0.04, right=0.967, bottom=0.19, top=0.795, wspace=0.22)
    for i, name in enumerate(sorted(gt)):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        tracks = {
            "GT": gt[name],
            **{a: arrays["VAL_" + a][name] for a in ["R0", SCALE, V0[1], V0[2]]},
        }
        for (method, p), color, style, marker, title in zip(
            tracks.items(),
            [BLACK, GREY, VIOLET, GOLD, GREEN],
            ["--", ":", "-.", "-", "-"],
            ["", "x", "^", "s", "o"],
            ["GT", "R0", "Scale only", "MLP V0", "DeepLie V0"],
        ):
            ax.plot(
                *p[:, :3, 3].T,
                label=title,
                color=color,
                ls=style,
                marker=marker,
                ms=2.4,
                markevery=2,
                lw=1.25 if method == "GT" else 1.0,
                markeredgewidth=0.7,
            )
        xyz = np.concatenate([p[:, :3, 3] for p in tracks.values()])
        mid = 0.5 * (xyz.max(0) + xyz.min(0))
        half = 0.56 * np.ptp(xyz, axis=0).max()
        for v, lim in zip(mid, [ax.set_xlim, ax.set_ylim, ax.set_zlim]):
            lim(v - half, v + half)
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.set_major_locator(MaxNLocator(3))
            axis.labelpad = -4.0
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=24, azim=-56)
        ax.set_proj_type("ortho")
        ax.tick_params(labelsize=6, pad=-1.0)
        ax.set(xlabel="x", ylabel="y", zlabel="z", title=name)
    fig.legend(
        *ax.get_legend_handles_labels(), ncol=5, loc="upper center", columnspacing=1.1
    )
    fig.supxlabel(
        "First-camera coordinates (m)  /  No fitted alignment. Equal axis units within each panel.",
        fontsize=7,
    )
    save(fig, "15_trajectories")


def motion_curves():
    h = read_csv("multihorizon_rpe").query("split=='VAL' and trajectory=='ALL'")
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.85), layout="constrained")
    for ax, k in zip(axes, [RT, RR]):
        for a, color, marker, name in zip(
            ["R0", SCALE, *V0],
            [GREY, VIOLET, BLUE, GOLD, GREEN],
            ["x", "D", "s", "^", "o"],
            ["R0", "Scale only", "Geometry V0", "MLP V0", "DeepLie V0"],
        ):
            rows = h[h.method == a].sort_values("k")
            assert rows.k.tolist() == [1, 2, 3, 5, 8, 10]
            ax.plot(
                rows.k,
                rows[k],
                lw=1.15,
                marker=marker,
                ms=3.5,
                color=color,
                ls="--" if a in ("R0", SCALE) else "-",
                label=name,
            )
        ax.grid(axis="y")
        ax.set(xticks=[1, 2, 3, 5, 8, 10], xlabel="Frame gap", ylabel=TITLE[k])
    header(fig, axes[0], 5)
    fig.supxlabel("Scale only retains the R0 rotation curve.", fontsize=7)
    save(fig, "16_rpe")

    fig, axes = plt.subplots(
        2, 3, figsize=(7.12, 3.98), layout="constrained", sharex=True
    )
    for j, a in enumerate(C):
        for i in [0, 1]:
            ax = axes[i, j]
            for v in range(i * 3, i * 3 + 3):
                rows = read_csv(f"R-{a}1-V{v}_pilot")
                assert len(rows) == 1000
                ax.plot(
                    rows.step,
                    rows.total.rolling(50).mean(),
                    lw=1,
                    color=[BLUE, GOLD, GREEN][v % 3],
                    ls=["-", "--", "-."][v % 3],
                    label=["1.0×", "0.1×", "0×"][v % 3],
                )
            ax.set_title(NET[a] + "  /  " + ["P0", "P1"][i])
            ax.set_xticks([0, 250, 500, 750, 1000])
            ax.grid(axis="y")
    header(fig, axes[0, 0], 3, 0.08)
    fig.supylabel("Weighted loss, 50-step mean", fontsize=8)
    fig.supxlabel(
        "TRAIN step  /  Lines show penalty multipliers. Loss weights differ across models.",
        fontsize=7,
    )
    save(fig, "17_convergence")


def paired_changes():
    """VAL diagnostics for every V. Show all paths and all six evaluation gaps."""
    paths = read_csv("per_trajectory_metrics").query("split=='VAL'")
    rpe = read_csv("multihorizon_rpe").query("split=='VAL' and trajectory=='ALL'")
    fig, axes = plt.subplots(2, 2, figsize=(7.12, 4.45), layout="constrained")
    for i, (data, column, fields) in enumerate(
        [(paths, "trajectory", [T, R]), (rpe, "k", [RT, RR])]
    ):
        for j, field in enumerate(fields):
            ax = axes[i, j]
            mat = data.pivot(index=column, columns="method", values=field)
            delta = np.array([mat["R-M1-" + v] - mat["R-D1-" + v] for v in VARIANTS]).T
            # A shared zero and symmetric scale within each subplot.
            from matplotlib.colors import TwoSlopeNorm

            cmap = LinearSegmentedColormap.from_list("paired", [GOLD, "white", GREEN])
            lim = np.max(abs(delta))
            ax.pcolormesh(
                np.arange(7) - 0.5,
                np.arange(len(mat) + 1) - 0.5,
                delta,
                cmap=cmap,
                norm=TwoSlopeNorm(0, -lim, lim),
            )
            ax.invert_yaxis()
            for (y, x), z in np.ndenumerate(delta):
                ax.text(
                    x,
                    y,
                    f"{z:+.2f}" if j == 0 else f"{z:+.3f}",
                    color="white" if abs(z) > 0.69 * lim else BLACK,
                    ha="center",
                    va="center",
                    fontsize=7,
                )
            ax.set(
                xticks=range(6),
                xticklabels=VARIANTS,
                yticks=range(len(mat)),
                yticklabels=mat.index,
                title=TITLE[field].replace(" (", " gain ("),
            )
            if i:
                ax.set_ylabel("Frame gap")
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
    fig.supxlabel(
        "VAL  /  MLP error minus DeepLie error. Positive values favor DeepLie. Color scales vary by panel.",
        fontsize=7,
    )
    save(fig, "18_paired_changes")


def main():
    from .evaluate import frozen_arrays, labels

    arrays = frozen_arrays()
    gt = labels(arrays, "VAL")
    val = read_csv("val_pose_metrics").set_index("method")
    assert set(val.index) == set(ARMS + ["R0"]) and val.index.is_unique
    paths = read_csv("per_trajectory_metrics").query("split=='VAL'")
    F.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        profiles(val)
        masks(val, paths)
        gains(val)
        heatmaps(val)
        gradient_plots()
        latent_plots()
        scale_plots(val)
        trajectories(arrays, gt)
        motion_curves()
        paired_changes()


if __name__ == "__main__":
    main()
