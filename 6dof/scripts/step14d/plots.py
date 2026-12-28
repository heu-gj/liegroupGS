"""Step14D figures for already frozen, scored experiments.

Run with python -m step14d.plots. No dataset access. All image-based panels
use the scorer's RGB export and appear only as comparative contact sheets.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import EllipseCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .common import FIG, OUT, W, METHODS, RUNS, read, table, sha

INK, GRAY, BLUE, ORANGE, GREEN = "#162839", "#647688", "#2862A4", "#BB511E", "#00756B"
GRID = "#D5DFE6"
COLORS = [GRAY, BLUE, ORANGE, GREEN]
MARKERS = ["D", "s", "^", "o"]
NAMES = ["Base", "Geometry", "MLP", "DeepLie"]
GROUP = dict(A="A  ·  Visual scale", B="B  ·  Radius recovery")
PHASE = dict(F="Fixed", J="Joint")
FIELDS = {"psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "lpips": "LPIPS ↓"}
PILOT = "Replica office_2   /   seed 401   /   exploratory pilot   /   non-commercial research"
UNITS = "A is diagnostic at 1 visual unit/m. Most A views show mainly background. B uses radius recovery."
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.titlesize": 8,
    "axes.titleweight": "semibold",
    "axes.titlepad": 6,
    "axes.labelsize": 8,
    "axes.labelcolor": INK,
    "axes.axisbelow": True,
    "axes.edgecolor": GRAY,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.size": 2.7,
    "ytick.major.size": 2.7,
    "grid.color": GRID,
    "grid.linewidth": 0.55,
    "grid.alpha": 0.8,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "axes.formatter.useoffset": False,
    "lines.linewidth": 1.25,
    "lines.markersize": 4.2,
    "axes.unicode_minus": True,
}


def save(fig, stem, title, note=""):
    fig.suptitle(title, fontsize=9.5, weight="semibold")
    fig.supxlabel((note + "\n" if note else "") + PILOT, fontsize=7, color="#395267")

    for suffix in ("png", "pdf"):
        fig.savefig(
            FIG / f"{stem}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.06
        )
    plt.close(fig)


def axis_range(values, pad=0.085):
    lo, hi = np.min(values), np.max(values)
    margin = max(hi - lo, 1e-6) * pad
    return lo - margin, hi + margin


def summary_scores(summary):
    """A common horizontal range across budgets, with unrounded differences."""
    y = np.array([8, 7, 6, 5, 3, 2, 1, 0])
    for i, (field, label) in enumerate(FIELDS.items()):
        precision = 3 if field == "psnr" else 5
        means = summary[field].to_numpy().reshape(2, 2, 4)
        deltas = means - means[:, :, :1]
        for j, (phase, name) in enumerate(PHASE.items()):
            fig, axes = plt.subplots(
                1,
                4,
                figsize=(6.95, 2.85),
                sharey=True,
                width_ratios=[3, 1.05, 2.05, 1.1],
                layout="constrained",
            )
            raw, num, diff, delta = axes
            for ax in axes:
                ax.axhspan(4.5, 8.5, color="#F0F5FA", zorder=-5)
                ax.axhspan(-0.5, 3.5, color="#F1F7F5", zorder=-5)
                ax.set_ylim(-0.5, 8.5)
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y", length=0)
            for ax, limits in ((raw, axis_range(means)), (diff, axis_range(deltas))):
                ax.grid(axis="x")
                ax.set_xlim(limits)
                ax.xaxis.set_major_locator(MaxNLocator(5 if ax is raw else 3))
            diff.axvline(0, color=GRAY, lw=0.75)
            raw.set_yticks(
                y, [f"{phase}-{m}   {NAMES[k%4]}" for k, m in enumerate(METHODS)]
            )
            raw.set_title(label)
            num.set_title("Mean")
            diff.set_title("Change from base")
            delta.set_title("Difference")
            for ax in (num, delta):
                ax.spines["bottom"].set_visible(False)
                ax.set_xticks([])
                ax.set_xlim(0, 1)
            for k, yy in enumerate(y):
                p, q = divmod(k, 4)
                value, change = means[j, p, q], deltas[j, p, q]
                props = dict(marker=MARKERS[q], color=COLORS[q], ms=4.9)
                raw.plot(value, yy, **props)
                diff.hlines(yy, 0, change, color=COLORS[q], linewidth=1.2)
                diff.plot(change, yy, **props)
                num.text(0.5, yy, f"{value:.{precision}f}", va="center", ha="center")
                delta.text(
                    0.5,
                    yy,
                    f"{change:+.{precision}f}" if q else "—",
                    va="center",
                    ha="center",
                )
            save(
                fig,
                f"{3*j+i+1:02}_{name.lower()}_{field}",
                f"{name}   /   {label}   /   45 validation views",
                "Base is A0 or B0 within its group. Positive differences increase the displayed metric.\n"
                + UNITS,
            )


def camera_paths():
    with np.load(W / "scene.npz") as init, np.load(W / "endpoints.npz") as end:
        for family in GROUP:
            fig, axes = plt.subplots(
                4,
                3,
                figsize=(7.1, 7.25),
                layout="constrained",
                width_ratios=(1, 1, 1.25),
            )
            arrays = []
            for k in range(4):
                key = f"{family}{k}"
                a, b = [
                    data[name][:, :3, 3].reshape(14, 15, 3)
                    for data, name in [(init, key), (end, f"J-{key}")]
                ]
                arrays.append((a, b, np.linalg.norm(a - b, axis=-1)))
            span = np.vstack(
                [centres.reshape(-1, 3) for x in arrays for centres in x[:2]]
            )
            for k, (a, b, dist) in enumerate(arrays):
                for col, d in enumerate((0, 1)):
                    ax = axes[k, col]
                    for pre, post in zip(a, b):
                        ax.plot(pre[:, d], pre[:, 2], color=GRAY, ls="--", lw=1.65)
                        ax.plot(
                            post[:, d],
                            post[:, 2],
                            color=COLORS[k] if k else INK,
                            lw=0.72,
                        )
                    ax.scatter(0, 0, marker="*", color=INK, s=20, zorder=5)
                    ax.set_aspect("equal", adjustable="box")
                    lo, hi = axis_range(span[:, d])
                    half = max((hi - lo) / 2, 0.43 * np.ptp(span[:, 2]))
                    ax.set_xlim((lo + hi) / 2 - half, (lo + hi) / 2 + half)
                    ax.set_ylim(axis_range(span[:, 2]))
                    ax.grid()
                    if not col:
                        ax.set_ylabel(f"{family}{k}  {NAMES[k]}\nZ")
                    ax.xaxis.set_major_locator(MaxNLocator(3))
                    ax.yaxis.set_major_locator(MaxNLocator(4))
                    if k == 0:
                        ax.set_title(["X–Z plane", "Y–Z plane"][col])
                    if k == 3:
                        ax.set_xlabel("XY"[col])
                ax = axes[k, 2]
                image = ax.pcolormesh(
                    np.arange(1, 17) - 0.5,
                    np.arange(1, 16) - 0.5,
                    dist,
                    vmin=0,
                    vmax=max(x[2].max() for x in arrays),
                    cmap="viridis",
                )
                ax.set(
                    xticks=[1, 5, 10, 15], yticks=[1, 5, 10, 14], ylabel="TRAIN track"
                )
                ax.invert_yaxis()
                if not k:
                    ax.set_title("Camera displacement")
                if k == 3:
                    ax.set_xlabel("Frame in track")
            fig.colorbar(
                image,
                ax=axes[:, 2],
                label="Distance in scene units",
                aspect=40,
                pad=0.03,
            )
            save(
                fig,
                "10_trajectories_" + family,
                GROUP[family] + "   /   Joint camera centres",
                "Dashed paths show initialization. Solid paths show step 3,000. The star marks the fixed reference.\n"
                "Each row in the displacement map is one TRAIN trajectory in split order.",
            )


def clouds():
    """Separate geometry statistics and a combined TRAIN RGB point projection."""
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.9), layout="constrained")
    gallery, grid = plt.subplots(2, 2, figsize=(6.5, 5.0), layout="constrained")
    with np.load(W / "cloud.npz") as cloud:
        for row, family in enumerate(GROUP):
            xyz, rgb, scale = [
                cloud[f"{family}_{name}"] for name in ("xyz", "rgb", "scale")
            ]
            assert xyz.shape == rgb.shape == (24000, 3)
            assert (scale > 0).all() and 0 <= rgb.min() and rgb.max() <= 1
            radius = scale.reshape(len(xyz), -1).mean(1)
            x, z = xyz[:, 0], xyz[:, 2]
            ax = axes[row, 0]
            h = ax.hexbin(
                x, z, gridsize=48, mincnt=1, bins="log", cmap="viridis", linewidths=0.1
            )
            fig.colorbar(h, ax=ax, label="Count per bin", aspect=26)
            axes[row, 1].hist(
                radius,
                bins=38,
                color=(BLUE, GREEN)[row],
                edgecolor="white",
                linewidth=0.25,
            )
            axes[row, 1].grid(axis="y")
            axes[row, 1].set(xlabel="Mean Gaussian scale (scene units)", ylabel="Count")
            for gj, other in enumerate(grid[row]):
                if gj == 0:
                    other.scatter(x, z, s=0.36, c=rgb, linewidths=0, rasterized=True)
                else:
                    # Radius, in each family's own units, maps to a 1-sigma disc.
                    other.add_collection(
                        EllipseCollection(
                            2 * radius,
                            2 * radius,
                            np.zeros_like(radius),
                            units="xy",
                            offsets=np.c_[x, z],
                            offset_transform=other.transData,
                            facecolors=rgb,
                            edgecolors="none",
                            alpha=0.64,
                            rasterized=True,
                        )
                    )
                other.set_facecolor("#F0F3F4")
            for other in (ax, *grid[row]):
                other.set(
                    xlabel="X", ylabel="Z", xlim=axis_range(x), ylim=axis_range(z)
                )
                other.set_aspect("equal", adjustable="box")
            ax.set_title(GROUP[family] + "   /   centres")
            axes[row, 1].set_title(f"{family}   /   24,000 Gaussians")
            grid[row, 0].set_title(GROUP[family] + "   /   centres")
            grid[row, 1].set_title(f"{family}   /   1σ discs")
    save(
        fig,
        "11_cloud_statistics",
        "Initial Gaussian distributions",
        "Each family has its own scene units. All centres are projected onto the X–Z plane.",
    )
    save(
        gallery,
        "11_cloud_rgb",
        "TRAIN point clouds and Gaussian footprints",
        "The X–Z projection shows all 24,000 centres. Disc radii equal the mean scale across three axes.",
    )


def legend(fig, *, symbols=True):
    fig.legend(
        handles=[
            Line2D([], [], color=c, label=n, marker=m if symbols else None)
            for n, c, m in zip(NAMES, COLORS, MARKERS)
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.20 / fig.get_figheight()),
        borderaxespad=0,
        ncols=4,
        columnspacing=1.6,
    )


def convergence():
    log = pd.read_csv(OUT / "training_curves.csv")
    step = log.loc[log.step.between(1, 3000)].copy()
    step["bin"] = 100 * ((step.step - 1) // 100 + 1)
    mean = step.groupby(["bin", "method"]).loss.mean().unstack().loc[:, RUNS]
    assert len(mean) == 30 and np.isfinite(mean.values).all()
    fig, axes = plt.subplots(
        2, 2, figsize=(6.95, 4.55), sharex=True, sharey=True, layout="constrained"
    )
    paired, diff = plt.subplots(
        1, 2, figsize=(6.95, 2.8), sharex=True, sharey=True, layout="constrained"
    )
    for j, group in enumerate(GROUP):
        for k, color in enumerate(COLORS):
            fixed, joint = [mean[f"{p}-{group}{k}"] for p in PHASE]
            for i, vals in enumerate((fixed, joint, fixed - joint)):
                ax = axes[i, j] if i < 2 else diff[j]
                ax.plot(
                    mean.index,
                    vals,
                    marker=MARKERS[k],
                    ms=3.2,
                    markevery=(k, 5),
                    color=color,
                )
        for i, ax in enumerate([*axes[:, j], diff[j]]):
            if i:
                ax.axvline(600, color=GRAY, lw=0.9, ls="--")
                ax.set_xlabel("Training step")
            ax.grid()
            ax.set(xlim=(0, 3000), xticks=[0, 600, 1200, 1800, 2400, 3000])
            if i != 2:
                if not j:
                    ax.set_ylabel("Photometric loss")
                ax.set_title(GROUP[group] + "   /   " + ["Fixed", "Joint"][i])
            else:
                ax.axhline(0, color=GRAY, lw=0.8)
                ax.set_title(GROUP[group])
                if j == 0:
                    ax.set_ylabel("Fixed loss − Joint loss")
    for f in (fig, paired):
        legend(f)
    save(
        fig,
        "12_training_loss",
        "Training loss over 3,000 steps",
        "Each point is a non-overlapping 100-step mean. Joint cameras unfreeze after step 600.",
    )
    save(
        paired,
        "13_paired_convergence",
        "Loss reduction from joint optimization",
        "Values above zero favour Joint. Both runs use the same ordered views in each 100-step window.",
    )


def pose_quality(summary):
    fig, axes = plt.subplots(
        2, 3, figsize=(7.1, 4.4), sharey="row", layout="constrained"
    )
    for i, family in enumerate(GROUP):
        for j, (field, label) in enumerate(
            [
                ("t_rmse", "Position RMSE (units)"),
                ("rot_rmse", "Rotation RMSE (°)"),
                ("shape", "Shape error"),
            ]
        ):
            ax = axes[i, j]
            if not j:
                ax.set_ylabel(GROUP[family] + "\nPSNR (dB)")
            for k, (color, marker) in enumerate(zip(COLORS, MARKERS)):
                rows = summary.loc[[f"{p}-{family}{k}" for p in PHASE]]
                x, y = rows[field].to_numpy(), rows.psnr.to_numpy()
                ax.plot(x, y, color=color, linewidth=0.8, alpha=0.8)
                for a, b, fc in zip(x, y, ["white", color]):
                    ax.plot(a, b, marker=marker, mec=color, mfc=fc, mew=1.05, ms=5)
            ax.grid()
            ax.set_xlabel(label)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.margins(0.13, 0.14)
    legend(fig)
    save(
        fig,
        "14_pose_vs_psnr",
        "TRAIN camera errors and validation quality",
        "Open markers denote Fixed. Filled markers denote Joint. Lines connect the same initialization.\n"
        + UNITS,
    )


class ContactSheet:
    """One embedded RGB mosaic per figure with vector labels and a common error scale."""

    mapper = plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="inferno")
    dx, dy = 167, 153

    def __init__(self, rows, *, heat=False):
        self.fig, self.ax = plt.subplots(
            figsize=(7.12, 1.225 * rows + (0.98 if heat else 0.7)), layout="constrained"
        )
        self.canvas = np.ones((rows * self.dy, 5 * self.dx - 7, 3), dtype=np.float32)
        self.heat = heat

    def label(self, x, y, content, *, title=False):
        self.ax.text(
            x,
            y,
            content,
            ha="right" if x < 0 else "center",
            va="center",
            fontsize=7.1,
            weight="semibold" if title else "normal",
        )

    def row(self, row, left_label, titles, images, captions):
        y = row * self.dy
        self.label(-7, y + 76, left_label)
        for i, (image, note) in enumerate(zip(images, captions, strict=True)):
            x = i * self.dx
            if titles:
                self.label(x + 80, y + 7, titles[i], title=True)
            if image.ndim == 2:
                image = self.mapper.to_rgba(image)[:, :, :3]
            self.canvas[y + 16 : y + 136, x : x + 160] = image
            self.label(x + 80, y + 145, note)

    def export(self, stem, title, note=UNITS):
        self.ax.imshow(self.canvas, interpolation="none")
        self.ax.set_axis_off()
        if self.heat:
            self.fig.colorbar(
                self.mapper,
                ax=self.ax,
                location="bottom",
                shrink=0.65,
                aspect=56,
                label="Mean absolute RGB error per pixel",
                pad=0.01,
            )
        save(self.fig, stem, title, note)


def gallery(images, identifiers, tracks, scores):
    # Frame 8 of 15 in every trajectory, independent of the metric values.
    chosen = tracks[:, 7]
    psnr = scores["psnr"]

    def view(idx):
        row = identifiers.loc[idx]
        return f"{row.trajectory}\n#{int(row.frame)}"

    def error(m, idx):
        return np.abs(images[m][idx] - images["GT"][idx]).mean(axis=-1)

    for stem, heading, groups in [
        ("07_mlp_deeplie", "MLP and DeepLie", [("A2", "A3"), ("B2", "B3")]),
        ("08_base_deeplie", "Base cameras and DeepLie", [("A0", "A3"), ("B0", "B3")]),
        ("09_scale_routes", "VGGT and radius recovery", [("A0", "B0"), ("A3", "B3")]),
    ]:
        sheet = ContactSheet(6)
        for i, group in enumerate(groups):
            methods = [f"{p}-{m}" for p in PHASE for m in group]
            titles = ["Reference"] + [f"{PHASE[m[0]]}   {m[2:]}" for m in methods]
            for t, idx in enumerate(chosen):
                sheet.row(
                    i * 3 + t,
                    view(idx),
                    titles if not t else [],
                    [images[m][idx] for m in ["GT"] + methods],
                    [""] + [f"{psnr.at[idx,m]:.2f} dB" for m in methods],
                )
        sheet.export(stem, heading + "   /   eighth view of every VAL trajectory")

    conditions = ("F-A", "F-B", "J-A", "J-B")
    for t, idx in enumerate(chosen):
        identity = view(idx).replace("\n", "   /   ")
        for heat in (False, True):
            sheet = ContactSheet(4, heat=heat)
            for row, group in enumerate(conditions):
                methods = [group + str(k) for k in range(4)]
                sheet.row(
                    row,
                    PHASE[group[0]] + "  " + group[-1],
                    [] if row else ["Reference"] + NAMES,
                    [images["GT"][idx]]
                    + [error(m, idx) if heat else images[m][idx] for m in methods],
                    [""] + [f"{m}   {psnr.at[idx,m]:.2f} dB" for m in methods],
                )
            stem = "16_absolute_error" if heat else "15_all_renders"
            title = "Rendering errors" if heat else "Matched views"
            sheet.export(f"{stem}_track_{t+1}", title + "   /   " + identity)

    sheet = ContactSheet(4, heat=True)
    for row, group in enumerate(conditions):
        ref, dl = group + "0", group + "3"
        diff = psnr[dl] - psnr[ref]
        idx = diff.idxmin()
        sheet.row(
            row,
            view(idx),
            (
                []
                if row
                else ["Reference", "Base", "DeepLie", "Base error", "DeepLie error"]
            ),
            [images[m][idx] for m in ("GT", ref, dl)]
            + [error(m, idx) for m in (ref, dl)],
            [f"Δ {diff.at[idx]:+.4f} dB"]
            + [f"{m}   {psnr.at[idx,m]:.2f} dB" for m in (ref, dl)]
            + [f"SSIM   {scores['ssim'].at[idx,m]:.3f}" for m in (ref, dl)],
        )
    sheet.export(
        "17_worst_paired_views",
        "Stress cases   /   lowest DeepLie minus base PSNR in each condition",
        "Rows can show different views. Each row keeps the same target camera and reference.\n"
        + UNITS,
    )


def paired(scores, tracks, names):
    """Plot signed changes. Reverse LPIPS only for the colour direction."""
    pairs = [
        (f"{p}-{g}3", f"{p}-{g}{k}") for p in PHASE for g in GROUP for k in range(3)
    ]
    pairs += [(f"{p}-B3", f"{p}-A3") for p in PHASE]
    pairs += [("J-" + m, "F-" + m) for m in METHODS]
    cmap = LinearSegmentedColormap.from_list("changes", [ORANGE, "white", GREEN])
    note = "Green favours the first method. Values are first minus second, with reversed LPIPS colours."

    def values(field, selected):
        table = scores[field]
        return np.stack([(table[a] - table[b]).to_numpy()[tracks] for a, b in selected])

    fig, axes = plt.subplots(3, 1, figsize=(7.12, 6.45), layout="constrained")
    for ax, field in zip(axes, FIELDS):
        data = values(field, pairs[:12]).reshape(12, 45)
        lim = max(abs(data).max(), 1e-9)
        plot = ax.pcolormesh(
            data,
            cmap=cmap.reversed() if field == "lpips" else cmap,
            vmin=-lim,
            vmax=lim,
        )
        ax.set_yticks(np.arange(12) + 0.5, [f"{a} − {b}" for a, b in pairs[:12]])
        ax.set_xticks(np.arange(3) * 15 + 7.5, names)
        ax.set_title(FIELDS[field])
        for x in (15, 30):
            ax.axvline(x, color=INK, lw=0.7)
        for y in (3, 6, 9):
            ax.axhline(y, color=INK, lw=0.55)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        fig.colorbar(plot, ax=ax, pad=0.015, aspect=21)
    save(
        fig,
        "18_per_view_differences",
        "DeepLie comparisons across all 45 VAL views",
        "15 frames per track. " + note + "\n" + UNITS,
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(7.1, 5.8), sharey=True, layout="constrained"
    )
    for ax, field in zip(axes, FIELDS):
        data = values(field, pairs).mean(axis=-1)
        lim = max(abs(data).max(), 1e-9)
        ax.pcolormesh(
            data,
            cmap=cmap.reversed() if field == "lpips" else cmap,
            vmin=-lim,
            vmax=lim,
            edgecolors="white",
            linewidth=0.5,
        )
        for (i, j), val in np.ndenumerate(data):
            digits = 3 if field == "psnr" else 4
            caption = (
                f"{val:+.{digits}f}" if round(val, digits) != 0 else f"{0:.{digits}f}"
            )
            ax.text(
                j + 0.5,
                i + 0.5,
                caption,
                fontsize=6.6,
                ha="center",
                va="center",
                color="white" if abs(val) > 0.72 * lim else INK,
            )
        for y in (3, 6, 9, 12, 14, 18):
            ax.axhline(y, color=INK, lw=0.6)
        ax.set_title(FIELDS[field])
        ax.set_xticks(np.arange(3) + 0.5, [n.replace("traj_", "#") for n in names])
        ax.set_yticks(np.arange(len(pairs)) + 0.5, [f"{a} − {b}" for a, b in pairs])
        ax.tick_params(length=0)
    axes[0].invert_yaxis()
    save(
        fig,
        "19_trajectory_differences",
        "Paired changes in mean score per VAL trajectory",
        note + "\n" + UNITS,
    )


def sensitivity(summary):
    adjusted = pd.read_csv(OUT / "sensitivity.csv").set_index("method").loc[RUNS]
    fig, axes = plt.subplots(
        1, 3, figsize=(7.1, 4.3), sharey=True, layout="constrained"
    )
    y = np.arange(len(RUNS))
    for ax, field in zip(axes, FIELDS):
        for i, (x1, x2) in enumerate(zip(summary[field], adjusted[field])):
            color = COLORS[i % 4]
            ax.plot([x1, x2], [i, i], color=color, lw=0.95)
            ax.plot(x1, i, marker=MARKERS[i % 4], mec=color, mfc="white", ms=5)
            ax.plot(x2, i, marker=MARKERS[i % 4], mec=color, mfc=color, ms=4.3)
        for j in (3.5, 7.5, 11.5):
            ax.axhline(j, color=GRAY, lw=0.6)
        ax.grid(axis="x")
        ax.set_yticks(y, RUNS)
        ax.set_title(FIELDS[field])
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.margins(x=0.1, y=0.05)
    axes[0].invert_yaxis()
    save(
        fig,
        "20_query_scale_sensitivity",
        "Known-camera evaluation   /   sensitivity to query scale",
        "Open markers show primary scores. Filled markers use a shared TRAIN baseline per family for scoring only.\n"
        + UNITS,
    )


def geometry(summary):
    fig, axes = plt.subplots(2, 3, figsize=(7.12, 3.6), layout="constrained")
    fields = [
        ("reprojection_px", "Match reprojection (px)"),
        ("cloud_px", "Cloud offset (px)"),
        ("map_radius_ratio", "Map radius ratio"),
    ]
    for i, g in enumerate(GROUP):
        for j, (key, title) in enumerate(fields):
            ax = axes[i, j]
            ax.set_yticks(np.arange(4), [g + str(k) for k in range(4)])
            ax.set_ylim(3.5, -0.5)
            if not i:
                ax.set_title(title)
            if not j:
                ax.set_ylabel(GROUP[g])
            if j == 2:
                ax.axvline(1, color=GRAY, lw=0.9, ls="--")
            for k, (color, marker) in enumerate(zip(COLORS, MARKERS)):
                start, stop = [summary.at[f"{phase}-{g}{k}", key] for phase in PHASE]
                ax.hlines(k, start, stop, color=color, linewidth=1.1)
                ax.plot(start, k, marker=marker, mec=color, mfc="white", ms=5.7)
                ax.plot(stop, k, marker=marker, mec=color, mfc=color, ms=4.4)
            ax.grid(axis="x")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.margins(x=0.1)
    save(
        fig,
        "21_map_consistency",
        "TRAIN geometry in the shared visual map",
        "Open markers show Fixed and filled markers show Joint. Each row uses separate horizontal ranges.\n"
        "Pixel values are medians. The cloud uses original Gaussian centres. Radius is relative to the reference cameras.",
    )


def scale_components():
    """Describe the initialization change, without using any reference cameras.

    Flatten each centred path into a vector of 45 coordinates. The projection
    of the change onto the baseline vector is a uniform expansion/contraction
    of that path. Pool squared norms over tracks before taking the fraction.
    This neither adjusts poses nor estimates a physical scene scale.
    """
    names = read(OUT / "registration_audit.json")["trajectories"]
    fig, axes = plt.subplots(
        2, 2, figsize=(7.1, 4.35), layout="constrained", width_ratios=[2.45, 1]
    )
    records = []
    with np.load(W / "scene.npz") as scene:

        def path(method):
            x = scene[method][:, :3, 3].astype(np.float64).reshape(14, 15, 3)
            return (x - x[:, :1]).reshape(14, -1)

        for i, g in enumerate(GROUP):
            left, right = axes[i]
            baseline = path(g + "0")
            base_norm = np.linalg.norm(baseline, axis=1)
            assert (base_norm > 0).all()
            ids = np.arange(len(names))
            left.axhline(1, color=GRAY, ls="--", lw=0.85)
            for k in (1, 2, 3):
                m = g + str(k)
                x = path(m)
                ratio = np.linalg.norm(x, axis=1) / base_norm
                change = x - baseline
                beta = np.sum(change * baseline, axis=1) / base_norm**2
                radial = beta[:, None] * baseline
                total_sq = np.square(change).sum(axis=1)
                radial_sq = np.square(radial).sum(axis=1)
                other_sq = np.square(change - radial).sum(axis=1)
                np.testing.assert_allclose(total_sq, radial_sq + other_sq, atol=1e-12)
                pooled = radial_sq.sum() / total_sq.sum()
                for j, name in enumerate(names):
                    records.append(
                        dict(
                            method=m,
                            baseline=g + "0",
                            trajectory=name,
                            base_radius=base_norm[j] / np.sqrt(15),
                            corrected_radius=base_norm[j] * ratio[j] / np.sqrt(15),
                            radius_ratio=ratio[j],
                            projection_coefficient=beta[j],
                            change_sq=total_sq[j],
                            scale_sq=radial_sq[j],
                            residual_sq=other_sq[j],
                            scale_share=(
                                radial_sq[j] / total_sq[j] if total_sq[j] > 0 else ""
                            ),
                        )
                    )
                left.plot(
                    ids + (k - 2) * 0.20,
                    ratio,
                    ls="none",
                    color=COLORS[k],
                    marker=MARKERS[k],
                    ms=4.5,
                    label=NAMES[k],
                )
                right.barh(k, 100 * pooled, color=COLORS[k], height=0.54)
                right.text(
                    100 * pooled - 2.8,
                    k,
                    f"{100*pooled:.2f}%",
                    ha="right",
                    va="center",
                    color="white",
                    fontsize=7,
                )
            left.set_ylabel(GROUP[g] + "\nRadius ratio")
            left.set_xticks(ids, [n.split("_")[-1] for n in names])
            left.grid(axis="y")
            left.margins(y=0.14)
            left.yaxis.set_major_locator(MaxNLocator(5))
            right.set_yticks([1, 2, 3], NAMES[1:])
            right.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], ylim=(3.5, 0.5))
            right.grid(axis="x")
            if not i:
                left.set_title("Corrected RMS radius / base RMS radius")
                right.set_title("Scale component")
            else:
                left.set_xlabel("TRAIN trajectory")
                right.set_xlabel("Share of squared change (%)")
    table("scale_components.csv", records)
    save(
        fig,
        "22_scale_components",
        "How pose corrections alter TRAIN trajectories before mapping",
        "Each path starts at its own first camera. The scale component projects the change onto the base path.\n"
        "Shares pool squared lengths over 14 tracks. No reference poses enter this comparison.",
    )


def main():
    from .collect import sealed

    sealed()
    summary = pd.read_csv(OUT / "summary.csv").set_index("method").loc[RUNS]
    per_view = pd.read_csv(OUT / "per_view_nvs.csv")
    index = np.arange(45)
    assert len(per_view) == 16 * 45 and per_view["status"].eq("ok").all()
    assert sha(W / "renders.npz") == read(OUT / "render_manifest.json")["sha256"]
    identifiers = (
        per_view[["index", "trajectory", "frame"]]
        .drop_duplicates()
        .set_index("index")
        .sort_index()
    )
    np.testing.assert_array_equal(identifiers.index, index)
    groups = identifiers.groupby("trajectory", sort=False)
    names = list(groups.groups)
    tracks = np.stack([rows.index.to_numpy() for _, rows in groups])
    assert tracks.shape == (3, 15)
    scores = {}
    for field in FIELDS:
        data = per_view.pivot(index="index", columns="method", values=field).loc[
            index, RUNS
        ]
        assert np.isfinite(data.to_numpy()).all()
        np.testing.assert_allclose(data.mean().values, summary[field].values, atol=1e-6)
        scores[field] = data
    with plt.rc_context(STYLE):
        scale_components()
        summary_scores(summary)
        with np.load(W / "renders.npz") as archive:
            images = {m: archive[m] for m in ["GT"] + RUNS}
        for a in images.values():
            assert a.shape == (45, 120, 160, 3) and 0 <= a.min() and a.max() <= 1
        # Independent index and image pairing check against the scoring ledger.
        for method in RUNS:
            mse = np.square(images[method] - images["GT"], dtype=np.float64).mean(
                axis=(1, 2, 3)
            )
            np.testing.assert_allclose(
                -10 * np.log10(np.maximum(mse, 1e-8)), scores["psnr"][method], atol=1e-5
            )
        gallery(images, identifiers, tracks, scores)
        camera_paths()
        clouds()
        convergence()
        pose_quality(summary)
        paired(scores, tracks, names)
        sensitivity(summary)
        geometry(summary)


if __name__ == "__main__":
    main()
