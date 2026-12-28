"""ICME figures 01, 02 and 17–27 for the sealed Step14E-2 pilot.

No capture loader is used. The qualitative plates reproduce RGB values from
the locked P2_shared 160 x 120 render bank, in frame order. A single raster
mosaic per page keeps the quantitative annotations as vector PDF text.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
import pandas as pd
from .common import W, R, FIG, RUNS, STEPS, sealed

INK = "#192939"
GRAY = "#526579"
GRID = "#CED9E1"
PALE = "#F2F6F8"
COLORS = [GRAY, "#C07C22", "#256ABD", "#008575", "#9A52A5", "#D64B3A"]
MARKS = ["o", "^", "s", "D", "v", "P"]
METHODS = ["VGGT", "Geometry", "MLP", "DeepLie", "Camera only", "Visual"]
NAMES = [f"S{i}  {name}" for i, name in enumerate(METHODS)]
MODES = dict(F="Fixed", J="Joint")
FIELDS = dict(psnr="PSNR (dB) ↑", ssim="SSIM ↑", lpips="LPIPS ↓")
PILOT = "Replica office_2    /    seed 401    /    exploratory pilot    /    non-commercial research"
PROTOCOL = "P2_shared   ·   160 × 120   ·   45 validation views"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7.4,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.edgecolor": GRID,
    "axes.labelsize": 7.4,
    "axes.titlesize": 8.1,
    "axes.titleweight": "semibold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.formatter.useoffset": False,
    "axes.axisbelow": True,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "grid.color": GRID,
    "grid.alpha": 0.8,
    "grid.linewidth": 0.45,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}
WIDTH = 514


def ordered(mode):
    return [f"S{i}-{mode}" for i in range(6)]


def block(df, width=160, protocol="P2_shared"):
    rows = df[(df.width == width) & (df.protocol == protocol)]
    if "step" in rows:
        rows = rows[rows.step == 3000]
    return rows[rows.run.isin(RUNS)].set_index("run", verify_integrity=True).loc[RUNS]


def span(vals, margin=0.11):
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    pad = max(hi - lo, 1e-6) * margin
    return lo - pad, hi + pad


def trim(v, _=None):
    return f"{v:.5g}".replace("-", "−")


def style_x(ax):
    ax.xaxis.set_major_locator(MaxNLocator(4, min_n_ticks=2))
    ax.xaxis.set_major_formatter(FuncFormatter(trim))
    ax.grid(axis="x")


def marker(ax, x, y, i, filled=True):
    ax.plot(
        x,
        y,
        marker=MARKS[i],
        ls="none",
        mfc=COLORS[i] if filled else "white",
        mec=COLORS[i],
        mew=0.95,
        ms=4.6,
        zorder=4,
    )


class Page:
    """Page and plot geometry in printer points, top left as origin."""

    def __init__(self, height, title, subtitle):
        self.h = height
        self.fig = plt.figure(figsize=(WIDTH / 72, height / 72))
        self.bg = self.fig.add_axes([0, 0, 1, 1], frameon=False)
        self.bg.set(xlim=(0, WIDTH), ylim=(height, 0))
        self.bg.set_axis_off()
        self.text(12, 13, title, size=10.0, strong=True)
        self.text(12, 26, subtitle, size=7.3, color=GRAY)
        self.line(12, 35, WIDTH - 12, 35)
        self.line(12, height - 20, WIDTH - 12, height - 20)
        self.text(12, height - 10, PILOT, size=6.8, color=GRAY)

    def ax(self, x, y, w, h):
        return self.fig.add_axes(
            [x / WIDTH, 1 - (y + h) / self.h, w / WIDTH, h / self.h]
        )

    def line(self, x, y, x2, y2, color=GRID, lw=0.6):
        self.bg.plot([x, x2], [y, y2], color=color, linewidth=lw, zorder=1)

    def text(self, x, y, s, size=7.4, color=INK, align="left", strong=False):
        self.bg.text(
            x,
            y,
            s,
            color=color,
            fontsize=size,
            fontweight="semibold" if strong else "normal",
            ha=align,
            va="center",
            linespacing=1.30,
        )

    def arrow(self, x, y, x2, y2):
        self.bg.annotate(
            "",
            (x2, y2),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=0.8,
                color=GRAY,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=7,
            ),
        )

    def box(self, x, y, w, h, title, detail, color=GRAY, fill=PALE, body=7.25):
        self.bg.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=3",
                lw=0.6,
                ec=color,
                fc=fill,
                zorder=2,
            )
        )
        self.text(
            x + w / 2, y + 11, title, size=7.9, color=color, align="center", strong=True
        )
        self.text(x + w / 2, y + (h + 16) / 2, detail, size=body, align="center")

    def legend(self, y):
        for i, x in enumerate([12, 80, 166, 228, 311, 421]):
            self.bg.plot(x + 3, y, marker=MARKS[i], color=COLORS[i], ms=4.4)
            self.text(x + 10, y, NAMES[i], size=7)

    def save(self, name):
        # Check that the vector text, including tick labels, fits on the page.
        self.fig.canvas.draw()
        bbox = self.fig.get_tightbbox(self.fig.canvas.get_renderer())
        width, height = self.fig.get_size_inches()
        if (
            bbox.xmin < -0.02
            or bbox.ymin < -0.02
            or bbox.xmax > width + 0.02
            or bbox.ymax > height + 0.02
        ):
            raise ValueError((name, bbox.bounds, tuple(self.fig.get_size_inches())))
        for ext in ("png", "pdf"):
            self.fig.savefig(FIG / f"{name}.{ext}", dpi=300)
        plt.close(self.fig)


def pipeline():
    p = Page(
        327,
        "Global visual geometry and local pose correction",
        "One frozen VGGT pass supplies all six initializations. Network weights stay frozen throughout mapping.",
    )
    p.box(
        12, 47, 132, 42, "TRAIN RGB", "210 views at 640 × 480\n14 ordered trajectories"
    )
    p.arrow(146, 68, 160, 68)
    p.box(
        162,
        47,
        146,
        42,
        "Frozen VGGT-1B",
        "One scene coordinate frame\nPredicted cameras, K and depth",
        COLORS[2],
        "#F0F6FD",
    )
    p.arrow(310, 68, 324, 68)
    p.box(
        326,
        47,
        176,
        42,
        "Shared E5a assets",
        "24,000 source pixels and RGB values\nOne image schedule for all runs",
    )
    p.arrow(414, 91, 414, 100)
    p.line(69, 100, 441, 100, GRAY, 0.8)
    for x in [69, 250, 441]:
        p.arrow(x, 100, x, 110)
    p.box(
        12,
        112,
        114,
        63,
        "S0   /   Baseline",
        "Original cameras\nand original cloud\nfrom E5a",
    )
    p.box(
        138,
        112,
        224,
        63,
        "S1–S4   /   Frozen correction",
        "C1 uses raw visual units and 14 local anchors.\nS1, S2, S3 rebuild points at corrected poses.\nS4 uses S3 poses with the S0 cloud.",
        COLORS[3],
        "#EDF8F6",
    )
    p.box(
        374,
        112,
        128,
        63,
        "S5   /   Visual fit",
        "TRAIN matches constrain\nposes, depth and focal\nlength before mapping.",
        COLORS[5],
        "#FCF3EF",
    )
    for x in [69, 250, 441]:
        p.line(x, 177, x, 186, GRAY, 0.8)
    p.line(69, 186, 441, 186, GRAY, 0.8)
    for x in [132, 382]:
        p.arrow(x, 186, x, 196)
    p.box(
        12,
        198,
        239,
        44,
        "Fixed   /   6 runs",
        "3,000 Gaussian updates with constant cameras\n160 × 120 training, degree 0, fixed count",
    )
    p.box(
        263,
        198,
        239,
        44,
        "Joint   /   6 independent restarts",
        "600 fixed steps, then 2,400 joint steps\nRight-local pose increments, fixed camera 0",
    )
    for x in [132, 382]:
        p.arrow(x, 244, x, 255)
    p.box(
        12,
        257,
        490,
        41,
        "Freeze all 12 endpoints and intermediate checkpoints before evaluation",
        "45 known validation cameras at 160 × 120 and 640 × 480. No validation pose refinement.\nPrimary P2_shared uses one E5a-to-reference similarity fitted on all 210 TRAIN centres.",
        INK,
        "#F5F7FA",
    )
    p.save("01_global_pipeline")


def architecture():
    p = Page(
        338,
        "Frozen 16-dimensional pose refinement",
        "U-D1-V4 at inference   ·   15 frames per trajectory   ·   the first camera remains fixed",
    )
    p.box(
        12,
        47,
        211,
        52,
        "First-camera coordinates",
        r"$X_i=T_0^{-1}T_i,\quad Q_i=\mathrm{Trans}(c)\,X_i$"
        + "\n"
        + "D1 centre c and scale s define the pose chart.",
    )
    p.arrow(225, 73, 239, 73)
    p.box(
        241,
        47,
        261,
        52,
        "Frozen pose encoder",
        r"$f_i=[(t(Q_i)-c)/s,\;\mathrm{vec}(R_i)],\quad z_i=S\,E(f_i)$"
        + "\n"
        + "12 → 64 → 64 → 16 with SiLU and orthogonal basis S",
    )
    p.arrow(372, 101, 372, 109)
    p.line(132, 109, 382, 109, GRAY, 0.8)
    for x in [132, 382]:
        p.arrow(x, 109, x, 118)
    p.box(
        12,
        120,
        239,
        67,
        "S2   /   MLP motion control",
        r"$\widehat{z}_j=z_i+\mathrm{MLP}([z_i,b_{ij}])$"
        + "\n"
        + "22 → 16 → 16 with a residual connection\nThe D1 basis is folded into the initial encoder.",
        COLORS[2],
        "#F0F6FD",
    )
    p.box(
        263,
        120,
        239,
        67,
        "S3 and S4   /   DeepLie left action",
        r"$g_{ji}=Q_jQ_i^{-1},\quad \widehat{z}_j=M(g_{ji})z_i$"
        + "\n"
        + r"$M(g)=S\,[I_4\otimes(AgA^{-1})]S^{\top}$"
        + "\n"
        + "A applies the D1 translation and scale change.",
        COLORS[3],
        "#EDF8F6",
    )
    for x in [132, 382]:
        p.arrow(x, 189, x, 199)
    p.box(
        12,
        201,
        490,
        54,
        "One 304-dimensional input per corrected frame",
        r"$[f_i,\;z_i,\;\{b_{ij},\;\widehat{z}_j-z_j,\;m_{ij}\}_{j\in\mathcal{N}(i)}]$"
        + "     12 + 16 + 12 × (6 + 16 + 1)\n"
        + "Body twist b uses the right relative pose. Mask m zeros missing neighbours at offsets ±1, ±2, ±3, ±5, ±8, ±10.",
    )
    p.arrow(127, 257, 127, 267)
    p.box(
        12,
        269,
        231,
        42,
        "Correction head",
        "304 → 64 → 64 → 6 with SiLU\n20° bound per rotation component",
    )
    p.arrow(245, 290, 259, 290)
    p.box(
        261,
        269,
        241,
        42,
        "Right-local pose update",
        r"$Y_i=X_i\,\exp(\delta\xi_i),\quad T_i^{\prime}=T_0Y_i$"
        + "\n"
        + "Restore E5a units once for the C1 scene.",
        COLORS[3],
        "#EDF8F6",
    )
    p.save("02_frozen_architecture")


def dot_panel(p, y, caption, df, limits, signed=False):
    """Six aligned rows of points with an explicit numerical column."""
    p.text(12, y, caption, strong=True, size=8.3)
    top = y + 11
    h = 78
    for i in range(6):
        p.text(12, top + (i + 0.5) * h / 6, NAMES[i], color=COLORS[i], strong=i == 3)
    for a, (key, name) in enumerate(FIELDS.items()):
        xx = 95 + 139 * a
        p.text(xx + 45, y, name, size=7.3, strong=True, align="center")
        ax = p.ax(xx, top, 85, h)
        v = df[key].to_numpy()
        ax.set(xlim=limits[key], ylim=(5.5, -0.5), yticks=[])
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(3, min_n_ticks=2))
        ax.xaxis.set_major_formatter(FuncFormatter(trim))
        ax.tick_params(axis="x", labelsize=6.5)
        ax.grid(axis="x")
        ref = 0 if signed else v[0]
        ax.axvline(ref, color=GRAY, lw=0.75, ls="--")
        for i, value in enumerate(v):
            ax.hlines(i, ref, value, colors=COLORS[i], lw=0.95)
            marker(ax, value, i, i)
            precision = 3 if key == "psnr" else 5
            s = (
                f"{value:+.{precision}f}" if signed else f"{value:.{precision}f}"
            ).replace("-", "−")
            if signed and round(value, precision) == 0:
                s = "≈0" if value else "0"
            p.text(
                xx + 125,
                top + (i + 0.5) * h / 6,
                s,
                color=COLORS[i],
                size=7.05,
                align="right",
                strong=i == 3,
            )


def summary_figures(s):
    levels = [block(s, w) for w in (160, 640)]
    for num, mode in enumerate(MODES, 17):
        p = Page(
            312,
            (
                f"{MODES[mode]} cameras   /   reconstruction at 3,000 steps"
                if mode == "F"
                else "Joint optimization   /   reconstruction at 3,000 steps"
            ),
            "P2_shared   ·   45 validation views   ·   the dashed line marks S0 at the corresponding resolution",
        )
        for a, (width, rows) in enumerate(zip((160, 640), levels)):
            # Shared ranges between F and J let the two pages be compared directly.
            limits = {k: span(rows[k]) for k in FIELDS}
            dot_panel(
                p,
                53 + 120 * a,
                f"{width} × {width*3//4}",
                rows.loc[ordered(mode)],
                limits,
            )
        p.text(
            12,
            281,
            "S3 and S4 use the same corrected cameras. S3 rebuilds the point cloud and S4 retains the baseline cloud.",
            color=GRAY,
        )
        p.save(f"{num}_{MODES[mode].lower()}_metrics")
    delta = block(s, protocol="P2")[list(FIELDS)] - levels[0][list(FIELDS)]
    p = Page(
        312,
        "Effect of changing the evaluation transform",
        "P2 minus P2_shared   ·   160 × 120   ·   the same 3,000-step endpoints and all 45 validation views",
    )
    limits = {k: span(np.r_[delta[k], 0]) for k in FIELDS}
    for a, mode in enumerate(MODES):
        dot_panel(p, 53 + 120 * a, MODES[mode], delta.loc[ordered(mode)], limits, True)
    p.text(
        12,
        281,
        "P2 fits one similarity per run to TRAIN centres. P2_shared uses the baseline fit for every run. Arrows show better directions.",
        color=GRAY,
        size=7.05,
    )
    p.save("19_alignment_differences")


def convergence(c):
    t = c[
        (c.protocol == "P2_shared")
        & (c.width == 160)
        & (c.run.isin(RUNS))
        & (c.step.isin(STEPS))
    ]
    p = Page(
        460,
        "Learning curves at eight prespecified checkpoints",
        "TRAIN and validation PSNR   ·   160 × 120   ·   P2_shared for validation   ·   shaded interval ends at step 600",
    )
    p.legend(47)
    series = {}
    for k in ["train_psnr", "psnr"]:
        series[k] = t.pivot(index="step", columns="run", values=k).loc[STEPS, RUNS]
        assert np.isfinite(series[k]).all().all()
    gap = np.column_stack(
        [
            series["psnr"][f"S3-{m}"] - series["psnr"][f"S{i}-{m}"]
            for m in MODES
            for i in [0, 2]
        ]
    )
    for j, m in enumerate(MODES):
        left = 42 + j * 245
        p.text(left + 105, 65, MODES[m], align="center", size=8.6, strong=True)
        for a, key in enumerate(["train_psnr", "psnr", "gap"]):
            ax = p.ax(left, 74 + a * 113, 207, 87)
            ax.axvspan(0, 600, color="#EDF2F6", zorder=-1)
            ax.axvline(600, color=GRAY, ls=":", lw=0.8)
            ax.set(xlim=(0, 3050), xticks=[100, 600, 1500, 2000, 2500, 3000])
            if key != "gap":
                traces = series[key]
                for i, r in enumerate(ordered(m)):
                    ax.plot(
                        STEPS,
                        traces[r],
                        c=COLORS[i],
                        marker=MARKS[i],
                        ms=3.5,
                        lw=1.1,
                        mfc="white" if i == 4 else COLORS[i],
                        ls="--" if i == 4 else "-",
                    )
                ax.set_ylim(*span(traces.to_numpy()))
            else:
                ax.axhline(0, color=GRAY, lw=0.8)
                for i in [0, 2]:
                    d = series["psnr"][f"S3-{m}"] - series["psnr"][f"S{i}-{m}"]
                    ax.plot(STEPS, d, c=COLORS[i], marker=MARKS[i], ms=3.4, lw=1.15)
                ax.set_ylim(*span(np.r_[gap.flatten(), 0]))
                ax.set_xlabel("3DGS step")
            ax.grid(axis="y")
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_ylabel(["TRAIN (dB)", "Validation (dB)", "Δ validation (dB)"][a])
    p.text(
        12,
        429,
        "Bottom row shows S3 minus S0 (grey circles) and S3 minus S2 (blue squares). No intermediate model is selected.",
        color=GRAY,
        size=7.05,
    )
    p.save("20_checkpoint_convergence")


def frame_deltas(tables, tracks):
    p = Page(
        331,
        "DeepLie minus the 16D MLP at each validation view",
        PROTOCOL + "   ·   3,000 steps   ·   differences are S3 minus S2",
    )
    for i, (key, name) in enumerate(FIELDS.items()):
        dv = tables[key]
        group = [dv[f"S3-{m}"] - dv[f"S2-{m}"] for m in MODES]
        extent = max(np.abs(group).max(), 1e-7) * 1.12
        ax = p.ax(56, 57 + i * 79, 441, 65)
        ax.axvspan(14.5, 29.5, color="#F0F4F6", zorder=-1)
        ax.axhline(0, color=GRAY, lw=0.7)
        for track in tracks.values():
            for j, d in enumerate(group):
                ax.plot(
                    track,
                    d.loc[track],
                    color=COLORS[j + 2],
                    marker=["s", "o"][j],
                    ms=2.7,
                    lw=0.8,
                    mfc=["white", COLORS[3]][j],
                    zorder=3,
                )
        ax.set(xlim=(-0.5, 44.5), ylim=(-extent, extent), ylabel="Δ " + name, xticks=[])
        if i == 0:
            for n, track in enumerate(tracks):
                ax.text(
                    (n + 0.5) / 3,
                    1.07,
                    track,
                    ha="center",
                    va="bottom",
                    transform=ax.transAxes,
                    fontsize=7.8,
                    fontweight="semibold",
                )
        ax.yaxis.set_major_locator(MaxNLocator(4, symmetric=True))
        ax.grid(axis="y")
    for j, label in enumerate(MODES.values()):
        x = 12 + j * 65
        p.bg.plot(
            x + 3,
            299,
            marker=["s", "o"][j],
            color=COLORS[j + 2],
            mfc=["white", COLORS[3]][j],
            ms=3.5,
        )
        p.text(x + 10, 299, label, size=7.2)
    p.text(
        155,
        299,
        "Each strip follows 15 consecutive frames. Lower LPIPS is better.",
        size=7.2,
        color=GRAY,
    )
    p.save("21_paired_views")


class Gallery:
    """Cartesian plate with unprocessed RGB panels and a common error map."""

    def __init__(self, title, caption, columns, error=False):
        self.n = len(columns)
        self.x = 62
        self.width = 440
        self.start = 55
        self.dx, self.dy = 166, 158
        self.scale = self.width / (self.n * self.dx - 6)
        self.mosaic = np.ones(
            (6 * self.dy - 4, self.n * self.dx - 6, 3), dtype=np.float32
        )
        self.end = self.start + self.scale * self.mosaic.shape[0]
        self.page = Page(self.end + 66 if error else self.end + 42, title, caption)
        self.error = error
        self.cm = plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="inferno")
        for i, col in enumerate(columns):
            self.page.text(
                self.x + (80 + i * self.dx) * self.scale,
                46,
                col,
                align="center",
                strong=True,
            )

    def add(self, row, left, samples, values):
        assert len(samples) == len(values) == self.n
        y = row * self.dy
        self.page.text(
            self.x - 6,
            self.start + (y + 60) * self.scale,
            left,
            align="right",
            size=7.2,
        )
        for i, (sample, note) in enumerate(zip(samples, values)):
            x = i * self.dx
            if sample.ndim == 2:
                sample = self.cm.to_rgba(sample)[..., :3]
            assert sample.shape == (120, 160, 3)
            self.mosaic[y : y + 120, x : x + 160] = sample
            self.page.text(
                self.x + (x + 80) * self.scale,
                self.start + (y + 136) * self.scale,
                note,
                align="center",
                size=7,
            )

    def save(self, name, note):
        p = self.page
        p.bg.imshow(
            self.mosaic,
            interpolation="none",
            aspect="auto",
            extent=[self.x, self.x + self.width, self.end, self.start],
            origin="upper",
            zorder=0,
        )
        if self.error:
            cbar = self.page.ax(268, self.end + 5, 226, 6)
            p.fig.colorbar(
                self.cm, cax=cbar, orientation="horizontal", ticks=np.linspace(0, 1, 6)
            )
            p.text(
                12, self.end + 9, "Absolute RGB error averaged over channels", size=7.1
            )
        p.text(12, p.h - 31, note, size=7.05, color=GRAY)
        p.save(name)


def qualitative(images, tracks, frames, tables):
    """All view choices were fixed before scoring. GT is the archived reference."""

    def error(key, i):
        return np.abs(images["GT"][i] - images[key][i]).mean(axis=2)

    for heat in (False, True):
        page = Gallery(
            (
                "Per-pixel error on identical views"
                if heat
                else "Novel views at the fixed endpoint"
            ),
            "P2_shared   ·   160 × 120   ·   eighth frame of each validation trajectory   ·   step 3,000",
            [
                "Reference",
                "S0  VGGT",
                "S1  Geom.",
                "S2  MLP",
                "S3  DeepLie",
                "S4  Camera",
                "S5  Visual",
            ],
            heat,
        )
        r = 0
        for traj, ids in tracks.items():
            i = ids[7]
            for m in MODES:
                runs = ordered(m)
                if heat:
                    samples = [error(k, i) for k in runs]
                    notes = [f"{x.mean():.4f}" for x in samples]
                else:
                    samples = [images[k][i] for k in runs]
                    notes = [f'{tables["psnr"].at[i,k]:.2f} dB' for k in runs]
                page.add(
                    r,
                    f"{traj}\n{MODES[m]}",
                    [images["GT"][i], *samples],
                    [f"#{frames[i]}", *notes],
                )
                r += 1
        page.save(
            "23_rgb_errors" if heat else "22_matched_renders",
            (
                "The same linear colour scale applies to all errors. Labels show mean absolute error per view."
                if heat
                else "All views use the same RGB display range. S4 pairs S3 cameras with the VGGT baseline cloud at initialization."
            ),
        )

    quality = tables["psnr"]
    for high in (True, False):
        page = Gallery(
            ("Largest" if high else "Smallest")
            + " DeepLie minus MLP PSNR difference per trajectory",
            "P2_shared   ·   160 × 120   ·   step 3,000   ·   one extreme per mode and trajectory, with signed differences",
            [
                "Reference",
                "S0  VGGT",
                "S2  MLP",
                "S3  DeepLie",
                "MLP error",
                "DeepLie error",
            ],
            True,
        )
        r = 0
        for traj, ids in tracks.items():
            for m in MODES:
                keys = [f"S{i}-{m}" for i in (0, 2, 3)]
                delta = quality.loc[ids, keys[2]] - quality.loc[ids, keys[1]]
                i = delta.idxmax() if high else delta.idxmin()
                samples = [
                    images["GT"][i],
                    *[images[k][i] for k in keys],
                    *[error(k, i) for k in keys[1:]],
                ]
                note = f"{delta.at[i]:+.3f} dB".replace("-", "−")
                page.add(
                    r,
                    f"{traj}\n{MODES[m]}\n{note}",
                    samples,
                    [
                        f"#{frames[i]}",
                        *[f"{quality.at[i,k]:.2f} dB" for k in keys],
                        *[f"{s.mean():.4f}" for s in samples[-2:]],
                    ],
                )
                r += 1
        page.save(
            "24_highest_differences" if high else "25_lowest_differences",
            "Differences above zero favour S3. Each row uses the same frame. These examples do not change the 45-view averages.",
        )


def geometry(summary):
    p = Page(
        376,
        "Camera accuracy and novel-view quality at the endpoint",
        "210 TRAIN cameras and 45 validation renders at 160 × 120   ·   each segment joins two optimization modes",
    )
    p.legend(47)
    p.text(
        12,
        61,
        "Open marker   /   Fixed          Filled marker   /   Joint          Both axes use the indicated evaluation transform.",
        color=GRAY,
        size=7.15,
    )
    for a, protocol in enumerate(["P2_shared", "P2"]):
        df = block(summary, protocol=protocol)
        for j, (field, label, factor) in enumerate(
            [
                ("ate_m", "TRAIN ATE (mm)", 1000),
                ("rot_deg", "TRAIN rotation RMSE (°)", 1),
            ]
        ):
            ax = p.ax(44 + 244 * j, 85 + 135 * a, 208, 86)
            ax.set_title("Shared baseline fit" if not a else "Individual fit")
            x = df[field] * factor
            y = df.psnr
            ax.set(xlim=span(x), ylim=span(y), xlabel=label, ylabel="VAL PSNR (dB)")
            style_x(ax)
            ax.grid(axis="y")
            ax.yaxis.set_major_locator(MaxNLocator(4))
            for i in range(6):
                keys = [f"S{i}-{mode}" for mode in MODES]
                ax.plot(x.loc[keys], y.loc[keys], color=COLORS[i], lw=1, alpha=0.75)
                for key in keys:
                    marker(ax, x.at[key], y.at[key], i, key.endswith("J"))
    p.text(
        12,
        345,
        "The modes use separate training runs. The twelve points share a scene, images and a random seed.",
        size=7.1,
        color=GRAY,
    )
    p.save("26_camera_accuracy_and_psnr")


def efficiency(summary):
    if (R / "efficiency.csv").is_file():
        cost = (
            pd.read_csv(R / "efficiency.csv")
            .set_index("run", verify_integrity=True)
            .loc[RUNS]
        )
    else:
        from .paired import costs

        cost = pd.DataFrame.from_dict(costs(sealed()), orient="index").loc[RUNS]
    if "inference_ms" not in cost:
        cost = cost.rename(columns={"correction_ms": "inference_ms"})
    assert (
        cost[["inference_ms", "init_s", "train_s", "peak_mib"]].to_numpy() >= 0
    ).all()
    df = block(summary)
    p = Page(
        311,
        "Correction cost and reconstruction quality",
        "P2_shared   ·   160 × 120   ·   corrections for 210 TRAIN cameras   ·   endpoint quality over 45 validation views",
    )
    p.legend(47)
    p.text(
        12,
        62,
        "Open marker   /   Fixed          Filled marker   /   Joint",
        size=7.2,
        color=GRAY,
    )
    x = cost.inference_ms
    y = df.psnr
    # Asinh keeps the zero-cost baseline and resolves neural and iterative runtimes.
    scaled = np.arcsinh(x)
    ax = p.ax(46, 78, 209, 147)
    maxlog = int(np.ceil(np.log10(max(float(x.max()), 10))))
    ticks = np.r_[0.0, 10.0 ** np.arange(0, maxlog + 1)]
    step = max(int(np.ceil(len(ticks) / 6)), 1)
    ticks = np.r_[0.0, ticks[1::step]]
    ax.set_xticks(np.arcsinh(ticks), [f"{v:g}" for v in ticks])
    ax.set(
        xlim=span(scaled),
        ylim=span(y),
        xlabel="Correction time (ms, asinh scale)",
        ylabel="VAL PSNR (dB)",
    )
    ax.grid()
    for i in range(6):
        keys = [f"S{i}-{m}" for m in MODES]
        ax.plot(scaled.loc[keys], y.loc[keys], color=COLORS[i], lw=0.9, alpha=0.7)
        for key in keys:
            marker(ax, scaled.at[key], y.at[key], i, key.endswith("J"))
    for x0, label in zip(
        [287, 340, 392, 444, 496], ["Run", "Pose (ms)", "Init (s)", "Fit (s)", "MiB"]
    ):
        p.text(x0, 77, label, align="right", size=7.05, strong=True)
    for a, m in enumerate(MODES):
        p.line(264, 83 + a * 83, 502, 83 + a * 83)
        for i, name in enumerate(ordered(m)):
            q = cost.loc[name]
            values = [
                name,
                f"{q.inference_ms:.2f}",
                f"{q.init_s:.3f}",
                f"{q.train_s:.2f}",
                f"{q.peak_mib:.1f}",
            ]
            for x0, v in zip([287, 340, 392, 444, 496], values):
                p.text(
                    x0,
                    91 + i * 12.5 + a * 83,
                    v,
                    color=COLORS[i],
                    align="right",
                    size=7,
                    strong=i == 3,
                )
    p.text(
        12,
        263,
        "Pose includes the iterative visual solver for S5. S0 uses cached geometry. S4 reuses the S3 correction.",
        size=7.15,
        color=GRAY,
    )
    p.text(
        12,
        277,
        "Init and fit measure Gaussian initialization and training. MiB denotes peak allocated GPU memory in training.",
        size=7.15,
        color=GRAY,
    )
    p.save("27_compute_and_quality")


def main(include_curves=True):
    sealed()
    summary = pd.read_csv(R / "summary.csv")
    ledger = pd.read_csv(R / "per_view.csv")
    if "step" in ledger:
        ledger = ledger[ledger.step == 3000]
    v = ledger[
        (ledger.protocol == "P2_shared") & (ledger.width == 160) & ledger.run.isin(RUNS)
    ].copy()
    assert len(v) == 45 * 12 and v[list(FIELDS)].notna().all().all()
    idf = (
        v[["frame", "trajectory"]]
        .drop_duplicates()
        .sort_values("frame")
        .reset_index(drop=True)
    )
    assert len(idf) == idf.frame.nunique() == 45
    tracks = {
        n: rows.index.to_numpy() for n, rows in idf.groupby("trajectory", sort=False)
    }
    assert len(tracks) == 3 and all(len(t) == 15 for t in tracks.values())
    frames = idf.frame.to_numpy()
    tables = {}
    for key in FIELDS:
        vals = (
            v.pivot(index="frame", columns="run", values=key)
            .loc[frames, RUNS]
            .reset_index(drop=True)
        )
        np.testing.assert_allclose(vals.mean().values, block(summary)[key], atol=1e-6)
        tables[key] = vals
    with np.load(W / "renders.npz") as bank:
        images = {k: bank[k] for k in ["GT", *RUNS]}
    for key, x in images.items():
        assert x.shape == (45, 120, 160, 3) and 0 <= x.min() and x.max() <= 1
        if key != "GT":
            mse = np.mean((x.astype(float) - images["GT"]) ** 2, axis=(1, 2, 3))
            np.testing.assert_allclose(
                -10 * np.log10(mse.clip(1e-8)), tables["psnr"][key], atol=1e-4
            )
    with plt.rc_context(STYLE):
        pipeline()
        architecture()
        summary_figures(summary)
        if include_curves:
            convergence(pd.read_csv(R / "convergence.csv"))
        frame_deltas(tables, tracks)
        qualitative(images, tracks, frames, tables)
        geometry(summary)
        efficiency(summary)


if __name__ == "__main__":
    main()
