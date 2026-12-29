"""Scientific comparison panels from post-seal render tensors and score ledgers."""

import hashlib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from .tables import R, G, F, W, GROUPS, METRICS, LABEL, COLORS, read

INK, MUTED, GRID = "#11243b", "#425975", "#e1e9ef"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
    }
)


def save(fig, name, dpi=155):
    for ext in ["png", "pdf"]:
        fig.savefig(F / f"{name}.{ext}", dpi=dpi, facecolor="white")
    plt.close(fig)


def data():
    assert read(R / "verification.json")["passed"]
    rgb, frames = {}, {}
    for g in GROUPS:
        p = W / f"{g}-F_val_160x120.npz"
        assert (
            hashlib.sha256(p.read_bytes()).hexdigest()
            == read(G / f"{g}-F_audit.json")["renders"]["160x120"]["sha256"]
        )
        f = (
            pd.read_csv(G / f"{g}-F_frames.csv")
            .query('protocol=="P2_shared"')
            .reset_index(drop=True)
        )
        with np.load(p, allow_pickle=False) as z:
            np.testing.assert_array_equal(f.frame, z["ids"])
            if g == "G0":
                rgb["GT"] = z["GT"]
            np.testing.assert_array_equal(rgb["GT"], z["GT"])
            rgb[g] = z["P2_shared"]
        frames[g] = f
    return rgb, frames


def render_grid(rgb, frames, indices, gt=False, errors=False):
    """No resizing before scoring, no enhanced colors. The same indices in every column."""
    groups = (["GT"] if gt else []) + list(GROUPS)
    n = len(indices)
    w = 1.4 + 2.78 * len(groups)
    h = 1.20 + n * (2.34 if not errors else 4.44) + 0.45
    fig = plt.figure(figsize=(w, h))
    fig.text(
        0.30 / w,
        1 - 0.44 / h,
        "Held-out views" + (" and RGB error" if errors else ""),
        weight="bold",
        size=20,
    )
    fig.text(
        1 - 0.30 / w,
        1 - 0.43 / h,
        "office_2    /    P2_shared    /    3,000 steps    /    160 × 120",
        ha="right",
        size=11,
        color=MUTED,
    )
    starts = np.arange(len(groups)) * 2.78 + 1.25
    for j, g in enumerate(groups):
        x = starts[j]
        label = "Reference" if g == "GT" else g + "   " + LABEL[GROUPS.index(g)]
        fig.text(
            (x + 1.35) / w,
            1 - 0.95 / h,
            label,
            ha="center",
            weight="bold",
            size=11.6,
            color=INK if g == "GT" else COLORS[GROUPS.index(g)],
        )
    for i, k in enumerate(indices):
        row = frames["G0"].iloc[k]
        top = 1.15 + i * (4.44 if errors else 2.34)
        fig.text(
            0.63 / w,
            1 - (top + 0.88) / h,
            "T" + row.trajectory[-3:],
            ha="center",
            size=12,
            weight="bold",
        )
        fig.text(
            0.63 / w,
            1 - (top + 1.14) / h,
            f"view {int(row.within)+1:02d}",
            ha="center",
            size=10,
            color=MUTED,
        )
        if errors:
            fig.text(
                0.63 / w,
                1 - (top + 3.18) / h,
                "|ΔRGB|",
                ha="center",
                size=10,
                color=MUTED,
            )
        for j, g in enumerate(groups):
            x = starts[j]
            ax = fig.add_axes([x / w, 1 - (top + 2.025) / h, 2.70 / w, 2.025 / h])
            ax.imshow(rgb[g][k], interpolation="nearest")
            ax.set_axis_off()
            txt = (
                f"frame {int(row.frame)}"
                if g == "GT"
                else f"{frames[g].psnr[k]:.2f} dB"
            )
            fig.text(
                (x + 1.35) / w,
                1 - (top + 2.23) / h,
                txt,
                size=10,
                color=MUTED,
                ha="center",
            )
            if errors:
                ax = fig.add_axes([x / w, 1 - (top + 4.32) / h, 2.70 / w, 2.025 / h])
                err = np.mean(abs(rgb[g][k] - rgb["GT"][k]), axis=2)
                ax.imshow(err, interpolation="nearest", cmap="magma", vmin=0, vmax=0.20)
                ax.set_axis_off()
    if errors:
        fig.text(
            0.30 / w,
            0.24 / h,
            "Mean absolute error across RGB channels    /    RGB in [0, 1]    /    color saturates at 0.20",
            size=10,
            color=MUTED,
        )
        cax = fig.add_axes([0.71, 0.33 / h, 0.26, 0.11 / h])
        fig.colorbar(
            ScalarMappable(norm=Normalize(0, 0.20), cmap="magma"),
            cax=cax,
            orientation="horizontal",
            ticks=[0, 0.05, 0.10, 0.15, 0.20],
        )
        cax.tick_params(labelsize=9, pad=1, length=2)
    else:
        fig.text(
            0.30 / w,
            0.21 / h,
            "PSNR per frame    /    fixed camera poses    /    same frame order across all groups",
            size=10,
            color=MUTED,
        )
    return fig


def paired_plot():
    selected = ["G2-G1", "G3-G2", "G4-G0", "G2-G0", "G3-G0", "G3-G4"]
    meaning = [
        "Rebuild under R4",
        "Fuse under R4",
        "Fuse under VGGT",
        "R4 and rebuild",
        "R4 and fusion",
        "R4 vs VGGT, fused",
    ]
    df = pd.read_csv(G / "paired.csv").query('protocol=="P2_shared"')
    tracks = sorted(set(df.trajectory) - {"all"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.4), sharey=True)
    fig.subplots_adjust(left=0.201, bottom=0.17, right=0.977, top=0.77, wspace=0.23)
    fig.text(
        0.025, 0.923, "Where does the change come from?", weight="bold", fontsize=20
    )
    fig.text(
        0.025,
        0.862,
        "Mean paired change   /   left group minus right group   /   45 held-out views   /   P2_shared",
        color=MUTED,
        fontsize=12,
    )
    y = np.arange(len(selected))[::-1]
    for j, (m, title) in enumerate(
        zip(METRICS, ["PSNR   (dB)   ↑", "SSIM   ↑", "LPIPS   ↓"])
    ):
        ax = axes[j]
        ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=9)
        ax.set_ylim(-0.5, len(y) - 0.5)
        ax.set_yticks([])
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.axvline(0, lw=1.3, color=INK, zorder=1)
        for row in y:
            ax.axhline(row, lw=0.75, color=GRID, zorder=0)
        for t, off, c, mk in zip(
            tracks + ["all"],
            [0.14, 0, -0.14, 0],
            ["#9380c2", "#d88142", "#259990", INK],
            ["o", "s", "^", "D"],
        ):
            vals = (
                df[df.trajectory == t]
                .set_index("contrast")
                .loc[selected, "delta_" + m]
                .to_numpy()
            )
            if t == "all":
                ax.hlines(
                    y,
                    np.minimum(0, vals),
                    np.maximum(0, vals),
                    color=INK,
                    lw=2.3,
                    zorder=1,
                )
            ax.scatter(
                vals,
                y + off,
                c=c,
                marker=mk,
                s=68 if t == "all" else 46,
                edgecolors="white",
                lw=0.6,
                label=t.replace("traj_", "Track ") if t != "all" else "All views",
                zorder=4 if t == "all" else 3,
            )
        ax.margins(x=0.08)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10)
        ax.locator_params(axis="x", nbins=5)
        if j == 0:
            for h, name, note in zip(y, selected, meaning):
                for dis, txt, weight, sz, clr in [
                    (0.09, name, "bold", 12, INK),
                    (-0.19, note, "normal", 10, MUTED),
                ]:
                    ax.text(
                        -0.09,
                        h + dis,
                        txt,
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        fontsize=sz,
                        color=clr,
                        weight=weight,
                    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.022, 0.018),
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.975,
        0.05,
        "Higher PSNR and SSIM, lower LPIPS are better.",
        ha="right",
        color=MUTED,
    )
    save(fig, "paired")


def main():
    rgb, frames = data()
    F.mkdir(parents=True, exist_ok=True)
    save(render_grid(rgb, frames, [0, 7, 14, 15, 22, 29, 30, 37, 44]), "renders", 128)
    save(render_grid(rgb, frames, [7, 22, 37], errors=True), "errors", 136)
    paired_plot()
    with PdfPages(W / "all_views.pdf") as pdf:
        for start in range(0, 45, 5):
            fig = render_grid(rgb, frames, list(range(start, start + 5)), gt=True)
            pdf.savefig(fig, dpi=118)
            plt.close(fig)


if __name__ == "__main__":
    main()
