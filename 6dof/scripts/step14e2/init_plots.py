"""Figures 15–16. Inspect original Gaussian centres and cross-view consistency."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from .common import W, R, FIG, read, sha, pose_seal

COLORS = ["#526579", "#C07C22", "#256ABD", "#008575", "#9A52A5", "#D64B3A"]
LABELS = [
    "S0  VGGT",
    "S1  Geometry",
    "S2  MLP",
    "S3  DeepLie",
    "S4  Camera only",
    "S5  Visual",
]
INK = "#192939"
GRID = "#CED9E1"
FOOT = "Replica office_2    /    seed 401    /    exploratory pilot    /    non-commercial research"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7.4,
    "axes.titlesize": 8,
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "xtick.color": COLORS[0],
    "ytick.color": COLORS[0],
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.titleweight": "semibold",
    "grid.color": GRID,
    "grid.alpha": 0.85,
    "grid.linewidth": 0.45,
}


def export(fig, stem):
    for ext in ["png", "pdf"]:
        fig.savefig(FIG / (stem + "." + ext), dpi=300, facecolor="white")
    plt.close(fig)


def clouds():
    items = [0, 3, 5]
    states = []
    cameras = []
    for m in items:
        p = W / f"S{m}_init.pt"
        src = W / f"S{m}.npz"
        info = read(R / f"S{m}_init.json")
        assert sha(p) == info["init_sha"] and sha(src) == info["scene_sha"]
        state = torch.load(p, map_location="cpu", weights_only=True)
        if states:
            assert torch.equal(state["color"], states[0]["color"])
        states.append(state)
        with np.load(src) as z:
            cameras.append(z["c2w"][:, :3, 3])
    pts = np.stack([s["xyz"].numpy() for s in states])
    assert pts.shape == (3, 24000, 3)
    all_pts = np.concatenate((pts.reshape(-1, 3), np.concatenate(cameras)))
    lo = all_pts.min(0)
    hi = all_pts.max(0)
    centre = (hi + lo) / 2
    side = np.max(hi - lo) * 0.53
    color = states[0]["color"].sigmoid().numpy()
    fig, axes = plt.subplots(2, 3, figsize=(7.14, 5.30))
    fig.subplots_adjust(
        left=0.078, right=0.987, bottom=0.153, top=0.842, hspace=0.17, wspace=0.12
    )
    fig.text(
        0.027,
        0.959,
        "Initial point clouds in a common scene frame",
        fontsize=10,
        weight="semibold",
    )
    fig.text(
        0.027,
        0.928,
        "All 24,000 Gaussian centres use identical source pixels and colours. Dots in the method colour mark 210 cameras.",
    )
    for col, m in enumerate(items):
        for row, y in enumerate([2, 1]):
            ax = axes[row, col]
            ax.set_aspect("equal")
            ax.set_xlim(centre[0] - side, centre[0] + side)
            ax.set_ylim(centre[y] - side, centre[y] + side)
            if row:
                ax.invert_yaxis()
            ax.scatter(
                pts[col, :, 0],
                pts[col, :, y],
                s=0.54,
                c=color,
                edgecolors="none",
                rasterized=True,
            )
            ax.scatter(
                cameras[col][:, 0],
                cameras[col][:, y],
                s=2.3,
                c=COLORS[m],
                edgecolors="white",
                linewidths=0.13,
            )
            ax.grid()
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(4, integer=True))
            if col == 0:
                ax.set_ylabel(["Z  ·  forward", "Y  ·  down"][row])
            else:
                ax.tick_params(labelleft=False)
            if row == 0:
                ax.set_title(LABELS[m], color=COLORS[m])
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("X  ·  right")
    fig.text(
        0.5,
        0.065,
        "Axes in E5a visual units. S3 backprojects the same depth with corrected cameras. S5 also updates depth and focal length.",
        ha="center",
        fontsize=7,
    )
    fig.text(0.5, 0.026, FOOT, ha="center", fontsize=6.8, color=COLORS[0])
    export(fig, "15_initial_clouds")


def compare():
    dat = pd.read_csv(R / "initial_geometry.csv")
    dat = dat[dat.part == "hold"].set_index("method").loc[[f"S{i}" for i in range(6)]]
    assert dat.associations.nunique() == 1
    fig, axes = plt.subplots(2, 2, figsize=(7.14, 4.84))
    fig.subplots_adjust(
        left=0.143, right=0.913, bottom=0.183, top=0.824, hspace=0.53, wspace=0.45
    )
    fig.text(
        0.03, 0.954, "Camera and cloud synchronization", fontsize=10, weight="semibold"
    )
    fig.text(
        0.03,
        0.917,
        "S3 and S4 use identical cameras. S3 updates the cloud. S4 retains the original S0 cloud.",
    )
    fig.text(
        0.03,
        0.884,
        f"Source checks use 24,000 centres. Cross-view checks use {int(dat.associations.iloc[0]):,} held-out TRAIN feature matches.",
    )
    columns = [
        ("source_within5_fraction", "Source offsets < 5 px (%)", 100),
        ("median_px", "Cross-view residual (px)", 1),
        ("median_abs_log_z", "Cross-view depth discrepancy (|Δ log z|)", 1),
        ("ghost_relative", "Paired 3D separation / depth (%)", 100),
    ]
    for idx, (ax, (key, title, fac)) in enumerate(zip(axes.flat, columns)):
        xx = dat[key].to_numpy() * fac
        ax.set_title(title, loc="left", pad=5)
        ax.set_yticks(range(6), LABELS)
        ax.tick_params(axis="y", labelleft=idx % 2 == 0, length=0)
        ax.set_ylim(5.6, -0.6)
        ax.set_xlim(0, 100 if idx == 0 else xx.max() * 1.05)
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.axhspan(2.5, 4.5, color="#EEF3F6", zorder=-2)
        for i, x in enumerate(xx):
            ax.barh(i, x, height=0.52, color=COLORS[i])
            number = f"{x:.4f}" if idx == 2 else f"{x:.2f}"
            ax.text(
                1.025,
                i,
                number,
                ha="left",
                va="center",
                fontsize=7,
                transform=ax.get_yaxis_transform(),
            )
    fig.text(
        0.5,
        0.085,
        "Cross-view medians project the source cloud into the paired camera. Paired 3D separation measures cloud duplication.",
        ha="center",
        fontsize=7,
    )
    fig.text(0.5, 0.041, FOOT, ha="center", fontsize=6.8, color=COLORS[0])
    export(fig, "16_cloud_sync")


if __name__ == "__main__":
    pose_seal()
    with plt.rc_context(STYLE):
        clouds()
        compare()
