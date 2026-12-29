"""Post hoc decomposition using frozen CSVs, with no refitting or exclusions in main scores."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .tables import R, G, read, GROUPS, METRICS
from .figures import save, INK, MUTED, GRID


def alignment():
    rows = []
    for g in GROUPS:
        maps = read(G / f"{g}-F_audit.json")["transforms"]
        a, b = maps["P2_shared"], maps["P2"]
        relrot = np.asarray(b["rotation"]) @ np.asarray(a["rotation"]).T
        angle = np.rad2deg(np.arccos(np.clip((np.trace(relrot) - 1) / 2, -1, 1)))
        origin_shift = np.linalg.norm(np.subtract(b["translation"], a["translation"]))
        scores = pd.read_csv(G / f"{g}-F_trajectory.csv").query('split=="val"')
        s = scores.pivot(index="trajectory", columns="protocol", values=METRICS)
        dif = s.xs("P2", level=1, axis=1) - s.xs("P2_shared", level=1, axis=1)
        dif.loc["all"] = dif.mean()
        for track, x in dif.iterrows():
            rows.append(
                dict(
                    group=g,
                    trajectory=track,
                    scale_change_percent=100 * (b["scale"] / a["scale"] - 1),
                    angle_deg=angle,
                    mapped_origin_shift_mm=1000 * origin_shift,
                    **x.to_dict(),
                )
            )
    pd.DataFrame(rows).to_csv(R / "alignment_change.csv", index=False)


def decompose():
    d = {}
    for g in ["G0", "G3"]:
        pose = (
            pd.read_csv(G / f"{g}-F_pose_trajectory.csv")
            .query('protocol=="P2_shared"')
            .set_index("trajectory")
        )
        train = (
            pd.read_csv(G / f"{g}-F_trajectory.csv")
            .query('protocol=="TRAIN"')
            .set_index("trajectory")
        )
        assert len(train) == len(pose) == 14 and (train.views == 15).all()
        assert list(pose.index) == list(train.index)
        d[g] = pose[["t_rmse", "rot_rmse"]].join(train[METRICS])
        d[g]["t_rmse"] *= 1000
    frame = pd.concat([v.add_prefix(g + "_") for g, v in d.items()], axis=1)
    for m in ["t_rmse", "rot_rmse"]:
        a, b = d["G0"][m] ** 2, d["G3"][m] ** 2
        diff = a - b
        frame[m + "_sse_net_reduction_pct"] = 100 * diff / diff.sum()
        for g, v in [("G0", a), ("G3", b)]:
            frame[g + "_" + m + "_without_track"] = np.sqrt((v.sum() - v) / 13)
    frame.to_csv(R / "train_influence.csv")
    print(frame.loc["traj_015"])
    return d["G3"] - d["G0"]


def plot(diff):
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.6), sharey=True)
    fig.subplots_adjust(left=0.109, bottom=0.152, right=0.976, top=0.775, wspace=0.14)
    fig.text(
        0.033,
        0.911,
        "Pose error and image quality by training trajectory",
        size=19,
        weight="bold",
    )
    fig.text(
        0.033,
        0.85,
        "G3 minus G0    /    15 views per trajectory    /    pose RMSE in the shared alignment    /    PSNR at the fixed training cameras",
        color=MUTED,
        size=11,
    )
    y = np.arange(len(diff))[::-1]
    for j, (m, title, sign) in enumerate(
        [
            ("t_rmse", "Centre RMSE   (mm)   ↓", -1),
            ("rot_rmse", "Rotation RMSE   (°)   ↓", -1),
            ("psnr", "TRAIN PSNR   (dB)   ↑", 1),
        ]
    ):
        ax = axes[j]
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=9)
        ax.set_ylim(-0.67, len(y) - 0.33)
        if j == 0:
            ax.set_yticks(y, [t[-3:] for t in diff.index])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.axvline(0, lw=1, color=INK, zorder=1)
        ax.axhspan(0.52, 1.48, color="#edf3f5", zorder=0)
        vals = diff[m].to_numpy()
        ax.barh(
            y, vals, color=np.where(vals * sign > 0, "#087675", "#bb5336"), height=0.56
        )
        for v, k in zip(vals, y):
            txt = f"{v:+.1f}" if j == 0 else f"{v:+.2f}"
            ax.annotate(
                txt,
                (v, k),
                xytext=(4 if v >= 0 else -4, 0),
                textcoords="offset points",
                ha="left" if v >= 0 else "right",
                va="center",
                fontsize=8.8,
            )
        ax.margins(x=0.18)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10)
        ax.locator_params(axis="x", nbins=5)
    fig.text(0.036, 0.042, "Better", weight="bold", color="#087675")
    fig.text(0.102, 0.042, "Worse", weight="bold", color="#bb5336")
    fig.text(
        0.975,
        0.042,
        "Lower pose error and higher PSNR are better.  Track 015 is highlighted.",
        color=MUTED,
        ha="right",
        fontsize=10,
    )
    save(fig, "influence")


if __name__ == "__main__":
    assert read(R / "verification.json")["passed"]
    alignment()
    plot(decompose())
