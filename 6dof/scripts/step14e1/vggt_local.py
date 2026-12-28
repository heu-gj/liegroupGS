"""Read frozen TRAIN P2 rows and plot one path in the same world frame. No refit."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .paths import R, read, train_ids
from .vggt_compare import reference
from .vggt_views import AMBER, BLUE, INK, save


def rows(name):
    with (R / name).open() as f:
        return list(csv.DictReader(f))


def column(data, key):
    return np.array([float(row[key]) for row in data])


def load(method, world, ids, tracks):
    tag = method + "-F"
    assert read(R / (tag + "_audit.json"))["frozen"]
    pose = [r for r in rows(tag + "_pose.csv") if r["protocol"] == "P2"]
    depth = [r for r in rows("vggt_depth_frames.csv")
             if r["method"] == method and r["diagnostic"] == "TRAIN_centres_P2"]
    head = [r for r in rows("vggt_depth_head_frames.csv") if r["method"] == method]
    for data, key in [(pose, "frame"), (depth, "id"), (head, "id")]:
        np.testing.assert_array_equal(column(data, key), ids)
    np.testing.assert_array_equal([r["trajectory"] for r in pose], tracks)
    np.testing.assert_array_equal([r["track"] for r in depth], tracks)
    # Archived P2 coordinates use the first TRAIN camera basis. Return to the
    # fixed Habitat world basis for the horizontal display with no new fit.
    centres = np.stack([column(pose, key) for key in "xyz"], axis=1)
    xyz = centres @ world[0, :3, :3].T + world[0, :3, 3]
    err = column(pose, "centre_error")
    np.testing.assert_allclose(np.linalg.norm(xyz-world[:, :3, 3], axis=1), err, atol=1e-7)
    return xyz, [err, column(pose, "rotation_error_deg"), 100*column(depth, "abs_rel"),
                 100*(1-column(head, "positive")/column(head, "points"))]


def floor(xyz):
    return xyz[:, [0, 2]] * np.array([1, -1])


def bounds(all_points):
    pts = np.concatenate(all_points)
    mid = (pts.max(0) + pts.min(0)) / 2
    radius = max(np.ptp(pts, axis=0)) * .56
    return np.stack((mid-radius, mid+radius), axis=1)


def main():
    _, world, frames = reference()
    ids = train_ids()
    tracks = np.array([row["trajectory_id"] for row in frames])
    mask = tracks == "traj_015"
    local = ids[mask]
    np.testing.assert_array_equal(local, np.arange(225, 240))
    gt = floor(world[:, :3, 3])
    methods = [("E2", BLUE, "o"), ("E5a", AMBER, "s")]
    data = {name: load(name, world, ids, tracks) for name, _, _ in methods}
    xy = {name: floor(p) for name, (p, _) in data.items()}
    common = bounds([gt, *xy.values()])
    zoom = bounds([p[mask] for p in [gt, *xy.values()]])
    fig = plt.figure(figsize=(7.2, 6.2))
    fig.text(.065, .986, "Joint VGGT    /    Global camera accuracy and a local failure", va="top",
             weight="bold", fontsize=11)
    fig.text(.065, .941, "Frozen P2 coordinates for all 210 TRAIN views. Both overview maps share one scale.",
             fontsize=8.4, va="top")
    ax = fig.subplots(1, 3, gridspec_kw=dict(left=.073, right=.983, bottom=.554, top=.864, wspace=.22))
    for j, a in enumerate(ax):
        limits = common if j < 2 else zoom
        a.set(xlim=limits[0], ylim=limits[1], xlabel="X (m)", aspect="equal")
        if not j:
            a.set_ylabel("−Z (m)")
        a.grid(lw=.4, alpha=.4)
        a.tick_params(labelsize=7, length=2, pad=1.5)
        a.set_axisbelow(True)
        if j < 2:
            name, color, _ = methods[j]
            err = data[name][1][0]
            a.set_title(f"{name}-F    ATE {np.sqrt(np.mean(err**2)):.3f} m", weight="bold", color=color)
            for path in np.unique(tracks):
                idx = tracks == path
                for values, shade in [(gt, INK), (xy[name], color)]:
                    a.plot(*values[idx].T, color=shade, lw=.85, alpha=.66)
            for values, shade in [(gt, INK), (xy[name], color)]:
                a.plot(*values[mask].T, c=shade, lw=1.7, marker="o", ms=2.3)
        else:
            a.set_title("traj_015    /    detail", weight="bold")
            for values, shade, m in [(gt, INK, "o"), (xy["E2"], BLUE, "o"), (xy["E5a"], AMBER, "s")]:
                a.plot(*values[mask].T, c=shade, lw=1.25, marker=m, ms=2.4)
                a.scatter(*values[mask][-1], marker="X", s=41, color=shade, edgecolor="white", lw=.4, zorder=5)
    keys = [Line2D([], [], color=INK, label="Ground truth")]
    keys.extend(Line2D([], [], color=c, marker=m, ms=3, label=name+"-F") for name, c, m in methods)
    keys.append(Line2D([], [], color=INK, marker="X", ms=5, ls="", label="Frame 239"))
    fig.legend(handles=keys, frameon=False, ncol=4, loc="center", bbox_to_anchor=(.5, .464), fontsize=8)
    fig.text(.065, .412, "traj_015    /    The shaded interval marks frames 233–234", fontsize=9.2, weight="bold")
    axes = fig.subplots(2, 2, gridspec_kw=dict(left=.078, right=.986, bottom=.073, top=.354, wspace=.225, hspace=.64))
    labels = ["Centre error (m)", "Rotation error (°)", "Depth AbsRel (%)", "Point head with z ≤ 0 (%)"]
    for i, (a, title) in enumerate(zip(axes.ravel(), labels)):
        a.axvspan(232.5, 234.5, fc="#E5E9EF", ec="none", zorder=0)
        for name, c, m in methods:
            a.plot(local, data[name][1][i][mask], color=c, marker=m, ms=3, lw=1.2,
                   markeredgewidth=.35, markeredgecolor="white")
        a.set_xlim(224.6, 239.4)
        a.set_ylim(bottom=-a.get_ylim()[1]*.04)
        if i == 3:
            a.set_ylim(-4, 100)
            a.set_yticks([0, 50, 100])
        if i == 0:
            a.set_yticks([0, .5, 1, 1.5])
        a.set_xticks(local[::2])
        if i >= 2:
            a.set_xlabel("TRAIN frame ID")
        a.grid(axis="y", lw=.4, alpha=.4)
        a.tick_params(labelsize=7.2, length=2, pad=1.5)
        a.set_title(title, loc="left", weight="medium", fontsize=8.5, pad=3)
    save(fig, "local_trajectory")
    for name, (_, values) in data.items():
        err = values[0]
        print(name, "ATE, path ATE, path squared-error fraction", np.sqrt(np.mean(err**2)),
              np.sqrt(np.mean(err[mask]**2)), np.sum(err[mask]**2)/np.sum(err**2))
        print("Path rotation RMSE, mean AbsRel", np.sqrt(np.mean(values[1][mask]**2)), values[2][mask].mean())


if __name__ == "__main__":
    main()
