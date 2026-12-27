"""Render VAL figures from the same first-frame coordinates as the CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import HORIZONS, METHODS, canonical, errors, rpe

COLORS = dict(GT="#20242B", B0="#C34E0B", B1="#9971B0", B2="#008868", B3="#0068AF")
LABELS = dict(GT="GT", B0="B0 · VGGT", B1="B1 · MLP", B2="B2 · k=1 loss",
              B3="B3 · DeepLie D1")
MARKERS = dict(GT="", B0="o", B1="s", B2="^", B3="D")


def _save(fig, folder, stem, title):
    fig.suptitle(title, fontsize=11, fontweight="medium")
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.18 if "trajectories" in stem else .08)
    plt.close(fig)


def _line(axis, method, x, y):
    axis.plot(x, y, color=COLORS[method], marker=MARKERS[method], markersize=4,
              label=LABELS[method], lw=1.5)


def _trajectories(keys, gt, p, folder, suffix, corrected):
    # A common equal-aspect scale in all three axes per trajectory. Keep both
    # figures on identical limits so a different auto-zoom cannot mimic a gain.
    fig = plt.figure(figsize=(3.4 * len(keys), 3.4), constrained_layout=True)
    for i, key in enumerate(keys):
        ax = fig.add_subplot(1, len(keys), i + 1, projection="3d")
        tracks = {m: t[i, :, :3, 3] for m, t in {"GT": gt, **{m: p[m] for m in ("B0","B3") if m in p}}.items()}
        all_points = np.concatenate(list(tracks.values()))
        mid = (all_points.min(0) + all_points.max(0)) * .5
        width = max(.001, np.ptp(all_points, axis=0).max()) * .56
        for c, limit in zip(mid, [ax.set_xlim, ax.set_ylim, ax.set_zlim]):
            limit(c - width, c + width)
        ax.set_box_aspect((1, 1, 1))
        for method, xyz in tracks.items():
            if method == "B3" and not corrected:
                continue
            ax.plot(*xyz.T, color=COLORS[method], ls="--" if method == "GT" else "-",
                    label=LABELS[method], marker=MARKERS[method], markersize=2.3,
                    linewidth=1.7 if method == "GT" else 1.1)
        ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title=str(key))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.labelpad = 2
        ax.tick_params(labelsize=7, pad=0)
        ax.legend(loc="upper left", fontsize=7, frameon=False)
    title = "DeepLie correction" if corrected else "VGGT trajectory"
    _save(fig, folder, "refined_trajectories" if corrected else "vggt_trajectories",
          f"{title} in first-camera coordinates   /   {suffix}")


def scene_effects(scene_scores, folder, suffix):
    """One group per observed scene. Pilot contains only office_2."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.35), constrained_layout=True)
    x = np.arange(len(scene_scores))
    for ax, metric, unit in zip(axes, ["translation_rmse_mm", "rotation_rmse_deg"], ["mm", "°"]):
        for j, m in enumerate(METHODS[1:]):
            gain = [s["B0"][metric] - s[m][metric] for s in scene_scores.values()]
            ax.bar(x + (j-1) * .23, gain, width=.21, color=COLORS[m], label=LABELS[m])
        ax.axhline(0, color="#424854", lw=.8)
        ax.set(xticks=x, xticklabels=list(scene_scores), ylabel=f"RMSE reduction ({unit})")
    axes[0].legend(fontsize=8, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1))
    _save(fig, folder, "scene_effects", f"Reduction from VGGT by scene   /   {suffix}")


def make_figures(val_gt, val_preds, figs, *, scene="office_2", seed=401):
    folder = Path(figs)
    folder.mkdir(parents=True, exist_ok=True)
    keys, g, p = canonical(val_gt, val_preds)
    suffix = f"{scene} · VAL · seed {seed}"
    style = {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
             "axes.spines.right": False, "axes.axisbelow": True, "axes.labelcolor": "#343946"}
    with plt.rc_context(style):
        for corrected in (False, True):
            _trajectories(keys, g, p, folder, suffix, corrected)
        scores = {m: {} for m in METHODS}
        for j, name, unit, factor in [(0, "translation", "mm", 1000), (1, "rotation", "deg", 1)]:
            fig, ax = plt.subplots(figsize=(6.4, 3.3), constrained_layout=True)
            x = np.arange(len(keys) + 1)
            for i, m in enumerate(METHODS):
                e = errors(g, p[m])[j] * factor
                pooled = float(np.sqrt(np.mean(e**2)))
                scores[m][name + "_rmse_" + unit] = pooled
                vals = [*np.sqrt(np.mean(e**2, axis=1)), pooled]
                ax.bar(x + .19 * (i - 1.5), vals, width=.175, color=COLORS[m], label=LABELS[m])
            ax.set(xticks=x, xticklabels=[*map(str, keys), "Pooled"], ylabel=f"RMSE ({unit})")
            ax.grid(axis="y", alpha=.2)
            ax.legend(frameon=False, ncol=2, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1))
            _save(fig, folder, name + "_error", f"{name.title()} error by trajectory   /   {suffix}")

        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.35), constrained_layout=True)
        for ax, field, label in zip(axes, ["translation_rpe_mm", "rotation_rpe_deg"],
                                    ["Translation RMSE (mm)", "Rotation RMSE (°)"]):
            for m in METHODS:
                _line(ax, m, HORIZONS, [rpe(g, p[m], k)[field] for k in HORIZONS])
            ax.set(xlabel="Frame separation k", xticks=HORIZONS, ylabel=label, ylim=(0, None))
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1))
        _save(fig, folder, "multihorizon_rpe", f"Relative pose errors   /   {suffix}")

        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.35), constrained_layout=True)
        for j, label in enumerate(["Position change (mm)", "Angle change (°)"]):
            for m in METHODS[1:]:
                changes = errors(p["B0"], p[m])[j].ravel() * (1000 if j == 0 else 1)
                x = np.sort(changes)
                axes[j].step(np.r_[0, x], np.linspace(0, 1, len(x)+1), where="post",
                             color=COLORS[m], label=LABELS[m])
            axes[j].set(xlabel=label, ylabel="Cumulative fraction", xlim=(0, None), ylim=(0, 1.04))
            axes[j].grid(alpha=.2)
        axes[0].legend(fontsize=8, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1))
        _save(fig, folder, "correction_distribution", f"Correction magnitude   /   {suffix}")
        scene_effects({scene: scores}, folder, f"VAL · seed {seed}")


def baseline_report(train_gt, val_gt, raw, out, figs):
    """Publish B0-only measurements when the TRAIN scale check blocks training."""
    from .metrics import relative, _score, _write

    figs.mkdir(exist_ok=True, parents=True)
    motion = []
    for split, labels in [("train", train_gt), ("val", val_gt)]:
        keys = sorted(labels)
        g, x = [np.stack([relative(source[k]) for k in keys]) for source in (labels, raw[split])]
        rows = []
        for i, name in enumerate(keys + ["ALL"]):
            idx = slice(None) if name == "ALL" else slice(i, i+1)
            meta = dict(scene="office_2", split=split.upper(), trajectory=name, method="B0",
                        assumption="one native unit treated as one metre")
            stats, horizons = _score(g[idx], x[idx], x[idx])
            rows.append({**meta, **stats})
            motion.extend({**meta, **row} for row in horizons)
        _write(out / f"{split}_pose_metrics.csv", rows)
    _write(out / "multihorizon_rpe.csv", motion)
    _trajectories(keys, g, {"B0": x}, figs, "office_2 VAL, 1 unit assumed = 1 m", False)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), constrained_layout=True)
    for ax, unit, label in zip(axes, ("translation_rpe_mm", "rotation_rpe_deg"),
                               ("Translation (mm)", "Rotation (degrees)")):
        for name in keys + ["ALL"]:
            points = [r[unit] for r in motion if r["split"] == "VAL" and r["trajectory"] == name]
            ax.plot(HORIZONS, points, ".-", label=name,
                    **({"color": "#172940", "lw": 2.4} if name == "ALL" else {"lw": 1}))
        ax.set(xticks=HORIZONS, xlabel="Frame gap", ylabel=label)
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=7)
    _save(fig, figs, "vggt_rpe", "B0 VGGT relative errors   /   office_2 VAL, 1 unit assumed = 1 m")
