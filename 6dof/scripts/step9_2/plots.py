"""Plots for the fixed Step9 formal protocol."""
from collections import defaultdict
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

GROUPS = ("G1", "C1", "MLP")
COLORS = dict(G1="#63748A", C1="#1D7682", MLP="#B76D43")


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def cell_id(row):
    return row["scene"], row["seed"]


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def grouped_cells(axes, cells, rows, metrics, mode=None):
    x = np.arange(len(cells))
    for ax, (key, label) in zip(axes, metrics):
        for i, group in enumerate(GROUPS):
            data = {cell_id(row): row[key] for row in rows
                    if row["method"] == group and (mode is None or row["mode"] == mode)}
            ax.bar(x + (i - 1) * .24, [data[cell_id(c)] for c in cells],
                   width=.23, color=COLORS[group], label=group)
        ax.set_ylabel(label)
        labels = [f"{c['scene'].replace('office_', 'O')} / {c['seed']}" for c in cells]
        ax.set_xticks(x, labels, rotation=30, ha="right", fontsize=8)
        clean(ax)


def pose_plot(folder, cells, rows):
    rows = [r for r in rows if r["stage"] == "final" and r["metric_scope"] == "val_same_world_pose"]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.4), layout="constrained")
    grouped_cells(ax, cells, rows, [("translation_rmse_m", "Translation RMSE (m)"),
                                    ("rotation_geodesic_rmse_deg", "Rotation RMSE (°)")])
    ax[0].legend(frameon=False, ncol=3)
    fig.suptitle("Independent validation camera pose recovery")
    save(fig, folder, "pose_accuracy")


def render_plot(folder, cells, rows):
    fig, axs = plt.subplots(2, 3, figsize=(15, 6.2), layout="constrained")
    for i, mode in enumerate(("gt_camera", "estimated_camera")):
        grouped_cells(axs[i], cells, rows, [("PSNR", "PSNR (dB)"), ("SSIM", "SSIM"), ("LPIPS", "LPIPS")], mode)
        for ax, title in zip(axs[i], ("PSNR", "SSIM", "LPIPS")):
            ax.set_title(f"{'GT' if i == 0 else 'Estimated'} cameras · {title}", fontsize=10)
    axs[0, 0].legend(frameon=False, ncol=3, fontsize=8)
    save(fig, folder, "render_quality")


def paired_plot(folder, cells, pairs):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, max(3.4, len(cells) * .46)), layout="constrained")
    labels = [f"{c['scene']} / {c['seed']}" for c in cells]
    for ax, key, title, mult in zip(axes, ("translation_rmse_m", "rotation_geodesic_rmse_deg"),
                                   ("Translation RMSE gain (mm)", "Rotation RMSE gain (°)"), (1000, 1)):
        lookup = {cell_id(r): r["benefit"] * mult for r in pairs
                  if r["contrast"] == "C1_vs_MLP" and r["scope"] == "val_pose" and r["metric"] == key}
        values = [lookup[cell_id(c)] for c in cells]
        ax.barh(labels, values, color=[COLORS["C1"] if v >= 0 else COLORS["MLP"] for v in values])
        ax.invert_yaxis()
        ax.axvline(0, c="black", lw=.8)
        ax.set_xlabel(title)
        clean(ax)
    fig.suptitle("C1 vs MLP · positive favors C1")
    save(fig, folder, "paired_c1_mlp_benefit")


def scene_plot(folder, cells, rows):
    scenes = list(dict.fromkeys(c["scene"] for c in cells))
    fig, axes = plt.subplots(2, len(scenes), figsize=(4.0 * len(scenes), 5.6), squeeze=False, layout="constrained")
    for n, scene in enumerate(scenes):
        for index, (key, label) in enumerate((("translation_rmse_m", "Translation RMSE (m)"),
                                             ("rotation_geodesic_rmse_deg", "Rotation RMSE (°)"))):
            ax = axes[index, n]
            for j, method in enumerate(GROUPS):
                values = [r[key] for r in rows if r["method"] == method and r["scene"] == scene
                          and r["metric_scope"] == "val_same_world_pose" and r["stage"] == "final"]
                ax.bar(j, np.mean(values), color=COLORS[method], alpha=.85, width=.57)
                ax.scatter(j + np.linspace(-.12, .12, len(values)), values, color="black", s=12, zorder=3)
            ax.set(xticks=range(3), xticklabels=GROUPS, ylabel=label)
            if index == 0:
                ax.set_title(scene)
            clean(ax)
    save(fig, folder, "scene_pose_comparison")


def latent_plot(folder, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), layout="constrained")
    for ax, key, label in zip(axes, ("raw_L2_RMSE", "normalized_L2_RMSE"),
                             ("Latent L2 RMSE", "L2 RMSE / TRAIN centered RMS")):
        for method in ("C1", "MLP"):
            values = defaultdict(list)
            for row in rows:
                if row["method"] == method and row["k"] is not None:
                    values[row["k"]].append(row[key])
            x = sorted(values)
            mean = [np.mean(values[k]) for k in x]
            minimum = [min(values[k]) for k in x]
            maximum = [max(values[k]) for k in x]
            ax.plot(x, mean, "o-", color=COLORS[method], label=method)
            ax.fill_between(x, minimum, maximum, color=COLORS[method], alpha=.12)
        ax.set(xlabel="Prediction horizon", ylabel=label, xticks=x)
        ax.legend(frameon=False)
        clean(ax)
    save(fig, folder, "latent_window_prediction")


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def convergence(folder, results, cells):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
    for method in GROUPS:
        all_rows = defaultdict(list)
        all_prior = defaultdict(list)
        for cell in cells:
            root = results / cell["scene"] / f"seed{cell['seed']}"
            for row in jsonl(root / method / "3dgs_train.jsonl"):
                all_rows[row["step"]].append(row["photometric_loss"])
            if method != "G1":
                raw = jsonl(root / f"{method}_prior_train.jsonl")
                for start in range(0, len(raw), 100):
                    all_prior[start + 100].append(np.mean([r["loss"] for r in raw[start:start + 100]]))
        x = sorted(all_rows)
        axes[0].plot(x, [np.mean(all_rows[k]) for k in x], label=method, color=COLORS[method])
        if all_prior:
            x = sorted(all_prior)
            axes[1].plot(x, [np.mean(all_prior[k]) for k in x], label=method, color=COLORS[method])
        val_rows = defaultdict(list)
        for cell in cells:
            root = results / cell["scene"] / f"seed{cell['seed']}"
            for row in jsonl(root / method / "val_pose_train.jsonl"):
                val_rows[row["step"]].append(row["photo"])
        x = sorted(val_rows)
        averaged = [np.mean([v for k in x[start:start+15] for v in val_rows[k]]) for start in range(0, len(x), 15)]
        axes[2].plot(x[14::15], averaged, label=method, color=COLORS[method])
    axes[0].axvspan(0, 600, color="grey", alpha=.12)
    for ax, title, ylab in zip(axes, ("3DGS TRAIN", "Prior TRAIN (100-step bins)", "VAL pose fit (15-step bins)"),
                              ("Photometric loss", "Training loss", "Photometric loss")):
        ax.set(xlabel="Iteration", ylabel=ylab, title=title)
        ax.legend(frameon=False, fontsize=8)
        clean(ax)
    save(fig, folder, "training_convergence")


def trajectory_and_views(folder, outputs, results, cells):
    examples = [cell for cell in cells if cell["seed"] == 401]
    fig, axes = plt.subplots(1, len(examples), figsize=(4.2 * len(examples), 4), squeeze=False, layout="constrained")
    for ax, cell in zip(axes[0], examples):
        place = results / cell["scene"] / "seed401"
        for method in GROUPS:
            rows = json.loads((place / method / "val_trajectory.json").read_text())
            first = rows[0]["track"]
            rows = [r for r in rows if r["track"] == first]
            if method == "G1":
                for key, name, linestyle in (("reference", "GT", "-"), ("noisy", "Noisy", "--")):
                    a = np.array([r[key] for r in rows])
                    ax.plot(a[:, 0], a[:, 2], color="#24262B" if key == "reference" else "#AAAAAA",
                            ls=linestyle, label=name)
            a = np.array([r["estimate"] for r in rows])
            ax.plot(a[:, 0], a[:, 2], color=COLORS[method], label=method, lw=1.2)
        ax.set(xlabel="World X (m)", ylabel="World Z (m)", title=f"{cell['scene']} / 401 · {first}")
        ax.set_aspect("equal")
        clean(ax)
    axes[0][0].legend(frameon=False, fontsize=8)
    save(fig, folder, "validation_trajectories")

    fig, axes = plt.subplots(2 * len(examples), 4, figsize=(10, 3.05 * len(examples)), squeeze=False, layout="constrained")
    for n, cell in enumerate(examples):
        for j, mode in enumerate(("gt_camera", "estimated_camera")):
            row = axes[2*n+j]
            for i, method in enumerate(GROUPS):
                path = outputs / cell["scene"] / "seed401" / method / "examples" / mode / "000_target_render.png"
                with Image.open(path) as image:
                    w, h = image.size
                    row[i+1].imshow(image.crop((w//2, 0, w, h)))
                    if not i:
                        row[0].imshow(image.crop((0, 0, w//2, h)))
                if not n and not j:
                    row[i+1].set_title(method)
            if not n and not j:
                row[0].set_title("VAL target")
            row[0].set_ylabel(f"{cell['scene']}\n{'GT camera' if not j else 'Estimated camera'}", fontsize=8)
            for ax in row:
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
    save(fig, folder, "validation_rendering_examples")


def make_figures(folder, outputs, results, cells, tables, pairs):
    folder.mkdir(parents=True, exist_ok=True)
    pose_plot(folder, cells, tables["pose_metrics"])
    render_plot(folder, cells, tables["render_metrics"])
    paired_plot(folder, cells, pairs)
    scene_plot(folder, cells, tables["pose_metrics"])
    latent_plot(folder, tables["latent_geometry_metrics"])
    convergence(folder, results, cells)
    trajectory_and_views(folder, outputs, results, cells)
