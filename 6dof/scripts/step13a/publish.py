"""Assemble the completed campaign from persisted measurements."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pose_metrics import METHODS, RPE_HORIZONS, table
from preflight import HORIZONS, SCENES

COLORS = ("#64748b", "#275b8c", "#20806d", "#ad6e29", "#9d3f55")
LABELS = ("DFNet", "GS-CPR", "+ SE(3)", "+ D0", "+ D1")


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save(figure, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        figure.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(figure)


def by_scene(rows, metrics, folder, name):
    group = {(r["scene"], r["method"]): r for r in rows}
    f, axs = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 3), squeeze=False)
    x = np.arange(len(SCENES))
    for ax, (metric, label) in zip(axs[0], metrics):
        for i, (m, color, description) in enumerate(zip(METHODS, COLORS, LABELS)):
            vals = [float(group[s, m][metric]) for s in SCENES]
            ax.bar(x + (i - 2) * 0.15, vals, 0.15, label=description, color=color)
        ax.set_xticks(x, SCENES, rotation=45, ha="right")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.2)
    f.legend(*axs[0][0].get_legend_handles_labels(), loc="upper center", ncols=5, frameon=False)
    f.tight_layout(rect=(0, 0, 1, .88))
    save(f, folder, name)


def multi_horizon(curves, ylabel, filename, figures):
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    ks = sorted(next(iter(curves.values())))
    for method, ys in curves.items():
        color = COLORS[METHODS.index(method)] if method in METHODS else COLORS[3 + int(method[-1])]
        label = LABELS[METHODS.index(method)] if method in METHODS else method
        ax.plot(ks, [ys[k] for k in ks], color=color, marker="o", label=label)
    ax.set(xlabel="Frame offset", ylabel=ylabel, xticks=ks)
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    save(fig, figures, filename)


def trajectories_and_renders(task, archive, figures, views):
    from PIL import Image

    scene_fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
    for s, ax in zip(("chess", "office", "stairs"), axs):
        seq_path = min((task / "estimated" / s).glob("seq-*.npz"))
        with np.load(seq_path, allow_pickle=False) as result:
            gt = np.stack([np.loadtxt(archive / "datasets" / f"pgt_7scenes_{s}" / "test" / "poses" /
                                      name.replace(".color.png", ".pose.txt"))
                           for name in result["image_name"]])
            ax.plot(gt[:, 0, 3], gt[:, 2, 3], color="black", lw=1.3, label="PGT")
            for m, i in (("B0", 0), ("B1", 1), ("B4", 4)):
                poses = result[m]
                ax.plot(poses[:, 0, 3], poses[:, 2, 3], color=COLORS[i], lw=0.85, label=LABELS[i])
        ax.set(title=f"{s} / {seq_path.stem}", xlabel="X (m)", ylabel="Z (m)", aspect="equal")
    scene_fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncols=4, frameon=False)
    scene_fig.tight_layout(rect=(0, 0, 1, .86))
    save(scene_fig, figures, "qualitative_trajectories")

    sample_fig, axes = plt.subplots(3, 5, figsize=(10, 5))
    for s, axes_row in zip(("chess", "office", "stairs"), axes):
        options = sorted({row["image_name"] for row in views if row["scene"] == s})
        frame = options[1]
        candidates = {row["method"]: row for row in views if row["scene"] == s and row["image_name"] == frame}
        paths = [candidates["B0"]["reference_rgb"]] + [
            candidates[m]["synthesized_rgb"] for m in ("B0", "B1", "B2", "B4")
        ]
        for ax, path, label in zip(axes_row, paths, ("Query", *LABELS[:3], LABELS[4])):
            with Image.open(path) as image:
                ax.imshow(np.array(image))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
            if s == "chess":
                ax.set_title(label)
        axes_row[0].set_ylabel(s)
    sample_fig.tight_layout(pad=.5)
    save(sample_fig, figures, "qualitative_renders")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    task, out = args.task, args.output
    priors, calibration, optical, views, optim, edge_list, training = {}, {}, [], [], [], [], []
    for scene in SCENES:
        prior_dir = task / "priors" / scene
        receipt = read(prior_dir / "prior_summary.json")
        priors[scene] = receipt
        calibration[scene] = read(task / "calibration" / f"{scene}.json")
        for method in ("D0", "D1"):
            for line in (prior_dir / method / "training.jsonl").read_text().splitlines():
                training.append({"scene": scene, "method": method, **json.loads(line)})
        for row in read(task / "estimated" / scene / "sequence_optimization_metrics.json"):
            horizon = row.pop("horizon_losses")
            fd = row.pop("finite_difference_check")
            optim.append({"scene": scene, **row, **{f"objective_k{k}": v for k, v in horizon.items()},
                          **{f"fd_{key}": value for key, value in fd.items()}})
        edge_list.extend({"scene": scene, **row} for row in
                         csv_rows(task / "estimated" / scene / "temporal_edge_manifest.csv"))
        optical.extend(csv_rows(task / "render_evaluation" / scene / "rendering_metrics.csv"))
        selection = task / "render_evaluation" / scene / "qualitative_frame_manifest.csv"
        if selection.is_file():
            views.extend(csv_rows(selection))
    write_json(out / "deeplie_train_manifest.json", priors)
    write_json(out / "temporal_gradient_calibration.json", calibration)
    table(out / "d0_d1_training_metrics.csv", training)
    table(out / "temporal_edge_manifest.csv", edge_list)
    table(out / "sequence_optimization_metrics.csv", optim)
    table(out / "rendering_metrics.csv", optical)
    table(out / "qualitative_frame_manifest.csv", views)

    scenes = csv_rows(out / "pose_metrics_by_scene.csv")
    trajectories = csv_rows(out / "trajectory_ate_rpe.csv")
    render_index = {(r["scene"], r["method"]): r for r in optical}
    paired_path = out / "paired_comparison.csv"
    paired = csv_rows(paired_path)
    for row in paired:
        a = render_index[row["scene"], row["candidate"]]
        b = render_index[row["scene"], row["control"]]
        row.update({f"delta_{metric}": float(a[metric]) - float(b[metric])
                    for metric in ("PSNR", "SSIM", "LPIPS")})
    table(paired_path, paired)
    by_scene(scenes, (("median_translation_cm", "Median translation (cm)"),
                      ("median_rotation_deg", "Median rotation (°)")),
             args.figures, "localization_error")
    by_scene(scenes, (("accuracy_5cm_5deg_pct", "5 cm / 5° (%)"),
                      ("accuracy_2cm_2deg_pct", "2 cm / 2° (%)")),
             args.figures, "localization_accuracy")
    by_scene(scenes, (("ATE_translation_rmse_m", "ATE translation RMSE (m)"),
                      ("ATE_rotation_rmse_deg", "ATE rotation RMSE (°)")),
             args.figures, "trajectory_ate")
    by_scene(optical, (("PSNR", "PSNR (dB)"), ("SSIM", "SSIM"), ("LPIPS", "LPIPS")),
             args.figures, "rendering_quality")
    for key, label in (("translation_rmse_m", "RPE translation RMSE (m)"),
                       ("rotation_rmse_deg", "RPE rotation RMSE (°)")):
        multi_horizon({m: {k: np.mean([
            float(row[f"RPE_k{k}_{key}"]) for row in trajectories
            if row["method"] == m and row.get(f"RPE_k{k}_{key}")
        ]) for k in RPE_HORIZONS} for m in METHODS}, label, f"trajectory_rpe_{key}", args.figures)
    multi_horizon({m: {k: np.mean([priors[s]["models"][m][f"k{k}_train_raw_L2_rmse"]
                                  for s in SCENES]) for k in HORIZONS} for m in ("D0", "D1")},
                  "TRAIN latent endpoint RMSE", "deeplie_motion_error", args.figures)
    trajectories_and_renders(task, args.upstream, args.figures, views)


if __name__ == "__main__":
    main()
