"""Assemble the completed campaign from persisted measurements."""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pose_metrics import METHODS, RPE_HORIZONS, table
from preflight import HORIZONS, SCENES
from src.se3_deeplie_v1.representation import relative_left
from temporal import edges, frozen_priors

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
        path = folder / f"{name}.{ext}"
        figure.savefig(path, dpi=300, bbox_inches="tight")
        if ext == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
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


@torch.no_grad()
def endpoint_evaluation(task, upstream, scene):
    """Score frozen encoders on reference motions after all estimated poses are saved."""
    metrics = defaultdict(lambda: [0.0, 0])
    models = frozen_priors(task / "priors" / scene, torch.device("cpu"))
    for path in sorted((task / "estimated" / scene).glob("seq-*.npz")):
        with np.load(path, allow_pickle=False) as package:
            ref = upstream / "datasets" / f"pgt_7scenes_{scene}" / "test" / "poses"
            poses = torch.from_numpy(np.stack([
                np.loadtxt(ref / name.replace(".color.png", ".pose.txt"), dtype=np.float32)
                for name in package["image_name"]
            ]))
            windows = edges(package["frame_id"].tolist(), poses.device)
        for method, (model, _) in models.items():
            z = model(poses)
            for k, window in windows.items():
                if len(window):
                    i, j = window.unbind(-1)
                    delta = z[j] - model.action(relative_left(poses[i], poses[j]), z[i])
                    metrics[method, k][0] += float(delta.double().square().sum())
                    metrics[method, k][1] += len(i)
    rows = []
    for (method, k), (sum_sq, count) in sorted(metrics.items()):
        rmse = np.sqrt(sum_sq / count)
        rows.append({"scene": scene, "method": method, "k": k, "windows": count,
                     "raw_L2_rmse": rmse, "normalized_by_train_latent_rms": rmse / models[method][1]})
    return rows


def trajectories_and_renders(task, archive, figures, views):
    from PIL import Image

    date = datetime.now(timezone.utc).date().isoformat()
    notice = f"Adapted from Microsoft 7-Scenes for non-commercial research. Figure generated {date}."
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
    scene_fig.text(.5, .015, notice, ha="center", fontsize=7)
    scene_fig.tight_layout(rect=(0, .045, 1, .86))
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
    sample_fig.text(.5, .015, notice, ha="center", fontsize=7)
    sample_fig.tight_layout(rect=(0, .045, 1, 1), pad=.5)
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
    baseline_path = out / "gscpr_baseline_metrics.csv"
    baseline = csv_rows(baseline_path)
    official = {(row["scene"], row["method"]): row for row in baseline}
    partitions = {}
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
        with (task / "formal" / "poses" / scene / "frames.jsonl").open() as file:
            frames = [json.loads(line) for line in file]
        score = official[scene, "B1"]
        if len(frames) != int(score["frames"]):
            raise ValueError(f"Incomplete upstream GS-CPR frame export for {scene}")
        reprojection = [row["pnp_inlier_reprojection_rmse_px"] for row in frames
                        if row["pnp_inlier_reprojection_rmse_px"] is not None]
        score.update({
            "pnp_successful_frames": sum(row["pnp_success"] for row in frames),
            "median_pnp_matches": np.median([row["pnp_match_count"] for row in frames]),
            "median_pnp_inliers": np.median([row["pnp_inlier_count"] for row in frames]),
            "median_inlier_reprojection_rmse_px": np.median(reprojection) if reprojection else None,
            "timed_render_seconds": sum(row["render_seconds"] for row in frames),
            "timed_refinement_seconds": sum(row["refinement_seconds"] for row in frames),
        })
        receipt_path = task / "formal" / "poses" / scene / "partition_receipt.json"
        if receipt_path.is_file():
            partitions[scene] = read(receipt_path)
    table(baseline_path, baseline)
    if partitions:
        manifest_path = out / "gscpr_commit_manifest.json"
        manifest = read(manifest_path)
        manifest["query_partitions"] = partitions
        manifest["independent_partition_parity"] = read(task / "shard_parity" / "receipt.json")
        write_json(manifest_path, manifest)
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
    endpoint_rows = [row for scene in SCENES
                     for row in endpoint_evaluation(task, args.upstream, scene)]
    table(out / "prior_test_endpoint_metrics.csv", endpoint_rows)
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
    for key, label in (("raw_L2_rmse", "TEST latent endpoint RMSE"),
                       ("normalized_by_train_latent_rms", "TEST endpoint RMSE / TRAIN latent RMS")):
        multi_horizon({m: {k: np.mean([row[key] for row in endpoint_rows
                                      if row["method"] == m and row["k"] == k])
                          for k in HORIZONS} for m in ("D0", "D1")},
                      label, f"deeplie_motion_error_{key}", args.figures)
    trajectories_and_renders(task, args.upstream, args.figures, views)


if __name__ == "__main__":
    main()
