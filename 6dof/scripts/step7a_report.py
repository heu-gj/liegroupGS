"""Archive TRAIN pose and known-camera VAL rendering results for Step7A."""
import csv
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from common import ROOT, write_json
from src.cameras.se3 import inverse, pose_errors, rotation_geodesic, se3_log
from step6C3_2_c2_paired_baseline_v1.shared import read, require, table


def error_rows(camera, reference, frames):
    tracks = np.array([f["trajectory_id"] for f in frames])
    ids = np.array([f["frame_id"] for f in frames])
    pairs = {k: [] for k in (1, 2, 4)}
    for track in sorted(set(tracks)):
        index = np.flatnonzero(tracks == track)
        index = index[np.argsort(ids[index])]
        for k in pairs:
            pairs[k].extend(zip(index[:-k], index[k:]))
    rows = [{"metric_scope": "train_same_world_ATE", "frames_or_pairs": len(camera),
             "offset": 0, **pose_errors(camera, reference)}]
    for k, pair in pairs.items():
        ij = torch.tensor(pair)
        i, j = ij[:, 0], ij[:, 1]
        pred = inverse(camera[i]) @ camera[j]
        expected = inverse(reference[i]) @ reference[j]
        rows.append({"metric_scope": "train_within_trajectory_RPE", "frames_or_pairs": len(ij),
                     "offset": k, **pose_errors(pred, expected)})
    return rows


def archive_group(group, run_dir, report_dir, result, train, gt, noisy, edges):
    selected = torch.load(ROOT / result["checkpoint"], map_location="cpu", weights_only=True)["camera_c2w"]
    final = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=True)["camera_c2w"]
    reference = gt.detach().cpu()
    scores = []
    for stage, camera in (("noisy", noisy.detach().cpu()), ("selected", selected), ("final", final)):
        scores.extend({"group": group, "stage": stage, **row} for row in error_rows(camera, reference, train.frames))
        t = (camera[:, :3, 3] - reference[:, :3, 3]).norm(dim=-1)
        r = torch.rad2deg(rotation_geodesic(camera[:, :3, :3], reference[:, :3, :3]))
        table(report_dir / f"train_cameras_{stage}.csv", [
            {"frame_id": frame["frame_id"], "trajectory": frame["trajectory_id"],
             **dict(zip(("x", "y", "z"), camera[n, :3, 3].tolist())),
             **dict(zip(("gt_x", "gt_y", "gt_z"), reference[n, :3, 3].tolist())),
             "translation_error_m": float(t[n]), "rotation_error_deg": float(r[n])}
            for n, frame in enumerate(train.frames)
        ])
    with torch.no_grad():
        prediction = selected.to(edges.z.device)
        obs_i, obs_j = prediction[edges.i], prediction[edges.j]
        residual = se3_log(edges.z_inverse @ inverse(obs_i) @ obs_j)
        result["train_observation_fit"] = {
            "translation_tangent_rmse_m": float(residual[:, :3].square().sum(-1).mean().sqrt()),
            "rotation_rmse_deg": float(torch.rad2deg(residual[:, 3:].square().sum(-1).mean().sqrt())),
            "count": len(residual),
        }
    result["final_checkpoint"] = str((run_dir / "final.pt").relative_to(ROOT))
    write_json(report_dir / "training_summary.json", result)
    table(report_dir / "pose_metrics.csv", scores)
    for filename in ("train.jsonl", "protocol.json"):
        shutil.copyfile(run_dir / filename, report_dir / filename)


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def create_plots(folder, groups):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for group in groups:
        log = [json.loads(line) for line in (folder / group / "train.jsonl").read_text().splitlines()]
        for ax, key in zip(axes, ("photometric_loss", "translation_rmse_m", "rotation_geodesic_rmse_deg")):
            ax.plot([row["step"] for row in log], [row[key] for row in log], label=group)
            ax.axvline(600, color="#999999", linewidth=.6, linestyle="--")
    for ax, title in zip(axes, ("Photometric training loss", "TRAIN translation RMSE (m)", "TRAIN rotation RMSE (°)")):
        ax.set(xlabel="Update", ylabel=title)
    axes[0].legend(frameon=False)
    fig.savefig(folder / "training_curves.png", dpi=200)
    plt.close(fig)

    base = read_rows(folder / "G0/train_cameras_selected.csv")
    cols = "xyz"
    plane = sorted(np.argsort(np.var([[float(row[f"gt_{c}"]) for c in cols] for row in base], axis=0))[-2:])
    x, y = [cols[i] for i in plane]
    tracks = sorted({row["trajectory"] for row in base})
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained", sharex=True, sharey=True)
    for group, ax in zip(groups, axes.flat):
        points = read_rows(folder / group / "train_cameras_selected.csv")
        for n, trajectory in enumerate(tracks):
            path = [row for row in points if row["trajectory"] == trajectory]
            ax.plot([float(p[f"gt_{x}"]) for p in path], [float(p[f"gt_{y}"]) for p in path],
                    color="#63666A", linewidth=.8, alpha=.7, label="GT" if n == 0 else None)
            ax.plot([float(p[x]) for p in path], [float(p[y]) for p in path],
                    color="#2B7394", linewidth=1.0, alpha=.8, label="Optimized" if n == 0 else None)
        ax.set(title=group, xlabel=f"World {x} (m)", ylabel=f"World {y} (m)", aspect="equal")
    axes.flat[0].legend(frameon=False)
    fig.savefig(folder / "trajectory_comparison.png", dpi=200)
    plt.close(fig)

    example_names = sorted((folder / "G0/examples").glob("*.png"))
    require(len(example_names) == 3, "Expected three shared VAL views")
    fig, axes = plt.subplots(3, len(groups) + 1, figsize=(10, 4.8), layout="constrained")
    rendering = read(folder / "G0/rendering.json")["per_view"]
    for row, example in enumerate(example_names):
        view = int(example.name.split("_")[0])
        image = np.asarray(Image.open(example))
        width = image.shape[1] // 2
        axes[row, 0].imshow(image[:, :width])
        for col, group in enumerate(groups, 1):
            frame = np.asarray(Image.open(folder / group / "examples" / example.name))
            require(np.array_equal(frame[:, :width], image[:, :width]), "Comparison targets differ")
            axes[row, col].imshow(frame[:, width:])
        for col, ax in enumerate(axes[row]):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(("VAL target", *groups)[col])
        axes[row, 0].set_ylabel(f"Frame {rendering[view]['frame_id']}")
    fig.savefig(folder / "rendering_comparison.png", dpi=200)
    plt.close(fig)


def summarize(folder, groups):
    pose, renders, comparison = [], [], []
    for group in groups:
        local_pose = read_rows(folder / group / "pose_metrics.csv")
        pose.extend(local_pose)
        rendered = read(folder / group / "rendering.json")
        renders.extend({"group": group, "scope": "VAL_known_camera", **row} for row in rendered["per_view"])
        result = read(folder / group / "training_summary.json")
        selected = [row for row in local_pose if row["stage"] == "selected"]
        ate, rpe = [row for row in selected if row["offset"] in ("0", "1")]
        comparison.append({
            "group": group, "selected_step": result["selected_step"], "iterations": result["iterations"],
            "train_translation_ATE_rmse_m": float(ate["translation_rmse_m"]),
            "train_rotation_ATE_rmse_deg": float(ate["rotation_geodesic_rmse_deg"]),
            "train_adjacent_translation_RPE_rmse_m": float(rpe["translation_rmse_m"]),
            "train_adjacent_rotation_RPE_rmse_deg": float(rpe["rotation_geodesic_rmse_deg"]),
            **{f"val_known_camera_{key}": value for key, value in rendered["mean"].items()},
            "optimization_seconds": result["seconds"],
            **{f"train_obs_{key}": value for key, value in result["train_observation_fit"].items() if key != "count"},
        })
    table(folder / "main_comparison.csv", comparison)
    table(folder / "pose_metrics.csv", pose)
    table(folder / "rendering_metrics.csv", renders)
    create_plots(folder, groups)
