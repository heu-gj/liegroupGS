"""Final pose scoring in the original PGT reference frame."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from preflight import SCENES, read_split
from temporal import edges
from src.cameras.se3 import inverse, rotation_geodesic

METHODS = ("B0", "B1", "B2", "B3", "B4")
RPE_HORIZONS = (1, 3, 5, 8, 10)


def error(target, poses):
    translation = (poses[:, :3, 3] - target[:, :3, 3]).norm(dim=-1)
    rotation = torch.rad2deg(rotation_geodesic(target[:, :3, :3], poses[:, :3, :3]))
    return translation.numpy(), rotation.numpy()


def rmse(x):
    return np.sqrt(np.mean(np.square(x)))


def scores(t, r):
    return {
        "frames": len(t), "median_translation_cm": 100 * np.median(t),
        "median_rotation_deg": np.median(r), "mean_translation_cm": 100 * np.mean(t),
        "mean_rotation_deg": np.mean(r), "ATE_translation_rmse_m": rmse(t),
        "ATE_rotation_rmse_deg": rmse(r),
        "accuracy_5cm_5deg_pct": 100 * np.mean((t < 0.05) & (r < 5)),
        "accuracy_2cm_2deg_pct": 100 * np.mean((t < 0.02) & (r < 2)),
    }


def score_scene(upstream, scene, path):
    data = upstream / "datasets"
    split = read_split(data / "7scenes_source" / scene / "TestSplit.txt")
    if not split:
        raise FileNotFoundError(f"Missing official TEST split for {scene}")
    ref = data / f"pgt_7scenes_{scene}" / "test" / "poses"
    estimates = set(path.glob("seq-*.npz"))
    if {p.stem for p in estimates} != split:
        raise ValueError(f"Expected all official TEST sequences in {path}")
    per_method = defaultdict(list)
    trajectories = []
    for file in sorted(estimates):
        with np.load(file, allow_pickle=False) as data:
            names = data["image_name"].tolist()
            ids = data["frame_id"].tolist()
            if len(names) != len(ids) or any(
                name != f"{file.stem}-frame-{frame_id:06d}.color.png"
                for name, frame_id in zip(names, ids)
            ):
                raise ValueError(f"Invalid sequence ID binding: {file}")
            files = sorted(p.name for p in ref.glob(f"{file.stem}-frame-*.pose.txt"))
            if sorted(name.replace(".color.png", ".pose.txt") for name in names) != files:
                raise ValueError(f"Missing official TEST frame results: {file}")
            gt = torch.from_numpy(np.stack([np.loadtxt(ref / name.replace(".color.png", ".pose.txt"))
                                           for name in names]))
            graph = edges(ids, torch.device("cpu"))
            for method in METHODS:
                cams = torch.as_tensor(data[method], dtype=gt.dtype)
                if cams.shape != gt.shape or not torch.isfinite(cams).all():
                    raise ValueError(f"Invalid pose results: {file}/{method}")
                t, r = error(gt, cams)
                per_method[method].append((t, r))
                row = {"scene": scene, "sequence_id": file.stem, "method": method, **scores(t, r)}
                for k in RPE_HORIZONS:
                    i, j = graph[k].unbind(-1)
                    row[f"RPE_k{k}_pairs"] = len(i)
                    if len(i):
                        dt, dr = error(inverse(gt[i]) @ gt[j], inverse(cams[i]) @ cams[j])
                        row[f"RPE_k{k}_translation_rmse_m"] = rmse(dt)
                        row[f"RPE_k{k}_rotation_rmse_deg"] = rmse(dr)
                trajectories.append(row)
    totals = []
    for method in METHODS:
        t, r = (np.concatenate(items) for items in zip(*per_method[method]))
        totals.append({"scene": scene, "method": method, **scores(t, r)})
    return totals, trajectories


def table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--estimated-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cells, trajectories = [], []
    for scene in SCENES:
        scores_by_scene, sequence_scores = score_scene(args.upstream, scene, args.estimated_root / scene)
        cells.extend(scores_by_scene)
        trajectories.extend(sequence_scores)
    args.output.mkdir(parents=True, exist_ok=True)
    table(args.output / "pose_metrics_by_scene.csv", cells)
    table(args.output / "trajectory_ate_rpe.csv", trajectories)
    keys = list(cells[0])[3:]
    averages = [{"method": method, "scenes": len(SCENES), **{
        key: np.mean([row[key] for row in cells if row["method"] == method]) for key in keys
    }} for method in METHODS]
    table(args.output / "pose_metrics_summary.csv", averages)
    table(args.output / "gscpr_baseline_metrics.csv", [row for row in cells if row["method"] in ("B0", "B1")])
    keyed = {(row["scene"], row["method"]): row for row in cells}
    paired = []
    for scene in SCENES:
        candidate = keyed[scene, "B4"]
        for control in ("B1", "B2", "B3"):
            paired.append({"scene": scene, "candidate": "B4", "control": control, **{
                f"delta_{key}": candidate[key] - keyed[scene, control][key] for key in keys
            }})
    table(args.output / "paired_comparison.csv", paired)
    (args.output / "pose_evaluation_receipt.json").write_text(json.dumps({
        "reference": "official GS-CPR 7-Scenes SfM PGT", "alignment": "none",
        "methods": METHODS, "scenes": SCENES, "checkpoint_selection": "fixed output",
        "summary_weighting": "scene macro average", "strict_thresholds": True,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
