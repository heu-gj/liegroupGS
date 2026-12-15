"""Read-only synthesis of historical gradient, rank, pose, and equivariance evidence."""
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/shares2/zhangqun/LiePoseGS")
OUT = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4B3_historical_gradient_synthesis"
B0 = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4B0_loss_gradient_audit"
A = ROOT / "6dof/outputs/MS_SE3_DeepLie/step4C4A_time_diagnostic_v1"
A_RES = ROOT / "6dof/results/step4C4A_time_diagnostic_v1"
B1 = ROOT / "6dof/results/step4C4B1_rotation_coverage_audit"
B2 = ROOT / "6dof/results/step4C4B2_synthetic_angle_support_pilot"
NEW_RESULT = ROOT / "6dof/results/step4C4B3_historical_gradient_synthesis"
NEW_FIGURE = ROOT / "6dof/figures/step4C4B3_historical_gradient_synthesis"

LOSS_WEIGHT = {"reconstruction": 1.0, "metric": 0.1, "equivariance": 1.0}
PAIRS = [
    ("reconstruction", "metric"),
    ("reconstruction", "equivariance"),
    ("metric", "equivariance"),
]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = OUT / path if not Path(path).is_absolute() else Path(path)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def read_csv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path = OUT / path if not Path(path).is_absolute() else Path(path)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def f(value):
    return float(value) if value not in (None, "") else None


def inventory_protected():
    result = {}
    exclusions = {OUT.resolve(), NEW_RESULT.resolve(), NEW_FIGURE.resolve()}
    for base_name in ["3dof", "6dof", "results"]:
        base = ROOT / base_name
        if not base.exists():
            continue
        for directory, dirs, files in os.walk(base, followlinks=False):
            current = Path(directory)
            dirs[:] = [
                name for name in dirs
                if name not in {".git", "__pycache__"}
                and (current / name).resolve() not in exclusions
            ]
            for name in files:
                path = current / name
                if path.is_symlink() or not path.is_file():
                    continue
                stat = path.stat()
                result[str(path.relative_to(ROOT))] = {
                    "sha256": sha(path),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
    return result


def source_paths():
    paths = [
        B0 / "diagnosis.md",
        B0 / "gradient_rank_analysis.md",
        B0 / "gradient_cosine_matrix.csv",
        B0 / "gradient_cosine_statistics.csv",
        B0 / "gradient_norms.csv",
        B0 / "fixed_batch_manifest.json",
        B0 / "loss_definition_audit.md",
        B0 / "audit/protocol.json",
        B0 / "audit/numerical_summary.json",
        B0 / "scripts/run_audit.py",
        A_RES / "diagnosis.md",
        A_RES / "summary.json",
        A_RES / "rank_progression.csv",
        A_RES / "equivariance_progression.csv",
        A_RES / "pose_reconstruction_progression.csv",
        A_RES / "jacobian_progression.csv",
        A_RES / "training_log.csv",
        A_RES / "training_config.json",
        A_RES / "checkpoint_manifest.json",
        A_RES / "resume_audit.md",
        A_RES / "figures/conditioning_and_conflict.png",
        A / "scripts/run.py",
        A / "raw/gradient_conflict_progression.csv",
        B1 / "diagnosis.md",
        B1 / "summary.json",
        B1 / "rotation_direction_statistics.csv",
        B1 / "rotation_magnitude_statistics.csv",
        B1 / "training_exposure_by_stage.csv",
        B1 / "trajectory_rotation_statistics.csv",
        B2 / "diagnosis.md",
        B2 / "summary.json",
        B2 / "baseline_vs_treatment.csv",
        B2 / "raw/gradient_conflict_step200.csv",
        B2 / "rank_comparison.csv",
        B2 / "equivariance_comparison.csv",
        B2 / "rotation_bucket_comparison.csv",
        B2 / "exposure_statistics.csv",
        B2 / "treatment_training_config.json",
        B2 / "treatment_checkpoint_manifest.json",
        B2 / "preflight/synthetic_pair_manifest.json",
        ROOT / "6dof/src/se3_deeplie_v1/losses.py",
        ROOT / "6dof/src/se3_deeplie_v1/representation.py",
    ]
    for step in [100, 200, 300, 400]:
        for prefix in ["gradient_conflict", "rank", "spectrum", "pose", "jacobian_summary", "equivariance"]:
            paths.append(A / f"raw/{prefix}_step{step}.csv")
    for prefix in ["rank", "spectrum", "pose", "jacobian_summary", "equivariance"]:
        paths.append(B2 / f"raw/{prefix}_step200.csv")
    return paths


def build_timeline():
    # Step100 source is B0. Its values are checked for exact parity with 4C4A step100.
    norm_rows = read_csv(B0 / "gradient_norms.csv")
    norms = {
        (row["scene"], row["batch_id"], row["term"]): row
        for row in norm_rows
        if row["space"] == "parameter" and row["scope"] == "encoder"
    }
    cosine_rows = read_csv(B0 / "gradient_cosine_matrix.csv")
    b0_rows = []
    for row in cosine_rows:
        if not (
            row["space"] == "parameter"
            and row["scope"] == "encoder"
            and row["comparison"] == "all_parameter_space_zero_embedding"
            and (row["loss_i"], row["loss_j"]) in PAIRS
        ):
            continue
        a, b = row["loss_i"], row["loss_j"]
        na = float(norms[(row["scene"], row["batch_id"], a)]["raw_norm"])
        nb = float(norms[(row["scene"], row["batch_id"], b)]["raw_norm"])
        b0_rows.append({
            "experiment": "Step4C4B0",
            "model_condition": "C0",
            "global_step": 100,
            "scene": row["scene"],
            "batch_id": row["batch_id"],
            "loss_pair": f"{a}_vs_{b}",
            "loss_a": a,
            "loss_b": b,
            "cosine": float(row["cosine"]),
            "norm_a": na,
            "norm_b": nb,
            "weight_a": LOSS_WEIGHT[a],
            "weight_b": LOSS_WEIGHT[b],
            "weighted_norm_a": na * LOSS_WEIGHT[a],
            "weighted_norm_b": nb * LOSS_WEIGHT[b],
            "raw_norm_ratio_a_over_b": na / nb,
            "weighted_norm_ratio_a_over_b": na * LOSS_WEIGHT[a] / (nb * LOSS_WEIGHT[b]),
            "conflict": row["negative"],
            "parameter_scope": "shared_encoder_6_parameter_tensors",
            "data_condition": "Original fixed diagnostic batch",
            "comparability": "strictly_comparable",
            "precision": "float64 from stored float32 model/pairs",
            "parameter_updates_in_diagnostic": 0,
        })

    historical100 = read_csv(A / "raw/gradient_conflict_step100.csv")
    indexed = {(r["scene"], r["batch_id"], r["loss_a"], r["loss_b"]): r for r in historical100}
    for row in b0_rows:
        old = indexed[(row["scene"], row["batch_id"], row["loss_a"], row["loss_b"])]
        assert abs(row["cosine"] - float(old["cosine"])) < 1e-14
        assert abs(row["norm_a"] - float(old["norm_a"])) < 1e-14
        assert abs(row["norm_b"] - float(old["norm_b"])) < 1e-14

    rows = list(b0_rows)
    for step in [200, 300, 400]:
        for row in read_csv(A / f"raw/gradient_conflict_step{step}.csv"):
            a, b = row["loss_a"], row["loss_b"]
            na, nb = float(row["norm_a"]), float(row["norm_b"])
            rows.append({
                "experiment": "Step4C4A",
                "model_condition": "C0",
                "global_step": step,
                "scene": row["scene"],
                "batch_id": row["batch_id"],
                "loss_pair": f"{a}_vs_{b}",
                "loss_a": a,
                "loss_b": b,
                "cosine": float(row["cosine"]),
                "norm_a": na,
                "norm_b": nb,
                "weight_a": LOSS_WEIGHT[a],
                "weight_b": LOSS_WEIGHT[b],
                "weighted_norm_a": na * LOSS_WEIGHT[a],
                "weighted_norm_b": nb * LOSS_WEIGHT[b],
                "raw_norm_ratio_a_over_b": na / nb,
                "weighted_norm_ratio_a_over_b": na * LOSS_WEIGHT[a] / (nb * LOSS_WEIGHT[b]),
                "conflict": row["conflict"],
                "parameter_scope": "shared_encoder_6_parameter_tensors",
                "data_condition": "Original fixed diagnostic batch",
                "comparability": "strictly_comparable",
                "precision": "float64 from stored float32 model/pairs",
                "parameter_updates_in_diagnostic": 0,
            })
    for row in read_csv(B2 / "raw/gradient_conflict_step200.csv"):
        a, b = row["loss_a"], row["loss_b"]
        na, nb = float(row["norm_a"]), float(row["norm_b"])
        rows.append({
            "experiment": "Step4C4B-2",
            "model_condition": "Treatment",
            "global_step": 200,
            "scene": row["scene"],
            "batch_id": row["batch_id"],
            "loss_pair": f"{a}_vs_{b}",
            "loss_a": a,
            "loss_b": b,
            "cosine": float(row["cosine"]),
            "norm_a": na,
            "norm_b": nb,
            "weight_a": LOSS_WEIGHT[a],
            "weight_b": LOSS_WEIGHT[b],
            "weighted_norm_a": na * LOSS_WEIGHT[a],
            "weighted_norm_b": nb * LOSS_WEIGHT[b],
            "raw_norm_ratio_a_over_b": na / nb,
            "weighted_norm_ratio_a_over_b": na * LOSS_WEIGHT[a] / (nb * LOSS_WEIGHT[b]),
            "conflict": row["conflict"],
            "parameter_scope": "shared_encoder_6_parameter_tensors",
            "data_condition": "Treatment-trained model evaluated on Original fixed diagnostic batch",
            "comparability": "strictly_comparable_model_condition; diagnostic_batches_identical",
            "precision": "float64 from stored float32 model/pairs",
            "parameter_updates_in_diagnostic": 0,
        })
    rows.sort(key=lambda r: (r["model_condition"], r["global_step"], r["scene"], r["batch_id"], r["loss_pair"]))
    return rows


def summarize_timeline(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["experiment"], row["model_condition"], row["global_step"], row["loss_pair"])].append(row)
    output = []
    for key, values in sorted(groups.items(), key=lambda item: (item[0][2], item[0][1], item[0][3])):
        cosines = [r["cosine"] for r in values]
        output.append({
            "experiment": key[0],
            "model_condition": key[1],
            "global_step": key[2],
            "loss_pair": key[3],
            "n_batches": len(values),
            "mean_cosine": statistics.fmean(cosines),
            "median_cosine": statistics.median(cosines),
            "std_population_cosine": statistics.pstdev(cosines),
            "conflict_batches": sum(value < 0 for value in cosines),
            "conflict_batch_ratio": sum(value < 0 for value in cosines) / len(values),
            "mean_raw_norm_a": statistics.fmean(r["norm_a"] for r in values),
            "mean_raw_norm_b": statistics.fmean(r["norm_b"] for r in values),
            "mean_weighted_norm_a": statistics.fmean(r["weighted_norm_a"] for r in values),
            "mean_weighted_norm_b": statistics.fmean(r["weighted_norm_b"] for r in values),
            "mean_raw_norm_ratio_a_over_b": statistics.fmean(r["raw_norm_ratio_a_over_b"] for r in values),
            "mean_weighted_norm_ratio_a_over_b": statistics.fmean(r["weighted_norm_ratio_a_over_b"] for r in values),
            "parameter_scope": "shared_encoder_6_parameter_tensors",
        })
    return output


def condition_files(condition, step, prefix):
    if condition == "Treatment":
        assert step == 200
        return B2 / f"raw/{prefix}_step200.csv"
    return A / f"raw/{prefix}_step{step}.csv"


def build_joint(timeline):
    gradient_groups = defaultdict(list)
    for row in timeline:
        gradient_groups[(row["model_condition"], row["global_step"], row["scene"], row["loss_pair"])].append(row)
    rows = []
    conditions = [("C0", step) for step in [100, 200, 300, 400]] + [("Treatment", 200)]
    for condition, step in conditions:
        rank = read_csv(condition_files(condition, step, "rank"))
        spectrum = read_csv(condition_files(condition, step, "spectrum"))
        pose = read_csv(condition_files(condition, step, "pose"))
        jac = read_csv(condition_files(condition, step, "jacobian_summary"))
        eq = read_csv(condition_files(condition, step, "equivariance"))
        for scene in ["office_0", "office_1"]:
            pose_by_split = {split: next(r for r in pose if r["scene"] == scene and r["split"] == split) for split in ["train", "val"]}
            for split in ["train", "val"]:
                rr = next(r for r in rank if r["scene"] == scene and r["split"] == split)
                pp = pose_by_split[split]
                jj = next(r for r in jac if r["scene"] == scene and r["split"] == split)
                ee = next(r for r in eq if r["scene"] == scene and r["split"] == split and r["source"] == "2B_frozen_pairs" and r["motion_group"] == "all_frozen_pairs")
                ss = sorted((r for r in spectrum if r["scene"] == scene and r["split"] == split), key=lambda r: int(r["PC"]))
                row = {
                    "model_condition": condition,
                    "data_condition": "Original" if condition == "C0" else "Treatment",
                    "global_step": step,
                    "scene": scene,
                    "split": split,
                    "effective_rank": f(rr["effective_rank"]),
                    "PC1_fraction": f(rr["PC1_fraction"]),
                    "PC12_fraction": f(rr["PC12_fraction"]),
                    "total_variance": f(rr["total_variance"]),
                    "rank_gate_pass": rr["rank_pass"],
                    "Jacobian_rank6_count": int(jj["rank6_count"]),
                    "Jacobian_n": int(jj["n"]),
                    "Jacobian_minimum_singular_value_min": f(jj["minimum_singular_value_min"]),
                    "Jacobian_condition_median": f(jj["condition_median"]),
                    "Jacobian_condition_max": f(jj["condition_max"]),
                    "equivariance_RMSE_all_frozen_pairs": f(ee["normalized_equivariance_RMSE"]),
                    "translation_RMSE_m": f(pp["translation_RMSE_m"]),
                    "rotation_RMSE_deg": f(pp["rotation_RMSE_deg"]),
                    "reconstruction_loss_original_poses": f(pp["reconstruction_loss_original_poses"]),
                    "translation_train_val_gap_m": f(pose_by_split["val"]["translation_RMSE_m"]) - f(pose_by_split["train"]["translation_RMSE_m"]),
                    "rotation_train_val_gap_deg": f(pose_by_split["val"]["rotation_RMSE_deg"]) - f(pose_by_split["train"]["rotation_RMSE_deg"]),
                    "causal_interpretation": "descriptive_joint_observation_only; single_seed_and_few_timepoints",
                }
                for index, spectral in enumerate(ss, 1):
                    row[f"eigenvalue_PC{index:02d}"] = f(spectral["eigenvalue"])
                    row[f"variance_fraction_PC{index:02d}"] = f(spectral["variance_fraction"])
                for loss_a, loss_b in PAIRS:
                    name = f"{loss_a}_vs_{loss_b}"
                    values = gradient_groups[(condition, step, scene, name)]
                    cosines = [value["cosine"] for value in values]
                    prefix = name
                    row[f"{prefix}_mean_cosine"] = statistics.fmean(cosines)
                    row[f"{prefix}_median_cosine"] = statistics.median(cosines)
                    row[f"{prefix}_std_population"] = statistics.pstdev(cosines)
                    row[f"{prefix}_conflict_batches"] = sum(value < 0 for value in cosines)
                    row[f"{prefix}_total_batches"] = len(values)
                    row[f"{prefix}_mean_weighted_norm_a"] = statistics.fmean(value["weighted_norm_a"] for value in values)
                    row[f"{prefix}_mean_weighted_norm_b"] = statistics.fmean(value["weighted_norm_b"] for value in values)
                    row[f"{prefix}_mean_weighted_norm_ratio_a_over_b"] = statistics.fmean(value["weighted_norm_ratio_a_over_b"] for value in values)
                rows.append(row)
    return rows


def make_plots(summary, joint):
    os.environ["MPLCONFIGDIR"] = str(OUT / "audit/matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"reconstruction_vs_metric": "#4c78a8", "reconstruction_vs_equivariance": "#f58518", "metric_vs_equivariance": "#e45756"}
    fig, ax = plt.subplots(figsize=(9, 5))
    for loss_pair, color in colors.items():
        baseline = [r for r in summary if r["model_condition"] == "C0" and r["loss_pair"] == loss_pair]
        baseline.sort(key=lambda r: r["global_step"])
        ax.plot([r["global_step"] for r in baseline], [r["mean_cosine"] for r in baseline], marker="o", color=color, label=loss_pair.replace("_", " "))
        treatment = next(r for r in summary if r["model_condition"] == "Treatment" and r["loss_pair"] == loss_pair)
        ax.scatter([200], [treatment["mean_cosine"]], marker="D", s=80, color=color, edgecolor="black")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Global step"); ax.set_ylabel("Mean gradient cosine on 6 fixed batches")
    ax.set_title("Loss-gradient relationships: C0 timeline; diamonds = Treatment step200")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "loss_gradient_comparison.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    metric_eq = {r["global_step"]: r for r in summary if r["model_condition"] == "C0" and r["loss_pair"] == "metric_vs_equivariance"}
    steps = [100, 200, 300, 400]
    axes[0].plot(steps, [metric_eq[s]["mean_cosine"] for s in steps], marker="o", color="#e45756", label="Metric–Eq cosine")
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_xlabel("Global step"); axes[0].set_ylabel("Mean cosine")
    ax2 = axes[0].twinx()
    for scene, color in [("office_0", "#4c78a8"), ("office_1", "#72b7b2")]:
        values = [next(r for r in joint if r["model_condition"] == "C0" and r["global_step"] == s and r["scene"] == scene and r["split"] == "val")["effective_rank"] for s in steps]
        ax2.plot(steps, values, marker="s", color=color, label=f"{scene} val rank")
    ax2.axhline(2, color="gray", linestyle="--", linewidth=1); ax2.set_ylabel("Validation effective rank")
    lines = axes[0].lines[:1] + ax2.lines[:2]; axes[0].legend(lines, [line.get_label() for line in lines], fontsize=8, loc="center right")
    axes[0].set_title("Co-occurrence, not causal regression")
    conflict = [metric_eq[s]["conflict_batch_ratio"] for s in steps]
    axes[1].plot(steps, conflict, marker="o", label="Metric–Eq conflict ratio")
    axes[1].plot(steps, [metric_eq[s]["mean_weighted_norm_ratio_a_over_b"] for s in steps], marker="s", label="Weighted norm ratio Metric/Eq")
    axes[1].set_xlabel("Global step"); axes[1].set_title("Conflict frequency and gradient-scale ratio"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "rank_conflict_progression.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for scene, color in [("office_0", "#4c78a8"), ("office_1", "#f58518")]:
        base = [next(r for r in joint if r["model_condition"] == "C0" and r["global_step"] == s and r["scene"] == scene and r["split"] == "val") for s in steps]
        axes[0].plot(steps, [r["equivariance_RMSE_all_frozen_pairs"] for r in base], marker="o", color=color, label=scene)
        axes[1].plot(steps, [r["effective_rank"] for r in base], marker="o", color=color, label=scene)
        treatment = next(r for r in joint if r["model_condition"] == "Treatment" and r["scene"] == scene and r["split"] == "val")
        axes[0].scatter([200], [treatment["equivariance_RMSE_all_frozen_pairs"]], marker="D", s=70, color=color, edgecolor="black")
        axes[1].scatter([200], [treatment["effective_rank"]], marker="D", s=70, color=color, edgecolor="black")
    axes[0].set_title("Val equivariance RMSE (lower better)"); axes[1].set_title("Val effective rank (higher better)")
    axes[1].axhline(2, color="black", linestyle="--", linewidth=1)
    for ax in axes: ax.set_xlabel("Global step"); ax.legend(fontsize=8)
    fig.suptitle("C0 lines; Treatment step200 diamonds")
    fig.tight_layout(); fig.savefig(OUT / "equivariance_rank_comparison.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = ["Rec–Metric", "Rec–Eq", "Metric–Eq"]
    pair_names = ["reconstruction_vs_metric", "reconstruction_vs_equivariance", "metric_vs_equivariance"]
    baseline = [next(r for r in summary if r["model_condition"] == "C0" and r["global_step"] == 200 and r["loss_pair"] == pair) for pair in pair_names]
    treatment = [next(r for r in summary if r["model_condition"] == "Treatment" and r["global_step"] == 200 and r["loss_pair"] == pair) for pair in pair_names]
    x = np.arange(3); width = 0.36
    axes[0].bar(x-width/2, [r["mean_cosine"] for r in baseline], width, label="Baseline")
    axes[0].bar(x+width/2, [r["mean_cosine"] for r in treatment], width, label="Treatment")
    axes[0].axhline(0, color="black", linewidth=1); axes[0].set_xticks(x, labels); axes[0].set_ylabel("Mean cosine"); axes[0].legend()
    axes[1].bar(x-width/2, [r["conflict_batch_ratio"] for r in baseline], width, label="Baseline")
    axes[1].bar(x+width/2, [r["conflict_batch_ratio"] for r in treatment], width, label="Treatment")
    axes[1].set_xticks(x, labels); axes[1].set_ylabel("Conflict batch ratio"); axes[1].set_ylim(0, 1.05); axes[1].legend()
    fig.suptitle("Strict paired fixed-batch comparison at step200")
    fig.tight_layout(); fig.savefig(OUT / "baseline_treatment_gradient_comparison.png", dpi=180); plt.close(fig)


def main():
    assert (OUT / "audit/protected_before.json").exists()
    sources = []
    for path in source_paths():
        sources.append({
            "path": str(path.relative_to(ROOT)),
            "exists": path.exists(),
            "sha256": sha(path) if path.exists() else None,
            "bytes": path.stat().st_size if path.exists() else None,
        })
    missing = [row["path"] for row in sources if not row["exists"]]
    write_json("source_inventory.json", {
        "date": "2026-12-15",
        "repository_head": "f6329613428e5a191682392ad0cfa22a5d6a1ae0",
        "CPU_read_only": True,
        "GPU_used": False,
        "optimizer_step_calls": 0,
        "test_used": False,
        "sources": sources,
        "missing": missing,
    })
    assert not missing

    timeline = build_timeline()
    assert len(timeline) == 90
    write_csv("historical_gradient_conflict_timeline.csv", timeline)
    summary = summarize_timeline(timeline)
    write_csv("historical_gradient_conflict_summary.csv", summary)
    joint = build_joint(timeline)
    assert len(joint) == 20
    write_csv("gradient_rank_pose_joint_analysis.csv", joint)
    make_plots(summary, joint)
    print(json.dumps({"sources": len(sources), "timeline_rows": len(timeline), "summary_rows": len(summary), "joint_rows": len(joint)}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "protect-before":
        write_json("audit/protected_before.json", inventory_protected())
    elif len(sys.argv) == 2 and sys.argv[1] == "protect-after":
        before = read_json(OUT / "audit/protected_before.json")
        changed, missing = [], []
        for relative, expected in before.items():
            path = ROOT / relative
            if not path.exists():
                missing.append(relative)
            else:
                stat = path.stat()
                if sha(path) != expected["sha256"] or stat.st_size != expected["size"] or stat.st_mtime_ns != expected["mtime_ns"]:
                    changed.append(relative)
        write_json("audit/protection_verification.json", {
            "passed": not changed and not missing,
            "protected_files": len(before),
            "changed": changed,
            "missing": missing,
        })
    else:
        main()
