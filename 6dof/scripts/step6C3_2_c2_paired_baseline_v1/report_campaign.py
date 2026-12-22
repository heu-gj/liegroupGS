"""Archive completed C2 training, paired evaluations, and figures."""
import argparse
import csv
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from step6C3_2_c2_paired_baseline_v1.evaluate_cell import METRICS
from step6C3_2_c2_paired_baseline_v1.shared import (
    NAME, ROOT, STEP6A, STEP6B, History, git, np, read, require, sha, table, write,
)

RESULTS = ROOT / "6dof/results" / NAME
FIGURES = ROOT / "6dof/figures" / NAME
SECONDARY = ("chart_median", "chart_maximum", "condition_max",
             "singular_min", "validation_effective_rank")
STATS_METRICS = (*METRICS, *SECONDARY)
PALETTE = {"C1": "#526B91", "C2": "#BA564C"}


def load_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def group_stats(pairs, cells, config):
    rng = np.random.default_rng(config["seed"])
    groups = {"all": cells}
    groups.update({scene: [cell for cell in cells if cell[0] == scene]
                   for scene in sorted({scene for scene, _ in cells})})
    groups.update({f"seed{seed}": [cell for cell in cells if cell[1] == seed]
                   for seed in sorted({seed for _, seed in cells})})
    output = []
    for label, selected in groups.items():
        samples = rng.integers(len(selected), size=(config["draws"], len(selected)))
        for metric in STATS_METRICS:
            data = [pairs[cell][metric] for cell in selected]
            result = {"group": label, "metric": metric, "independent_pairs": len(selected),
                      "C2_lower_count": sum(row["absolute_change"] < 0 for row in data)}
            for name in ("absolute_change", "relative_change_pct"):
                values = np.array([row[name] for row in data], dtype=float)
                interval = np.quantile(values[samples].mean(axis=1), [0.025, 0.975])
                result.update({
                    f"{name}_mean": float(values.mean()), f"{name}_median": float(np.median(values)),
                    f"{name}_p95": float(np.quantile(values, .95)),
                    f"{name}_mean_ci95_low": float(interval[0]), f"{name}_mean_ci95_high": float(interval[1]),
                })
            output.append(result)
    return output


def decide(pairs, detailed, health, groups, thresholds, historical_cell):
    cells = list(pairs)
    n = len(cells)
    percent = lambda cell, metric: pairs[cell][metric]["relative_change_pct"]
    pose = {cell: all(percent(cell, m) < 0 for m in METRICS[:2]) for cell in cells}
    chart = {cell: all(percent(cell, m) < 0 for m in ("chart_mean", "chart_p95")) for cell in cells}
    pose_gate = {cell: all(percent(cell, m) <= 100 * thresholds["mean_pose_rmse_non_degradation"]
                           for m in METRICS[:2]) for cell in cells}
    motion = {cell: all(percent(cell, m) > 0 for m in ("k3", "k5")) for cell in cells}
    k1_gate = {cell: percent(cell, "k1") <= 100 * thresholds["mean_k1_non_degradation"] for cell in cells}
    chart_all_tracks = {
        cell: all(float(data["C2"][key]) < float(data["C1"][key]) for key in data["C1"]
                  if key.startswith("chart_mean_traj_"))
        for cell, data in detailed.items()
    }
    by_group = {(row["group"], row["metric"]): row["relative_change_pct_mean"] for row in groups}
    scene_seed_groups = sorted({group for group, _ in by_group if group != "all"})

    def stable(outcomes, metrics):
        return (sum(outcomes.values()) >= thresholds["paired_wins_min"] and
                all(by_group[group, metric] < 0 for group in scene_seed_groups for metric in metrics))

    pose_stable = stable(pose, METRICS[:2])
    chart_stable = stable(chart, ("chart_mean", "chart_p95"))
    motion_degradation = sum(motion.values()) > n // 2
    motion_positive = all(by_group[group, metric] < 0 for group in scene_seed_groups
                          for metric in ("k1", "k3", "k5"))
    formal = bool(pose_stable and chart_stable and motion_positive and
                  all(pose_gate.values()) and all(k1_gate.values()) and all(health.values()))
    a100_cells = [cell for cell in cells if cell != historical_cell]
    return {
        "pose_improvement_stable": pose_stable,
        "chart_improvement_stable": chart_stable,
        "joint_k3_k5_degradation_in_majority": motion_degradation,
        "recommended_as_formal_improvement_baseline": formal,
        "ready_for_c3r": formal,
        "prioritize_multistep_degradation": motion_degradation,
        "recommend_historical_cell_a100_replay": bool(motion[historical_cell]
                                                     and not any(motion[cell] for cell in a100_cells)),
        "pose_improved_pairs": sum(pose.values()), "pose_noninferior_pairs": sum(pose_gate.values()),
        "chart_mean_and_p95_improved_pairs": sum(chart.values()),
        "chart_all_three_trajectories_improved_pairs": sum(chart_all_tracks.values()),
        "both_k3_and_k5_degraded_pairs": sum(motion.values()), "k1_noninferior_pairs": sum(k1_gate.values()),
        "geometry_passed_pairs": sum(health.values()), "pairs": n,
        "a100_only_sensitivity": {
            "pairs": len(a100_cells), "pose_improved": sum(pose[cell] for cell in a100_cells),
            "chart_improved": sum(chart[cell] for cell in a100_cells),
            "joint_k3_k5_degraded": sum(motion[cell] for cell in a100_cells),
            "mean_relative_change_pct": {
                metric: float(np.mean([percent(cell, metric) for cell in a100_cells]))
                for metric in ("k1", "k3", "k5")
            },
        },
        "by_cell": [
            {"scene": cell[0], "seed": cell[1], "pose_improves": pose[cell],
             "pose_within_2_percent": pose_gate[cell], "chart_mean_and_p95_improve": chart[cell],
             "chart_all_validation_trajectories_improve": chart_all_tracks[cell],
             "both_k3_k5_degrade": motion[cell], "k1_within_2_percent": k1_gate[cell],
             "geometry_pass": health[cell]} for cell in cells
        ],
        "statistical_unit": "one scene-seed pair; two scenes and three seeds",
        "stability_rule": "At least five joint improvements and negative mean changes for the metrics in each scene and seed group",
        "mixed_C2_training_hardware": True,
    }


def figures(cells, pairs, detailed, geometries, multistep):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "figure.dpi": 135})
    labels = [f"{scene.replace('_', ' ')}\nseed {seed}" for scene, seed in cells]
    pos = np.arange(len(cells))

    def save(fig, name):
        fig.savefig(FIGURES / name, bbox_inches="tight", dpi=180)
        plt.close(fig)

    def pair_bars(ax, values, title, ylabel):
        for i, label in enumerate(("C1", "C2")):
            ax.bar(pos + (i - .5) * .34, [values[cell][label] for cell in cells], width=.34,
                   color=PALETTE[label], label=label)
        ax.set(title=title, ylabel=ylabel, xticks=pos, xticklabels=labels)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)

    def extract(metric):
        return {cell: pairs[cell][metric] for cell in cells}

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
    for ax, k in zip(axes, (1, 3, 5)):
        pair_bars(ax, extract(f"k{k}"), f"k = {k}", "Normalized RMSE")
    axes[0].legend(frameon=False, ncol=2)
    save(fig, "multistep_k1_k3_k5.png")

    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), layout="constrained")
    for ax, metric, label in zip(axes, ("chart_mean", "chart_p95"), ("Mean", "95th percentile")):
        pair_bars(ax, extract(metric), f"All 24 charts · {label}", "Relative L2 error")
    axes[0].legend(frameon=False, ncol=2)
    save(fig, "chart_generalization.png")

    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), layout="constrained")
    for ax, metric, label, unit in zip(axes, METRICS[:2], ("Translation", "Rotation"), ("m", "°")):
        pair_bars(ax, extract(metric), label, f"RMSE ({unit})")
    axes[0].legend(frameon=False, ncol=2)
    save(fig, "pose_recovery.png")

    track_motion = {(row["scene"], row["seed"], row["method"], row["trajectory"], int(row["k"])):
                    float(row["normalized_rmse"]) for row in multistep}
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.8), layout="constrained")
    for i, track in enumerate(("traj_005", "traj_016", "traj_019")):
        metric = "chart_mean_" + track
        chart_change = [100 * (float(detailed[cell]["C2"][metric]) /
                               float(detailed[cell]["C1"][metric]) - 1) for cell in cells]
        axes[0].bar(pos + (i - 1) * .24, chart_change, width=.22, label=track)
        for axis, k in zip(axes[1:], (3, 5)):
            change = [100 * (track_motion[(*cell, "C2", track, k)] /
                             track_motion[(*cell, "C1", track, k)] - 1) for cell in cells]
            axis.bar(pos + (i - 1) * .24, change, width=.22)
    for axis, title in zip(axes, ("Chart mean error", "k = 3 normalized RMSE", "k = 5 normalized RMSE")):
        axis.axhline(0, color="#606060", linewidth=.8)
        axis.set(title=title, ylabel="C2 vs C1 change (%)", xticks=pos, xticklabels=labels)
    axes[0].legend(frameon=False, ncol=3)
    save(fig, "trajectory_comparison.png")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for label, color in PALETTE.items():
        ax.scatter([geometries[cell][label]["latent"]["train_centered_latent_rms"] for cell in cells],
                   [pairs[cell]["k5"][label] for cell in cells], label=label, color=color, s=34)
    for cell in cells:
        ax.plot([geometries[cell][label]["latent"]["train_centered_latent_rms"] for label in PALETTE],
                [pairs[cell]["k5"][label] for label in PALETTE], color="#B7B7B7", zorder=0)
    ax.set(title="Latent scale and multi-step error", xlabel="TRAIN centered latent RMS",
           ylabel="k = 5 normalized RMSE")
    ax.legend(frameon=False)
    save(fig, "latent_rms_vs_normalized_rmse.png")

    metrics = ("translation_rmse_m", "rotation_rmse_deg", "chart_mean", "chart_p95", "k1", "k3", "k5")
    matrix = np.array([[pairs[cell][metric]["relative_change_pct"] for cell in cells] for metric in metrics])
    extent = max(1, float(np.abs(matrix).max()))
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    image = ax.imshow(matrix, cmap="RdBu_r", aspect="auto", vmin=-extent, vmax=extent)
    ax.set(xticks=pos, xticklabels=labels, yticks=range(len(metrics)),
           yticklabels=("Translation", "Rotation", "Chart mean", "Chart P95", "k = 1", "k = 3", "k = 5"),
           title="Paired percentage change across scenes and seeds")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:+.1f}%", ha="center", va="center",
                color="white" if abs(value) > .6 * extent else "#202020")
    fig.colorbar(image, ax=ax, label="C2 vs C1 change (%)")
    save(fig, "cross_scene_cross_seed.png")

    fig, axes = plt.subplots(2, 1, figsize=(8, 5.7), layout="constrained")
    pair_bars(axes[0], extract("singular_min"), "Minimum validation Jacobian singular value", "Singular value")
    pair_bars(axes[1], extract("condition_max"), "Maximum validation Jacobian condition number", "Condition number")
    axes[0].legend(frameon=False, ncol=2)
    save(fig, "jacobian_geometry_health.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    args = parser.parse_args()
    history = History(args.asset_root)
    config = history.config
    historical = tuple(config["historical_cell"])
    new_cells = [tuple(row) for row in config["training_order"]]
    cells = sorted([historical, *new_cells])
    results = RESULTS / "training"
    tables = {
        "multistep_equivariance": "multistep_comparison",
        "global_chart_equivariance": "chart_comparison",
        "pose_recovery": "pose_recovery_comparison",
    }
    details = {key: [] for key in tables}
    pairs, detailed, geometries, health = {}, {}, {}, {}
    geometry_rows, hardware, training = [], [], []
    legacy = read(ROOT / "6dof/results" / STEP6B.name / "gpu_environment.json")
    c1_environment = read(history.source / STEP6A / "preflight_audit.json")["device"]
    for cell in cells:
        scene, seed = cell
        _, val, source_cell = history.cell(scene, seed)
        for filename in ("sample_schedule.npz", "C1/step0000.pt", "C1/step5000.pt", "C1/summary.json"):
            history.verify(source_cell / filename)
        folder = results / scene / f"seed{seed}"
        identity = {"scene": scene, "seed": seed}
        detailed[cell] = {row["method"]: row for row in load_rows(folder / "validation_metrics.csv")}
        geometries[cell] = read(folder / "geometry_health.json")
        health[cell] = all(info["healthy"] for info in geometries[cell].values())
        pairs[cell] = {}
        for metric in STATS_METRICS:
            c1, c2 = (float(detailed[cell][label][metric]) for label in ("C1", "C2"))
            pairs[cell][metric] = {**identity, "metric": metric, "C1": c1, "C2": c2,
                                   "absolute_change": c2 - c1, "relative_change_pct": 100 * (c2 / c1 - 1)}
        for key in tables:
            details[key].extend({**identity, **row} for row in load_rows(folder / f"{key}.csv"))
        for label, info in geometries[cell].items():
            latent = info["latent"]
            for frame, row in enumerate(info["rows"]):
                geometry_rows.append({
                    **identity, "method": label, "validation_index": frame,
                    "frame_id": int(val["id"][frame]), "trajectory": str(val["trajectory"][frame]), **row,
                    "train_centered_latent_rms": latent["train_centered_latent_rms"],
                    "val_centered_latent_rms": math.sqrt(latent["val_trace_covariance"]
                                                       * (len(info["rows"]) - 1) / len(info["rows"])),
                    "train_effective_rank": latent["train_effective_rank"],
                    "val_effective_rank": latent["val_effective_rank"],
                    "motion_composition_max": detailed[cell][label]["motion_composition_max"],
                    "nonfinite": info["nonfinite"],
                })
        if cell == historical:
            history.verify(STEP6B / "checkpoints/step5000.pt")
            hardware.append({**identity, "method": "C2", "origin": "historical Step6B GPU",
                             "GPU": legacy["snapshot"]["name"], "driver": legacy["snapshot"]["driver"],
                             "torch": legacy["torch"], "cuda": legacy["cuda"], "cudnn": legacy["cudnn"],
                             "seconds": read(history.source / STEP6B / "execution_resources.json")["seconds"]})
        else:
            smoke = read(folder / "smoke_report.json")
            manifest = read(folder / "checkpoint_manifest.json")["checkpoints"]
            execution = read(folder / "execution_resources.json")
            require(smoke["passed"] and execution["updates"] == 5000, f"Incomplete run for {cell}")
            require([row["step"] for row in manifest] == config["checkpoints"], f"Missing checkpoints for {cell}")
            require(all(row["standalone_reload"] and sha(Path(row["path"])) == row["sha256"] for row in manifest),
                    f"Checkpoint recheck failed for {cell}")
            log = load_rows(folder / "training_log.csv")
            require([int(row["step"]) for row in log] == list(range(1, 5001)), f"Training step gap for {cell}")
            q_file = folder / "augmentation_schedule.csv"
            require(len(load_rows(q_file)) == 5000 and
                    sha(q_file) == read(folder / "protocol_lock.json")["checkpoint_lineage"]["augmentation_schedule_sha256"],
                    f"Q schedule verification failed for {cell}")
            environment = read(folder / "gpu_environment.json")
            training.append({**identity, **execution, "smoke": True, "checkpoints_verified": len(manifest)})
            hardware.append({**identity, "method": "C2", "origin": "A100", "GPU": environment["GPU"]["name"],
                             "driver": environment["GPU"]["driver_version"], "torch": environment["torch"],
                             "cuda": environment["cuda"], "cudnn": environment["cudnn"],
                             "python": environment["python"], "numpy": environment["numpy"],
                             "seconds": execution["seconds"]})
        hardware.append({**identity, "method": "C1", "origin": "historical Step6A campaign preflight",
                         "GPU": c1_environment["gpu"], "torch": c1_environment["torch_version"],
                         "cuda": c1_environment["torch_cuda"]})
    summary = group_stats(pairs, cells, config["bootstrap"])
    decision = decide(pairs, detailed, health, summary, history.settings["evaluation"]["pass"], historical)
    history.recheck()
    table(RESULTS / "six_cell_paired_results.csv", [row for rows in pairs.values() for row in rows.values()])
    table(RESULTS / "scene_seed_summary.csv", summary)
    table(RESULTS / "geometry_health_comparison.csv", geometry_rows)
    table(RESULTS / "hardware_environment_comparison.csv", hardware)
    for key, destination in tables.items():
        table(RESULTS / f"{destination}.csv", details[key])
    FIGURES.mkdir(parents=True, exist_ok=False)
    figures(cells, pairs, detailed, geometries, details["multistep_equivariance"])
    write(RESULTS / "decision.json", decision)
    write(RESULTS / "delivery_verification.json", {
        "baseline": git("rev-parse", "HEAD"), "training": training, "paired_cells": len(cells),
        "historical_evaluator": read(results / "historical_evaluator_check.json"),
        "protected_step6c3_2a_files": {str(path.relative_to(ROOT)): digest
                                      for path, digest in history.audit_hashes.items()},
        "rechecked_historical_inputs": {str(path): digest for path, digest in history.checked.items()},
        "training_data_scope": "frozen TRAIN and VAL only", "test_opened": False,
        "historical_hardware_mixed": True, "c3r_trained": False,
        "figures": {path.name: sha(path) for path in FIGURES.glob("*.png")},
    })
    aggregate = {row["metric"]: row for row in summary if row["group"] == "all"}
    c2_only = decision["a100_only_sensitivity"]
    diagnosis = [
        "# Step6C3-2B · A100 C2 paired results", "",
        f"All {len(training)} A100 runs completed 5000 updates and passed the step-100 Smoke. "
        "All seven checkpoints per run passed CPU reload and SHA-256 verification. The historical "
        "office_0/seed101 C2 checkpoint was reused.", "",
        "## Main comparisons", "",
        "| Metric | Mean paired change | 95% paired bootstrap interval | C2 lower |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        row = aggregate[metric]
        mean, low, high = (row[f"relative_change_pct_mean{suffix}"] for suffix in ("", "_ci95_low", "_ci95_high"))
        diagnosis.append(f"| {metric} | {mean:+.2f}% | [{low:+.2f}%, {high:+.2f}%] | {row['C2_lower_count']}/6 |")
    diagnosis.extend([
        "", f"Pose translation and rotation improved together in {decision['pose_improved_pairs']}/6 pairs. "
        f"Chart mean and P95 improved together in {decision['chart_mean_and_p95_improved_pairs']}/6 pairs. "
        f"Both k=3 and k=5 degraded in {decision['both_k3_and_k5_degraded_pairs']}/6 pairs.", "",
        f"Among the five A100 C2 pairs, the corresponding counts were {c2_only['pose_improved']}/5, "
        f"{c2_only['chart_improved']}/5, and {c2_only['joint_k3_k5_degraded']}/5. "
        "Step6A documents RTX 4090 D in its campaign-level preflight. The historical C2 was trained on an RTX 4090 D. "
        "The historical C1 runtime flags were not archived per cell. The six-unit comparison includes "
        "hardware differences. The 95% percentile bootstrap intervals use 10,000 draws of scene–seed pairs. "
        "With two scenes and three seeds, interpret them as descriptive uncertainty for these units.", "",
        "The archived evaluator reproduced the primary results within the historical absolute tolerance. "
        "The exact discrepancy in the archived C2 relative-motion rotation-axis detail is recorded in "
        "training/historical_evaluator_check.json.", "",
        "## Recommendation", "",
        ("Advance the validated C2 baseline to C3-R protocol design."
         if decision["ready_for_c3r"] else
         "Keep C2 as a comparison arm and defer C3-R. Inspect the scene- and seed-specific paired changes "
         "before treating C2 as a formal improvement."),
    ])
    if decision["prioritize_multistep_degradation"]:
        diagnosis.append("Prioritize diagnosing the k=3/5 degradation with the raw and normalized multi-step errors.")
    if decision["recommend_historical_cell_a100_replay"]:
        scene, seed = historical
        old = pairs[historical]
        k_changes = ", ".join(f"{metric} {old[metric]['relative_change_pct']:+.2f}%"
                              for metric in ("k1", "k3", "k5"))
        diagnosis.append(f"Replay {scene}/seed{seed} on A100 before the formal baseline decision. "
                         f"Its legacy checkpoint changed the three normalized errors by {k_changes}. "
                         "It is the only pair with joint k=3/5 degradation. "
                         "A matched replay would test whether this result repeats on A100.")
    with (results / "diagnosis.md").open("x") as file:
        file.write("\n".join(diagnosis) + "\n")


if __name__ == "__main__":
    main()
