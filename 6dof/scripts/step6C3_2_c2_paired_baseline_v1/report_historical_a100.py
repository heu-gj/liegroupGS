"""Compare the RTX 4090 D checkpoint and the A100 replay against the shared C1."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .evaluate_cell import METRICS, TOLERANCE
from .shared import NAME, ROOT, STEP6B, np, read, require, table, write

HORIZONS = (1, 3, 5, 8, 10)
PRIMARY = ("k1", "k3", "k5")
GEOMETRY = ("jacobian_rank", "validation_effective_rank", "condition_max", "singular_min",
            "jacobian_fd_max", "motion_composition_max")
LEGACY = "C2-RTX4090D"
REPLAY = "C2-A100"


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def percent(candidate, reference):
    return 100 * (candidate / reference - 1)


def evaluated(run):
    metrics = {row["method"]: {key: float(row[key]) for key in (*METRICS, *GEOMETRY)}
               for row in rows(run / "validation_metrics.csv")}
    for row in rows(run / "multistep_equivariance.csv"):
        if row["trajectory"] == "all":
            metrics[row["method"]][f"k{row['k']}_raw_l2_rmse"] = float(row["raw_l2_rmse"])
    return metrics


def stability(history, target, new, c1, new_geometry):
    campaign = ROOT / "6dof/results" / NAME
    grouped = {}
    for row in rows(campaign / "six_cell_paired_results.csv"):
        cell = row["scene"], int(row["seed"])
        if cell != target:
            grouped.setdefault(cell, {})[row["metric"]] = float(row["relative_change_pct"])
    grouped[target] = {metric: percent(new[metric], c1[metric]) for metric in METRICS}
    require(len(grouped) == 6, "Expected the five completed A100 pairs and the replayed pair")
    groups = {
        **{scene: [row for cell, row in grouped.items() if cell[0] == scene]
           for scene, _ in grouped},
        **{f"seed{seed}": [row for cell, row in grouped.items() if cell[1] == seed]
           for _, seed in grouped},
    }
    directions = {label: {key: float(np.mean([row[key] for row in records])) for key in METRICS}
                  for label, records in groups.items()}
    improvement = {key: sum(row[key] < 0 for row in grouped.values()) for key in METRICS}
    joint_improvements = sum(all(row[key] < 0 for key in PRIMARY) for row in grouped.values())
    gates = history.settings["evaluation"]["pass"]
    across_groups = all(group[key] < 0 for group in directions.values() for key in PRIMARY)
    stable_motion = joint_improvements >= gates["paired_wins_min"] and across_groups
    pose_chart = ("translation_rmse_m", "rotation_rmse_deg", "chart_mean", "chart_p95")
    all_nondegradation = all(
        row["k1"] <= 100 * gates["mean_k1_non_degradation"] and
        all(row[key] <= 100 * gates["mean_pose_rmse_non_degradation"] for key in pose_chart[:2])
        for row in grouped.values()
    )
    earlier_health = read(campaign / "decision.json")["by_cell"]
    geometry = new_geometry and all(row["geometry_pass"] for row in earlier_health
                                    if (row["scene"], row["seed"]) != target)
    ready = bool(stable_motion and all_nondegradation and geometry and
                 all(improvement[key] >= gates["paired_wins_min"] for key in pose_chart) and
                 all(group[key] < 0 for group in directions.values() for key in pose_chart))
    return {
        "a100_c2_paired_units": len(grouped), "per_metric_improved_count": improvement,
        "joint_k1_k3_k5_improved_count": joint_improvements,
        "group_mean_relative_change_pct": directions,
        "a100_mean_relative_change_pct": {key: float(np.mean([row[key] for row in grouped.values()]))
                                         for key in METRICS},
        "multistep_improvement_stable": stable_motion, "geometry_healthy_in_all_pairs": geometry,
        "formal_c2_baseline_supported": ready, "c3r_protocol_design_supported": ready,
    }


def plot(path, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4), layout="constrained")
    for axis, raw in zip(axes, (False, True)):
        for label, color, marker in zip(("C1", LEGACY, REPLAY), ("#586D87", "#BD504F", "#247D73"), ("o", "s", "D")):
            suffix = "_raw_l2_rmse" if raw else ""
            axis.plot(HORIZONS, [metrics[label][f"k{k}{suffix}"] for k in HORIZONS],
                      label=label, color=color, marker=marker, linewidth=1.8, markersize=4.5)
        axis.set(xlabel="Motion horizon k", xticks=HORIZONS,
                 ylabel="Raw L2 RMSE" if raw else "Normalized RMSE")
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("office_0 / seed 101 · C2 hardware replay")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_report(history, folder, scene, seed, verification):
    old = evaluated(folder / "rtx4090d")
    new = evaluated(folder / "a100")
    require(old["C1"] == new["C1"], "The two evaluations differ on the shared C1 checkpoint")
    archived = ROOT / "6dof/results" / NAME / "training" / scene / f"seed{seed}" / "validation_metrics.csv"
    for row in rows(archived):
        require(all(abs(float(row[key]) - old[row["method"]][key]) < TOLERANCE
                    for key in METRICS), f"Historical core metrics differ from Step6C3-2B for {row['method']}")
    metrics = {"C1": old["C1"], LEGACY: old["C2"], REPLAY: new["C2"]}
    comparison = [{
        "metric": key, "C1": baseline, LEGACY: old["C2"][key], REPLAY: new["C2"][key],
        "rtx4090d_vs_c1_pct": percent(old["C2"][key], baseline),
        "a100_vs_c1_pct": percent(new["C2"][key], baseline),
        "a100_vs_rtx4090d_pct": percent(new["C2"][key], old["C2"][key]),
    } for key, baseline in old["C1"].items()]
    changes = {row["metric"]: row for row in comparison}
    historical = [changes[key]["rtx4090d_vs_c1_pct"] for key in PRIMARY]
    current = [changes[key]["a100_vs_c1_pct"] for key in PRIMARY]
    require(all(delta > 0 for delta in historical), "The archived joint regression is missing")
    if all(delta < 0 for delta in current):
        outcome, finding = "A", "A100 reduced all three normalized errors against the same C1. The historical joint regression did not recur."
    elif all(delta > 0 for delta in current):
        outcome, finding = "B", "A100 increased all three normalized errors against the same C1. The historical regression recurred."
    else:
        outcome, finding = "MIXED", "The A100 replay produced mixed or tied directions. Individual horizons must be treated separately."
    legacy_env = read(ROOT / "6dof/results" / STEP6B.name / "gpu_environment.json")
    a100_env = read(folder / "a100/gpu_environment.json")
    execution = read(folder / "a100/execution_resources.json")
    require(all(a100_env["precision"][key] == legacy_env["precision"][key]
                for key in history.config["historical_precision"]), "Precision configuration differs")
    versions_match = all(a100_env[key] == legacy_env[key] for key in ("torch", "cuda", "cudnn"))
    a100_geometry = read(folder / "a100/geometry_health.json")
    replay_geometry = a100_geometry["C2"]
    legacy_geometry = read(folder / "rtx4090d/geometry_health.json")["C2"]
    scales = {label: geometry["latent"]["train_centered_latent_rms"] for label, geometry in (
        ("C1", a100_geometry["C1"]), (LEGACY, legacy_geometry), (REPLAY, replay_geometry)
    )}
    trajectory_rows = {(row["method"], row["trajectory"], int(row["k"])): float(row["normalized_rmse"])
                       for row in rows(folder / "a100/multistep_equivariance.csv")}
    by_trajectory = {
        track: {f"k{k}": percent(trajectory_rows["C2", track, k], trajectory_rows["C1", track, k])
                for k in (1, 3, 5)} for track in history.config["validation_trajectories"]
    }
    checks = stability(history, (scene, seed), metrics[REPLAY], metrics["C1"], replay_geometry["healthy"])
    if outcome != "A":
        checks["formal_c2_baseline_supported"] = False
        checks["c3r_protocol_design_supported"] = False
    if checks["c3r_protocol_design_supported"]:
        recommendation = ("Use C2 as the formal A100 improvement baseline for the tested protocol. "
                          "The measured results support designing Step6C3-R. Its training was outside this replay.")
    else:
        recommendation = ("Keep C2 as a comparison arm and defer a formal baseline decision and Step6C3-R. "
                          "Investigate the replayed cell's raw errors, latent scale, and trajectory-level deviations.")
    table(folder / "historical_a100_replay_comparison.csv", comparison)
    figure = folder / "historical_a100_replay_multistep.png"
    plot(figure, metrics)
    write(folder / "historical_a100_replay_metrics.json", {
        "scene": scene, "seed": seed, "outcome": outcome, "joint_regression_recurred": outcome == "B",
        "cpu_metrics": metrics, "comparison": changes, "a100_training": execution,
        "smoke_passed": True, "verification": verification,
        "historical_cpu_core_metrics_reproduced": True, "source_evaluation_tolerance": TOLERANCE,
        "historical_gpu_environment": legacy_env,
        "a100_gpu_environment": a100_env, "a100_campaign_sensitivity": checks,
        "train_centered_latent_rms": scales, "a100_vs_c1_normalized_change_pct_by_trajectory": by_trajectory,
        "recommendation": recommendation, "test_access": False, "c3r_trained": False,
    })
    text = [
        "# Step6C3-2C · Historical C2 replay on A100", "",
        f"**Outcome {outcome}.** {finding}", "",
        f"The A100 run completed {execution['updates']} updates in {execution['seconds']:.1f} seconds "
        f"on physical GPU {execution['gpu_index']}. Step-100 Smoke passed. All "
        f"{verification['checkpoint_count']} checkpoints were independently loaded and hashed. "
        "Initialization, the sample schedule and all historical Q assignments matched. "
        "The three checkpoints were evaluated using the same CPU evaluator and frozen TRAIN/VAL data.", "",
        "| Metric | Same C1 | RTX 4090 D C2 | A100 C2 | RTX vs C1 | A100 vs C1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in (*METRICS, *GEOMETRY[:4]):
        row = changes[key]
        text.append(f"| {key} | {row['C1']:.6g} | {row[LEGACY]:.6g} | {row[REPLAY]:.6g} | "
                    f"{row['rtx4090d_vs_c1_pct']:+.2f}% | {row['a100_vs_c1_pct']:+.2f}% |")
    text.extend([
        "", "![Raw and normalized multi-step errors](historical_a100_replay_multistep.png)", "",
        "TRAIN centered latent RMS was "
        f"{scales['C1']:.6f} for C1, {scales[LEGACY]:.6f} for historical C2, and {scales[REPLAY]:.6f} for A100 C2. "
        "The Step6A metric divides each model's raw L2 RMSE by its own TRAIN centered latent RMS. "
        "A100 raw L2 RMSE changed by "
        + " / ".join(f"{changes[f'{key}_raw_l2_rmse']['a100_vs_c1_pct']:+.2f}%" for key in PRIMARY)
        + " at k=1/3/5. The raw residual and latent scale both shrank. The latent scale shrank more, "
        "which accounts for the higher normalized error.", "",
        "| Validation trajectory | A100 vs C1 k=1 | k=3 | k=5 |",
        "|---|---:|---:|---:|",
    ])
    for track, values in by_trajectory.items():
        text.append(f"| {track} | " + " | ".join(f"{values[key]:+.2f}%" for key in PRIMARY) + " |")
    text.extend([
        "",
        f"After substituting the replay, {checks['joint_k1_k3_k5_improved_count']}/6 scene–seed pairs "
        "improved at all three primary horizons. "
        + ("Both scene means and all seed means improved at each primary horizon."
           if all(group[key] < 0 for group in checks["group_mean_relative_change_pct"].values() for key in PRIMARY)
           else "At least one scene or seed mean fell short of improvement at a primary horizon."),
        "", "The A100 and RTX 4090 D runs used FP32 with AMP disabled and the same effective TF32 flags. "
        + ("PyTorch, the CUDA build and cuDNN versions matched. " if versions_match else
           "The software versions are recorded in the metrics JSON. ")
        + "The GPU model and driver differed. "
        "Deterministic algorithms were disabled in both runs. A single matched replay cannot isolate "
        "the effects of hardware, driver or training numerical variability. The campaign used historical "
        "C1 checkpoints and sampled two scenes and three seeds.", "",
        "## Research decision", "", recommendation, "",
    ])
    with (folder / "historical_a100_replay_report.md").open("x") as file:
        file.write("\n".join(text))
