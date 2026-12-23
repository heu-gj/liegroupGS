"""Summarize the Step8 probes using scene–seed cells as descriptive units."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from step6C3_2_c2_paired_baseline_v1.shared import table

from probes import correlations
from decision import explain

COLORS = {"C1": "#376780", "C2": "#B45A46"}
KEYS = ("scene", "seed", "method")
METRIC_NAMES = {
    "photo_loss": "Photometric loss", "latent_loss": "Latent loss",
    "latent_fraction": "Weighted latent / total", "geo_weighted": "Weighted geometry",
    "translation_rmse_m": "Translation RMSE (m)", "rotation_rmse_deg": "Rotation RMSE (°)",
}


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def numbers(rows, metric):
    return np.array([row[metric] for row in rows if row.get(metric) is not None], dtype=float)


def median(rows, metric):
    v = numbers(rows, metric)
    return float(np.median(v)) if len(v) else None


def rms(rows, metric):
    v = numbers(rows, metric)
    return float(np.sqrt(np.mean(v**2))) if len(v) else None


def summarize_edges(rows):
    data = []
    for keys, sample in grouped(rows, (*KEYS, "condition")).items():
        strata = grouped(sample, ("motion_category",))
        for category, matches in [("all", sample), *((k[0], v) for k, v in strata.items())]:
            row = dict(zip((*KEYS, "condition"), keys), motion_category=category, n_edges=len(matches))
            for field in ("raw_l2", "normalized_l2", "observation_response_raw_l2",
                          "observation_response_normalized_l2"):
                if field not in matches[0]:
                    continue
                vals = numbers(matches, field)
                row.update({f"{field}_rms": rms(matches, field), f"{field}_median": float(np.median(vals)),
                            f"{field}_p95": float(np.quantile(vals, .95))})
            if row["condition"] == "gt_endpoints_rgbd_motion":
                row["median_rgbd_minus_gt_raw_l2"] = median(matches, "rgbd_added_raw_l2")
                for field in ("reprojection_rmse_px", "pnp_inliers", "inlier_ratio",
                              "rgbd_translation_error_tangent_m", "rgbd_rotation_error_deg"):
                    v = numbers(matches, field)
                    row[f"{field}_median"] = float(np.median(v))
                    row[f"observation_response_vs_{field}_pearson"] = correlations(
                        v, numbers(matches, "observation_response_normalized_l2")
                    )
            data.append(row)
    return data


def summarize_corrections(rows, by_trajectory):
    keys = (*KEYS, "stage", "trajectory") if by_trajectory else (*KEYS, "stage")
    result = []
    for ident, matches in grouped(rows, keys).items():
        row = {**dict(zip(keys, ident)), "n_cameras": len(matches)}
        for variable, units in (("translation", "m"), ("rotation", "deg")):
            for stage in ("initial", "final"):
                row[f"{stage}_{variable}_rmse_{units}"] = rms(matches, f"{stage}_{variable}_error_{units}")
            key = f"correction_{variable}_{units}"
            gain_key = f"{variable}_gain_{units}"
            amount, gain = numbers(matches, key), numbers(matches, gain_key)
            row.update({f"{key}_median": float(np.median(amount)),
                        f"{key}_rms": float(np.sqrt(np.mean(amount**2))),
                        f"{key}_p95": float(np.quantile(amount, .95)),
                        f"{variable}_improved_count": int(np.sum(gain > 0)),
                        f"{key}_vs_accuracy_gain_pearson": correlations(amount, gain),
                        f"{variable}_direction_to_gt_median": median(matches, f"{variable}_direction_cosine_to_gt"),
                        f"{variable}_c1_c2_direction_median": median(matches, f"{variable}_c1_c2_direction_cosine")})
            prog = [r for r in matches if r[f"{variable}_signed_progress_to_gt"] is not None]
            row[f"{variable}_opposite_progress_count"] = sum(r[f"{variable}_signed_progress_to_gt"] < 0 for r in prog)
            row[f"{variable}_overshoot_and_worse_count"] = sum(
                r[f"{variable}_signed_progress_to_gt"] > 1 and r[gain_key] < 0 for r in prog
            )
            initial = numbers(matches, f"initial_{variable}_error_{units}")
            row[f"{variable}_correction_below_half_initial_error_count"] = int(np.sum(amount < .5 * initial))
        result.append(row)
    return result


def summarize_dynamics(rows):
    result = []
    for ident, sample in grouped(rows, KEYS).items():
        after = [r for r in sample if r["pose_enabled"]]
        if not after:
            continue
        start, stop = after[0], after[-1]
        checkpoints = {r["step"]: r for r in sample}
        row = {**dict(zip(KEYS, ident)), "first_active_logged_step": start["step"], "last_step": stop["step"]}
        for key in ("translation_rmse_m", "rotation_rmse_deg", "latent_loss",
                    "latent_fraction", "geo_weighted", "latent_weighted"):
            row[f"{key}_first"] = start[key]
            row[f"{key}_last"] = stop[key]
        # First sampled half-gain relative to the warmup baseline and last measurement.
        base = checkpoints[600]
        for field in ("translation_rmse_m", "rotation_rmse_deg"):
            target = (base[field] + stop[field]) * .5
            row[f"{field}_half_gain_step"] = next((r["step"] for r in after if r[field] <= target), None) if stop[field] < base[field] else None
            row[f"{field}_vs_photo_pearson"] = correlations(numbers(after, field), numbers(after, "photo_loss"))
            row[f"{field}_vs_latent_pearson"] = correlations(numbers(after, field), numbers(after, "latent_loss"))
            for a, b in zip(after, after[1:]):
                key = f"{field}_flat_or_worse_when_latent_falls"
                row[key] = row.get(key, 0) + (b["latent_loss"] < a["latent_loss"] and b[field] >= a[field])
        row["photo_early_five_mean"] = float(numbers(after[:5], "photo_loss").mean())
        row["photo_last_five_mean"] = float(numbers(after[-5:], "photo_loss").mean())
        result.append(row)
    return result


def plot(figures, cells, edges, components, alignment, dynamics, corrections):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    x = np.arange(len(cells))
    labels = [f"{scene}\n{seed}" for scene, seed in cells]

    def save(fig, name):
        fig.savefig(figures / name, dpi=185)
        plt.close(fig)

    def bars(ax, idx, metric, offset, ylabel):
        for i, method in enumerate(COLORS):
            vals = [idx.get((*cell, method, *offset), {}).get(metric, np.nan) for cell in cells]
            ax.bar(x + (i - .5) * .35, vals, width=.32, color=COLORS[method], label=method)
        ax.set(xticks=x, xticklabels=labels, ylabel=ylabel)
        ax.tick_params(axis="x", labelsize=8)

    edge_index = {(*[r[k] for k in KEYS], r["condition"]): r for r in edges if r["motion_category"] == "all"}
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    for i, condition in enumerate(("gt_endpoints_gt_motion", "gt_endpoints_rgbd_motion")):
        for j, metric in enumerate(("raw_l2_rms", "normalized_l2_rms")):
            bars(axs[i, j], edge_index, metric, (condition,), "Raw latent RMS" if j == 0 else "TRAIN-normalized RMS")
            axs[i, j].set_title("GT motion" if i == 0 else "RGB-D motion")
    axs[0, 0].legend(frameon=False)
    save(fig, "gt_rgbd_latent_residuals.png")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    bars(axs[0], edge_index, "observation_response_raw_l2_rms", ("gt_endpoints_rgbd_motion",), "Raw response RMS")
    bars(axs[1], edge_index, "observation_response_normalized_l2_rms", ("gt_endpoints_rgbd_motion",), "Normalized response RMS")
    axs[0].legend(frameon=False)
    fig.suptitle("Effect of replacing GT motion with RGB-D motion at fixed GT endpoints")
    save(fig, "rgbd_motion_sensitivity.png")

    pairs = (("photo", "geo"), ("photo", "C1"), ("photo", "C2"), ("geo", "C1"), ("geo", "C2"), ("C1", "C2"))
    ai = {(r["scene"], r["seed"], r["scope"], r["first"], r["second"]): r["cosine"]
          for r in alignment if r["component"] == "all"}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    for ax, scope, title in zip(axs, ("calibration_8_camera_mean", "full_210_camera_mean"),
                               ("Eight calibration cameras", "All TRAIN cameras")):
        values = np.array([[ai.get((*cell, scope, *pair), np.nan) for pair in pairs] for cell in cells], dtype=float)
        im = ax.imshow(values, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            if np.isfinite(value):
                ax.text(j, i, f"{value:+.2f}", ha="center", va="center", color="white" if abs(value) > .60 else "black")
        ax.set(xticks=range(len(pairs)), xticklabels=[" / ".join(pair) for pair in pairs],
               yticks=range(len(cells)), yticklabels=[s.replace("\n", "/") for s in labels], title=title)
        ax.tick_params(axis="x", labelrotation=27)
    fig.colorbar(im, ax=list(axs), label="Pose-gradient cosine")
    save(fig, "gradient_alignment.png")

    s = {(r["scene"], r["seed"], r["term"], r["component"]): r for r in components
         if r["scope"] == "step7_calibration_reference"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, comp in zip(axs, ("translation", "rotation")):
        for i, method in enumerate(COLORS):
            v = []
            for cell in cells:
                a, b = s.get((*cell, method, comp)), s.get((*cell, method, "all"))
                v.append(a["weighted_norm"] / b["weighted_norm"] if a and b and b["weighted_norm"] else np.nan)
            ax.bar(x+(i-.5)*.35, v, .32, color=COLORS[method], label=method)
        ax.set(ylabel=f"{comp.capitalize()} norm / full norm", xticks=x, xticklabels=labels, ylim=(0, 1))
    axs[0].legend(frameon=False)
    save(fig, "gradient_components.png")

    series = grouped(dynamics, KEYS)
    for group, metric_set in (("losses", ("photo_loss", "latent_loss", "latent_fraction", "geo_weighted")),
                              ("pose", ("translation_rmse_m", "rotation_rmse_deg"))):
        fig, axs = plt.subplots(len(metric_set), len(cells), figsize=(14, 2.15 * len(metric_set)),
                                layout="constrained", squeeze=False, sharex=True)
        for col, cell in enumerate(cells):
            for row, metric in enumerate(metric_set):
                ax = axs[row, col]
                for method, color in COLORS.items():
                    sample = [r for r in series.get((*cell, method), []) if r.get(metric) is not None]
                    vals = numbers(sample, metric)
                    steps = [r["step"] for r in sample]
                    if metric == "photo_loss" and len(vals) >= 5:
                        vals, steps = np.convolve(vals, np.ones(5) / 5, "valid"), steps[2:-2]
                    ax.plot(steps, vals, label=method, color=color, linewidth=1.)
                ax.axvline(600, color="#999999", linewidth=.5)
                if col == 0:
                    ax.set_ylabel(METRIC_NAMES[metric])
                if row == 0:
                    ax.set_title(labels[col].replace("\n", " / "))
                if row == len(metric_set) - 1:
                    ax.set_xlabel("Update")
        axs[0, 0].legend(frameon=False)
        save(fig, f"optimization_{group}.png")

    idx = {tuple(r[k] for k in KEYS): r for r in corrections if r["stage"] == "selected"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, var, unit in zip(axs, ("translation", "rotation"), ("m", "deg")):
        bars(ax, idx, f"correction_{var}_{unit}_rms", (), f"Correction {var} RMS ({unit})")
    axs[0].legend(frameon=False)
    save(fig, "camera_correction_rms.png")


def deliver(output, figures, cohort, downstream, provenance):
    raw = {
        "latent_edge_residuals.csv": cohort["edges"],
        "latent_scale_comparison.csv": cohort["scales"],
        "gradient_alignment.csv": cohort["alignments"],
        "gradient_component_comparison.csv": cohort["components"],
        "optimization_dynamics.csv": cohort["dynamics"],
        "camera_corrections.csv": cohort["corrections"],
    }
    edges = summarize_edges(cohort["edges"])
    pose = summarize_corrections(cohort["corrections"], False)
    raw.update({
        "latent_residual_summary.csv": edges,
        "rgbd_edge_quality_comparison.csv": [r for r in edges if r["condition"] == "gt_endpoints_rgbd_motion"],
        "pose_correction_summary.csv": pose,
        "trajectory_correction_comparison.csv": summarize_corrections(cohort["corrections"], True),
        "optimization_stage_summary.csv": summarize_dynamics(cohort["dynamics"]),
    })
    for name, rows in raw.items():
        file = output / name
        if rows:
            table(file, rows)
        else:
            file.write_text("status\nunavailable\n")
    cells = sorted({(r["scene"], int(r["prior_seed"])) for r in downstream})
    plot(figures, cells, edges, cohort["components"], cohort["alignments"], cohort["dynamics"], pose)
    explain(output, raw, downstream, provenance)
