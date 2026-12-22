"""Evaluate C1 and C2 on CPU with the archived Step6B evaluator."""
import csv
from pathlib import Path

from .shared import STEP6B, np, read, replay, require, sha, table, torch, write

METRICS = ("translation_rmse_m", "rotation_rmse_deg", "k1", "k3", "k5",
           "k8", "k10", "chart_mean", "chart_p95")
TOLERANCE = 5e-6


def compare_rows(rows, reference, model):
    wanted = [row for row in reference if row["method"] == model]
    require(len(rows) == len(wanted), f"Wrong number of archived rows for {model}")
    axis_differences = []
    for got, expected in zip(rows, wanted):
        for key, value in got.items():
            if key == "method":
                continue
            if isinstance(value, (bool, int, str)) or value is None:
                require(("" if value is None else str(value)) == expected[key],
                        f"Archived {model} metadata differs on {key}: {value} vs {expected[key]}")
            else:
                delta = abs(float(value) - float(expected[key]))
                if delta < TOLERANCE:
                    continue
                require(key in {"rx_rmse_deg", "ry_rmse_deg", "rz_rmse_deg"},
                        f"Archived {model} metric differs on {key}: {value} vs {expected[key]}")
                axis_differences.append({
                    "model": model, "metric": key, "chart": got["chart"],
                    "trajectory": got["trajectory"], "horizon": got["k"], "measure": got["measure"],
                    "current": float(value), "archived": float(expected[key]), "absolute_delta": delta,
                })
    return axis_differences


def evaluate_model(history, label, checkpoint, train, val):
    model, state = history.model(checkpoint, train)
    model.eval().requires_grad_(False)
    jacobian = history.core.jacobian_audit(model, val["T"])
    orientations = history.augmentation.chart_transforms(history.core.normalizer(train)["center"])
    window = history.core.window_pool(val, "val")
    thresholds = history.settings["evaluation"]["smoke"]
    metrics = history.collect(label, model, train, val, window, {"evaluation": history.chart_settings}, orientations)
    jacobian["algebra"] = history.assess_action(model, train, history.settings)
    jacobian["latent"] = metrics[0]["latent"]
    jacobian["nonfinite"] = not all(torch.isfinite(value).all().item()
                                   for value in model.state_dict().values())
    jacobian["healthy"] = bool(not jacobian["nonfinite"] and
                               not history.run.eval_collapse(metrics[0], jacobian) and
                               jacobian["fd_max"] <= thresholds["jacobian_fd_abs"] and
                               max(jacobian["algebra"]["maximum_absolute_errors"].values())
                               <= thresholds["math_max_abs"])
    return metrics, jacobian, state


def summary(metrics, geometry):
    base, equivariance, _, charts, _, _ = metrics
    chart = {row["trajectory"]: row for row in charts if row["orientation"] == "all24"}
    return {
        **{key: base["pose"][key] for key in METRICS[:2]},
        **{f"k{row['k']}": row["normalized_rmse"] for row in equivariance if row["trajectory"] == "all"},
        **{f"chart_{key}": chart["all"][key] for key in ("mean", "median", "p95", "maximum")},
        **{f"chart_mean_{tid}": row["mean"] for tid, row in chart.items() if tid != "all"},
        "jacobian_rank": geometry["min_rank"],
        "condition_max": max(row["condition"] for row in geometry["rows"]),
        "singular_min": min(row["min_singular"] for row in geometry["rows"]),
        "jacobian_fd_max": geometry["fd_max"],
        "motion_composition_max": max(row["composed_vs_direct_l2"] for row in equivariance
                                      if row["trajectory"] == "all"),
        "validation_effective_rank": geometry["latent"]["val_effective_rank"],
    }


def historical_replay(history, seed, cell, config):
    cpu_archive = STEP6B.with_name("step6B_C2_office0_seed101_paired_v1")
    q_path = history.verify(cpu_archive / "augmentation_schedule.csv")
    archived = np.loadtxt(q_path, delimiter=",", dtype=np.int64, skiprows=1)
    path = history.verify(cell / "sample_schedule.npz")
    with np.load(path, allow_pickle=False) as data:
        generated = replay(data["adjacent_ids"], config, seed)
    require(np.array_equal(archived[:, 0], np.arange(1, len(generated) + 1)) and
            np.array_equal(archived[:, 1:], generated), "Historical Q replay differs")


def run_historical_check(history, report_root):
    scene, seed = history.config["historical_cell"]
    train, val, cell = history.cell(scene, seed)
    historical_replay(history, seed, cell, history.config)
    paths = {
        "C1-GPU": history.verify(cell / "C1/step5000.pt"),
        "C2-GPU": history.verify(STEP6B / "checkpoints/step5000.pt"),
    }
    archive = history.source / STEP6B
    files = {1: "multistep_equivariance.csv", 3: "global_chart_equivariance.csv",
             5: "pose_recovery.csv"}
    references = {}
    for metric, name in files.items():
        with (archive / name).open(newline="") as file:
            references[metric] = list(csv.DictReader(file))
    with (archive / "c1_c2_cpu_gpu_comparison.csv").open(newline="") as file:
        reference = {row["metric"]: row for row in csv.DictReader(file)}
    axis_differences = []
    for label, path in paths.items():
        metrics, geometry, _ = evaluate_model(history, label, path, train, val)
        require(geometry["healthy"], f"Historical model failed geometry checks: {label}")
        for i in files:
            axis_differences.extend(compare_rows(metrics[i], references[i], label))
        for key, value in summary(metrics, geometry).items():
            require(abs(float(reference[key][label]) - float(value)) < TOLERANCE,
                    f"Archived summary differs on {key} for {label}")
    write(report_root / "historical_evaluator_check.json", {
        "passed": True, "core_metrics_passed": True, "device": "CPU", "absolute_tolerance": TOLERANCE,
        "replayed_seed_q_matches_every_slot": True,
        "axis_differences_above_tolerance": axis_differences,
        "verified": [*files.values(), "c1_c2_cpu_gpu_comparison.csv"],
    })
    print("Historical C1/C2 evaluator and 5000-step Q replay PASS", flush=True)


def evaluate_cell(history, scene, seed, reports, is_historical):
    train, val, cell = history.cell(scene, seed)
    c1 = history.verify(cell / "C1/step5000.pt")
    if is_historical:
        c2 = history.verify(STEP6B / "checkpoints/step5000.pt")
    else:
        receipt = read(reports / "checkpoint_manifest.json")["checkpoints"][-1]
        c2 = Path(receipt["path"])
        require(sha(c2) == receipt["sha256"], f"Final C2 checkpoint SHA differs: {c2}")
    variants = {}
    for label, path in (("C1", c1), ("C2", c2)):
        metrics, geometry, state = evaluate_model(history, label, path, train, val)
        require((state["scene"], state["seed"], state["step"], state["method"]) ==
                (scene, seed, 5000, "C1" if label == "C1" else "C2-GPU"), f"Wrong final model: {path}")
        variants[label] = (metrics, geometry)
    base = variants["C1"][0][0]
    source = read(history.verify(cell / "C1/summary.json"))["final"]
    source_windows = {r["k"]: r["normalized_rmse"] for r in source["windows"]}
    require(all(abs(row["normalized_rmse"] - source_windows[row["k"]]) < TOLERANCE
                for row in base["windows"]), f"C1 window metric drift for {scene}/{seed}")
    require(all(abs(base["pose"][key] - source["pose"][key]) < TOLERANCE for key in METRICS[:2]),
            f"C1 pose metric drift for {scene}/{seed}")
    stats = {label: summary(*account) for label, account in variants.items()}
    table(reports / "validation_metrics.csv", [{"method": label, **row} for label, row in stats.items()])
    for i, name in enumerate(("multistep_equivariance", "equivariance_per_window",
                              "global_chart_equivariance", "global_chart_per_pose", "pose_recovery"), 1):
        table(reports / f"{name}.csv", [row for metrics, _ in variants.values() for row in metrics[i]])
    write(reports / "geometry_health.json", {label: data[1] for label, data in variants.items()})
    print(f"{scene}/seed{seed} CPU paired evaluation complete", flush=True)
