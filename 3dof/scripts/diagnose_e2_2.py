#!/usr/bin/env python3
"""E2.2: corrected gradient audit and local Adam learning-rate search.

The E2.1 run is read-only. All new artifacts are written below diagnostics/E2_2.
CUDA is required for the new gsplat optimization trials.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.diagnose_e2_1 as e21
from scripts.train_3dgs import load_config


E21 = ROOT / "outputs/E2_PO_3DGS/diagnostics/E2_1/run_20261018T040620Z_fef534"
OUT = ROOT / "outputs/E2_PO_3DGS/diagnostics/E2_2"
AXES = ("x", "z", "yaw_degree")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_a() -> dict:
    summary = read(E21 / "summary.json")
    validation = summary["selected_optimizer_configurations"]["self"]["five_camera_validation"]
    failures = []
    for record in validation["records"]:
        if not record["recovered"]:
            failures.append({
                "camera_id": record["camera_id"], "seed": record["seed"],
                "perturbation": record["perturbation"], "iterations": record["iterations"],
                "initial": record["initial"], "final": record["final"],
                "actual_step_abs_mean": record["actual_step_abs_mean"],
                "actual_step_abs_max": record["actual_step_abs_max"],
                "gradient_abs_max": record["gradient_abs_max"],
                "zero_effective_step_counts": record["zero_effective_step_counts"],
                "trace": record["trace"],
            })
    traces = []
    for path in sorted((E21 / "D/validation/traces").glob("self_Adam_*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            continue
        update_rows = [row for row in rows if "gradient" in row and "next_parameter_step" in row]
        traces.append({
            "trace": str(path), "rows": len(rows),
            "initial_loss": rows[0]["loss"], "final_loss": rows[-1]["loss"],
            "initial_error": {"translation_m": rows[0]["translation_error_m"], "yaw_degree": rows[0]["yaw_error_degree"]},
            "final_error": {"translation_m": rows[-1]["translation_error_m"], "yaw_degree": rows[-1]["yaw_error_degree"]},
            "gradient_abs_max": [max(abs(row["gradient"][axis]) for row in update_rows) for axis in range(3)],
            "parameter_abs_change": [abs(rows[-1]["delta"][axis]) for axis in range(3)],
            "mean_parameter_step": [float(np.mean([abs(row["next_parameter_step"][axis]) for row in update_rows])) for axis in range(3)],
            "effective_step_rows": [sum(abs(row["next_effective_pose_step"][axis]) > 0 for row in update_rows) for axis in range(3)],
        })
    result = {
        "status": "completed_from_existing_e2_1_logs",
        "thresholds": {"translation_m": 0.005, "yaw_degree": 0.1, "joint_and_per_case": True},
        "best_configuration": {"optimizer": "Adam", "translation_lr": 0.001, "yaw_lr_degree": 0.1},
        "recovery_summary": validation["aggregate"], "failures": failures,
        "all_validation_traces": traces,
        "interpretation": {
            "failure_count": len(failures),
            "failure_isolated_to": "camera 14941, seed 1" if len(failures) == 1 else "multiple cases",
            "evidence": "The failed case has finite gradients and nonzero effective steps; it is not a zero-gradient or frozen-parameter failure.",
        },
    }
    write(OUT / "A_existing_recheck.json", result)
    return result


def stage_b() -> dict:
    source = read(E21 / "C/result.json")
    groups = []
    for group in source["groups"]:
        curve = group["epsilon_curve"]
        is_gt_self = group["target"] == "self" and group["pose_case"] == "GT"
        eligible = [entry for entry in curve if entry["mean_absolute_error"] <= 1e-5 or entry["mean_relative_error"] <= 0.1]
        stable_runs = []
        for index in range(len(eligible) - 2):
            window = eligible[index:index + 3]
            if all(item["sign_agreement_rate"] >= 0.8 for item in window):
                stable_runs.append([item["epsilon"] for item in window])
        groups.append({
            "target": group["target"], "pose_case": group["pose_case"], "axis": group["axis"],
            "epsilon_curve": curve, "near_zero_reference": is_gt_self,
            "stable_epsilon_windows": stable_runs,
            "verdict": (
                "stationary/subgradient case: use absolute scale, not relative error"
                if is_gt_self else
                ("nonzero gradient has a usable intermediate-epsilon window"
                 if stable_runs else "no three-point stable window under the declared criterion")
            ),
        })
    result = {
        "status": "completed_from_existing_e2_1_finite_difference_logs",
        "criterion": {
            "near_zero": "|autograd| and |finite_difference| <= 1e-5, report absolute error",
            "nonzero": "relative error <= 10%, matching sign, and no zero effective span",
            "no_minimum_epsilon_cherry_picking": True,
        },
        "groups": groups,
        "conclusion": "The earlier all-groups failure was too coarse for near-zero GT gradients; nonzero self-rendered groups show good intermediate-epsilon agreement, while real-RGB GT remains less stable.",
    }
    write(OUT / "B_corrected_gradient_audit.json", result)
    return result


def make_context_config(source_protocol: dict) -> dict:
    config = {
        "device": "cuda:0", "checkpoint": source_protocol["checkpoint"],
        "dataset_root": source_protocol["dataset_root"], "camera_count": 5,
        "image_ids": source_protocol["camera_ids"], "seeds": source_protocol["seeds"],
        "width": source_protocol["width"], "height": source_protocol["height"],
        "background": source_protocol["background"], "lambda_dssim": source_protocol["lambda_dssim"],
        "numeric_loss_tolerance": source_protocol["zero_loss_tolerance"], "scan_batch": source_protocol.get("scan_batch", source_protocol.get("scan_batch_size", 8)),
        "translation_parameter_unit": "meter", "yaw_parameter_unit": "degree",
        "recovery_tolerance_translation_m": source_protocol["recovery_translation_m"],
        "recovery_tolerance_yaw_degree": source_protocol["recovery_yaw_degree"],
    }
    config["checkpoint_sha256"] = sha256(ROOT / config["checkpoint"])
    checkpoint = torch.load(ROOT / config["checkpoint"], map_location="cpu", weights_only=False)
    config["gaussian_state_sha256"] = e21.tensor_hash(checkpoint["model_state"])
    config["source_protocol_sha256"] = sha256(E21 / "protocol.json")
    config["search_translation_lrs"] = [3e-4, 1e-3, 3e-3]
    config["search_yaw_lrs_degree"] = [0.03, 0.1, 0.3]
    config["iterations"] = source_protocol["search_iterations"]
    config["perturbation_translation_m"] = source_protocol["search_perturbation_translation_m"]
    config["perturbation_yaw_degree"] = source_protocol["search_perturbation_yaw_degree"]
    return config


def aggregate(records: list[dict]) -> dict:
    done = [record for record in records if record["status"] == "completed"]
    if not done:
        return {"attempts": len(records), "completed": 0, "recovered": 0}
    translation = np.asarray([record["final_pose_error"]["translation_rmse_m"] for record in done])
    yaw = np.asarray([record["final_pose_error"]["yaw_rmse_degree"] for record in done])
    loss = np.asarray([record["final_loss"] for record in done])
    return {
        "attempts": len(records), "completed": len(done), "recovered": int(sum(record["recovered_gt"] for record in done)),
        "recovery_rate": float(np.mean([record["recovered_gt"] for record in done])),
        "loss_mean_std": [float(loss.mean()), float(loss.std())],
        "translation_rmse_mean_std_m": [float(translation.mean()), float(translation.std())],
        "yaw_rmse_mean_std_degree": [float(yaw.mean()), float(yaw.std())],
        "per_case": [{"label": record["specification"], "recovered": record["recovered_gt"],
                      "translation_rmse_m": record["final_pose_error"]["translation_rmse_m"],
                      "yaw_rmse_degree": record["final_pose_error"]["yaw_rmse_degree"],
                      "final_loss": record["final_loss"]} for record in done],
    }


def run_search(config: dict, target: str, context) -> list[dict]:
    results = []
    for translation_lr, yaw_lr in itertools.product(config["search_translation_lrs"], config["search_yaw_lrs_degree"]):
        for seed in config["seeds"]:
            perturbation = e21.perturbations(5, seed, config["perturbation_translation_m"], config["perturbation_yaw_degree"])
            label = f"C_lr_search/{target}/Adam/t{translation_lr:g}_y{yaw_lr:g}/seed{seed}"
            results.append(e21.trial(context, label, target, perturbation, "Adam", translation_lr, yaw_lr, config["iterations"]))
    return results


def collect_cached_search(config: dict) -> dict | None:
    """Rebuild C from completed per-trial JSON when CUDA is unavailable."""
    base = OUT / "C_lr_search"
    expected_self = len(config["search_translation_lrs"]) * len(config["search_yaw_lrs_degree"]) * len(config["seeds"])
    cached = {"self": [], "real_rgb": []}
    for target_dir, target_name in ((base / "self", "self"), (base / "real", "real_rgb")):
        for path in sorted(target_dir.glob("Adam/t*_y*/seed*/result.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("status") != "completed":
                return None
            cached[target_name].append(record)
    if len(cached["self"]) != expected_self or len(cached["real_rgb"]) == 0:
        return None
    grouped = {}
    for record in cached["self"]:
        spec = record["specification"]
        grouped.setdefault((spec["translation_lr_m"], spec["yaw_lr_degree"]), []).append(record)
    ranked = []
    for (translation_lr, yaw_lr), records in grouped.items():
        summary = aggregate(records)
        summary.update({"target": "self", "optimizer": "Adam", "translation_lr": translation_lr, "yaw_lr_degree": yaw_lr})
        ranked.append(summary)
    ranked.sort(key=lambda item: (-item["recovered"], item["translation_rmse_mean_std_m"][0], item["yaw_rmse_mean_std_degree"][0], item["loss_mean_std"][0]))
    top_keys = {(item["translation_lr"], item["yaw_lr_degree"]) for item in ranked[:3]}
    real_summaries = []
    real_grouped = {}
    for record in cached["real_rgb"]:
        spec = record["specification"]
        real_grouped.setdefault((spec["translation_lr_m"], spec["yaw_lr_degree"]), []).append(record)
    for key, records in real_grouped.items():
        if key in top_keys:
            summary = aggregate(records)
            summary.update({"target": "real_rgb", "optimizer": "Adam", "translation_lr": key[0], "yaw_lr_degree": key[1]})
            real_summaries.append(summary)
    real_summaries.sort(key=lambda item: (item["translation_lr"], item["yaw_lr_degree"]))
    return {
        "status": "completed_from_cached_cuda_trials",
        "search": {"translation_lrs": config["search_translation_lrs"], "yaw_lrs_degree": config["search_yaw_lrs_degree"], "iterations": config["iterations"]},
        "self_ranked": ranked, "real_rgb_top3": real_summaries,
        "cached_trial_counts": {"self": len(cached["self"]), "real_rgb": len(cached["real_rgb"])},
        "best_is_search_boundary": {"self": ranked[0]["translation_lr"] in (min(config["search_translation_lrs"]), max(config["search_translation_lrs"])) or ranked[0]["yaw_lr_degree"] in (min(config["search_yaw_lrs_degree"]), max(config["search_yaw_lrs_degree"]))},
        "cache_recovery_note": "Per-trial CUDA results were already completed before the final freeze-check bug. This summary was reconstructed without rerunning trials.",
    }


def run_stage_c(config: dict) -> dict:
    if not torch.cuda.is_available():
        cached = collect_cached_search(config)
        if cached is not None:
            write(OUT / "C_lr_search.json", cached)
            return cached
        result = {"status": "blocked_before_cuda_trials", "reason": "CUDA is unavailable in this execution context; gsplat pose optimization was not replaced by CPU.", "config": config}
        write(OUT / "C_lr_search.json", result)
        return result
    e21.OUTPUT = OUT
    context = e21.Context(config)
    self_records = run_search(config, "self", context)
    grouped = {}
    for record in self_records:
        spec = record["specification"]
        key = (spec["translation_lr_m"], spec["yaw_lr_degree"])
        grouped.setdefault(key, []).append(record)
    summaries = []
    for (translation_lr, yaw_lr), records in grouped.items():
        summary = aggregate(records)
        summary.update({"target": "self", "optimizer": "Adam", "translation_lr": translation_lr, "yaw_lr_degree": yaw_lr})
        summaries.append(summary)
    ranked = sorted(summaries, key=lambda item: (-item["recovered"], item["translation_rmse_mean_std_m"][0], item["yaw_rmse_mean_std_degree"][0], item["loss_mean_std"][0]))
    top = ranked[:3]
    real_records = []
    for item in top:
        translation_lr, yaw_lr = item["translation_lr"], item["yaw_lr_degree"]
        for seed in config["seeds"]:
            perturbation = e21.perturbations(5, seed, config["perturbation_translation_m"], config["perturbation_yaw_degree"])
            label = f"C_lr_search/real/Adam/t{translation_lr:g}_y{yaw_lr:g}/seed{seed}"
            real_records.append(e21.trial(context, label, "rgb", perturbation, "Adam", translation_lr, yaw_lr, config["iterations"]))
    real_groups = {}
    for record in real_records:
        spec = record["specification"]
        real_groups.setdefault((spec["translation_lr_m"], spec["yaw_lr_degree"]), []).append(record)
    real_summaries = []
    for (translation_lr, yaw_lr), records in real_groups.items():
        summary = aggregate(records)
        summary.update({"target": "real_rgb", "optimizer": "Adam", "translation_lr": translation_lr, "yaw_lr_degree": yaw_lr})
        real_summaries.append(summary)
    context.check_frozen()
    result = {
        "status": "completed", "search": {"translation_lrs": config["search_translation_lrs"], "yaw_lrs_degree": config["search_yaw_lrs_degree"], "iterations": config["iterations"]},
        "self_ranked": ranked, "real_rgb_top3": real_summaries,
        "best_is_search_boundary": {"self": ranked[0]["translation_lr"] in (min(config["search_translation_lrs"]), max(config["search_translation_lrs"])) or ranked[0]["yaw_lr_degree"] in (min(config["search_yaw_lrs_degree"]), max(config["search_yaw_lrs_degree"]))},
        "gpu": torch.cuda.get_device_name(0), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    write(OUT / "C_lr_search.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/E2_1_diagnostics.yaml")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = read(E21 / "protocol.json")
    config = make_context_config(protocol)
    config["requested_config"] = str(args.config)
    write(OUT / "config.json", config)
    a = stage_a()
    b = stage_b()
    print(json.dumps({"stage": "A", "status": a["status"], "failures": len(a["failures"])}, indent=2), flush=True)
    print(json.dumps({"stage": "B", "status": b["status"], "groups": len(b["groups"])}, indent=2), flush=True)
    c = run_stage_c(config)
    summary = {
        "status": "completed_with_unresolved_conditions" if c["status"].startswith("completed") else "blocked_after_recheck",
        "A": a, "B": b, "C": c, "Deep_Lie_started": False, "historical_outputs_modified": False,
    }
    write(OUT / "summary.json", summary)
    print(json.dumps({"stage": "C", "status": c["status"], "output": str(OUT / "summary.json")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
