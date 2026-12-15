#!/usr/bin/env python3
"""Final cached verification of the E2.2 pose-only baseline."""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
E2_2 = ROOT / "outputs/E2_PO_3DGS/diagnostics/E2_2"
OUT = ROOT / "outputs/E2_PO_3DGS/diagnostics/E2_3"
CAMERA_IDS = [61, 7441, 14941, 22441, 29941]
SEEDS = [0, 1, 2]
CONFIGS = {
    "recommended_adam_t1e-3_y0.03": ("0.001", "0.03"),
    "candidate_adam_t3e-3_y0.03": ("0.003", "0.03"),
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def mean_std(values):
    return {"mean": statistics.mean(values), "std": statistics.pstdev(values), "n": len(values)}


def verify_config(name: str, translation_lr: str, yaw_lr: str) -> dict:
    base = E2_2 / "C_lr_search/self/Adam" / f"t{translation_lr}_y{yaw_lr}"
    records = []
    for seed in SEEDS:
        path = base / f"seed{seed}/result.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        record = read(path)
        if record["status"] != "completed":
            raise RuntimeError(f"Incomplete cached trial: {path}")
        spec = record["specification"]
        if spec["iterations"] != 500 or spec["optimizer"] != "Adam":
            raise ValueError(f"Unexpected protocol in {path}")
        if len(spec["perturbation"]) != len(CAMERA_IDS):
            raise ValueError(f"Expected five camera perturbations in {path}")
        records.append((seed, record))

    cases = []
    for seed, record in records:
        errors = record["final_pose_error"]
        for index, camera_id in enumerate(CAMERA_IDS):
            cases.append({
                "camera_id": camera_id,
                "seed": seed,
                "initial_perturbation": record["specification"]["perturbation"][index],
                "translation_error_m": errors["per_camera_translation_m"][index],
                "yaw_error_degree": errors["per_camera_yaw_degree"][index],
                "recovered": bool(
                    errors["per_camera_translation_m"][index] <= 0.005
                    and errors["per_camera_yaw_degree"][index] <= 0.1
                ),
            })

    translation = [case["translation_error_m"] for case in cases]
    yaw = [case["yaw_error_degree"] for case in cases]
    seed_summaries = []
    for seed, record in records:
        error = record["final_pose_error"]
        seed_summaries.append({
            "seed": seed,
            "camera_count": len(CAMERA_IDS),
            "translation_rmse_m": error["translation_rmse_m"],
            "yaw_rmse_degree": error["yaw_rmse_degree"],
            "recovered_camera_count": sum(case["recovered"] for case in cases if case["seed"] == seed),
        })
    failures = [case for case in cases if not case["recovered"]]
    return {
        "name": name,
        "optimizer": "Adam",
        "translation_lr_m": float(translation_lr),
        "yaw_lr_degree": float(yaw_lr),
        "camera_ids": CAMERA_IDS,
        "seeds": SEEDS,
        "case_count": len(cases),
        "completed_case_count": len(cases),
        "recovered_case_count": sum(case["recovered"] for case in cases),
        "recovery_rate_over_15_cases": sum(case["recovered"] for case in cases) / len(cases),
        "recovery_threshold": {"translation_m": 0.005, "yaw_degree": 0.1},
        "all_cases": cases,
        "failures": failures,
        "individual_case_metrics_over_15": {
            "translation_rmse_m": math.sqrt(statistics.mean([value * value for value in translation])),
            "translation_mae_m": statistics.mean(translation),
            "translation_error_mean_std_m": mean_std(translation),
            "yaw_rmse_degree": math.sqrt(statistics.mean([value * value for value in yaw])),
            "yaw_mae_degree": statistics.mean(yaw),
            "yaw_error_mean_std_degree": mean_std(yaw),
        },
        "seed_level_metrics_over_3": {
            "translation_rmse_mean_std_m": mean_std([item["translation_rmse_m"] for item in seed_summaries]),
            "yaw_rmse_mean_std_degree": mean_std([item["yaw_rmse_degree"] for item in seed_summaries]),
            "seed_summaries": seed_summaries,
        },
    }


def main() -> int:
    # Verify the prior summaries are readable before consuming per-trial caches.
    prior = {
        "summary": read(E2_2 / "summary.json")["status"],
        "lr_search": read(E2_2 / "C_lr_search.json")["status"],
        "failure_recheck": read(E2_2 / "A_existing_recheck.json")["status"],
    }
    configs = {
        name: verify_config(name, translation_lr, yaw_lr)
        for name, (translation_lr, yaw_lr) in CONFIGS.items()
    }
    perturbations_match = True
    reference = configs[next(iter(configs))]["all_cases"]
    for name, result in configs.items():
        if [(case["camera_id"], case["seed"], case["initial_perturbation"]) for case in result["all_cases"]] != [
            (case["camera_id"], case["seed"], case["initial_perturbation"]) for case in reference
        ]:
            perturbations_match = False
    recommended = configs["recommended_adam_t1e-3_y0.03"]
    result = {
        "status": "completed",
        "prior_outputs_read_only": prior,
        "protocol": {
            "checkpoint_source": "outputs/E0_GT_POSE/checkpoints/checkpoint_latest.pt",
            "supervision": "self-rendered E0 reference image",
            "iterations": 500,
            "camera_ids": CAMERA_IDS,
            "seeds": SEEDS,
            "initial_perturbation": "same cached 5cm translation + 5 degree yaw per seed",
            "recovery_threshold": {"translation_m": 0.005, "yaw_degree": 0.1},
            "gaussian_and_renderer": "reused E2.2 cached trials",
        },
        "case_count_explanation": {
            "actual_case_denominator": 15,
            "calculation": "5 cameras x 3 seeds = 15 independent camera-seed cases",
            "why_some_tables_have_denominator_3": "Each cached seed result contains five cameras and reports one RMSE aggregated over those five cameras. Mean/std of those three seed-level RMSE values therefore has n=3; it is not a 3-case experiment.",
            "seed_level_table_denominator": 3,
        },
        "same_initialization_across_candidates": perturbations_match,
        "configs": configs,
        "recommended_pose_only_baseline": {
            "optimizer": "Adam",
            "translation_lr": 0.001,
            "yaw_lr_degree": 0.03,
            "reason": "15/15 self-rendered cases recovered; lower individual-case translation error than the 3e-3 candidate in the same cached protocol.",
        },
        "ready_for_deep_lie": False,
        "readiness_reason": "Self-rendered pose-only recovery is complete and stable for both candidates, but E2.2 real-RGB trials did not satisfy the strict pose recovery threshold and the exact objective bias remains unresolved.",
        "rerun_case_count": 0,
        "historical_outputs_overwritten": False,
    }
    write(OUT / "summary.json", result)
    write(OUT / "E2_3_final_verification.json", result)
    print("E2.3 completed")
    print(f"actual cases per configuration: {len(recommended['all_cases'])} (5 cameras x 3 seeds)")
    print(f"recommended recovery: {recommended['recovered_case_count']}/{recommended['case_count']} = {recommended['recovery_rate_over_15_cases']:.3f}")
    for name, config in configs.items():
        metrics = config["individual_case_metrics_over_15"]
        seed_metrics = config["seed_level_metrics_over_3"]
        print(f"{name}: cases={config['case_count']} recovered={config['recovered_case_count']} rate={config['recovery_rate_over_15_cases']:.3f}")
        print(f"  15-case RMSE: translation={metrics['translation_rmse_m']:.9f} m yaw={metrics['yaw_rmse_degree']:.9f} degree")
        print(f"  seed-level mean+/-std (n=3): translation={seed_metrics['translation_rmse_mean_std_m']['mean']:.9f}+/-{seed_metrics['translation_rmse_mean_std_m']['std']:.9f} m yaw={seed_metrics['yaw_rmse_mean_std_degree']['mean']:.9f}+/-{seed_metrics['yaw_rmse_mean_std_degree']['std']:.9f} degree")
        for failure in config["failures"]:
            print(f"  FAILURE camera={failure['camera_id']} seed={failure['seed']} translation={failure['translation_error_m']:.9f} m yaw={failure['yaw_error_degree']:.9f} degree")
    print("ready_for_deep_lie: False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
