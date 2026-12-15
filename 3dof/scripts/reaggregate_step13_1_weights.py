#!/usr/bin/env python3
"""Reaggregate Step 13.1 motion weights using best validation checkpoints."""

import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "outputs/LiePoseGS/step13/core_v1"
OUT = ROOT / "outputs/LiePoseGS/step13/diagnosis_v1/weight_validation"


def stats(rows, key):
    values = [float(r[key]) for r in rows]
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def best_rows(noise_index, lam):
    rows = []
    for seed in (0, 1, 2):
        if lam in (0.0, 1.0):
            method = "E3" if lam == 0.0 else "E4"
            path = CORE / "experiments" / f"noise{noise_index}_seed{seed}_{method}"
        else:
            path = OUT / f"noise{noise_index}_seed{seed}_lambda{lam:g}"
        summary = json.loads((path / "summary.json").read_text())
        best = json.loads((path / "best_val_metrics.json").read_text())["mean"]
        rows.append({"seed": seed, "val": best, "pose_final": summary["final_pose"], "seconds": summary["seconds"],
                     "best_val_render_loss": summary["best_val_render_loss"],
                     "best_checkpoint": str(path / "best_val.pt")})
    return rows


def main():
    config = json.loads((CORE / "config.json").read_text())
    result = {"status": "completed", "candidates": [0.0, 0.01, 0.1, 1.0, 10.0],
              "selection_metric": "mean best validation render_loss across three seeds",
              "test_used": False, "reused_core_v1": {"lambda0": "E3", "lambda1": "E4"}, "conditions": []}
    for noise_index, noise in enumerate(config["noise_conditions"]):
        candidates = []
        for lam in result["candidates"]:
            rows = best_rows(noise_index, lam)
            candidates.append({"noise": noise, "lambda_motion": lam,
                               "val": {key: stats([r["val"] for r in rows], key) for key in rows[0]["val"]},
                               "pose_final": {key: stats([r["pose_final"] for r in rows], key) for key in rows[0]["pose_final"]},
                               "seconds_mean": statistics.mean(r["seconds"] for r in rows),
                               "runs": rows})
        selected = min(candidates, key=lambda x: x["val"]["render_loss"]["mean"])
        result["conditions"].append({"noise": noise, "candidates": candidates, "selected_by_validation": selected["lambda_motion"]})
    (OUT / "weight_validation_best.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "selected": [(x["noise"], x["selected_by_validation"]) for x in result["conditions"]]}, indent=2))


if __name__ == "__main__":
    main()
