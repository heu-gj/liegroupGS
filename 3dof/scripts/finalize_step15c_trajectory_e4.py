#!/usr/bin/env python3
"""Rebuild Step15C aggregate artifacts from completed run directories."""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts.run_step15c_trajectory_e4 import aggregate, edge_sampling_counts, read_json, write
from src.data.deep_lie_pretrain_a import sha256

ROOT = Path(__file__).resolve().parents[1]


def main(args):
    config = read_json(ROOT / args.config)
    output = ROOT / config["output_dir"]
    selection = read_json(output / "validation_selection.json")
    selected = float(selection["selected_lambda_lie"])
    graph = read_json(output / "trajectory_graph.json")
    runs = []
    pattern = re.compile(r"noise(\d+)_seed(\d+)_lambda(.+)$")
    for path in sorted((output / "final_runs").iterdir()):
        if not path.is_dir():
            continue
        match = pattern.fullmatch(path.name)
        if not match:
            continue
        noise_index, seed = int(match.group(1)), int(match.group(2))
        if float(match.group(3)) != selected:
            continue
        summary = read_json(path / "summary.json")
        evaluation = read_json(path / "evaluation.json")
        trajectory_path = path / "trajectory_summary.json"
        if trajectory_path.exists():
            trajectory = read_json(trajectory_path)
            edge_sampling = trajectory["edge_sampling"]
        else:
            edge_sampling = edge_sampling_counts(seed, graph["edges"],
                                                 int(config["iterations"]))
        noise = config["noise_conditions"][noise_index]
        runs.append({
            "seed": seed,
            "noise": noise,
            "pose": evaluation["selected_pose"],
            "val": evaluation["val_GT_camera"]["mean"],
            "test": evaluation["test_GT_camera"]["mean"],
            "initial_pose": summary["initial_pose"],
            "seconds": summary["seconds"],
            "peak_allocated_bytes": summary["peak_allocated_bytes"],
            "selected_step": evaluation["selected_step"],
            "edge_sampling": edge_sampling,
            "run_dir": str(path),
        })
    expected = len(config["noise_conditions"]) * len(config["seeds"])
    if len(runs) != expected:
        raise RuntimeError(f"Expected {expected} final runs, found {len(runs)}")

    groups = []
    for noise in config["noise_conditions"]:
        subset = [r for r in runs if r["noise"] == noise]
        group = {"noise": noise, "method": "E4_trajectory", "n_seeds": len(subset), "aggregate": {}}
        for field in ("pose", "val", "test", "initial_pose", "seconds", "peak_allocated_bytes"):
            if isinstance(subset[0][field], dict):
                keys = subset[0][field].keys()
                group["aggregate"][field] = {
                    k: aggregate([{k: r[field][k]} for r in subset], k) for k in keys
                }
            else:
                group["aggregate"][field] = aggregate(
                    [{"value": r[field]} for r in subset], "value"
                )
        groups.append(group)

    summary = {
        "status": "completed",
        "selected_lambda_lie": selected,
        "groups": groups,
        "runs": runs,
        "test_used_for_selection": False,
        "protocol": config["protocol"],
        "graph": graph,
        "limitations": [
            "46 strict-trajectory train nodes are isolated and receive no motion edge loss.",
            "This is noisy-GT initialization pose optimization, not pose-free inference.",
            "Test renders use fixed GT cameras as an oracle-camera diagnostic.",
        ],
    }
    write(output / "summary.json", summary)

    rows = []
    for label, path in (("E0", ROOT / "outputs/E0_GT_POSE/metrics.json"),
                        ("E1", ROOT / "outputs/E1_FIXED_NOISY/metrics.json")):
        if path.exists():
            data = read_json(path)
            rows.append({"method": label, "source": str(path), "PSNR": data.get("PSNR"),
                         "SSIM": data.get("SSIM"), "LPIPS": data.get("LPIPS")})
    final_eval = ROOT / "outputs/LiePoseGS/step13/final_evaluation/summary.json"
    if final_eval.exists():
        data = read_json(final_eval)
        for method in ("E2", "E3"):
            for noise in config["noise_conditions"]:
                group = next(x for x in data["groups"]
                             if x["method"] == method and x["noise"] == noise)
                rows.append({"method": method, "noise_translation": noise["translation"],
                             "noise_yaw": noise["yaw"],
                             "translation_rmse": group["aggregate"]["pose"]["translation_rmse"]["mean"],
                             "yaw_rmse_degree": group["aggregate"]["pose"]["yaw_rmse_degree"]["mean"],
                             "PSNR": group["aggregate"]["test"]["PSNR"]["mean"],
                             "SSIM": group["aggregate"]["test"]["SSIM"]["mean"],
                             "LPIPS": group["aggregate"]["test"]["LPIPS"]["mean"]})
    for group in groups:
        rows.append({"method": "E4_trajectory", "noise_translation": group["noise"]["translation"],
                     "noise_yaw": group["noise"]["yaw"],
                     "translation_rmse": group["aggregate"]["pose"]["translation_rmse"]["mean"],
                     "yaw_rmse_degree": group["aggregate"]["pose"]["yaw_rmse_degree"]["mean"],
                     "PSNR": group["aggregate"]["test"]["PSNR"]["mean"],
                     "SSIM": group["aggregate"]["test"]["SSIM"]["mean"],
                     "LPIPS": group["aggregate"]["test"]["LPIPS"]["mean"]})
    if rows:
        fields = sorted({key for row in rows for key in row})
        with (ROOT / "results/main_pilot_table_trajectory_v1.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    report = ROOT / "results/E4_LIEPOSE_GS_trajectory_v1.md"
    report.write_text(
        "# E4 LiePose-GS trajectory v1\n\n"
        f"- Strict trajectory edges: {len(graph['edges'])}\n"
        f"- Covered nodes: {graph['covered_nodes']}/{graph['train_nodes']}\n"
        f"- Selected lambda_lie: {selected}\n"
        "- Selection: validation only; test used for final reporting only\n"
        "- Motion interface: T_ij local translation rotated back to world X-Z before A-adapt M_loc\n"
        "- Protocol: noisy-GT initialization pose optimization, not pose-free\n"
        "- Test rendering: fixed GT-camera oracle diagnostic, not GT-free inference\n\n"
        "See `outputs/E4_LIEPOSE_GS/trajectory_v1/summary.json` for complete metrics and checkpoints.\n"
    )
    write(output / "provenance.json", {
        "core_output": str(ROOT / config["core_output"]),
        "legacy_modified": False,
        "manifest_sha256": sha256(ROOT / config["manifest"]),
        "selected_lambda_lie": selected,
        "test_used_for_selection": False,
        "reconstructed_from_completed_runs": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(json.dumps({"status": "completed", "selected_lambda_lie": selected,
                      "final_runs": len(runs), "groups": groups}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step15c_trajectory_e4.json")
    main(parser.parse_args())
