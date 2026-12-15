#!/usr/bin/env python3
"""Finite validation-only sweep for the E4 motion-loss weight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_step13_lieposegs import train_run, write
from scripts.train_3dgs import load_poses, load_target_images
from src.data.deep_lie_pretrain_a import sha256
from src.data.mp3d_dataset import MP3DDataset
from src.gs.lie_constraints import FrozenPoseConstraints


def main(args):
    device = torch.device(args.device)
    core = Path(args.core)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((core / "config.json").read_text())
    protocol = json.loads((core / "data_protocol.json").read_text())
    graph = json.loads((core / "rgb_pair_graph.json").read_text())
    selection = json.loads((core / "selection.json").read_text())
    if sha256(ROOT / config["manifest"]) != config["expected_manifest_sha256"]:
        raise ValueError("Manifest hash changed")
    if protocol["test_used_for_tuning"]:
        raise ValueError("Existing protocol reports test usage")
    dataset = MP3DDataset(ROOT / config["dataset_root"])
    train_ids, val_ids = protocol["train_ids"], protocol["val_ids"]
    train_gt = load_poses(dataset, train_ids, device)
    train_images = load_target_images(dataset, train_ids, config["width"], config["height"], device)
    val_poses = load_poses(dataset, val_ids, device)
    val_images = load_target_images(dataset, val_ids, config["width"], config["height"], device)
    constraints = FrozenPoseConstraints(ROOT / config["interface"], ROOT / config["direct_checkpoint"], device)
    features = constraints.encode_images(train_images)
    edges = torch.tensor([e["indices"] for e in graph["selected_edges"]], device=device, dtype=torch.long)
    rates = selection["pose_lrs"]
    lambdas = [0.01, 0.1, 10.0]
    run_config = dict(config)
    run_config["output_dir"] = str(out)
    write(out / "config.json", {"base_config": config, "motion_weight_candidates": lambdas,
                                "fixed_code_weight": 100.0, "fixed_pose_lrs": rates,
                                "iterations": config["iterations"], "validation_only_selection": True,
                                "manifest_sha256": sha256(ROOT / config["manifest"])})
    write(out / "protocol.json", {"train_ids": train_ids, "val_ids": val_ids, "test_used": False,
                                   "same_initialization_protocol": True, "method": "E4",
                                   "weights": "code=100, motion in {0.01,0.1,10}, direct=0",
                                   "noise_conditions": config["noise_conditions"], "seeds": config["seeds"],
                                   "edges": len(edges), "edge_selection_GT_used": False,
                                   "note": "lambda=0 and lambda=1 are reused from core_v1; only new lambdas are trained here."})
    summaries = []
    for noise_index, noise in enumerate(config["noise_conditions"]):
        for seed in config["seeds"]:
            for value in lambdas:
                run_dir = out / f"noise{noise_index}_seed{seed}_lambda{value:g}"
                if run_dir.exists():
                    raise FileExistsError(f"Refusing to overwrite {run_dir}")
                summary = train_run(config, "E4", seed, noise,
                                    {"code": 100.0, "motion": value, "direct": 0.0},
                                    rates, (train_gt, train_images, val_poses, val_images),
                                    constraints, features, edges, run_dir,
                                    config["iterations"], config["warmup"], final=True)
                summaries.append(summary)
                write(out / "progress.json", {"completed": len(summaries), "required": len(config["noise_conditions"]) * len(config["seeds"]) * len(lambdas)})
    aggregate = []
    for noise in config["noise_conditions"]:
        for value in lambdas:
            rows = [x for x in summaries if x["noise"] == noise and x["weights"]["motion"] == value]
            aggregate.append({"noise": noise, "lambda_motion": value,
                              "val": {k: {"mean": float(sum(r["final_val"][k] for r in rows) / len(rows)),
                                           "std": float(torch.tensor([r["final_val"][k] for r in rows]).std(unbiased=True))}
                                       for k in rows[0]["final_val"]},
                              "pose": {k: {"mean": float(sum(r["final_pose"][k] for r in rows) / len(rows)),
                                            "std": float(torch.tensor([r["final_pose"][k] for r in rows]).std(unbiased=True))}
                                       for k in rows[0]["final_pose"]},
                              "seconds_mean": float(sum(r["seconds"] for r in rows) / len(rows))})
    selected = {}
    for noise in config["noise_conditions"]:
        rows = [x for x in aggregate if x["noise"] == noise]
        selected[str(noise)] = min(rows, key=lambda x: x["val"]["render_loss"]["mean"])
    result = {"status": "completed", "candidates": [0.0, 0.01, 0.1, 1.0, 10.0],
              "reused_core_v1": {"lambda0": "E3", "lambda1": "E4"},
              "new_runs": len(summaries), "aggregate_new": aggregate,
              "validation_selected_new": selected, "test_used": False}
    write(out / "weight_validation.json", result)
    print(json.dumps({"status": result["status"], "new_runs": len(summaries), "selected": selected}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--core", type=Path, default=ROOT / "outputs/LiePoseGS/step13/core_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/LiePoseGS/step13/diagnosis_v1/weight_validation")
    parser.add_argument("--device", default="cuda:0")
    main(parser.parse_args())
