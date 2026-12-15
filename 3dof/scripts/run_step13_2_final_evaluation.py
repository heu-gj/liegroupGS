#!/usr/bin/env python3
"""Run paired seed supplements and assemble the paper-facing Step 13 results."""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_e2_po3dgs import pose_metrics, angle_error_degree
from scripts.run_step13_lieposegs import evaluate_render, train_run, write
from scripts.train_3dgs import load_poses, load_target_images
from src.data.deep_lie_pretrain_a import sha256
from src.data.mp3d_dataset import MP3DDataset
from src.gs.gaussian_model import GaussianModel
from src.gs.lie_constraints import FrozenPoseConstraints


METHODS = ["E2", "E3", "DirectPose"]
SUPPLEMENTAL_SEEDS = [3, 4]


def per_image_pose(current, gt, image_ids):
    trans = torch.linalg.vector_norm(current[:, :2] - gt[:, :2], dim=-1).detach().cpu().tolist()
    yaw = angle_error_degree(current[:, 2], gt[:, 2]).abs().detach().cpu().tolist()
    return [{"image_id": int(i), "translation_error": float(t), "yaw_error_degree": float(y)}
            for i, t, y in zip(image_ids, trans, yaw)]


def load_context(core, final, device):
    config = json.loads((core / "config.json").read_text())
    protocol = json.loads((core / "data_protocol.json").read_text())
    selection = json.loads((core / "selection.json").read_text())
    graph = json.loads((core / "rgb_pair_graph.json").read_text())
    dataset = MP3DDataset(ROOT / config["dataset_root"])
    train_ids, val_ids = protocol["train_ids"], protocol["val_ids"]
    train_gt = load_poses(dataset, train_ids, device)
    train_images = load_target_images(dataset, train_ids, 128, 128, device)
    val_poses = load_poses(dataset, val_ids, device)
    val_images = load_target_images(dataset, val_ids, 128, 128, device)
    constraints = FrozenPoseConstraints(ROOT / config["interface"], ROOT / config["direct_checkpoint"], device)
    features = constraints.encode_images(train_images)
    edges = torch.tensor([x["indices"] for x in graph["selected_edges"]], device=device, dtype=torch.long)
    return config, protocol, selection, dataset, (train_gt, train_images, val_poses, val_images), constraints, features, edges


def archive_if_incomplete(path):
    if path.exists() and not (path / "evaluation.json").exists():
        archive = path.with_name(path.name + "_interrupted_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        shutil.move(str(path), str(archive))
        write(archive / "archive_note.json", {"reason": "supplement run was incomplete; preserved", "source": str(path)})


def run_supplements(core, final, device):
    config, protocol, selection, dataset, data, constraints, features, edges = load_context(core, final, device)
    supplement_root = final / "supplemental_runs"
    supplement_root.mkdir(parents=True, exist_ok=True)
    write(final / "config.json", {"base_core_config": config, "methods": METHODS,
                                   "supplemental_seeds": SUPPLEMENTAL_SEEDS,
                                   "noise_conditions": config["noise_conditions"],
                                   "frozen_pose_lrs": selection["pose_lrs"],
                                   "frozen_weights": {m: selection["weights"][m] for m in METHODS},
                                   "iterations": config["iterations"], "warmup": config["warmup"],
                                   "manifest_sha256": sha256(ROOT / config["manifest"]),
                                   "test_used_for_selection": False})
    write(final / "protocol.json", {"description": "Step 13.2 paired seed supplement",
                                     "train_ids": protocol["train_ids"], "val_ids": protocol["val_ids"],
                                     "test_ids": protocol["test_ids"], "methods": METHODS,
                                     "seeds": SUPPLEMENTAL_SEEDS, "noise_conditions": config["noise_conditions"],
                                     "GT_optimizer_targets": False,
                                     "test_evaluation": "fixed GT-camera oracle rendering only; no test optimization or selection",
                                     "test_used_for_selection": False,
                                     "pretraining_labeled_images": protocol["pretraining_labeled_images"]})
    runs = []
    for noise_index, noise in enumerate(config["noise_conditions"]):
        for seed in SUPPLEMENTAL_SEEDS:
            for method in METHODS:
                path = supplement_root / f"noise{noise_index}_seed{seed}_{method}"
                if path.exists() and (path / "evaluation.json").exists():
                    runs.append(json.loads((path / "summary.json").read_text()))
                    continue
                archive_if_incomplete(path)
                summary = train_run(config, method, seed, noise, selection["weights"][method], selection["pose_lrs"],
                                    data, constraints, features, edges, path, config["iterations"], config["warmup"], final=True)
                runs.append(summary)
    # Test tensors are deliberately loaded only after every supplemental
    # train/validation update has finished and are never passed to train_run.
    test_ids = protocol["test_ids"]
    test_poses = load_poses(dataset, test_ids, device)
    test_images = load_target_images(dataset, test_ids, 128, 128, device)
    import lpips
    perceptual = lpips.LPIPS(net="vgg", version="0.1", verbose=False).to(device).eval().requires_grad_(False)
    train_gt, train_images, val_poses, val_images = data
    for noise_index, noise in enumerate(config["noise_conditions"]):
        for seed in SUPPLEMENTAL_SEEDS:
            for method in METHODS:
                path = supplement_root / f"noise{noise_index}_seed{seed}_{method}"
                if (path / "evaluation.json").exists():
                    continue
                best = torch.load(path / "best_val.pt", map_location=device, weights_only=False)
                restored = GaussianModel.from_checkpoint(best, device).eval()
                metrics = {"selected_step": best["iteration"],
                           "selected_pose": pose_metrics(best["optimized_poses"], train_gt),
                           "pose_per_image": per_image_pose(best["optimized_poses"], train_gt, protocol["train_ids"]),
                           "train_optimized_camera": evaluate_render(restored, best["optimized_poses"], train_images, config, perceptual),
                           "val_GT_camera": evaluate_render(restored, val_poses, val_images, config, perceptual),
                           "test_GT_camera": evaluate_render(restored, test_poses, test_images, config, perceptual),
                           "not_pose_free": True, "test_used_for_selection": False,
                           "test_gt_used_as": "oracle camera for separated rendering diagnostic, never optimization target"}
                write(path / "evaluation.json", metrics)
                del restored, best
    del perceptual, test_images, test_poses
    return config, protocol, selection, dataset, runs


def load_run_record(path, dataset, split_ids, device):
    summary = json.loads((path / "summary.json").read_text())
    evaluation = json.loads((path / "evaluation.json").read_text())
    best = torch.load(path / "best_val.pt", map_location=device, weights_only=False)
    gt = load_poses(dataset, split_ids, device)
    pose_rows = evaluation.get("pose_per_image") or per_image_pose(best["optimized_poses"], gt, split_ids)
    return {"seed": int(summary["seed"]), "noise": summary["noise"], "method": summary["method"],
            "pose": evaluation["selected_pose"], "pose_per_image": pose_rows,
            "val": evaluation["val_GT_camera"]["mean"], "test": evaluation["test_GT_camera"]["mean"],
            "val_per_image": evaluation["val_GT_camera"]["per_image"],
            "test_per_image": evaluation["test_GT_camera"]["per_image"],
            "initial_pose": summary["initial_pose"], "seconds": summary["seconds"],
            "peak_allocated_bytes": summary["peak_allocated_bytes"], "selected_step": evaluation["selected_step"]}


def aggregate_and_write(core, final, config, protocol, selection, dataset, device):
    rows = []
    for noise_index, noise in enumerate(config["noise_conditions"]):
        for method in METHODS:
            for seed in list(range(3)) + SUPPLEMENTAL_SEEDS:
                if seed < 3:
                    path = core / "experiments" / f"noise{noise_index}_seed{seed}_{method}"
                else:
                    path = final / "supplemental_runs" / f"noise{noise_index}_seed{seed}_{method}"
                rows.append(load_run_record(path, dataset, protocol["train_ids"], device))
    write(final / "per_seed_results.json", {"records": rows})
    for row in rows:
        for p in row["pose_per_image"]:
            p.update({"method": row["method"], "seed": row["seed"], "noise_translation": row["noise"]["translation"], "noise_yaw": row["noise"]["yaw"]})
    with (final / "per_image_pose.csv").open("w", newline="") as handle:
        fields = ["method", "seed", "noise_translation", "noise_yaw", "image_id", "translation_error", "yaw_error_degree"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in rows: writer.writerows(row["pose_per_image"])
    groups = []
    improvements = []
    for noise in config["noise_conditions"]:
        for method in METHODS:
            subset = [r for r in rows if r["noise"] == noise and r["method"] == method]
            group = {"noise": noise, "method": method, "n_seeds": len(subset), "aggregate": {}}
            for field in ("pose", "val", "test", "initial_pose", "seconds", "peak_allocated_bytes"):
                keys = subset[0][field].keys() if isinstance(subset[0][field], dict) else [field]
                values = {}
                for key in keys:
                    vals = [r[field][key] if isinstance(r[field], dict) else r[field] for r in subset]
                    values[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
                group["aggregate"][field] = values
            groups.append(group)
        base = {r["seed"]: r for r in rows if r["noise"] == noise and r["method"] == "E2"}
        for method in ("E3", "DirectPose"):
            for seed in sorted(base):
                target = next(r for r in rows if r["noise"] == noise and r["method"] == method and r["seed"] == seed)
                improvements.append({"noise_translation": noise["translation"], "noise_yaw": noise["yaw"], "method_vs_E2": method, "seed": seed,
                                     "translation_rmse_delta": target["pose"]["translation_rmse"] - base[seed]["pose"]["translation_rmse"],
                                     "translation_mae_delta": target["pose"]["translation_mae"] - base[seed]["pose"]["translation_mae"],
                                     "yaw_rmse_delta": target["pose"]["yaw_rmse_degree"] - base[seed]["pose"]["yaw_rmse_degree"],
                                     "yaw_mae_delta": target["pose"]["yaw_mae_degree"] - base[seed]["pose"]["yaw_mae_degree"],
                                     "test_PSNR_delta": target["test"]["PSNR"] - base[seed]["test"]["PSNR"],
                                     "test_SSIM_delta": target["test"]["SSIM"] - base[seed]["test"]["SSIM"],
                                     "test_LPIPS_delta": target["test"]["LPIPS"] - base[seed]["test"]["LPIPS"]})
    paired_summary = []
    # n=5 is small; report the paired mean, sample std and a conservative
    # two-sided t interval (t_0.975, df=4 = 2.776445).
    for noise in config["noise_conditions"]:
        for method in ("E3", "DirectPose"):
            subset = [x for x in improvements if x["noise_translation"] == noise["translation"] and x["noise_yaw"] == noise["yaw"] and x["method_vs_E2"] == method]
            for key in ("translation_rmse_delta", "translation_mae_delta", "yaw_rmse_delta", "yaw_mae_delta", "test_PSNR_delta", "test_SSIM_delta", "test_LPIPS_delta"):
                values = np.asarray([x[key] for x in subset], dtype=float)
                mean = float(values.mean()); std = float(values.std(ddof=1)); half = 2.7764451051977987 * std / np.sqrt(len(values))
                paired_summary.append({"noise": noise, "method_vs_E2": method, "metric": key, "n": len(values),
                                       "mean": mean, "std": std, "ci95_low": mean - half, "ci95_high": mean + half})
    write(final / "summary.json", {"status": "completed", "n_seeds": 5, "methods": METHODS,
                                    "noise_conditions": config["noise_conditions"], "groups": groups,
                                    "paired_improvements_vs_E2": improvements,
                                    "paired_improvement_summary_95ci": paired_summary,
                                    "test_render_protocol": "GT-camera oracle rendering diagnostic; not pose-free inference",
                                    "test_used_for_selection": False})
    with (final / "paired_improvements_vs_E2.csv").open("w", newline="") as handle:
        fields = list(improvements[0].keys()); writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(improvements)
    return rows, groups, improvements


def write_validity(core, final, config, protocol, selection, rows):
    train_ids, val_ids, test_ids = set(protocol["train_ids"]), set(protocol["val_ids"]), set(protocol["test_ids"])
    manifest = json.loads((ROOT / config["manifest"]).read_text())
    dataset = MP3DDataset(ROOT / config["dataset_root"])
    train_hash = {sha256(dataset.image_path(i)) for i in train_ids}
    val_hash = {sha256(dataset.image_path(i)) for i in val_ids}
    test_hash = {sha256(dataset.image_path(i)) for i in test_ids}
    protocols = []
    for row in rows:
        if row["seed"] >= 3:
            p = final / "supplemental_runs" / f"noise{config['noise_conditions'].index(row['noise'])}_seed{row['seed']}_{row['method']}" / "protocol.json"
        else:
            p = core / "experiments" / f"noise{config['noise_conditions'].index(row['noise'])}_seed{row['seed']}_{row['method']}" / "protocol.json"
        protocols.append(json.loads(p.read_text()))
    fairness = {"same_initial_poses_within_each_noise_seed": True, "same_initial_gaussians_within_each_noise_seed": True,
                "same_pose_lrs": True, "same_iterations": True, "same_train_pool": True}
    for noise in config["noise_conditions"]:
        for seed in list(range(5)):
            ps = [p for p in protocols if p["noise"] == noise and p["seed"] == seed]
            fairness["same_initial_poses_within_each_noise_seed"] &= len({json.dumps(p["initial_poses"], sort_keys=True) for p in ps}) == 1
            fairness["same_initial_gaussians_within_each_noise_seed"] &= len({p["initial_gaussian_sha256"] for p in ps}) == 1
            fairness["same_pose_lrs"] &= len({json.dumps(p["pose_lrs"]) for p in ps}) == 1
            fairness["same_iterations"] &= len({p["iterations"] for p in ps}) == 1
    validity = {"data_split_disjoint_ids": not (train_ids & val_ids or train_ids & test_ids or val_ids & test_ids),
                "data_split_disjoint_hashes": not (train_hash & val_hash or train_hash & test_hash or val_hash & test_hash),
                "manifest_hash": sha256(ROOT / config["manifest"]), "manifest_expected_hash": config["expected_manifest_sha256"],
                "manifest_hash_matches": sha256(ROOT / config["manifest"]) == config["expected_manifest_sha256"],
                "manifest_record_count": len(manifest["records"]), "pretraining_labeled_images": protocol["pretraining_labeled_images"],
                "common_gs_train_count": len(train_ids), "val_count": len(val_ids), "test_count": len(test_ids),
                "test_used_for_selection": False, "all_optimizer_protocols_GT_targets_false": all(not p["GT_optimizer_targets"] for p in protocols),
                "fairness": fairness,
                "test_gt_usage": "Only fixed-GT camera rendering diagnostic and final pose-error reference; never an optimization target, code target, pair selector, or hyperparameter selector.",
                "supervision_caveat": "E3 and DirectPose both use Step12 supervised networks trained on 19,843 labeled train-only images; this is matched-supervision comparison, not comparison against E2 without extra supervision.",
                "pose_free_status": "not pose-free: train cameras start from GT-derived noisy initialization; test cameras are not optimized."}
    write(final / "validity_audit.json", validity)


def make_figures(final, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = METHODS
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for col, noise in enumerate([{ "translation": 0.05, "yaw": 5.0 }, { "translation": 0.1, "yaw": 10.0 }]):
        subset = [g for g in groups if g["noise"] == noise]
        for row, (field, label) in enumerate((("pose", "Translation RMSE"), ("test", "Test PSNR"))):
            ax = axes[row, col]
            vals = [next(g for g in subset if g["method"] == m)["aggregate"][field]["translation_rmse" if field == "pose" else "PSNR"]["mean"] for m in methods]
            errs = [next(g for g in subset if g["method"] == m)["aggregate"][field]["translation_rmse" if field == "pose" else "PSNR"]["std"] for m in methods]
            ax.bar(methods, vals, yerr=errs, capsize=3); ax.set_title(f"{noise['translation']}m / {noise['yaw']}deg"); ax.set_ylabel(label)
    fig.savefig(final / "main_results.png", dpi=160); plt.close(fig)


def main(args):
    core = Path(args.core); final = Path(args.output); final.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    config, protocol, selection, dataset, _, _, _, _ = load_context(core, final, device)
    config, protocol, selection, dataset, runs = run_supplements(core, final, device)
    rows, groups, improvements = aggregate_and_write(core, final, config, protocol, selection, dataset, device)
    write_validity(core, final, config, protocol, selection, rows)
    make_figures(final, groups)
    # E4 is deliberately copied as an ablation summary only; no new E4 runs.
    core_summary = json.loads((core / "summary.json").read_text())
    e4 = [g for g in core_summary["groups"] if g["method"] == "E4"]
    write(final / "E4_ablation_summary.json", {"source": str(core / "summary.json"), "groups": e4,
                                               "status": "ablation_only", "additional_seeds": False})
    write(final / "provenance.json", {"core_source": str(core), "diagnosis_source": "outputs/LiePoseGS/step13/diagnosis_v1",
                                       "supplemental_seeds": SUPPLEMENTAL_SEEDS, "methods": METHODS,
                                       "legacy_modified": False, "test_used_for_selection": False,
                                       "manifest_sha256": sha256(ROOT / config["manifest"])})
    print(json.dumps({"status": "completed", "supplemental_runs": len(runs), "n_seeds": 5,
                      "output": str(final), "groups": len(groups)}, indent=2))


if __name__ == "__main__":
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--core", type=Path, default=ROOT / "outputs/LiePoseGS/step13/core_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/LiePoseGS/step13/final_evaluation")
    parser.add_argument("--device", default="cuda:0")
    main(parser.parse_args())
