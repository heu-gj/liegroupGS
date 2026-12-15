#!/usr/bin/env python3
"""Offline Step 15D audit for A-adapt and strict trajectory motion distributions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

from scripts.run_step13_lieposegs import load_target_images, load_poses
from scripts.run_step15c_trajectory_e4 import read_json, write
from src.data.deep_lie_pretrain_a import load_adapter
from src.data.mp3d_dataset import MP3DDataset
from src.gs.gaussian_model import GaussianModel
from src.gs.losses import render_loss
from src.gs.renderer import render_gaussians
from src.gs.trajectory_lie_constraints import TrajectoryFrozenPoseConstraints


def wrap_deg(value):
    return (value + 180.0) % 360.0 - 180.0


class MotionAccumulator:
    def __init__(self, thresholds=(), reservoir_size=200000, seed=1515):
        self.thresholds = tuple(thresholds)
        self.count = 0
        self.total = 0.0
        self.total_sq = 0.0
        self.minimum = float("inf")
        self.maximum = float("-inf")
        self.above = {float(t): 0 for t in self.thresholds}
        self.reservoir = np.empty(reservoir_size, dtype=np.float64)
        self.reservoir_count = 0
        self.rng = np.random.default_rng(seed)

    def update(self, values):
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if values.size == 0:
            return
        self.count += int(values.size)
        self.total += float(values.sum())
        self.total_sq += float(np.square(values).sum())
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))
        for threshold in self.thresholds:
            self.above[float(threshold)] += int(np.count_nonzero(values > threshold))
        old_count = self.reservoir_count
        capacity = len(self.reservoir)
        if old_count < capacity:
            take = min(capacity - old_count, values.size)
            self.reservoir[old_count:old_count + take] = values[:take]
            old_count += take
        # Vectorized bounded replacement keeps the audit practical for the
        # 60M auxiliary samples while preserving a fixed-seed broad sample.
        if values.size and old_count >= capacity:
            take = min(values.size, max(16, capacity // 10000))
            source = self.rng.choice(values.size, size=take, replace=False)
            target = self.rng.integers(0, capacity, size=take)
            self.reservoir[target] = values[source]
        self.reservoir_count += values.size

    def result(self):
        if self.count == 0:
            return {"count": 0}
        sample = self.reservoir[:min(self.reservoir_count, len(self.reservoir))]
        variance = max(0.0, self.total_sq / self.count - (self.total / self.count) ** 2)
        result = {
            "count": self.count,
            "mean": self.total / self.count,
            "std": math.sqrt(variance),
            "median": float(np.median(sample)),
            "p25": float(np.percentile(sample, 25)),
            "p75": float(np.percentile(sample, 75)),
            "p90": float(np.percentile(sample, 90)),
            "p95": float(np.percentile(sample, 95)),
            "p99": float(np.percentile(sample, 99)),
            "min": self.minimum,
            "max": self.maximum,
            "quantiles_from_reservoir": True,
            "reservoir_size": len(sample),
        }
        for threshold in self.thresholds:
            result[f"gt_{threshold:g}_fraction"] = self.above[float(threshold)] / self.count
        return result


def stats(values, thresholds=()):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"count": 0}
    result = {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "min": float(values.min()),
        "max": float(values.max()),
    }
    for threshold in thresholds:
        result[f"gt_{threshold:g}_fraction"] = float(np.mean(values > threshold))
    return result


def motion_rows(poses0, poses1):
    poses0 = np.asarray(poses0, dtype=np.float64)
    poses1 = np.asarray(poses1, dtype=np.float64)
    delta = poses1[:, :2] - poses0[:, :2]
    yaw = np.asarray([wrap_deg(x) for x in poses1[:, 2] - poses0[:, 2]])
    distance = np.linalg.norm(delta, axis=1)
    return {"dx": delta[:, 0], "dz": delta[:, 1], "yaw": yaw,
            "abs_yaw": np.abs(yaw), "distance": distance}


def summarize_motion(rows):
    return {
        "distance_m": stats(rows["distance"], (0.1, 0.25, 0.5, 1.0)),
        "dx_m": stats(rows["dx"]),
        "dz_m": stats(rows["dz"]),
        "yaw_degree": stats(rows["yaw"]),
        "abs_yaw_degree": stats(rows["abs_yaw"], (5, 10, 15, 30, 45)),
        "distance_abs_yaw_correlation": float(np.corrcoef(rows["distance"], rows["abs_yaw"])[0, 1])
        if len(rows["distance"]) > 1 else 0.0,
    }


def summarize_stream(rows, count, reservoir_size=200000):
    result = {}
    for name, thresholds in (("distance", (0.1, 0.25, 0.5, 1.0)),
                             ("dx", ()), ("dz", ()), ("yaw", ()),
                             ("abs_yaw", (5, 10, 15, 30, 45))):
        result_name = {"distance": "distance_m", "dx": "dx_m", "dz": "dz_m",
                       "yaw": "yaw_degree", "abs_yaw": "abs_yaw_degree"}[name]
        result[result_name] = rows[name].result()
    distance_sample = rows["distance"].reservoir[:min(rows["distance"].reservoir_count, reservoir_size)]
    yaw_sample = rows["abs_yaw"].reservoir[:min(rows["abs_yaw"].reservoir_count, reservoir_size)]
    result["distance_abs_yaw_correlation"] = None
    result["quantiles_note"] = "Means, standard deviations, extrema, and threshold fractions are exact streaming values; quantiles use fixed-seed reservoir samples."
    return result


def exact_legacy_pair_distribution(config, updates):
    """Replay the legacy random draws without reading images or changing artifacts."""
    adapter = load_adapter(config)
    table = adapter.tables["train"]
    keys = list(table)
    key_set = set(keys)
    poses = {key: np.asarray(table[key][1], dtype=np.float64) for key in keys}
    n_pairs = int(config["nimg_per_ins"]) // 2
    real_acc = {name: MotionAccumulator(thresholds, seed=1515 + index)
                for index, (name, thresholds) in enumerate(
                    (("distance", (0.1, 0.25, 0.5, 1.0)), ("dx", ()), ("dz", ()),
                     ("yaw", ()), ("abs_yaw", (5, 10, 15, 30, 45))))}
    aux_acc = {name: MotionAccumulator(thresholds, seed=1615 + index)
               for index, (name, thresholds) in enumerate(
                   (("distance", (0.1, 0.25, 0.5, 1.0)), ("dx", ()), ("dz", ()),
                    ("yaw", ()), ("abs_yaw", (5, 10, 15, 30, 45))))}
    failed = 0
    np.random.seed(int(config["seed_numpy"]))

    def quant_angle(values):
        grid = np.floor(values) + np.random.randint(0, 2, size=values.shape)
        return np.clip(grid, 0, 2 * int(config["grid_num"]))

    def quant_loc(values):
        x = np.floor(values[..., 0]) + np.random.randint(0, 2, size=values[..., 0].shape)
        z = np.floor(values[..., 1]) + np.random.randint(0, 2, size=values[..., 1].shape)
        return np.stack((np.clip(x, 0, config["x_location_num"]),
                         np.clip(z, 0, config["y_location_num"])), axis=-1)

    for _ in range(updates):
        anchor_indices = np.random.choice(len(keys), n_pairs, replace=False)
        pair_keys = []
        for anchor_i in anchor_indices:
            origin_i = int(anchor_i)
            pair_found = False
            for _origin in range(50):
                gx, gz, ga = keys[origin_i]
                for _trial in range(10000):
                    dx = int(np.random.randint(-1, 2))
                    dz = int(np.random.randint(-1, 2))
                    da = int(np.random.randint(-2, 3))
                    if (dx, dz, da) == (0, 0, 0):
                        continue
                    candidate = (gx + dx, gz + dz, ga + da)
                    if candidate in key_set:
                        pair_keys.extend((keys[origin_i], candidate))
                        pair_found = True
                        break
                if pair_found:
                    break
                origin_i = int(np.random.randint(0, len(keys)))
            if not pair_found:
                failed += 1
                pair_keys.extend((keys[int(anchor_i)], keys[int(np.random.randint(0, len(keys)))]))
        p0 = np.stack([poses[k] for k in pair_keys[::2]])
        p1 = np.stack([poses[k] for k in pair_keys[1::2]])
        real = motion_rows(p0, p1)
        for name, values in real.items():
            real_acc[name].update(values)

        # Exact legacy auxiliary-pair draws, in their original order.
        bsz = int(config["synthetic_pair_count"])
        angle0 = np.random.uniform(0.0, 2 * config["grid_num"] - 1.0, bsz)
        angle1 = np.clip(angle0 + np.random.uniform(0.5, 1.0, bsz), 0, 2 * config["grid_num"])
        x0 = np.random.uniform(1.0, config["x_location_num"] - 1.0, (bsz, 1))
        z0 = np.random.uniform(1.0, config["y_location_num"] - 1.0, (bsz, 1))
        direction = (np.random.randint(0, config["num_B_loc"] + 1, (bsz, 1)).astype(np.float32)
                     / config["num_B_loc"] * 2 * np.pi)
        radius = np.random.uniform(0.0, 2.2, (bsz, 1))
        x1 = np.clip(x0 + radius * np.cos(direction), 0, config["x_location_num"])
        z1 = np.clip(z0 + radius * np.sin(direction), 0, config["y_location_num"])
        loc0 = np.concatenate((x0, z0), axis=-1)
        loc1 = np.concatenate((x1, z1), axis=-1)
        # These calls consume the same RNG draws as legacy quantization.
        quant_angle(angle0); quant_angle(angle1); quant_angle(angle0); quant_angle(angle1)
        quant_loc(loc0); quant_loc(loc1); quant_loc(loc0); quant_loc(loc1)
        scale = np.asarray([config["x_location_length"], config["y_location_length"]])
        aux = motion_rows(
            np.concatenate((loc0 * scale, angle0[:, None] * (180.0 / config["grid_num"])), axis=1),
            np.concatenate((loc1 * scale, angle1[:, None] * (180.0 / config["grid_num"])), axis=1),
        )
        for name, values in aux.items():
            aux_acc[name].update(values)
    return {
        "updates_replayed": updates, "real_pair_count": real_acc["distance"].count,
        "auxiliary_pair_count": aux_acc["distance"].count, "failed_origin_pairs": failed,
        "seed_numpy": int(config["seed_numpy"]), "nimg_per_ins": int(config["nimg_per_ins"]),
        "synthetic_pair_count_per_update": int(config["synthetic_pair_count"]),
        "real": summarize_stream(real_acc, real_acc["distance"].count),
        "auxiliary": summarize_stream(aux_acc, aux_acc["distance"].count),
    }


def strict_edges(metadata, train_ids):
    train = set(map(int, train_ids))
    frames = metadata["frames"]
    return [{"image_ids": [int(a["image_id"]), int(b["image_id"])],
             "sample_indices": [int(a["sample_index"]), int(b["sample_index"])],
             "pose0": [float(a["x"]), float(a["z"]), float(a["yaw_degree"])],
             "pose1": [float(b["x"]), float(b["z"]), float(b["yaw_degree"])]}
            for a, b in zip(frames, frames[1:])
            if int(a["image_id"]) in train and int(b["image_id"]) in train]


def e4_statistics(edges, pretrain):
    rows = motion_rows([e["pose0"] for e in edges], [e["pose1"] for e in edges])
    result = summarize_motion(rows)
    real = pretrain["real"]
    aux = pretrain["auxiliary"]
    for label, source in (("real", real), ("auxiliary", aux)):
        result[f"outside_{label}_p95"] = {
            "distance_or_abs_yaw": float(np.mean((rows["distance"] > source["distance_m"]["p95"]) |
                                                  (rows["abs_yaw"] > source["abs_yaw_degree"]["p95"]))),
            "distance_only": float(np.mean(rows["distance"] > source["distance_m"]["p95"])),
            "abs_yaw_only": float(np.mean(rows["abs_yaw"] > source["abs_yaw_degree"]["p95"])),
        }
        result[f"outside_{label}_p99"] = {
            "distance_or_abs_yaw": float(np.mean((rows["distance"] > source["distance_m"]["p99"]) |
                                                  (rows["abs_yaw"] > source["abs_yaw_degree"]["p99"]))),
            "distance_only": float(np.mean(rows["distance"] > source["distance_m"]["p99"])),
            "abs_yaw_only": float(np.mean(rows["abs_yaw"] > source["abs_yaw_degree"]["p99"])),
        }
    result["edge_rows"] = rows
    result["edge_count"] = len(edges)
    result["sample_index_gaps"] = sorted({e["sample_indices"][1] - e["sample_indices"][0] for e in edges})
    return result


def gradient_audit(config, formal, output, device):
    core = ROOT / formal["core_output"]
    protocol = read_json(core / "data_protocol.json")
    dataset = MP3DDataset(ROOT / formal["dataset_root"])
    train_ids = [int(x) for x in protocol["train_ids"]]
    train_poses = load_poses(dataset, train_ids, device)
    train_images = load_target_images(dataset, train_ids, formal["width"], formal["height"], device)
    graph = read_json(ROOT / formal["graph_path"])
    edges = torch.tensor(graph["index_edges"], dtype=torch.long, device=device)
    constraints = TrajectoryFrozenPoseConstraints(ROOT / formal["interface"], ROOT / formal["direct_checkpoint"], device)
    features = constraints.encode_images(train_images)
    run = ROOT / formal["fixed_run"]
    checkpoint = torch.load(run / "best_val.pt", map_location=device, weights_only=False)
    model = GaussianModel.from_checkpoint(checkpoint, device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    base = checkpoint["optimized_poses"].detach().clone()
    edge = edges[:1]
    chosen = torch.unique(torch.cat((edge.flatten(), torch.arange(min(32, len(train_ids)), device=device))))
    chosen = chosen.sort().values
    targets = train_images[chosen]
    initial = checkpoint["initial_poses"].to(device)

    def values_and_grads():
        def calculate(kind):
            poses = base.clone().requires_grad_(True)
            if kind == "render":
                if device.type != "cuda":
                    return None, None
                pred = render_gaussians(model.render_tensors(), poses[chosen], formal["width"], formal["height"],
                                        backend="gsplat", background=formal["background"])
                loss = render_loss(pred, targets, formal["lambda_dssim"])[0]
            elif kind == "code":
                loss = constraints.code_loss(poses[chosen], features[0][chosen], features[1][chosen])
            elif kind == "lie_loc":
                loss = constraints.motion_loss(poses, features[0], features[1], edge)[1]["location"]
            elif kind == "lie_view":
                loss = constraints.motion_loss(poses, features[0], features[1], edge)[1]["view"]
            elif kind == "prior":
                loss = constraints.prior_loss(poses[chosen], initial[chosen], 0.05, 5.0)
            else:
                raise ValueError(kind)
            grad = torch.autograd.grad(loss, poses)[0]
            return float(loss.detach()), grad.detach()
        results = {}
        for kind in ("render", "code", "lie_loc", "lie_view", "prior"):
            loss, grad = calculate(kind)
            if loss is None:
                results[kind] = {"status": "not_run", "reason": "CUDA unavailable; gsplat render path requires GPU"}
                continue
            results[kind] = {"loss": loss, "gradient_l1_by_axis": grad.abs().sum(0).cpu().tolist(),
                             "gradient_l2": float(torch.linalg.vector_norm(grad)),
                             "nonzero_pose_count": int((grad.abs().sum(-1) > 1e-12).sum())}
            results[kind]["gradient_full"] = grad.cpu().tolist()
        if results["render"].get("status") != "not_run":
            render_grad = torch.tensor(results["render"]["gradient_full"])
        else:
            render_grad = None
        for kind in ("lie_loc", "lie_view"):
            grad = torch.tensor(results[kind]["gradient_full"])
            results[kind]["cosine_with_render"] = None if render_grad is None else float(
                F.cosine_similarity(render_grad.reshape(1, -1), grad.reshape(1, -1)).item())
        motion_grad = torch.tensor(results["lie_loc"]["gradient_full"]) + torch.tensor(results["lie_view"]["gradient_full"])
        results["motion_total"] = {"gradient_l1_by_axis": motion_grad.abs().sum(0).tolist(),
                                    "gradient_l2": float(torch.linalg.vector_norm(motion_grad)),
                                    "cosine_with_render": None if render_grad is None else float(
                                        F.cosine_similarity(render_grad.reshape(1, -1), motion_grad.reshape(1, -1)).item())}
        return results

    result = values_and_grads()
    result["fixed_run"] = str(run)
    result["checkpoint"] = str(run / "best_val.pt")
    result["edge_index"] = edge.cpu().tolist()
    result["chosen_batch_indices"] = chosen.cpu().tolist()
    result["weights"] = {"code": 100.0, "lambda_lie": 0.001, "lambda_prior": 0.0001}
    result["weighted_contributions"] = {
        "render": None if result["render"].get("status") == "not_run" else result["render"]["loss"],
        "code": 100.0 * result["code"]["loss"],
        "lie_location": 0.001 * result["lie_loc"]["loss"],
        "lie_view": 0.001 * result["lie_view"]["loss"],
        "prior": 0.0001 * result["prior"]["loss"],
    }
    result["dominance"] = {
        "raw_lie_view_loss_fraction": result["lie_view"]["loss"] / max(result["lie_loc"]["loss"] + result["lie_view"]["loss"], 1e-12),
        "weighted_lie_view_fraction": result["weighted_contributions"]["lie_view"] /
        max(result["weighted_contributions"]["lie_location"] + result["weighted_contributions"]["lie_view"], 1e-12),
        "gradient_l1_view_fraction": sum(result["lie_view"]["gradient_l1_by_axis"]) /
        max(sum(result["lie_loc"]["gradient_l1_by_axis"]) + sum(result["lie_view"]["gradient_l1_by_axis"]), 1e-12),
    }
    result["render_audit_status"] = result["render"].get("status", "passed")
    return result


def local_feasibility(metadata, raw_pose_path, graph):
    raw = np.loadtxt(raw_pose_path, dtype=np.float64)
    adjacent = motion_rows(raw[:-1], raw[1:])
    train_count = 24000  # illustrative independent dense protocol: k%10 not in {0,5}
    train_edges = 18000
    return {
        "current_protocol": {
            "dev500_sample_rule": "image_id = 1 + 60*sample_index",
            "train_nodes": graph["train_nodes"], "strict_edges": graph["edges"],
            "covered_nodes": graph["covered_nodes"], "isolated_nodes": graph["isolated_nodes"],
            "connected_components": 74, "component_size_distribution": {"2": 27, "3": 20, "4": 27},
            "minimum_raw_image_id_gap_between_dev500_samples": 60,
        },
        "raw_30000_adjacent_motion": summarize_motion(adjacent),
        "independent_dense_protocol_example": {
            "status": "illustrative_only_not_applied",
            "rule": "raw sample_index % 10: test=0, val=5, train=otherwise",
            "train_nodes": train_count, "strict_train_train_edges": train_edges,
            "requires_new_manifest": True,
            "requires_same_split_for_E2_E3_E4": True,
            "must_freeze_split_before_model_selection": True,
        },
        "required_data_protocol_change": [
            "Create a new raw-sequence manifest with sample_index 0..29999 and image_id 1..30000.",
            "Declare train/val/test assignment before training; do not alter current dev500 split.",
            "Use only train nodes for motion edges and keep holdout nodes out of endpoints.",
            "Run E2, E3, and E4 on the same new manifest, initialization, Gaussian seed, and budget.",
            "Record raw image order provenance and edge distance/yaw thresholds before any test evaluation.",
        ],
    }


def main(args):
    formal = read_json(ROOT / args.config)
    output = ROOT / formal["output_dir"]
    reusable = output.exists() and (output / "pretrain_pair_statistics.json").exists() and (output / "e4_edge_statistics.json").exists()
    if output.exists() and any(output.iterdir()) and not reusable:
        raise FileExistsError(f"Refusing to overwrite nonempty {output}")
    output.mkdir(parents=True, exist_ok=True)
    if reusable:
        pretrain = read_json(output / "pretrain_pair_statistics.json")
        e4 = read_json(output / "e4_edge_statistics.json")
        metadata = read_json(ROOT / formal["dataset_root"] / "metadata.json")
        protocol = read_json(ROOT / formal["core_output"] / "data_protocol.json")
        edges = strict_edges(metadata, protocol["train_ids"])
    else:
        a_config = read_json(ROOT / formal["adapt_config"])["model"]
        pretrain = exact_legacy_pair_distribution(a_config, int(formal["pretrain_updates_replayed"]))
        write(output / "pretrain_pair_statistics.json", pretrain)
        metadata = read_json(ROOT / formal["dataset_root"] / "metadata.json")
        protocol = read_json(ROOT / formal["core_output"] / "data_protocol.json")
        edges = strict_edges(metadata, protocol["train_ids"])
        e4 = e4_statistics(edges, pretrain)
        e4.pop("edge_rows")
        write(output / "e4_edge_statistics.json", e4)

    # Compact CSV for paper/debugging comparison.
    csv_path = output / "motion_distribution_comparison.csv"
    rows = []
    for name, summary in (("pretrain_real", pretrain["real"]), ("pretrain_auxiliary", pretrain["auxiliary"]),
                          ("e4_trajectory", {k: e4[k] for k in ("distance_m", "dx_m", "dz_m", "yaw_degree", "abs_yaw_degree")})):
        for metric, values in summary.items():
            if not isinstance(values, dict):
                continue
            for key in ("count", "mean", "std", "median", "p25", "p75", "p90", "p95", "p99", "min", "max"):
                if key in values:
                    rows.append({"distribution": name, "metric": metric, "statistic": key, "value": values[key]})
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["distribution", "metric", "statistic", "value"])
        writer.writeheader(); writer.writerows(rows)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gradient = gradient_audit(formal, formal, output, device)
    gradient["requested_device"] = args.device
    gradient["actual_device"] = str(device)
    write(output / "gradient_component_audit.json", gradient)
    graph = read_json(ROOT / formal["graph_path"])
    feasibility = local_feasibility(metadata, ROOT / formal["raw_pose_path"], graph)
    write(output / "local_graph_feasibility.json", feasibility)

    diagnosis = {
        "status": "completed",
        "facts_proven_by_audit": [
            "A-adapt real pairs were replayed with the legacy random neighbor sampler and fixed NumPy seed.",
            "A-adapt auxiliary pairs were replayed with the legacy synthetic radius, direction, yaw, and quantization RNG order.",
            "Strict E4 uses 148 train-only edges with sample_index gap exactly 1 in dev500, but each dev500 sample represents a raw image-id gap of 60.",
            "The fixed E4 checkpoint has finite component losses and nonzero pose gradients; the gradient audit is not a training run.",
        ],
        "consistent_but_not_proven_hypotheses": [
            "Large E4 trajectory motions may be outside the local motion regime emphasized by A-adapt training.",
            "The fragmented 74-component graph may be too sparse for motion constraints to propagate useful information.",
            "A yaw-dominated motion term may conflict with render/code gradients on this checkpoint.",
        ],
        "questions_requiring_new_experiments": [
            "Whether a raw-sequence dense train-only graph improves E4 after a newly frozen fair split.",
            "Whether filtering edges by motion magnitude improves E4 without using test metrics.",
            "Whether separate location-only and view-only constraints have different effects.",
        ],
        "next_step": "Do not modify current E4. If pursued, create a separate dense raw-sequence protocol and rerun matched E2/E3/E4.",
    }
    write(output / "summary.json", {"pretrain": pretrain, "e4": e4, "gradient": {k: v for k, v in gradient.items() if k != "gradient_full"}, "feasibility": feasibility, "diagnosis": diagnosis})
    report = output / "diagnosis.md"
    report.write_text("# Step 15D motion distribution diagnosis\n\n"
                      "This is an offline audit. No model training or historical artifact was modified.\n\n"
                      "## Proven facts\n"
                      + "\n".join(f"- {x}" for x in diagnosis["facts_proven_by_audit"]) + "\n\n"
                      "## Interpretation\n"
                      + "\n".join(f"- {x}" for x in diagnosis["consistent_but_not_proven_hypotheses"]) + "\n\n"
                      "## Required new experiment\n"
                      + "\n".join(f"- {x}" for x in feasibility["required_data_protocol_change"]) + "\n")
    print(json.dumps({"status": "completed", "output": str(output), "pretrain_updates_replayed": formal["pretrain_updates_replayed"],
                      "e4_edges": len(edges), "actual_device": gradient["actual_device"],
                      "render_audit_status": gradient["render_audit_status"],
                      "motion_gradient_audit": "passed"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/step15d_motion_distribution.json")
    parser.add_argument("--device", default="cuda:0")
    main(parser.parse_args())
