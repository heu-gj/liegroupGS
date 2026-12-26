"""Audit direct offset-five RGB-D measurements with the frozen Step5A estimator."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import cv2
import numpy as np

from common import ROOT, sha, write_json
from step9_prepare import connectivity, measure_edges, stats
from step9_preflight.prepared import load_capture, read, read_train_edges
from report import archive_feasibility

NAME = "step10A_multihorizon_deeplie_3dgs_v1"
STEP9_NAME = "step9_deeplie_vs_mlp_structural_validation_v1"
RESULTS = ROOT / "results" / NAME
FIGURES = ROOT / "figures" / NAME
OUTPUTS = ROOT / "outputs" / NAME
BASE = "51b5e9e530e34c38c925e34b4c70e472bf43ef60"
SCENE = "office_2"
SEED = 401
MASK_SEEDS = {"train": 10401, "val": 10402}
MIN_EDGES = 20
MIN_TRAJECTORIES = 8
GROUPS = ("G1", "C1", "MLP")


def table(path, rows, fields=None):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def frozen_assets():
    history = ROOT / "results" / STEP9_NAME / "step9_1"
    protocol = read(history / "protocol_lock.json")
    val_protocol = history / "val_pose_evaluation_protocol.json"
    split_path = ROOT / protocol["source_split"]["path"]
    if sha(split_path) != protocol["source_split"]["sha256"] or sha(val_protocol) != protocol["val_protocol_sha256"]:
        raise ValueError("Step9 split or validation protocol hash mismatch")
    record = read(split_path)["scenes"][SCENE]
    root = Path(record["root"])
    capture = read(root.parents[1] / "capture" / SCENE / "data_audit.json")
    if (record["transforms_sha256"], record["train_edges_sha256"]) != (
            capture["input_transforms_sha256"], capture["train_edges_sha256"]):
        raise ValueError("Step9 capture receipt mismatch")
    manifest = load_capture(root, capture)
    frozen = read(history / "rgbd_edge_manifest.json")[SCENE]
    train = read_train_edges(root, capture)
    val_path = Path(frozen["val"]["path"])
    if sha(val_path) != frozen["val"]["sha256"]:
        raise ValueError("Frozen VAL edge hash mismatch")
    val = read(val_path)
    for split, graph, path in (("train", train, root / "train_rgbd_edges.json"), ("val", val, val_path)):
        split_ids = defaultdict(list)
        for frame in manifest["frames"]:
            if frame["split"] == split:
                split_ids[frame["trajectory_id"]].append(frame["frame_id"])
        if (dict(split_ids) != record["split"][split] or sha(path) != frozen[split]["sha256"] or graph["GT_used"]
                or graph["test_access"] or [edge["edge_id"] for edge in graph["edges"]] != frozen[split]["edge_ids"]
                or any(edge["split"] != split or edge["GT_used"] for edge in graph["edges"])):
            raise ValueError(f"Step9 {split} assets differ from locked IDs and hash")
    return root, manifest, {"train": train, "val": val}, frozen, read(val_protocol)


def pose_free_manifest(manifest):
    keys = ("frame_id", "trajectory_id", "trajectory_frame", "split", "rgb", "depth")
    return {**{key: manifest[key] for key in ("K", "height", "width")},
            "frames": [{key: frame[key] for key in keys} for frame in manifest["frames"]]}


def graph_summary(frames, edges):
    by_track = defaultdict(list)
    for frame in frames:
        by_track[frame["trajectory_id"]].append(frame)
    ids = {e[key] for e in edges for key in ("frame_i", "frame_j")}
    pairs = defaultdict(list)
    for edge in edges:
        pairs[edge["trajectory_id"]].append((edge["frame_i"], edge["frame_j"]))
    return dict(count=len(edges), by_offset=dict(sorted(Counter(e["temporal_offset"] for e in edges).items())),
                trajectories_covered=len(pairs), cameras_with_edges=len(ids),
                unconstrained_frame_ids=[f["frame_id"] for f in frames if f["frame_id"] not in ids],
                trajectories={t: dict(edges=len(pairs[t]), components=connectivity(fs, pairs[t]))
                              for t, fs in sorted(by_track.items())})


def path_audit(frames, local, direct, split):
    frame_lookup = {(f["trajectory_id"], f["trajectory_frame"]): f["frame_id"] for f in frames}
    lookup = {(e["frame_i"], e["frame_j"]): e for e in local if e["temporal_offset"] == 1}
    local_index = {f["frame_id"]: f["trajectory_frame"] for f in frames}
    rows = []
    for edge in direct:
        track = edge["trajectory_id"]
        first = local_index[edge["frame_i"]]
        ids = [frame_lookup[track, index] for index in range(first, first + 6)]
        if ids[-1] != edge["frame_j"]:
            raise ValueError("Offset-five endpoint does not match trajectory index")
        path = [lookup.get((i, j)) for i, j in zip(ids, ids[1:])]
        if any(e is None for e in path):
            continue
        composed = np.eye(4)
        for segment in path:
            composed = composed @ np.asarray(segment["T_ij_obs"])
        observed = np.asarray(edge["T_ij_obs"])
        diff = np.linalg.solve(observed, composed)
        rows.append(dict(split=split, trajectory_id=track, direct_edge_id=edge["edge_id"],
                         path_edge_ids=" ".join(e["edge_id"] for e in path),
                         translation_difference_m=float(np.linalg.norm(diff[:3, 3])),
                         rotation_difference_deg=float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(diff[:3, :3])[0])))))
    return rows


def audit(reference_path):
    root, manifest, original, frozen, val_protocol = frozen_assets()
    if sha(reference_path) != val_protocol["rgbd"]["step5a_protocol_sha256"]:
        raise ValueError("Step5A matcher protocol differs from frozen settings")
    reference = read(reference_path)
    # Only the requested horizon changes. PnP, ORB and depth settings remain identical.
    cfg = dict(reference, pairs=dict(reference["pairs"], offsets=[5]))
    meta = pose_free_manifest(manifest)
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    all_observations, all_paths = [], []
    receipts, masks = {}, {}
    for split in ("train", "val"):
        cv2.setNumThreads(val_protocol["rgbd"]["opencv_threads"])
        cv2.setRNGSeed(val_protocol["rgbd"]["opencv_rng"])
        frames = [f for f in meta["frames"] if f["split"] == split]
        measured, attempts = measure_edges(root, meta, cfg, split)
        direct = measured["edges"]
        local = original[split]["edges"]
        paths = path_audit(frames, local, direct, split)
        all_paths.extend(paths)
        original_attempts = original[split].get("attempts")
        if original_attempts is None:
            with (root / "train_rgbd_matching.csv").open(newline="") as file:
                original_attempts = list(csv.DictReader(file))
        all_observations.extend(dict(row, split=split, temporal_offset=int(row["temporal_offset"]))
                                for row in [*original_attempts, *attempts])
        direct_path = RESULTS / f"offset5_{split}_edges.json"
        write_json(direct_path, measured)
        receipts[split] = dict(candidates=len(attempts), **graph_summary(frames, direct),
                               pnp_quality=measured["quality"],
                               accepted_rate=len(direct) / len(attempts),
                               screening=dict(below_minimum_inliers=sum(
                                   row["inliers"] < cfg["PnP"]["minimum_inliers"] for row in attempts),
                                   fewer_than_four_depth_matches=sum(row["valid_source"] < 4 for row in attempts)),
                               edge_file=direct_path.name, sha256=sha(direct_path), local_sha256=frozen[split]["sha256"],
                               path_overlap=len(paths), path_difference={key: stats([p[key] for p in paths]) if paths else None
                                   for key in ("translation_difference_m", "rotation_difference_deg")})
        rng = np.random.default_rng(MASK_SEEDS[split])
        n_drop = int(.4 * len(local) + .5)
        drop = set(rng.choice(len(local), size=n_drop, replace=False).tolist())
        masks[split] = dict(seed=MASK_SEEDS[split], local_original=len(local), local_removed=n_drop,
                            local_removed_fraction=n_drop / len(local),
                            removed_edge_ids=[e["edge_id"] for i, e in enumerate(local) if i in drop])
        for condition, edge_list in (("full", local + direct),
                                     ("sparse", [e for i, e in enumerate(local) if i not in drop] + direct)):
            path = OUTPUTS / f"{split}_{condition}_graph.json"
            write_json(path, dict(edges=edge_list, candidates=original[split]["candidates"] + len(attempts)
                                  - (n_drop if condition == "sparse" else 0)))
            masks[split][condition] = dict(file=path.name, sha256=sha(path), **graph_summary(frames, edge_list))
    write_json(RESULTS / "long_baseline_edge_manifest.json", dict(scene=SCENE, step5a_protocol_sha256=sha(reference_path),
               measurement="Independent endpoint RGB-D ORB/PnP; Step5A thresholds; GT and TEST excluded",
               thresholds=cfg["PnP"], opencv_version=cv2.__version__, splits=receipts, path_observations_used_in_loss=False))
    table(RESULTS / "edge_quality_statistics.csv", all_observations)
    table(RESULTS / "path_vs_direct_motion_audit.csv", all_paths, ["split", "trajectory_id", "direct_edge_id",
           "path_edge_ids", "translation_difference_m", "rotation_difference_deg"])
    write_json(RESULTS / "sparse_graph_manifest.json", masks)
    ready = receipts["train"]["count"] >= MIN_EDGES and receipts["train"]["trajectories_covered"] >= MIN_TRAJECTORIES
    status = "READY" if ready else "BLOCKED"
    write_json(RESULTS / "decision.json", dict(status=status, train_gate_pass=ready, formal_runs_completed=0,
               required_train_edges=MIN_EDGES, required_train_trajectories=MIN_TRAJECTORIES,
               train_edges=receipts["train"]["count"], train_trajectories=receipts["train"]["trajectories_covered"],
               test_access=False,
               stop_reason=None if ready else "TRAIN direct offset5 edge count and/or trajectory coverage below locked minima",
               smoke_runs_completed=0, threshold_relaxed=False, prior_retraining_started=False,
               research_outcome=None))
    formal = ROOT / "results" / STEP9_NAME / "step9_2"
    history = formal / SCENE / f"seed{SEED}"
    prior_hashes = {name: read(history / f"{name}_prior_summary.json")["checkpoint_hashes"]["5000"]
                    for name in ("C1", "MLP")}
    historical = dict(prior_step5000_sha256=prior_hashes,
                      prior_receipt_sha256=sha(history / "prior_receipt.json"),
                      initialization=read(history / "initialization.json"),
                      original_results={name: sha(history / name / "completion.json") for name in GROUPS},
                      training_and_validation=read(formal / "execution_protocol.json"))
    planned = dict(
        base=BASE, scene=SCENE, seed=SEED,
        measured=dict(offset=5, reference_sha256=sha(reference_path), opencv_rng=val_protocol["rgbd"]["opencv_rng"],
                      pnp=cfg["PnP"], orb=cfg["ORB"], depth=cfg["depth"]),
        pre_training_gate=dict(minimum_direct_train_edges=MIN_EDGES, minimum_train_trajectories=MIN_TRAJECTORIES),
        full_offsets=[1, 2, 3, 5], sparse=dict(local_drop_fraction=.4, prng="NumPy PCG64",
                  rounding="round half up to whole edge count", no_replacement=True, seed=MASK_SEEDS,
                  keep_all_offset5=True),
        planned_groups=[f"{group}-{condition}" for condition in ("full", "sparse") for group in GROUPS],
        prior_retraining=False, frozen_historical=historical,
        optimization=dict(initial_gaussians=24000, width=160, height=120, precision="FP32", device="A100",
                          use_step9_optimizer_and_losses=True, smoke_steps=30, smoke_warmup=15,
                          formal_steps=3000, formal_warmup=600, checkpoint_choice="fixed final",
                          cal_train_grad_ratio=dict(physical=.15, C1=.10, MLP=.10)),
        validation=dict(modes=["physical_only", "prior_active"], steps=300, val_recalibration=False,
                        frozen_gaussians=True, separate_gt_and_estimated_render_metrics=True,
                        gt_use="Controlled noise initialization and final scoring",
                        matched_val_graph_per_condition=True),
        specified_research_outcomes={
            "A": "C1 repeatedly helps on full and sparse graphs and improves over MLP",
            "B": "C1 helps only under sparse observations or long-motion metrics",
            "C": "G1 shows the same gains after adding offset5; C1 adds no improvement",
            "D": "No stable downstream C1 improvement",
        },
        test_access=False,
    )
    write_json(RESULTS / "protocol_lock.json", planned)
    archive_feasibility(RESULTS, FIGURES, receipts, masks, all_paths, ready)
    print(json.dumps({s: {k: r[k] for k in ("candidates", "count", "trajectories_covered", "path_overlap")}
                      for s, r in receipts.items()}), status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step5a", required=True, type=Path)
    audit(parser.parse_args().step5a)
