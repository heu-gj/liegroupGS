"""Validate Step9 TRAIN/VAL captures and build TRAIN-only measured RGB-D edges."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from audit_replica_6dof import project_overlap
from common import ROOT, sha, write_json
from rgbd_se3_pose_graph_pilot_v1 import estimate_edges as matcher
from step6B_multiview_geometry_v1.matches import feature_cache, pnp

NAME = "step9_deeplie_vs_mlp_structural_validation_v1"
OUT = ROOT / "outputs" / NAME
RESULTS = ROOT / "results" / NAME
SCENES = ("office_2", "office_3", "office_4")
POSE_TOLERANCE = 1e-6


def load(path):
    return json.loads(path.read_text())


def stats(values):
    a = np.asarray(values)
    return {"min": float(a.min()), "p10": float(np.quantile(a, .1)),
            "median": float(np.median(a)), "p90": float(np.quantile(a, .9)), "max": float(a.max())}


def rotation_degrees(a, b):
    trace = np.sum(a * b, axis=(-2, -1))
    return np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1)))


def check_capture(root):
    meta = load(root / "transforms.json")
    frames = meta["frames"]
    splits = Counter(row["split"] for row in frames)
    assert splits == {"train": 210, "val": 45}
    assert len({f["frame_id"] for f in frames}) == len(frames)
    assert len({f["rgb_sha256"] for f in frames}) == len(frames)
    groups = defaultdict(list)
    shape = (meta["height"], meta["width"])
    assert shape == (120, 160)
    k = np.array(meta["K"])
    assert k.shape == (3, 3) and np.isfinite(k).all() and min(k[0, 0], k[1, 1]) > 0
    for f in frames:
        groups[f["trajectory_id"]].append(f)
        for key in ("rgb", "depth"):
            assert sha(root / f[key]) == f[key + "_sha256"]
        with Image.open(root / f["rgb"]) as image:
            assert image.size == shape[::-1] and image.mode == "RGB"
            image.load()
            assert np.std(np.asarray(image)) >= 15
        depth = np.load(root / f["depth"], allow_pickle=False)
        assert depth.shape == shape and depth.dtype == np.float32
        assert np.mean(np.isfinite(depth) & (depth > .15) & (depth < 20)) >= .98
    t = np.array([f["T_c2w"] for f in frames])
    w2c = np.array([f["T_w2c"] for f in frames])
    gl = np.array([f["T_c2w_habitat_opengl"] for f in frames])
    r = t[:, :3, :3]
    assert np.isfinite(t).all() and np.max(np.abs(t[:, 3] - [0, 0, 0, 1])) < POSE_TOLERANCE
    assert np.max(np.abs(r.transpose(0, 2, 1) @ r - np.eye(3))) < POSE_TOLERANCE
    assert np.max(np.abs(np.linalg.det(r)-1)) < POSE_TOLERANCE
    assert np.max(np.abs(t @ w2c - np.eye(4))) < POSE_TOLERANCE
    assert np.max(np.abs(gl @ np.diag([1, -1, -1, 1]) - t)) < POSE_TOLERANCE
    mask = np.array([f["split"] == "train" for f in frames])
    space = np.linalg.norm(t[mask, :3, 3][:, None] - t[~mask, :3, 3][None, :], axis=-1)
    angles = rotation_degrees(r[mask][:, None], r[~mask][None, :])
    assert not np.any((space < .05) & (angles < 5)), "Near-duplicate TRAIN/VAL cameras"
    assert len(groups) == 17
    distributions = defaultdict(lambda: defaultdict(list))
    for group in groups.values():
        assert [row["trajectory_frame"] for row in group] == list(range(15))
        split, = {row["split"] for row in group}
        v = distributions[split]
        path = np.array([row["T_c2w"] for row in group])
        d = np.linalg.norm(np.diff(path[:, :3, 3], axis=0), axis=-1)
        a = rotation_degrees(path[:-1, :3, :3], path[1:, :3, :3])
        v["adjacent_translation_m"].extend(d)
        v["adjacent_rotation_deg"].extend(a)
        v["trajectory_translation_m"].append(sum(d))
        v["trajectory_rotation_deg"].append(sum(a))
        v["adjacent_depth_overlap"].extend(project_overlap(x, y, root, k, shape)[0]
                                          for x, y in zip(group, group[1:]))
    coverage = {split: {key: stats(vals) for key, vals in values.items()}
                for split, values in distributions.items()}
    pose_proxy = {split: np.array([f["capture_roll_pitch_yaw_deg"] for f in frames if f["split"] == split])
                  for split in splits}
    for split in splits:
        coverage[split]["capture_rpy_std_deg"] = pose_proxy[split].std(0).tolist()
        coverage[split]["position_std_m"] = t[mask if split == "train" else ~mask, :3, 3].std(0).tolist()
    passed = all(values["adjacent_depth_overlap"]["p10"] > .3 and
                 values["adjacent_translation_m"]["median"] > .01 and
                 values["adjacent_rotation_deg"]["median"] > .1 for values in coverage.values())
    return meta, groups, dict(passed=passed, split_frames=dict(splits), split_trajectories={"train": 14, "val": 3},
                              coverage=coverage, near_duplicate_train_val=0)


def connectivity(group, edges):
    links = {f["frame_id"]: set() for f in group}
    for i, j in edges:
        links[i].add(j)
        links[j].add(i)
    remaining = set(links)
    sizes = []
    while remaining:
        todo = [remaining.pop()]
        size = 0
        while todo:
            n = todo.pop()
            size += 1
            neighbors = remaining & links[n]
            remaining.difference_update(neighbors)
            todo.extend(neighbors)
        sizes.append(size)
    return sorted(sizes, reverse=True)


def measure_edges(root, meta, reference, split):
    if split not in {"train", "val"}:
        raise ValueError("Only TRAIN and VAL RGB-D matching is supported")
    cfg = dict(reference, K=np.asarray(meta["K"]), width=meta["width"], height=meta["height"])
    allowed = {"frame_id", "trajectory_id", "trajectory_frame", "split", "rgb", "depth"}
    frames_in_split = [{key: frame[key] for key in allowed} for frame in meta["frames"] if frame["split"] == split]
    # Only the pose-free index reaches the matcher.
    index = defaultdict(list)
    for frame in frames_in_split:
        index[frame["trajectory_id"]].append(frame)
    features = feature_cache(frames_in_split, root, cfg, matcher)
    records, full = [], []
    for track, frames in sorted(index.items()):
        for k in cfg["pairs"]["offsets"]:
            for a, b in zip(frames, frames[k:]):
                i, j = a["frame_id"], b["frame_id"]
                fi, fj = features[i], features[j]
                matched = matcher.mutual_ratio(fi["desc"], fj["desc"], cfg["ORB"]["ratio"])
                ij = np.array([(m.queryIdx, m.trainIdx) for m in matched], dtype=int).reshape(-1, 2)
                ui, pj, valid = fi["uv"][ij[:, 0]], fj["points"][ij[:, 1]], fj["valid"][ij[:, 1]]
                result, _, z = pnp(ui, pj, valid, cfg)
                row = {"edge_id": f"{i:06d}_{j:06d}", "trajectory_id": track, "frame_i": i, "frame_j": j,
                       "split": split, "temporal_offset": k, "descriptor_matches": len(matched), **result}
                records.append(row)
                if z is not None:
                    full.append(dict(row, GT_used=False, edge_weight=1.0, T_ij_obs=z.tolist()))
    components = {track: connectivity(group, [(e["frame_i"], e["frame_j"]) for e in full if e["trajectory_id"] == track])
                  for track, group in index.items()}
    offset = {str(k): {"accepted": sum(e["temporal_offset"] == k for e in full),
                       "candidates": sum(e["temporal_offset"] == k for e in records)}
              for k in cfg["pairs"]["offsets"]}
    quality = {key: stats([e[key] for e in full]) for key in ("inliers", "ratio", "rmse")} if full else {}
    summary = {"accepted": len(full), "candidates": len(records), "by_offset": offset, "quality": quality,
               f"connected_components_by_{split}_trajectory": components,
               f"{split}_cameras_with_edges": len({n for e in full for n in (e["frame_i"], e["frame_j"])}),
               "opencv_version": cv2.__version__, "GT_used": False, "test_access": False,
               "pnp_source": "Step5A ORB and Step6B full-match PnP with original Step5A thresholds"}
    return dict(summary, edges=full), records


def build_edges(root, meta, reference):
    graph, records = measure_edges(root, meta, reference, "train")
    assert len(records) == 546
    write_json(root / "train_rgbd_edges.json", graph)
    with (root / "train_rgbd_matching.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    return {key: value for key, value in graph.items() if key != "edges"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step5a-protocol", required=True, type=Path)
    parser.add_argument("--scene", choices=SCENES, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    root = OUT / "data" / args.scene
    meta, _, audit = check_capture(root)
    obs = build_edges(root, meta, load(args.step5a_protocol))
    audit.update(scene=args.scene, train_edges=obs, input_transforms_sha256=sha(root / "transforms.json"),
                 train_edges_sha256=sha(root / "train_rgbd_edges.json"),
                 train_matching_sha256=sha(root / "train_rgbd_matching.csv"))
    write_json(OUT / "capture" / args.scene / "data_audit.json", audit)
    print(args.scene, json.dumps({"coverage_pass": audit["passed"], "accepted": obs["accepted"],
                                 "offset_1": obs["by_offset"]["1"]}), flush=True)


if __name__ == "__main__":
    main()
