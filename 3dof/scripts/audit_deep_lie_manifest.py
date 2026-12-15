#!/usr/bin/env python3
"""Audit the legacy Deep Lie scene manifest without changing existing splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def image_id(filename: str) -> int:
    return int(Path(filename).stem)


def key_from_pose(pose: tuple[float, float, float]) -> tuple[int, int, int]:
    return int(pose[0] / 0.01), int(pose[1] / 0.01), int(pose[2] / 0.5)


def pair_neighbors(keys: list[tuple[int, int, int]]) -> dict[tuple[int, int, int], list[tuple[int, int, int]]]:
    key_set = set(keys)
    neighbors = {}
    for key in keys:
        x, z, yaw = key
        values = []
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for dyaw in (-2, -1, 0, 1, 2):
                    if dx == 0 and dz == 0 and dyaw == 0:
                        continue
                    candidate = (x + dx, z + dz, yaw + dyaw)
                    if candidate in key_set:
                        values.append(candidate)
        neighbors[key] = sorted(values)
    return neighbors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/manifests/deep_lie_train_audit_v1.json")
    args = parser.parse_args()

    raw_root = ROOT / "data/raw/mp3d/data/output"
    dev_root = ROOT / "data/processed/mp3d_dev500"
    with (raw_root / "train_meta.json").open("rb") as handle:
        train_meta = pickle.load(handle)
    with (raw_root / "test_meta.json").open("rb") as handle:
        test_meta = pickle.load(handle)
    split = load_json(dev_root / "split.json")
    metadata = load_json(dev_root / "metadata.json")
    frames = {int(frame["image_id"]): frame for frame in metadata["frames"]}
    dev_val_test = set(int(value) for value in split["val"] + split["test"])
    legacy_test_poses = {tuple(float(value) for value in pose) for _, pose in test_meta.values()}
    heldout_poses = set(legacy_test_poses)
    heldout_poses.update(
        tuple(float(frames[image_id][field]) for field in ("x", "z", "yaw_degree"))
        for image_id in dev_val_test
    )

    rows = []
    key_to_row = {}
    key_mismatches = []
    for key, (filename, pose_value) in train_meta.items():
        pose = tuple(float(value) for value in pose_value)
        image = image_id(filename)
        expected_key = key_from_pose(pose)
        if tuple(key) != expected_key:
            key_mismatches.append({"image_id": image, "stored_key": list(key), "expected_key": list(expected_key)})
        key_to_row[tuple(key)] = {
            "image_id": image,
            "image_path": str((raw_root / filename).resolve()),
            "scene_id": None,
            "instance_id": None,
            "x": pose[0],
            "z": pose[1],
            "yaw_degree": pose[2],
            "source_key": list(key),
            "source_manifest": "train_meta.json",
        }

    all_keys = sorted(key_to_row)
    all_neighbors = pair_neighbors(all_keys)
    eligible_keys = [
        key for key in all_keys
        if key_to_row[key]["image_id"] not in dev_val_test
        and (key_to_row[key]["x"], key_to_row[key]["z"], key_to_row[key]["yaw_degree"]) not in heldout_poses
    ]
    eligible_set = set(eligible_keys)
    eligible_neighbors = {
        key: [neighbor for neighbor in all_neighbors[key] if neighbor in eligible_set]
        for key in eligible_keys
    }

    records = []
    pair_records = []
    for key in all_keys:
        row = dict(key_to_row[key])
        neighbors = all_neighbors[key]
        eligible_neighbors_for_row = [neighbor for neighbor in neighbors if neighbor in eligible_set]
        image = row["image_id"]
        reasons = []
        if image in dev_val_test:
            reasons.append("dev500_val_or_test")
        if (row["x"], row["z"], row["yaw_degree"]) in heldout_poses:
            reasons.append("exact_pose_in_legacy_test_or_dev500_holdout")
        if row["scene_id"] is None or row["instance_id"] is None:
            reasons.append("scene_id_unconfirmed")
        row.update({
            "dev500_split": "val" if image in set(split["val"]) else "test" if image in set(split["test"]) else "train" if image in set(split["train"]) else None,
            "neighbor_ids": [key_to_row[neighbor]["image_id"] for neighbor in neighbors],
            "eligible_neighbor_ids": [key_to_row[neighbor]["image_id"] for neighbor in eligible_neighbors_for_row],
            "pair_valid": bool(eligible_neighbors_for_row) and not reasons,
            "invalid_reason": ";".join(reasons) if reasons else None,
        })
        records.append(row)
        if key in eligible_set:
            for neighbor in eligible_neighbors[key]:
                pair_records.append({
                    "image_id": row["image_id"],
                    "neighbor_id": key_to_row[neighbor]["image_id"],
                    "source_key": list(key),
                    "neighbor_key": list(neighbor),
                    "split": "train",
                    "scene_id": None,
                    "instance_id": None,
                    "pair_valid": False,
                    "invalid_reason": "scene_id_unconfirmed",
                })

    all_pair_count = sum(len(values) for values in all_neighbors.values())
    eligible_pair_count = sum(len(values) for values in eligible_neighbors.values())
    boundary_pairs = []
    for key, neighbors in all_neighbors.items():
        source = key_to_row[key]
        for neighbor in neighbors:
            target = key_to_row[neighbor]
            raw_delta = abs(source["yaw_degree"] - target["yaw_degree"])
            if raw_delta > 180 or (source["yaw_degree"] >= 350 and target["yaw_degree"] <= 10) or (target["yaw_degree"] >= 350 and source["yaw_degree"] <= 10):
                boundary_pairs.append({"image_id": source["image_id"], "neighbor_id": target["image_id"], "raw_delta_degree": raw_delta})

    train_ids = {row["image_id"] for row in records}
    test_ids = {image_id(filename) for filename, _ in test_meta.values()}
    exact_train_test_pose = sum(
        (row["x"], row["z"], row["yaw_degree"]) in legacy_test_poses
        for row in records
    )
    common_keys_train_test = len(set(train_meta) & set(test_meta))
    scene_dirs = [path for path in raw_root.iterdir() if path.is_dir()]
    output = {
        "manifest_status": "audit_only",
        "usable_for_formal_training": False,
        "reason": "scene_id and instance_id are absent from flat legacy output; formal scene-level leakage cannot be verified",
        "source": {
            "train_meta": str((raw_root / "train_meta.json").resolve()),
            "test_meta": str((raw_root / "test_meta.json").resolve()),
            "dev500_metadata": str((dev_root / "metadata.json").resolve()),
            "dev500_split": str((dev_root / "split.json").resolve()),
            "train_meta_sha256": hashlib.sha256((raw_root / "train_meta.json").read_bytes()).hexdigest(),
            "test_meta_sha256": hashlib.sha256((raw_root / "test_meta.json").read_bytes()).hexdigest(),
        },
        "semantics": {
            "key": "(int(x/0.01), int(z/0.01), int(yaw_degree/0.5))",
            "neighbor": "candidate key offsets dx,dz in [-1,1], dyaw in [-2,2], excluding zero offset; no yaw modulo",
            "scene_evidence": "viewer_save.py writes one flat output directory and does not persist scene handle or instance ID",
            "scene_directories_found": [str(path) for path in scene_dirs],
            "file_order_is_neighbor": False,
            "physical_distance_only_is_neighbor": False,
        },
        "counts": {
            "raw_images": len(list(raw_root.glob("*.jpg"))),
            "train_metadata_records": len(train_meta),
            "train_records_with_existing_images": sum((raw_root / filename).is_file() for filename, _ in train_meta.values()),
            "confirmed_scene_records": 0,
            "unconfirmed_scene_records": len(records),
            "legacy_test_metadata_records": len(test_meta),
            "legacy_train_test_image_id_overlap": len(train_ids & test_ids),
            "legacy_train_test_exact_pose_overlap_records": exact_train_test_pose,
            "legacy_train_test_common_quantized_keys": common_keys_train_test,
            "dev500_val_test_ids_in_legacy_train": sum(row["image_id"] in dev_val_test for row in records),
            "eligible_after_dev_and_pose_filters": len(eligible_keys),
            "full_neighbor_anchors": sum(bool(values) for values in all_neighbors.values()),
            "full_directed_pairs": all_pair_count,
            "eligible_neighbor_anchors": sum(bool(values) for values in eligible_neighbors.values()),
            "eligible_directed_pairs": eligible_pair_count,
            "yaw_boundary_directed_pairs": len(boundary_pairs),
        },
        "filters": {
            "dev500_val_test_excluded": True,
            "legacy_test_exact_pose_excluded": True,
            "scene_unconfirmed_blocks_pair_valid": True,
            "existing_metadata_and_split_modified": False,
        },
        "yaw_boundary_pairs": boundary_pairs,
        "key_mismatches": key_mismatches,
        "records": records,
        "pairs": pair_records,
    }
    output_path = ROOT / args.output
    write_json(output_path, output)
    print(json.dumps({"status": "written", "path": str(output_path), "counts": output["counts"]}, indent=2))


if __name__ == "__main__":
    main()
