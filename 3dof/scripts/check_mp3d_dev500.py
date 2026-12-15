#!/usr/bin/env python3
"""Validate the fixed MP3D-dev500 dataset contract."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.mp3d_dataset import MP3DDataset


RAW_ROOT = REPO_ROOT / "data" / "raw" / "mp3d" / "data" / "output"
DEV_ROOT = REPO_ROOT / "data" / "processed" / "mp3d_dev500"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def value_range(frames: list[dict], field: str) -> tuple[float, float]:
    values = [float(frame[field]) for frame in frames]
    return min(values), max(values)


def main() -> None:
    metadata_path = DEV_ROOT / "metadata.json"
    split_path = DEV_ROOT / "split.json"
    require(metadata_path.is_file(), f"Missing {metadata_path}")
    require(split_path.is_file(), f"Missing {split_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    frames = metadata["frames"]
    dataset = MP3DDataset(RAW_ROOT, validate_images=True)

    require(metadata["num_views"] == 500, "metadata num_views must be 500")
    require(len(frames) == 500, f"Expected 500 frames, found {len(frames)}")
    require(set(frame["sample_index"] for frame in frames) == set(range(500)), "sample indices are not exactly 0..499")

    expected_image_ids = [1 + 60 * index for index in range(500)]
    actual_image_ids = [frame["image_id"] for frame in frames]
    require(actual_image_ids == expected_image_ids, "image ids do not follow image_id = 1 + 60*k")
    require(len(set(actual_image_ids)) == 500, "image ids contain duplicates")

    split_sets = {}
    for split_name, expected_count in (("train", 400), ("val", 50), ("test", 50)):
        ids = split[split_name]
        require(len(ids) == expected_count, f"{split_name} must contain {expected_count} views")
        require(len(set(ids)) == len(ids), f"{split_name} contains duplicate image ids")
        split_sets[split_name] = set(ids)

    require(not (split_sets["train"] & split_sets["val"]), "train and val overlap")
    require(not (split_sets["train"] & split_sets["test"]), "train and test overlap")
    require(not (split_sets["val"] & split_sets["test"]), "val and test overlap")
    require(set().union(*split_sets.values()) == set(expected_image_ids), "split union is not exactly the 500 sampled views")

    frame_by_id = {frame["image_id"]: frame for frame in frames}
    for frame in frames:
        image_id = frame["image_id"]
        require(Path(frame["image_path"]).is_file(), f"Missing image: {frame['image_path']}")
        require(frame["image_path"] == str(dataset.image_path(image_id)), f"Wrong image path for {image_id}")
        reference_pose = dataset.pose(image_id)
        actual_pose = (frame["x"], frame["z"], frame["yaw_degree"])
        require(all(math.isfinite(float(value)) for value in actual_pose), f"Non-finite pose for {image_id}")
        require(all(abs(float(a) - float(b)) <= 1e-12 for a, b in zip(actual_pose, reference_pose)), f"Pose mismatch for {image_id}")

    for split_name, image_ids in split_sets.items():
        for image_id in image_ids:
            require(frame_by_id[image_id]["split"] == split_name, f"Frame split mismatch for {image_id}")

    overall_min = min(frame["sample_index"] for frame in frames)
    overall_max = max(frame["sample_index"] for frame in frames)
    overall_span = overall_max - overall_min
    coverage = {}
    for split_name, image_ids in split_sets.items():
        indices = [frame_by_id[image_id]["sample_index"] for image_id in image_ids]
        coverage[split_name] = (min(indices), max(indices))
        require(max(indices) - min(indices) >= 0.95 * overall_span, f"{split_name} does not span the trajectory")

    print("MP3D-dev500 checks: ALL PASSED")
    print(f"total: {len(frames)}")
    print(f"train: {len(split_sets['train'])}")
    print(f"val: {len(split_sets['val'])}")
    print(f"test: {len(split_sets['test'])}")
    for field in ("x", "z", "yaw_degree"):
        low, high = value_range(frames, field)
        print(f"{field}_range: [{low:.9f}, {high:.9f}]")
    print(f"first_image_id: {actual_image_ids[0]}")
    print(f"last_image_id: {actual_image_ids[-1]}")
    print(f"trajectory_sample_index_ranges: {coverage}")


if __name__ == "__main__":
    main()

