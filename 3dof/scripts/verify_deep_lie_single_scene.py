#!/usr/bin/env python3
"""Build a symlink-only layout and verify real legacy image loading on CPU."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.deep_lie_single_scene import (  # noqa: E402
    LEGACY, VARIANTS, SingleSceneAdapter, build_layout, extract_definitions,
    key_from_pose, legacy_scope, neighbor_table,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_counts(table):
    neighbors = neighbor_table(table)
    return {
        "records": len(table), "valid_keys": len(table),
        "anchors": sum(bool(values) for values in neighbors.values()),
        "directed_pairs": sum(map(len, neighbors.values())),
        "yaw_boundary_pairs": sum(
            abs(table[key][1][2] - table[other][1][2]) > 180
            for key, values in neighbors.items() for other in values
        ),
    }


def verify(layout_root, sample_count=20):
    started = time.perf_counter()
    raw = ROOT / "data/raw/mp3d/data/output"
    dev = ROOT / "data/processed/mp3d_dev500"
    audit_path = ROOT / "data/manifests/deep_lie_train_audit_v1.json"
    protected_files = [*LEGACY.glob("*.py"), audit_path,
                       *(raw / name for name in ("train_meta.json", "test_meta.json", "pose.txt", "pose_test.txt")),
                       dev / "metadata.json", dev / "split.json"]
    before = {str(path): digest(path) for path in protected_files}
    split = json.loads((dev / "split.json").read_text())
    metadata = json.loads((dev / "metadata.json").read_text())
    assert {name: len(split[name]) for name in ("train", "val", "test")} == {
        "train": 400, "val": 50, "test": 50,
    }
    frames = {int(frame["image_id"]): frame for frame in metadata["frames"]}
    holdout_ids = set(map(int, split["val"] + split["test"]))
    holdout_poses = {
        tuple(frames[index][field] for field in ("x", "z", "yaw_degree"))
        for index in holdout_ids
    }
    split_sets = {name: set(map(int, split[name])) for name in ("train", "val", "test")}
    assert not (split_sets["train"] & holdout_ids or split_sets["val"] & split_sets["test"])
    assert set.union(*split_sets.values()) == set(frames)
    scene_link = build_layout(layout_root, raw)
    adapter = SingleSceneAdapter(layout_root, holdout_ids, holdout_poses)
    source_train, source_test = (adapter.source_tables[name] for name in ("train", "test"))
    pose_filtered = adapter.pose_filtered_train
    train = adapter.tables["train"]
    pose_rows = [tuple(map(float, line.split()))
                 for line in (raw / "pose_test.txt").read_text().splitlines()]
    for index, frame in frames.items():
        assert tuple(frame[field] for field in ("x", "z", "yaw_degree")) == pose_rows[index - 1]
        assert Path(frame["image_path"]).resolve() == (raw / f"{index}.jpg").resolve()

    # Reproduce the original generator to verify which image survives each key.
    generator = extract_definitions(
        LEGACY / "txt_to_json.py",
        {"load_pose_entries", "split_train_test", "deduplicate_by_pose",
         "deduplicate_by_interval", "group_by_interval"}, {"random": random},
    )
    generated = generator["split_train_test"](
        generator["load_pose_entries"](str(raw / "pose_test.txt")), test_ratio=0.15, seed=42,
    )
    selection_matches = {}
    for mode, entries in zip(("train", "test"), generated):
        entries, _ = generator["deduplicate_by_pose"](entries)
        entries, _ = generator["deduplicate_by_interval"](entries, 0.01, 0.5)
        rebuilt = generator["group_by_interval"](entries, 0.01, 0.5)
        selection_matches[mode] = rebuilt == adapter.source_tables[mode]
        assert selection_matches[mode], f"Original key/image selection differs for {mode}"

    loaded = Counter()
    failures = []
    pixel_hashes = {"train": {}, "test": {}, "dev_holdout": {}}
    file_hashes = {"train": {}, "test": {}, "dev_holdout": {}}
    sampled_keys = {
        mode: set(random.Random(20261020 + i).sample(list(table), sample_count))
        for i, (mode, table) in enumerate(adapter.source_tables.items())
    }
    samples = []
    for mode, table in adapter.source_tables.items():
        for key, (filename, pose) in table.items():
            try:
                index = int(Path(filename).stem)
                assert Path(filename).name == filename and filename == f"{index}.jpg"
                assert (scene_link / filename).resolve() == (raw / filename).resolve()
                assert key_from_pose(pose) == key
                assert tuple(pose) == pose_rows[index - 1]
                image, actual_pose = adapter.read_record(key, mode, source=True)
                assert np.array_equal(actual_pose, pose)
                pixel_hashes[mode][index] = hashlib.sha256(image.tobytes()).hexdigest()
                file_hashes[mode][index] = digest(raw / filename)
                loaded[mode] += 1
                if key in sampled_keys[mode]:
                    samples.append({"split": mode, "image_id": index, "key": list(key),
                                    "pose": list(pose), "shape": list(image.shape),
                                    "key_pose_image_match": True})
            except Exception as error:
                failures.append({"split": mode, "file": filename,
                                 "error": f"{type(error).__name__}: {error}"})
        print(f"Decoded {loaded[mode]}/{len(table)} {mode} records", file=sys.stderr, flush=True)
    assert not failures, failures[:20]
    for index in holdout_ids:
        filename = f"{index}.jpg"
        image = adapter.scope["load_rgb"](str(scene_link / filename), 128, 128)
        pixel_hashes["dev_holdout"][index] = hashlib.sha256(image.tobytes()).hexdigest()
        file_hashes["dev_holdout"][index] = digest(raw / filename)

    source_train_ids = {int(Path(file).stem) for file, _ in source_train.values()}
    test_ids = {int(Path(file).stem) for file, _ in source_test.values()}
    train_ids = {int(Path(file).stem) for file, _ in train.values()}
    pose_filtered_ids = {int(Path(file).stem) for file, _ in pose_filtered.values()}
    test_poses = {tuple(pose) for _, pose in source_test.values()}
    train_poses = {tuple(pose) for _, pose in train.values()}
    protected_keys = set(source_test) | {key_from_pose(pose) for pose in holdout_poses}
    image_overlaps = {}
    image_overlaps_before_dedup = {}
    for name, hashes in (("file_sha256", file_hashes), ("legacy_loaded_rgb_sha256", pixel_hashes)):
        protected_hashes = set(hashes["test"].values()) | set(hashes["dev_holdout"].values())
        image_overlaps[name] = sorted(index for index in train_ids
                                      if hashes["train"][index] in protected_hashes)
        image_overlaps_before_dedup[name] = sorted(index for index in pose_filtered_ids
                                                 if hashes["train"][index] in protected_hashes)
    duplicate_details = []
    for index, matches in adapter.duplicate_image_matches.items():
        duplicate_details.append({
            "candidate_image_id": index, "candidate_pose": pose_rows[index - 1],
            "protected_matches": [
                {"image_id": other, "pose": pose_rows[other - 1],
                 "legacy_test": other in test_ids, "dev500_val_or_test": other in holdout_ids}
                for other in matches
            ],
        })

    overlap_keys = set(train) & set(source_test)
    collision_deltas = []
    for key in overlap_keys:
        first, second = train[key][1], source_test[key][1]
        collision_deltas.append([abs(a - b) for a, b in zip(first, second)])
    leakage = {
        "source_train_test_image_id_overlap": len(source_train_ids & test_ids),
        "source_train_test_exact_pose_overlap": sum(tuple(pose) in test_poses for _, pose in source_train.values()),
        "source_train_test_quantized_key_overlap": len(set(source_train) & set(source_test)),
        "source_train_dev_holdout_image_overlap": len(source_train_ids & holdout_ids),
        "source_train_dev_holdout_exact_pose_overlap": sum(tuple(pose) in holdout_poses for _, pose in source_train.values()),
        "excluded_by_heldout_id": len(source_train_ids & adapter.protected_ids),
        "excluded_by_heldout_pose": sum(tuple(pose) in adapter.protected_poses for _, pose in source_train.values()),
        "excluded_total": len(source_train) - len(train),
        "excluded_additional_byte_identical_images": len(adapter.duplicate_image_matches),
        "filtered_train_test_image_overlap": len(train_ids & test_ids),
        "filtered_train_dev_holdout_image_overlap": len(train_ids & holdout_ids),
        "filtered_train_test_exact_pose_overlap": len(train_poses & test_poses),
        "filtered_train_dev_holdout_exact_pose_overlap": len(train_poses & holdout_poses),
        "filtered_train_test_quantized_key_overlap": len(overlap_keys),
        "filtered_train_any_holdout_quantized_key_overlap": len(set(train) & protected_keys),
        "filtered_train_test_same_location_count": len(
            {tuple(pose[:2]) for _, pose in train.values()}
            & {tuple(pose[:2]) for _, pose in source_test.values()}
        ),
        "remaining_key_collision_max_abs_pose_delta": np.max(collision_deltas, axis=0).tolist() if collision_deltas else [],
        "duplicate_images_with_heldout": image_overlaps,
        "duplicate_images_after_prior_pose_filter": image_overlaps_before_dedup,
        "excluded_duplicate_image_details": duplicate_details,
        "policy": "Exclude held-out image IDs, exact full poses and byte-identical held-out images; retain different poses in a shared quantized bin. No split reassignment.",
    }
    assert all(leakage[key] == 0 for key in (
        "filtered_train_test_image_overlap", "filtered_train_dev_holdout_image_overlap",
        "filtered_train_test_exact_pose_overlap", "filtered_train_dev_holdout_exact_pose_overlap",
    ))

    original_checks = {}
    adapted_checks = {}
    source_neighbors = neighbor_table(source_train)
    for variant in VARIANTS:
        scope = legacy_scope(variant)
        original = scope["dataloader"](str(layout_root), 128, 128)
        calls = []
        original_rgb = scope["load_rgb"]

        def tracked_rgb(path, *args):
            calls.append(Path(path).name)
            return original_rgb(path, *args)

        scope["load_rgb"] = tracked_rgb
        np.random.seed(20261020)
        images, poses = original.get_item(0, 20, mode="train")
        for filename, pose in zip(calls, poses):
            assert tuple(pose) == pose_rows[int(Path(filename).stem) - 1]
        if variant == "diff":
            for a, b in zip(poses[::2], poses[1::2]):
                assert key_from_pose(b) in source_neighbors[key_from_pose(a)]
        try:
            original.get_item(0, 1, mode="test")
            test_error = None
        except (TypeError, ValueError) as error:
            test_error = f"{type(error).__name__}: {error}"
        assert test_error is not None, "Unexpected original test schema behavior"
        all_test_images, all_test_poses = original.get_all_test(0)
        assert all_test_images.shape == (3, 128, 128, 3)
        original_checks[variant] = {
            "loader_units": original.get_num_ins(), "train_images": len(images),
            "train_shape": list(images.shape), "test_get_item_error": test_error,
            "test_get_all_test_images": len(all_test_images),
            "train_pair_sampling": variant == "diff",
        }
        adapted = adapter if variant == "diff" else SingleSceneAdapter(layout_root, holdout_ids, holdout_poses, variant)
        np.random.seed(20261020)
        train_images, _ = adapted.get_item(20, mode="train")
        test_images, _ = adapted.get_item(20, mode="test")
        adapted_checks[variant] = {"train_images": len(train_images), "test_images": len(test_images),
                                   "train_shape": list(train_images.shape), "test_shape": list(test_images.shape)}

    counts = {"source_train": pair_counts(source_train), "source_test": pair_counts(source_test),
              "prior_pose_filtered_train": pair_counts(pose_filtered),
              "filtered_train": pair_counts(train), "decoded_train_images": loaded["train"],
              "decoded_test_images": loaded["test"], "decoded_filtered_train_images": len(train),
              "invalid_or_missing_images": len(failures), "random_records_checked": len(samples)}
    audit = json.loads(audit_path.read_text())
    def difference(values):
        return {
            "records": values["records"] - audit["counts"]["eligible_after_dev_and_pose_filters"],
            "anchors": values["anchors"] - audit["counts"]["eligible_neighbor_anchors"],
            "directed_pairs": values["directed_pairs"] - audit["counts"]["eligible_directed_pairs"],
        }

    baseline_differences = difference(counts["prior_pose_filtered_train"])
    differences = difference(counts["filtered_train"])
    assert not any(baseline_differences.values()), baseline_differences
    assert before == {str(path): digest(path) for path in protected_files}, "Protected file changed"
    assert len(samples) >= 20
    return {
        "status": "passed" if not any(image_overlaps.values()) else "heldout_image_duplicate_found",
        "device": "cpu", "seed": 20261020,
        "layout_root": str(layout_root), "scene_symlink": str(scene_link), "target": str(scene_link.resolve()),
        "layout_is_raw_unfiltered_view_not_training_manifest": True,
        "scene_identity_evidence": "User confirmed all 30000 images belong to one Habitat scene; original asset handle unknown",
        "group_name_is_placeholder_not_habitat_instance": True,
        "original_key_image_selection_reproduced": selection_matches,
        "original_loader": original_checks, "minimal_adapter": adapted_checks,
        "counts": counts, "difference_from_prior_audit": differences,
        "prior_filter_reproduction_difference": baseline_differences,
        "leakage": leakage, "sample_records": samples,
        "protected_files_unchanged": True, "formal_training_manifest_created": False,
        "training_started": False, "elapsed_seconds": time.perf_counter() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-root", type=Path, default=ROOT / "data/processed/deep_lie_single_scene")
    parser.add_argument("--sample-count", type=int, default=20)
    args = parser.parse_args()
    if args.sample_count < 20:
        parser.error("At least 20 random records per split are required")
    print(json.dumps(verify(args.layout_root.resolve(), args.sample_count), indent=2))
