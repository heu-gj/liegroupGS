"""Publish Step9 data provenance from the audited TRAIN/VAL captures."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from common import ROOT, sha, write_json
from step9_prepare import OUT, RESULTS, SCENES, load

BASELINE = "9a9c50302a4aeed27f6e5fc77cf9f8c724a74e8c"
EXCLUDED = {"office_0", "office_1"}


def inventory(source, nav):
    result = []
    for root in sorted(source.iterdir()):
        if not root.is_dir() or root.name in EXCLUDED:
            continue
        suffixes = Counter(p.suffix.lower() for p in root.rglob("*") if p.is_file())
        assert not set(suffixes) & {".png", ".jpg", ".jpeg", ".npy", ".npz", ".exr", ".tiff"}
        available = {key: (root / path).is_file() for key, path in (
            ("mesh", "mesh.ply"), ("navmesh", "habitat/mesh_semantic.navmesh"),
            ("stage_config", "habitat/replica_stage.stage_config.json"),
            ("ptex_parameters", "textures/parameters.json"),
        )}
        textures = list((root / "textures").glob("*-color-ptex.hdr"))
        assert all(available.values()) and textures and nav[root.name]["navigation_load_passed"]
        selected = root.name in SCENES
        result.append(dict(scene=root.name, **available, ptex_files=len(textures),
                           raw_rgb=False, raw_depth=False, raw_intrinsics=False, raw_6dof=False,
                           raw_train_val=False, needs_mesh_render=True, selected=selected,
                           navmesh_load_passed=True, navigable_area_m2=nav[root.name]["navigable_area_m2"],
                           validated_capture=selected, train_frames=210 if selected else 0,
                           val_frames=45 if selected else 0))
    assert len(result) == len(nav) == 16
    return result


def scene_receipt(scene, nav, reference):
    root = OUT / "data" / scene
    setup = OUT / "capture" / scene
    audit = load(setup / "data_audit.json")
    assert audit["passed"] and audit["split_frames"] == {"train": 210, "val": 45}
    assert audit["train_edges"]["accepted"] > 0 and not audit["train_edges"]["GT_used"]
    files = {}
    for name, key in (("transforms.json", "input_transforms_sha256"),
                      ("train_rgbd_edges.json", "train_edges_sha256"),
                      ("train_rgbd_matching.csv", "train_matching_sha256")):
        path = root / name
        digest = sha(path)
        assert digest == audit[key]
        files[name] = {"path": str(path.relative_to(ROOT)), "sha256": digest}
    meta = load(root / "transforms.json")
    samples = 0
    for row in meta["frames"]:
        if row["split"] == "train":
            depth = np.load(root / row["depth"], allow_pickle=False)[2::5, 2::5]
            samples += int(np.count_nonzero(np.isfinite(depth) & (depth > .2) & (depth < 8)))
    assert samples >= 24000
    return dict(scene=scene, path_relative_to_6dof=str(root.relative_to(ROOT)), files=files,
                intrinsics=meta["K"], image_size_wh=[meta["width"], meta["height"]],
                coordinate_convention=meta["coordinate_convention"],
                split_frame_ids={s: [f["frame_id"] for f in meta["frames"] if f["split"] == s]
                                 for s in ("train", "val")},
                split_trajectory_ids={s: sorted({f["trajectory_id"] for f in meta["frames"] if f["split"] == s})
                                      for s in ("train", "val")},
                training_points_available_to_rgbd_initializer=samples, capture=load(setup / "config.json"),
                capture_rejections=meta["trajectory_rejections"], habitat_version=meta["habitat_version"],
                camera_clearance_checks=meta["collision_checks"], navmesh=nav,
                source_assets=load(setup / "source_assets.json"), data_audit=audit,
                step5a_protocol_sha256=sha(reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--step5a-protocol", type=Path, required=True)
    args = parser.parse_args()
    nav = load(OUT / "replica_navmesh_inventory.json")
    candidates = inventory(args.source.resolve(), nav)
    scenes = [scene_receipt(s, nav[s], args.step5a_protocol) for s in SCENES]
    lock = load(RESULTS / "protocol_lock.json")
    pending = ["lock MLP architecture, parameter parity and equal supervision",
               "lock matched TRAIN gradient calibration and VAL pose-estimation protocols"]
    status = "DATA_READY_PRETRAINING_AUDIT_PENDING"
    lock.update(status=status, phase="data_preparation_complete", resumed_from=BASELINE,
                eligible_new_scenes=list(SCENES), gpu_context_initialized=True,
                capture_context="Habitat-Sim only", pending_before_smoke=pending)
    write_json(RESULTS / "protocol_lock.json", lock)
    write_json(RESULTS / "scene_selection_audit.json", dict(
        status=status, resumed_from=BASELINE, replica_root=str(args.source.resolve()),
        excluded_reused_scenes=sorted(EXCLUDED), candidates=candidates, directly_usable_raw_scenes=0,
        raw_scenes_requiring_capture=16, selected_and_verified_scenes=list(SCENES),
        remaining_mesh_only_scenes=13, test_created=False, test_access=False,
        selection_rule="Choose all three unused offices before capture to match the Step7 scene category. Verify each capture on motion and RGB-D quality.",
        selection_limit="The other 13 navigation meshes loaded and raw assets were inventoried. Full RGB-D capture quality was not measured for them."))
    with (RESULTS / "scene_availability.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=candidates[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(candidates)
    write_json(RESULTS / "train_val_manifest.json", dict(
        data_root_relative_to_6dof=str((OUT / "data").relative_to(ROOT)),
        scene_capture_seeds_are_not_downstream_experiment_seeds=True,
        scenes=scenes, test_created=False, test_access=False))
    write_json(RESULTS / "decision.json", dict(
        status=status, data_conditions_met=True, eligible_scenes=list(SCENES),
        can_start_formal_training=False, remaining_gates=pending + ["next training instruction and passing Smoke"],
        optimizer_steps=0, test_access=False))


if __name__ == "__main__":
    main()
