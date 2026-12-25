"""Capture one new scene with the historical Habitat RGB-D pipeline."""
import argparse
from pathlib import Path

import habitat_sim

from generate_replica_6dof import ROOT, capture, read_config, sha, write_json

NAME = "step9_deeplie_vs_mlp_structural_validation_v1"
SEEDS = {"office_2": 9202, "office_3": 9203, "office_4": 9204}


def inventory_navmeshes(source, run):
    rows = {}
    for root in sorted(source.iterdir()):
        if not root.is_dir() or root.name in {"office_0", "office_1"}:
            continue
        finder = habitat_sim.PathFinder()
        loaded = finder.load_nav_mesh(str(root / "habitat/mesh_semantic.navmesh"))
        rows[root.name] = {
            "navigation_load_passed": bool(loaded),
            "navigable_area_m2": float(finder.navigable_area) if loaded else None,
            "bounds_m": [list(v) for v in finder.get_bounds()] if loaded else None,
        }
    write_json(ROOT / run / "replica_navmesh_inventory.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scene", choices=SEEDS)
    mode.add_argument("--inventory", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    run = Path("outputs") / NAME
    if args.inventory:
        inventory_navmeshes(source, run)
        return
    raw = source / args.scene
    setup = run / "capture" / args.scene
    stage = setup / "replica.stage_config.json"
    dataset = run / "data" / args.scene
    write_json(ROOT / stage, {
        "render_asset": str(raw / "mesh.ply"), "collision_asset": str(raw / "mesh.ply"),
        "nav_asset": str(raw / "habitat/mesh_semantic.navmesh"),
        "up": [0, 1, 0], "front": [0, 0, -1], "shader_type": "flat",
    })
    scene_config = setup / "replica.scene_dataset_config.json"
    write_json(ROOT / scene_config, {
        "stages": {"paths": {".json": [stage.name]}},
        "scene_instances": {"default_attributes": {"default_lighting": "no_lights"}},
    })
    cfg = dict(read_config(), version=NAME, scene=args.scene, replica_root=str(source),
               stage_config=str(stage), scene_dataset_config=str(scene_config),
               output_dir=str(setup), dataset_dir=str(dataset), seed=SEEDS[args.scene],
               physical_gpu=args.gpu, trajectory_count=17, split_trajectory_counts=[14, 3, 0],
               capture_floor_y=None, avoid_cross_split_near_poses=True,
               capture_manifest=str(setup / "capture_manifest.json"))
    write_json(ROOT / setup / "config.json", cfg)
    capture(cfg, probe=args.probe)
    if not args.probe:
        write_json(ROOT / setup / "source_assets.json", {
            "mesh_sha256": sha(raw / "mesh.ply"),
            "navmesh_sha256": sha(raw / "habitat/mesh_semantic.navmesh"),
            "texture_parameters_sha256": sha(raw / "textures/parameters.json"),
            "ptex_files": [{"file": p.name, "bytes": p.stat().st_size}
                           for p in sorted((raw / "textures").glob("*-color-ptex.hdr"))],
        })


if __name__ == "__main__":
    main()
