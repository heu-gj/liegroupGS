"""Load all candidate navmeshes and render one saved TRAIN camera per prepared scene."""
import argparse
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import habitat_sim
import numpy as np
import quaternion

from generate_replica_6dof import SIM_FROM_WORLD, make_sim
from common import write_json
from prepared import load_capture, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-root", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    data = {"habitat_sim": habitat_sim.__version__, "gpu_index": args.gpu, "navmeshes": {}, "renders": {}}
    for path in sorted(args.replica_root.iterdir()):
        if not path.is_dir() or path.name in {"office_0", "office_1"}:
            continue
        pf = habitat_sim.PathFinder()
        ok = pf.load_nav_mesh(str(path / "habitat/mesh_semantic.navmesh"))
        data["navmeshes"][path.name] = {
            "loaded": bool(ok), "area_m2": float(pf.navigable_area) if ok else None,
            "bounds_m": [np.asarray(v).tolist() for v in pf.get_bounds()] if ok else None,
        }
    for scene in ("office_2", "office_3", "office_4"):
        root = args.prepared_root / "data" / scene
        receipt = read(args.prepared_root / "capture" / scene / "data_audit.json")
        manifest = load_capture(root, receipt)
        frame = next(f for f in manifest["frames"] if f["split"] == "train")
        pose = SIM_FROM_WORLD @ np.asarray(frame["T_c2w_habitat_opengl"])
        source = args.replica_root / scene
        with tempfile.TemporaryDirectory(prefix="step9-habitat-") as scratch:
            scratch = Path(scratch)
            stage = scratch / "scene.stage_config.json"
            config = scratch / "replica.scene_dataset_config.json"
            write_json(stage, {"render_asset": str(source / "mesh.ply"),
                               "collision_asset": str(source / "mesh.ply"),
                               "nav_asset": str(source / "habitat/mesh_semantic.navmesh"),
                               "up": [0, 1, 0], "front": [0, 0, -1], "shader_type": "flat"})
            write_json(config, {"stages": {"paths": {".json": [stage.name]}},
                                "scene_instances": {"default_attributes": {"default_lighting": "no_lights"}}})
            simulator = make_sim({"stage_config": stage, "scene_dataset_config": config,
                                  "replica_root": str(args.replica_root), "scene": scene,
                                  "physical_gpu": args.gpu, "seed": manifest["seed"],
                                  "height": manifest["height"], "width": manifest["width"], "hfov_deg": 80.})
            try:
                agent = simulator.initialize_agent(0)
                state = habitat_sim.AgentState()
                state.position = pose[:3, 3].astype(np.float32)
                state.rotation = quaternion.from_rotation_matrix(pose[:3, :3])
                agent.set_state(state)
                obs = simulator.get_sensor_observations()
                depth = obs["depth"]
                valid = np.isfinite(depth) & (depth > .15) & (depth < 20)
                archived = np.load(root / frame["depth"], allow_pickle=False)
                data["renders"][scene] = {"frame_id": frame["frame_id"], "split": "train",
                    "rgb_wh": list(obs["rgb"].shape[:2][::-1]),
                    "rgb_std": float(obs["rgb"][..., :3].std()), "valid_depth_fraction": float(valid.mean()),
                    "depth_dtype": str(depth.dtype), "max_abs_depth_difference_m": float(np.abs(depth-archived).max())}
            finally:
                simulator.close()
    write_json(args.output, data)


if __name__ == "__main__":
    main()
