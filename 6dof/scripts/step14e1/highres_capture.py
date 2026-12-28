"""Re-render archived office_2 sensor transforms with native 640 x 480 PINHOLE RGB.

Use the Step9 Habitat environment. Sensor poses are consumed only here, never saved into RGB bundles.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import habitat_sim
import numpy as np
import quaternion
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_replica_6dof import SIM_FROM_WORLD, make_sim, sha

OUTPUT = ROOT / "outputs/step14E1"
RESULTS = ROOT / "results/step14E1"
LOCK = "696dfe10b95d39432eb8575047719f7634e3a4a2e3d56646c2408bfbe281e755"
SPLIT = ROOT / "results/step9_preflight_replica_recovery_v1/train_val_split_manifest.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs():
    if sha(SPLIT) != LOCK:
        raise ValueError("Step9 split mismatch")
    scene = read(SPLIT)["scenes"]["office_2"]
    root = Path(scene["root"])
    manifest = root / "transforms.json"
    if sha(manifest) != scene["transforms_sha256"]:
        raise ValueError("Invalid transforms manifest")
    meta = read(manifest)
    cap = root.parents[1] / "capture" / "office_2"
    cfg = read(cap / "config.json")
    for key in ("stage_config", "scene_dataset_config"):
        cfg[key] = cap / Path(cfg[key]).name
    assert sha(cfg["stage_config"]) == meta["local_stage_override_sha256"]
    assert cfg["scene"] == meta["scene_id"] == "office_2"
    assert cfg["seed"] == meta["seed"] == scene["capture_seed"] == 9202
    assert meta["habitat_version"] == habitat_sim.__version__
    assert cfg["hfov_deg"] == 80 and (meta["width"], meta["height"]) == (160, 120)
    np.testing.assert_array_equal(SIM_FROM_WORLD, meta["T_sim_from_canonical_world"])
    rec = read(cap / "source_assets.json")
    src = Path(meta["source_root"]) / meta["scene_id"]
    checks = {}
    for key, rel in (("mesh_sha256", "mesh.ply"), ("navmesh_sha256", "habitat/mesh_semantic.navmesh"),
                     ("texture_parameters_sha256", "textures/parameters.json")):
        checks[rel] = sha(src / rel)
        assert checks[rel] == rec[key]
    for tex in rec["ptex_files"]:
        rel = "textures/" + tex["file"]
        assert (src / rel).stat().st_size == tex["bytes"]
        checks[rel] = sha(src / rel)
    frames = {f["frame_id"]: f for f in meta["frames"]}
    groups = {}
    for split, tracks in scene["split"].items():
        group = []
        for name in sorted(tracks):
            for i, key in enumerate(tracks[name]):
                row = frames[key]
                assert (row["split"], row["trajectory_id"], row["trajectory_frame"]) == (split, name, i)
                np.testing.assert_allclose(np.array(row["T_c2w"]) @ row["T_w2c"], np.eye(4), atol=1e-10)
                np.testing.assert_allclose(np.array(row["T_c2w_habitat_opengl"]) @ np.diag([1, -1, -1, 1]),
                                           row["T_c2w"], atol=1e-10)
                assert sha(root / row["rgb"]) == row["rgb_sha256"]
                group.append(row)
        groups[split] = group
    used = [f["frame_id"] for group in groups.values() for f in group]
    assert sorted(used) == sorted(frames) and len(used) == 255
    return root, cfg, meta, groups, checks


def camera(width, height, hfov):
    f = width / (2 * np.tan(np.deg2rad(hfov) / 2))
    return np.array([[f, 0., width / 2], [0., f, height / 2], [0., 0., 1.]])


def capture(cfg, groups, root, output):
    """Capture RGB at native resolution and check every sensor matrix before writing."""
    simulator = make_sim(cfg)
    reports = {}
    rows = []
    k = camera(cfg["width"], cfg["height"], cfg["hfov_deg"])
    try:
        agent = simulator.initialize_agent(0)
        for split, group in groups.items():
            start = time.perf_counter()
            bundle = output / f"highres_{split}.npz"
            ids = np.array([row["frame_id"] for row in group], dtype=np.int64)
            rgb = np.empty((len(ids), cfg["height"], cfg["width"], 3), dtype=np.uint8)
            for i, frame in enumerate(group):
                pose = SIM_FROM_WORLD @ np.array(frame["T_c2w_habitat_opengl"])
                state = habitat_sim.AgentState()
                state.position = pose[:3, 3].astype(np.float32)
                state.rotation = quaternion.from_rotation_matrix(pose[:3, :3])
                agent.set_state(state)
                sensor = agent.get_state().sensor_states["rgb"]
                rot = quaternion.as_rotation_matrix(sensor.rotation)
                rerr = float(np.abs(rot - pose[:3, :3]).max())
                terr = float(np.linalg.norm(sensor.position - pose[:3, 3]))
                if rerr > 2e-6 or terr > 1e-6:
                    raise ValueError((frame["frame_id"], terr, rerr))
                native = simulator.get_sensor_observations()["rgb"][..., :3]
                assert native.shape == rgb.shape[1:] and native.dtype == rgb.dtype
                rgb[i] = native
                with Image.open(root / frame["rgb"]) as old:
                    ref = np.asarray(old, dtype=np.float32)
                # A downsampled preview checks view correspondence only. It never feeds a model.
                reduced = native.reshape(120, 4, 160, 4, 3).mean((1, 3))
                rows.append(dict(split=split, frame_id=frame["frame_id"], track=frame["trajectory_id"],
                                 trajectory_frame=frame["trajectory_frame"], center_error_m=terr,
                                 rotation_max_abs_error=rerr, lowres_box_mae_uint8=float(np.abs(ref - reduced).mean()),
                                 native_rgb_sha256=hashlib.sha256(rgb[i].tobytes()).hexdigest()))
            if bundle.exists():
                raise FileExistsError(bundle)
            tmp = bundle.with_suffix(".new.npz")
            np.savez(tmp, ids=ids, rgb=rgb, K=k)
            with np.load(tmp, allow_pickle=False) as z:
                assert set(z.files) == {"ids", "rgb", "K"}
                for name, data in (("ids", ids), ("rgb", rgb), ("K", k)):
                    np.testing.assert_array_equal(data, z[name])
            tmp.replace(bundle)
            errs = [v["lowres_box_mae_uint8"] for v in rows if v["split"] == split]
            reports[split] = dict(name=bundle.name, sha256=sha(bundle), shape=list(rgb.shape),
                                  seconds=time.perf_counter() - start, lowres_box_mae_uint8_mean=float(np.mean(errs)),
                                  lowres_box_mae_uint8_max=float(np.max(errs)))
            print(split, reports[split], flush=True)
    finally:
        simulator.close()
    return k, rows, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, help="Physical GPU index for EGL")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    root, cfg, meta, groups, checks = inputs()
    old_k = camera(160, 120, cfg["hfov_deg"])
    np.testing.assert_allclose(old_k, meta["K"], rtol=0, atol=1e-10)
    cfg.update(width=640, height=480, physical_gpu=args.gpu)
    k, rows, reports = capture(cfg, groups, root, OUTPUT)
    np.testing.assert_allclose(k, np.diag([4., 4., 1.]) @ old_k, rtol=0, atol=1e-10)
    with (RESULTS / "highres_frames.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = dict(native_renderer="Habitat-Sim PINHOLE", habitat_sim=habitat_sim.__version__,
                  scene=cfg["scene"], gpu=args.gpu, hfov_deg=cfg["hfov_deg"], seed=cfg["seed"],
                  split_sha256=LOCK, transforms_sha256=sha(root / "transforms.json"), assets_sha256=checks,
                  K=k.tolist(), output=reports, center_error_max_m=max(row["center_error_m"] for row in rows),
                  rotation_max_abs_error=max(row["rotation_max_abs_error"] for row in rows),
                  archived_frame_count=len(rows), pixel_centers="u+0.5, v+0.5", depth_exported=False,
                  poses_exported=False, low_resolution_box_filter="QC only, mean absolute uint8 error per channel.")
    with (RESULTS / "highres_capture.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
