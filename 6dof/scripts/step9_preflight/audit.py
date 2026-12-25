"""Audit the 16 migrated Replica scenes and verify the prepared office captures."""
import argparse
from collections import Counter
import importlib.metadata
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import ROOT, sha, write_json
from run_po3dgs_6dof import ReplicaDataset, initialize, noisy_cameras, render_gaussians, render_loss
from src.cameras.se3 import inverse, update_pose
from src.se3_deeplie_v1.representation import PoseRepresentation
from step6C3_2_c2_paired_baseline_v1.shared import table
from step7a_constraints import Observations, PoseConstraints
from step9_prepare import check_capture, connectivity, rotation_degrees, stats
from prepared import load_capture, read, read_train_edges

NAME = "step9_preflight_replica_recovery_v1"
CONFIG = ROOT / "configs" / NAME / "protocol.json"
COLORS = {"train": "#3B708D", "val": "#B55743"}


class PreparedReplica(ReplicaDataset):
    def __init__(self, root, manifest, split):
        if split not in {"train", "val"}:
            raise ValueError("PreparedReplica accepts TRAIN or VAL only")
        self.root, self.metadata = root, manifest
        self.K = np.asarray(manifest["K"], dtype=np.float32)
        self.width, self.height = manifest["width"], manifest["height"]
        self.frames = [f for f in manifest["frames"] if f["split"] == split]


def inventory(root, protocol, runtime):
    data = []
    for scene in sorted(root.iterdir()):
        if not scene.is_dir() or scene.name in protocol["excluded_scenes"]:
            continue
        directories = {p.name.lower() for p in scene.rglob("*") if p.is_dir()}
        files = {p.name.lower() for p in scene.rglob("*") if p.is_file()}
        row = {
            "scene": scene.name, "mesh": (scene / "mesh.ply").is_file(),
            "navmesh": (scene / "habitat/mesh_semantic.navmesh").is_file(),
            "stage": (scene / "habitat/replica_stage.stage_config.json").is_file(),
            "ptex_parameters": (scene / "textures/parameters.json").is_file(),
            "ptex_texture_count": len(list((scene / "textures").glob("*-color-ptex.hdr"))),
            "navmesh_load_passed": runtime["navmeshes"][scene.name]["loaded"],
            "navigable_area_m2": runtime["navmeshes"][scene.name]["area_m2"],
            "raw_rgb_detected": bool({"rgb", "images", "color"} & directories),
            "raw_depth_detected": "depth" in directories,
            "raw_intrinsics_detected": bool({"intrinsics.json", "intrinsics.txt", "transforms.json"} & files),
            "raw_6dof_detected": bool({"poses", "trajectory", "trajectories"} & directories or
                                      {"transforms.json", "traj.txt", "poses.txt", "trajectory.txt"} & files),
            "raw_train_val_detected": {"train", "val"}.issubset(directories),
        }
        if any(row[field] for field in row if field.startswith("raw_")):
            raise ValueError(f"Unexpected raw capture asset in {scene}; audit separately")
        data.append(row)
    return data


def probe_interfaces(train, graph, cfg):
    device = torch.device("cuda:0")
    gt = torch.from_numpy(np.stack([train.camera(i) for i in range(len(train))])).to(device)
    noisy, _ = noisy_cameras(gt, cfg)
    gaussians = initialize(train, noisy, cfg).requires_grad_(False)
    edges = Observations.__new__(Observations)
    edges.set_edges(train, device, graph["edges"], "already_verified", graph["pnp_source"], graph["candidates"])
    tangent = torch.zeros((len(train), 6), dtype=torch.float32, device=device, requires_grad=True)
    # Untrained C1-shaped parameters exercise the interface only. No optimizer exists.
    centered = gt[:, :3, 3] - gt[:, :3, 3].mean(0)
    encoder = PoseRepresentation("C", gt[:, :3, 3].mean(0),
                                 centered.square().sum(-1).mean().sqrt()).to(device).eval().requires_grad_(False)
    with torch.no_grad():
        latent = encoder(gt)
        rms = float((latent - latent.mean(0)).square().sum(-1).mean().sqrt())
    intrinsic = torch.tensor(train.K, device=device)
    camera = update_pose(noisy[0], tangent[0])
    rendered = render_gaussians(gaussians.values(), camera, intrinsic, train.width, train.height)[0]
    target = torch.from_numpy(train.image(0))[None].to(device)
    photo, _ = render_loss(rendered, target, cfg["loss_dssim_weight"])
    pose = update_pose(noisy, tangent)
    ti, tj = pose[edges.i], pose[edges.j]
    convention = float(((ti @ edges.z @ inverse(ti)) @ ti - ti @ edges.z).detach().abs().max())
    _, terms = PoseConstraints(edges, 1., encoder, rms, 1.).loss(photo, noisy, tangent)
    gradients = {}
    for name, loss in {"photo": photo, **terms}.items():
        grad, = torch.autograd.grad(loss, tangent, retain_graph=True)
        gradients[name] = {"loss_finite": bool(torch.isfinite(loss)),
                           "pose_gradient_finite": bool(torch.isfinite(grad).all()),
                           "pose_gradient_norm": float(grad.norm())}
    passed = all(r["loss_finite"] and r["pose_gradient_finite"] and r["pose_gradient_norm"] > 0
                 for r in gradients.values()) and convention < 1e-5
    return {"passed": passed, "camera_frame_id": train.frames[0]["frame_id"],
            "gaussians": len(gaussians.xyz), "model_parameters_frozen": True,
            "left_action_convention_max_abs": convention, "terms": gradients}


def figures(output, inventory_rows, trajectories, motions, scenes):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.savefig(output / name, dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    columns = ("mesh", "navmesh_load_passed", "stage", "ptex_parameters", "prepared_rgbd", "prepared_edges")
    values = [[bool(row[key]) for key in columns] for row in inventory_rows]
    ax.imshow(values, vmin=0, vmax=1, cmap=matplotlib.colors.ListedColormap(["#E8E9EB", "#398172"]))
    ax.set(xticks=range(len(columns)), xticklabels=["Mesh", "Navmesh\nloaded", "Stage", "Ptex", "Prepared\nRGB-D", "TRAIN\nedges"],
           yticks=range(len(values)), yticklabels=[r["scene"] for r in inventory_rows])
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(j, i, "Yes" if value else "—", ha="center", va="center", color="white" if value else "#4D535B")
    save(fig, "scene_asset_completeness.png")

    fig, axes = plt.subplots(1, len(scenes), figsize=(11, 3.7), layout="constrained")
    for ax, scene in zip(axes, scenes):
        for split in ("train", "val"):
            for i, path in enumerate(trajectories[scene][split]):
                ax.plot(path[:, 0], path[:, 2], color=COLORS[split], alpha=.8, label=split.upper() if i == 0 else None)
                ax.scatter(path[0, 0], path[0, 2], color=COLORS[split], s=9)
        ax.set(title=scene, xlabel="World X (m)", ylabel="World Z (m)", aspect="equal")
    axes[0].legend(frameon=False)
    save(fig, "candidate_camera_trajectories.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    labels = [f"{scene}\n{split.upper()}" for scene in scenes for split in ("train", "val")]
    for j, (ax, title) in enumerate(zip(axes, ("Adjacent translation (m)", "Adjacent rotation (°)"))):
        samples = [np.concatenate(motions[scene][split][j]) for scene in scenes for split in ("train", "val")]
        boxes = ax.boxplot(samples, patch_artist=True, showfliers=False)
        for i, box in enumerate(boxes["boxes"]):
            box.set_facecolor(COLORS["train" if i % 2 == 0 else "val"])
            box.set_alpha(.6)
        ax.set(xticks=range(1, len(samples)+1), xticklabels=labels, ylabel=title)
    save(fig, "scene_motion_distributions.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica-root", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--runtime-probe", type=Path, required=True)
    args = parser.parse_args()

    protocol, runtime = read(CONFIG), read(args.runtime_probe)
    scene_rows = inventory(args.replica_root, protocol, runtime)
    if len(scene_rows) != 16 or not all(row["navmesh_load_passed"] for row in scene_rows):
        raise ValueError("The migrated 16-scene inventory did not pass navmesh loading")
    assets, edge_rows, traj_rows = [], [], []
    camera, formats, splits = {}, {}, {}
    trajectories, motions, probes = {}, {}, {}
    scenes = protocol["prepared_candidates"]
    cfg = read(ROOT / "configs/replica_6dof_baseline.yaml")
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(0)
    torch.manual_seed(0)
    for row in scene_rows:
        scene = row["scene"]
        row.update(prepared_rgbd=scene in scenes, prepared_edges=scene in scenes)
        status = "prepared_verified" if scene in scenes else "mesh_capture_pending"
        asset_row = {"scene": scene, "status": status, "mesh_capture_required_from_raw": True,
                     "has_rgb": False, "has_depth": False, "has_intrinsics": False, "has_6dof": False,
                     "has_train_val_split": False, "frame_count": 0, "trajectory_count": 0}
        assets.append(asset_row)
        if scene not in scenes:
            camera[scene] = {"status": status}
            formats[scene] = {"status": status}
            edge_rows.append({"scene": scene, "status": status, "accepted": 0, "candidates": 0})
            continue

        root = args.prepared_root / "data" / scene
        receipt = read(args.prepared_root / "capture" / scene / "data_audit.json")
        manifest = load_capture(root, receipt)
        manifest, groups, audit = check_capture(root)
        assert audit["passed"]
        render = runtime["renders"][scene]
        assert render["rgb_wh"] == [manifest["width"], manifest["height"]]
        assert render["split"] == "train" and render["rgb_std"] >= 15 and render["valid_depth_fraction"] >= .98
        edge_doc = read_train_edges(root, receipt)
        assert sha(root / "train_rgbd_matching.csv") == receipt["train_matching_sha256"]
        by_frame = {r["frame_id"]: r for r in manifest["frames"]}
        assert len(edge_doc["edges"]) == edge_doc["accepted"]
        counts = Counter()
        for edge in edge_doc["edges"]:
            a, b = (by_frame[edge[key]] for key in ("frame_i", "frame_j"))
            assert a["split"] == b["split"] == "train" and a["trajectory_id"] == b["trajectory_id"] == edge["trajectory_id"]
            assert b["trajectory_frame"] - a["trajectory_frame"] == edge["temporal_offset"]
            transform = np.asarray(edge["T_ij_obs"])
            assert transform.shape == (4, 4) and np.isfinite(transform).all()
            rotation = transform[:3, :3]
            assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7) and abs(np.linalg.det(rotation)-1) < 1e-7
            assert np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7)
            counts[edge["edge_id"]] += 1
        assert counts and max(counts.values()) == 1
        components = {track: connectivity(group, [(e["frame_i"], e["frame_j"]) for e in edge_doc["edges"]
                                                  if e["trajectory_id"] == track])
                      for track, group in groups.items() if group[0]["split"] == "train"}
        assert components == edge_doc["connected_components_by_train_trajectory"]
        edge_rows.append({"scene": scene, "status": "verified_TRAIN_only", "accepted": edge_doc["accepted"],
                          "candidates": edge_doc["candidates"], "adjacent_accepted": edge_doc["by_offset"]["1"]["accepted"],
                          "adjacent_candidates": edge_doc["by_offset"]["1"]["candidates"],
                          "cameras_with_edges": edge_doc["train_cameras_with_edges"],
                          "connected_train_trajectories": sum(v == [15] for v in components.values()),
                          "train_trajectories_without_edges": sum(v == [1]*15 for v in components.values()),
                          "median_reprojection_rmse_px": edge_doc["quality"]["rmse"]["median"],
                          "median_pnp_inliers": edge_doc["quality"]["inliers"]["median"],
                          "gt_used": False, "graph_sha256": receipt["train_edges_sha256"]})
        coordinates = manifest["coordinate_convention"]
        camera[scene] = {"status": status, "valid_se3": True, "coordinate_convention": coordinates,
                         "split_frames": audit["split_frames"], "split_trajectories": audit["split_trajectories"],
                         "near_duplicate_train_val": audit["near_duplicate_train_val"], "coverage": audit["coverage"]}
        formats[scene] = {"status": status, "resolution_wh": [manifest["width"], manifest["height"]],
                          "intrinsics": manifest["K"], "rgb_format": "8-bit RGB PNG",
                          "depth_format": "float32 NumPy NPY", "depth_unit": "meter, camera optical-axis depth",
                          "rgb_depth_sha256_checked": True, "rerender_probe": runtime["renders"][scene]}
        splits[scene] = {"root": str(root.resolve()), "capture_seed": manifest["seed"],
                         "transforms_sha256": receipt["input_transforms_sha256"],
                         "train_edges_sha256": receipt["train_edges_sha256"], "split": {}}
        trajectories[scene], motions[scene] = {}, {}
        for split in ("train", "val"):
            selection = {track: items for track, items in groups.items() if items[0]["split"] == split}
            splits[scene]["split"][split] = {track: [r["frame_id"] for r in frames] for track, frames in selection.items()}
            trajectories[scene][split], motions[scene][split] = [], ([], [])
            for track, frames in selection.items():
                poses = np.asarray([frame["T_c2w"] for frame in frames])
                path, rot = poses[:, :3, 3], poses[:, :3, :3]
                t = np.linalg.norm(np.diff(path, axis=0), axis=-1)
                r = rotation_degrees(rot[:-1], rot[1:])
                trajectories[scene][split].append(path)
                motions[scene][split][0].append(t)
                motions[scene][split][1].append(r)
                traj_rows.append({"scene": scene, "split": split, "trajectory": track, "frame_count": len(frames),
                                  "path_translation_m": float(t.sum()), "path_rotation_deg": float(r.sum()),
                                  "adjacent_translation_median_m": stats(t)["median"],
                                  "adjacent_rotation_median_deg": stats(r)["median"]})
        asset_row.update(has_rgb=True, has_depth=True, has_intrinsics=True, has_6dof=True,
                         has_train_val_split=True, frame_count=len(manifest["frames"]), trajectory_count=len(groups),
                         width=manifest["width"], height=manifest["height"], depth_dtype="float32", depth_unit="m",
                         pose_convention="OpenCV T_c2w, canonical native navmesh Y-up")
        probes[scene] = probe_interfaces(PreparedReplica(root, manifest, "train"), edge_doc, cfg)
        if not probes[scene]["passed"]:
            raise ValueError(f"Step7 read-only interface probe failed in {scene}")
        print(scene, "TRAIN/VAL verified,", edge_doc["accepted"], "TRAIN edges; interface:", probes[scene]["passed"])

    output = ROOT / "results" / NAME
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in (
        ("scene_inventory.csv", scene_rows), ("scene_asset_availability.csv", assets),
        ("trajectory_statistics.csv", traj_rows), ("rgbd_edge_availability.csv", edge_rows),
    ):
        table(output / filename, rows)
    write_json(output / "camera_pose_audit.json", camera)
    write_json(output / "rgbd_format_audit.json", formats)
    write_json(output / "train_val_split_manifest.json",
               {"split_policy": protocol["split"], "test_generated_or_read": False, "scenes": splits})
    write_json(output / "scene_selection.json", {"raw_scene_count": len(scene_rows), "raw_direct_use": 0,
                "raw_requires_mesh_capture": len(scene_rows), "prepared_ready_scenes": scenes,
                "pending_capture_count": len(scene_rows)-len(scenes), "selection_basis": protocol["selection_basis"],
                "test_access": False, "formal_training_ready": False})
    write_json(output / "code_compatibility_report.json", {
        "Habitat-Sim": runtime["habitat_sim"], "capture_probes": runtime["renders"],
        "navmesh_probe": runtime["navmeshes"], "gsplat": importlib.metadata.version("gsplat"),
        "GPU": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "checks": probes, "ReplicaDataset": "Read-only TRAIN/VAL adapter reuses RGB/NPY/camera methods.",
        "observations": "Load verified TRAIN RGB-D archive via Step7 Observations.set_edges, using measured Z.",
        "C1": "Existing untrained architecture used only to verify frozen differentiability and action convention.",
        "G1": "Existing photo and SE(3) geometry losses tested.",
        "MLP": "Separate differentiable prior interface and equal-supervision/parameter parity checks pending.",
        "optimizer_steps": 0, "test_access": False})
    figures(output, scene_rows, trajectories, motions, scenes)


if __name__ == "__main__":
    main()
