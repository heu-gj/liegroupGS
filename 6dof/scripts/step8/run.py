"""Run Step8 with frozen Step7 assets. No optimizer is constructed."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_po3dgs_6dof import ROOT, np, pose_errors, sha, state_digest, torch, write_json
from run_step7a_deeplie_3dgs import FrozenReplica
from run_step7b import CONFIG as STEP7B_CONFIG, Office1Observations, office1_manifest
from step6C3_2_c2_paired_baseline_v1.shared import git, read, require
from step7a_constraints import Observations
from step7a_report import read_rows
from step7b_report import HISTORICAL, STEP7A, run_folder

from probes import (auxiliary_gradients, correction_tables, gradient_tables, latent_scale,
                    photo_gradients, probe_edges)
from report import deliver

NAME = "step8_c1_c2_downstream_mechanism_v1"
BASELINE = "8d2cd16364e050f786a46f2a3af1149b2577775a"
STEP7B = "step7B_five_cell_multiseed_v1"
FOCUS_STEPS = (650, 1000, 1500, 2000, 2500, 3000)


class Assets:
    def __init__(self):
        self.paths = {}
        self.missing = []

    def record(self, path, expected=None):
        path = Path(path).resolve()
        if path not in self.paths:
            self.paths[path] = sha(path)
        if expected is not None:
            require(self.paths[path] == expected, f"Stored SHA-256 differs for {path}")
        return path

    def attempt(self, scope, operation, *args):
        try:
            return operation(*args)
        except FileNotFoundError as error:
            self.missing.append({"scope": scope, "path": str(error.filename or error)})
            print(f"Missing {scope}: {error}", flush=True)
            return None


def load_core(source, assets):
    step6 = assets.record(source / "6dof/scripts/step6A_relative_sequence_v1/core.py")
    bundle = source / "6dof/outputs/se3_deeplie_pretrain_v1"
    for name in ("frozen_data.pt", "protocol_freeze.json", "data_sampling_manifest.json"):
        assets.record(bundle / name)
    spec = importlib.util.spec_from_file_location("step8_frozen_core", step6)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.load_data()[1]


def scene_inputs(scene, poses, source, protocol, cfg, device, assets):
    train, val = (poses[scene, split] for split in ("train", "val"))
    step5a = source / "6dof/outputs/rgbd_se3_pose_graph_pilot_v1"
    if scene == "office_0":
        path = source / "6dof" / cfg["dataset_dir"]
        index = read(assets.record(step5a / "estimator_input_train_val_rgbd_only.json"))
        require(not index["test_frames_included"] and not index["pose_fields_included"],
                "Wrong Step5A input manifest")
        folder = step5a / "observations"
        manifest = read(assets.record(folder / "rgbd_edge_manifest.json"))
        quality = {r["edge_id"]: {"pnp_inliers": r["pnp_inliers"], "inlier_ratio": r["inlier_ratio"],
                                 "reprojection_rmse_px": r["reprojection_rmse_px"]}
                   for r in manifest["edges"] if r["split"] == "train"}
    else:
        path = source / "6dof" / protocol["office_1_dataset"]
        index = office1_manifest(path, train, val)
        folder = source / "6dof" / protocol["office_1_observations"]
        audit = read_rows(assets.record(folder / "rgbd_edge_audit.csv"))
        quality = {r["edge_id"]: {"pnp_inliers": int(r["full_inliers"]), "inlier_ratio": float(r["full_ratio"]),
                                 "reprojection_rmse_px": float(r["full_rmse"])}
                   for r in audit if r["scene"] == scene and r["split"] == "train" and r["full_accepted"] == "True"}
    data = FrozenReplica(path, index, "train", train)
    require(len(data) == 210, "Unexpected TRAIN camera count")
    edge_type, edge_path = (Observations, step5a) if scene == "office_0" else (Office1Observations, folder)
    edges = assets.attempt(f"{scene} RGB-D observations", edge_type, edge_path, data, device)
    metadata = []
    if edges is not None:
        name = folder / ("rgbd_edge_manifest.json" if scene == "office_0" else "pnp_edges_train_val.json")
        assets.record(name, edges.provenance["manifest_sha256"])
        metadata = [{"edge_id": name, "frame_i": data.frames[i]["frame_id"], "frame_j": data.frames[j]["frame_id"],
                     "trajectory": data.frames[i]["trajectory_id"],
                     "temporal_offset": data.frames[j]["trajectory_frame"] - data.frames[i]["trajectory_frame"],
                     **quality[name]} for name, i, j in zip(edges.provenance["edge_ids"], edges.i.tolist(), edges.j.tolist())]
    gt = torch.from_numpy(np.stack(data.poses)).to(device=device, dtype=torch.float32)
    return train, val, data, gt, edges, metadata


def initial_paths(scene, seed, a, b):
    if (scene, seed) == HISTORICAL:
        root = a / "outputs" / STEP7A
        return root / "initial_gaussians.pt", root / "noisy_train_cameras.pt"
    path = b / "outputs" / STEP7B / scene / "shared_initialization.pt"
    return path, path


def historical_initial(paths, data, locked, device, assets):
    p, q = paths
    # Load independently so the absence of Gaussian state only disables photo gradients.
    def load(path):
        return torch.load(assets.record(path), map_location=device, weights_only=True)

    state = assets.attempt("initial Gaussians", load, p)
    noise = state if p == q else assets.attempt("initial cameras", load, q)
    state = (state["initial_state"] if p == q else state) if state is not None else None
    if state is not None:
        require(state_digest(state) == locked["initial_gaussian_digest"], "Initial Gaussian digest changed")
    if noise is None:
        return state, None
    poses = noise["noise"] if p == q else noise["T_c2w"]
    ids = noise["frame_ids"]
    require(ids == [f["frame_id"] for f in data.frames] and
            state_digest({"camera": poses}) == locked["initial_cameras_sha256"], "Initial camera digest changed")
    return state, poses


def prior(source, core, train, scene, seed, method, receipt, device, assets):
    if method == "C1":
        path = source / f"6dof/outputs/MS_SE3_DeepLie/step6A_relative_sequence_v1/formal/{scene}/seed{seed}/C1/step5000.pt"
    elif (scene, seed) == HISTORICAL:
        path = source / "6dof/outputs/MS_SE3_DeepLie/step6C3_2c_historical_a100_replay_v1/checkpoints/step5000.pt"
    else:
        manifest = ROOT / f"results/step6C3_2_c2_paired_baseline_v1/training/{scene}/seed{seed}/checkpoint_manifest.json"
        path = Path(read(assets.record(manifest))["checkpoints"][-1]["path"])
    saved = torch.load(assets.record(path, receipt["sha256"]), map_location="cpu", weights_only=True)
    require((saved["scene"], saved["seed"], saved["step"], saved["method"]) ==
            (scene, seed, 5000, receipt["method"]), "DeepLie checkpoint identity mismatch")
    model = core.PoseRepresentation("C", **core.normalizer(train))
    norm = {k: v.clone() for k, v in model.normalizer.state_dict().items()}
    model.load_state_dict(saved["model"], strict=True)
    require(all(torch.equal(v, model.normalizer.state_dict()[k]) for k, v in norm.items()),
            "DeepLie checkpoint normalizer mismatch")
    model.eval().requires_grad_(False)
    scale = latent_scale(model, train["T"].float())
    require(np.isclose(scale, receipt["train_latent_rms"], rtol=1e-6), "Step7 TRAIN scale mismatch")
    return model.to(device), receipt["train_latent_rms"]


def saved_pose(folder, stage, record, frames, device, assets):
    file = folder / f"optimized_train_poses_{stage}.json"
    legacy = folder / "optimized_train_poses.json"
    # Prefer full logged matrices, and verify them against the model checkpoint when available.
    payload = None
    if file.exists():
        payload = read(assets.record(file))
    elif legacy.exists():
        doc = read(assets.record(legacy))
        payload = {**doc[stage], "frame_ids": doc["frame_ids"]}
    matrices = torch.tensor(payload["T_c2w"], device=device, dtype=torch.float32) if payload else None
    if payload:
        require(payload["frame_ids"] == [f["frame_id"] for f in frames] and payload["step"] == record["step"],
                "Optimized pose archives differ")
    def checkpoint():
        state = torch.load(assets.record(record["path"], record["sha256"]), map_location="cpu", weights_only=True)
        require(state["step"] == record["step"], "Wrong 3DGS checkpoint step")
        return state["camera_c2w"].to(device)
    loaded = assets.attempt(f"{folder.name} {stage} 3DGS checkpoint", checkpoint)
    if matrices is not None and loaded is not None:
        require(torch.equal(matrices, loaded), "Saved poses differ from checkpoint")
    poses = matrices if matrices is not None else loaded
    positions_file = folder / f"train_cameras_{stage}.csv"
    if poses is not None and positions_file.exists():
        positions = read_rows(assets.record(positions_file))
        require([int(row["frame_id"]) for row in positions] == [f["frame_id"] for f in frames],
                "Archived camera CSV order changed")
        coords = poses.new_tensor([[float(row[key]) for key in ("x", "y", "z")] for row in positions])
        require(torch.equal(coords, poses[:, :3, 3]), "Archived camera CSV and matrix translations differ")
    return poses


def optimization_trace(path, objective):
    output = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        geo = objective["lambda_geo"] * row.get("geo_loss", 0.)
        latent = objective["lambda_latent"] * row.get("latent_loss", 0.)
        require(np.isclose(row["loss"], row["photometric_loss"] + geo + latent, rtol=2e-6),
                "Step7 training loss decomposition differs")
        output.append({"step": row["step"], "focus_step": row["step"] in FOCUS_STEPS,
                       "pose_enabled": row["pose_enabled"], "photo_loss": row["photometric_loss"],
                       "geo_loss": row.get("geo_loss"), "latent_loss": row.get("latent_loss"),
                       "geo_weighted": geo, "latent_weighted": latent, "total_loss": row["loss"],
                       "latent_fraction": latent / row["loss"], "translation_rmse_m": row["translation_rmse_m"],
                       "rotation_rmse_deg": row["rotation_geodesic_rmse_deg"]})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--step7a", type=Path, required=True, help="Step7A worktree's 6dof directory")
    parser.add_argument("--step7b", type=Path, required=True, help="Step7B worktree's 6dof directory")
    args = parser.parse_args()
    source, a, b = args.asset_root.resolve(), args.step7a.resolve(), args.step7b.resolve()
    require(git("rev-parse", "HEAD") == BASELINE, "Step8 requires the Step7B baseline")
    torch.set_num_threads(4)
    require(torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(0), "Select one A100")
    device = torch.device("cuda:0")
    assets = Assets()
    protocol = read(assets.record(STEP7B_CONFIG))
    cfg = read(assets.record(ROOT / "configs/replica_6dof_baseline.yaml"))
    core, poses = load_core(source, assets)
    cells = [HISTORICAL, *map(tuple, protocol["cells"])]
    checkpoint_manifest = read(assets.record(ROOT / "results" / STEP7B / "checkpoint_manifest.json"))
    cohort = {name: [] for name in ("edges", "scales", "dynamics", "corrections", "components", "alignments")}
    for scene in ("office_0", "office_1"):
        data_bundle = assets.attempt(f"{scene} data", scene_inputs, scene, poses, source, protocol, cfg, device, assets)
        if data_bundle is None:
            continue
        train, val, data, gt, edges, metadata = data_bundle
        photo_cache = {}
        intrinsic = torch.as_tensor(data.K, device=device)
        for cell in (cell for cell in cells if cell[0] == scene):
            seed = cell[1]
            identity = {"scene": scene, "seed": seed}
            historic = cell == HISTORICAL
            calibration_path = ROOT / "results" / (STEP7A if historic else f"{STEP7B}/{scene}/seed{seed}") / "calibration.json"
            cal = read(assets.record(calibration_path))
            prior_receipts = (read(assets.record(ROOT / "results" / STEP7A / "protocol_lock.json"))["frozen_priors"]
                              if historic else cal["priors"])
            stages = {"selected": {}, "final": {}}
            priors, weight = {}, {}
            for group, method in (("G2", "C1"), ("G3", "C2")):
                folder = run_folder(scene, seed, group)
                old = read(assets.record(folder / "protocol.json"))
                objective = old["objective"]
                require(weight.get("geo", objective["lambda_geo"]) == objective["lambda_geo"],
                        "G2 and G3 differ in physical weight")
                require(objective["lambda_latent"] == cal["latent"][group]["lambda_latent"],
                        "Archived latent weight differs from calibration")
                weight.update(geo=objective["lambda_geo"])
                weight[method] = objective["lambda_latent"]
                if edges is not None:
                    require(edges.provenance["manifest_sha256"] == objective["edge_manifest_sha256"], "Step7 edge set differs")
                info = checkpoint_manifest[str(folder.relative_to(ROOT))]
                for stage in stages:
                    value = assets.attempt(f"{cell} {method} {stage} pose", saved_pose, folder, stage, info[stage],
                                           data.frames, device, assets)
                    if value is not None:
                        stages[stage][method] = value
                        pose_metrics = folder / "pose_metrics.csv"
                        if pose_metrics.exists():
                            archived, = [r for r in read_rows(assets.record(pose_metrics))
                                         if (r["stage"], r["offset"]) == (stage, "0")]
                            measured = pose_errors(value, gt)
                            require(all(np.isclose(measured[key], float(archived[key]), rtol=2e-5)
                                        for key in ("translation_rmse_m", "rotation_geodesic_rmse_deg")),
                                    "Step7 archived ATE differs from the camera checkpoint")
                trace = assets.attempt(f"{cell} {method} training log",
                                       lambda: optimization_trace(assets.record(folder / "train.jsonl"), objective))
                if trace is not None:
                    cohort["dynamics"].extend({**identity, "method": method, **row} for row in trace)
                model = assets.attempt(f"{cell} {method} prior", prior, source, core, train, scene, seed, method,
                                       prior_receipts[group], device, assets)
                if model is not None:
                    priors[method] = model
                    train_scale = latent_scale(model[0], train["T"].to(device).float())
                    val_scale = latent_scale(model[0], val["T"].to(device).float())
                    cohort["scales"].append({**identity, "method": method,
                                             "train_latent_rms": train_scale, "val_latent_rms": val_scale,
                                             "historical_train_rms_for_loss": model[1]})
            paths = initial_paths(scene, seed, a, b)
            state, noisy = historical_initial(paths, data, old, device, assets)
            if noisy is not None:
                for stage, pair in stages.items():
                    cohort["corrections"].extend({**identity, **row} for row in correction_tables(noisy, gt, pair, data.frames, stage))
                for group in ("G2", "G3"):
                    folder = run_folder(scene, seed, group)
                    path = folder / "train_cameras_noisy.csv"
                    if path.exists():
                        rows = read_rows(assets.record(path))
                        require([int(r["frame_id"]) for r in rows] == [f["frame_id"] for f in data.frames],
                                "Archived noisy camera order changed")
                        coords = noisy.new_tensor([[float(r[k]) for k in ("x", "y", "z")] for r in rows])
                        require(torch.equal(coords, noisy[:, :3, 3]), "Archived noisy camera translations differ")
            if edges is not None:
                for method, (model, scale) in priors.items():
                    edge_stages = {"gt": gt}
                    if noisy is not None:
                        edge_stages["noisy"] = noisy
                    # Use both optimized pose sets for cross-scoring, to separate state and prior.
                    edge_stages.update({f"selected_{name.lower()}": p for name, p in stages["selected"].items()})
                    cohort["edges"].extend({**identity, "method": method, **row}
                                           for row in probe_edges(model, scale, edges, edge_stages, metadata))
            if noisy is not None and edges is not None:
                cache_key = old["initial_gaussian_digest"], old["initial_cameras_sha256"]
                def photo():
                    train_images = torch.from_numpy(np.stack([data.image(i) for i in range(len(data))])).to(device)
                    return photo_gradients(state, noisy, train_images, intrinsic, cfg)
                if cache_key not in photo_cache and state is not None:
                    photo_cache[cache_key] = assets.attempt(f"{scene} TRAIN photometric probe", photo)
                gradients = auxiliary_gradients(noisy, edges, priors)
                subset = [row["train_index"] for row in cal["photo_pose_gradient"]]
                photometric = photo_cache.get(cache_key)
                if photometric is not None:
                    observed = float(np.median(photometric[subset].norm(dim=-1).cpu().numpy()))
                    require(np.isclose(observed, cal["photo_median_l2"], rtol=.002),
                            "Photometric gradient differs from Step7 calibration")
                components, alignments = gradient_tables(photometric, gradients, weight, subset, data.frames,
                                                        cal["photo_median_l2"])
                cohort["components"].extend({**identity, **row} for row in components)
                cohort["alignments"].extend({**identity, **row} for row in alignments)
            print(f"{scene}/seed{seed} frozen probes complete", flush=True)
    provenance = {"files": {str(path): digest for path, digest in assets.paths.items()}, "missing": assets.missing}
    lock = {"baseline": BASELINE, "step7a": "47ca881f3ba6e49131b5d9ba0e7c3d8ef9f9d12d",
            "cells": cells, "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
            "test_access": False, "optimizer_steps": 0,
            "gradient_scope": "right-local delta=[rho in m, phi in rad]; the same 8 calibration cameras, per camera and averaged, plus all TRAIN cameras",
            "motion_classes": "TRAIN GT right-log translation/0.05m, rotation/5deg; one dominates at >2x; otherwise coupled",
            "pose_stages": ["selected", "final"], "optimization_focus_steps": FOCUS_STEPS}
    output = ROOT / "results" / NAME
    figures = ROOT / "figures" / NAME
    output.mkdir(parents=True, exist_ok=False)
    figures.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol_lock.json", lock)
    write_json(output / "asset_manifest.json", provenance)
    downstream = read_rows(ROOT / "results" / STEP7B / "all_six_cells_comparison.csv")

    deliver(output, figures, cohort, downstream, provenance)


if __name__ == "__main__":
    main()
