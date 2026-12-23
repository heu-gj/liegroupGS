"""Run the five paired Step7B cells with shared scene-specific E2 baselines."""
import argparse
import csv
import hashlib
import importlib.util
import json
import mmap
from pathlib import Path
import re

from run_po3dgs_6dof import (
    ROOT, GaussianModel, atomic_save, evaluate, initialize, make_lpips, noisy_cameras,
    np, run_method, sha, state_digest, torch, write_json,
)
from run_step7a_deeplie_3dgs import (
    CONFIG as STEP7A_CONFIG, NAME as STEP7A, FrozenReplica, calibration, frozen_priors,
)
from step6C3_2_c2_paired_baseline_v1.shared import NAME as C2_CAMPAIGN, git, read, require
import step7a_report
from step7a_constraints import Observations, PoseConstraints

NAME = "step7B_five_cell_multiseed_v1"
RESULTS = ROOT / "results" / NAME
OUTPUTS = ROOT / "outputs" / NAME
CONFIG = ROOT / "configs" / NAME / "protocol.json"


def office1_manifest(path, train, val):
    allowed = {int(n): (split, track, pose.numpy())
               for split, data in (("train", train), ("val", val))
               for n, track, pose in zip(data["id"], data["trajectory"], data["T"])}
    frames = []
    frame_fields = ("frame_id", "trajectory_id", "trajectory_frame", "split", "rgb", "depth")
    with (path / "transforms.json").open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        header_end = data.find(b'  "frames": [')
        require(header_end > 0, "Missing Replica frame list")
        header = json.loads(data[:header_end].rstrip().rstrip(b",") + b"}")
        require(header["scene_id"] == "office_1" and "OpenCV" in header["coordinate_convention"],
                "Wrong office_1 data header")
        for match in re.finditer(rb'^    \{\n      "frame_id": (\d+),', data, re.MULTILINE):
            frame_id = int(match[1])
            if frame_id not in allowed:
                continue
            end = data.find(b"\n    }", match.end())
            require(end >= 0, f"Truncated record for frame {frame_id}")
            row = json.loads(data[match.start():end + 6])
            split, track, pose = allowed[frame_id]
            require((row["split"], row["trajectory_id"]) == (split, track)
                    and np.array_equal(np.asarray(row["T_c2w"]), pose), f"Frozen frame mismatch {frame_id}")
            frames.append({key: row[key] for key in frame_fields})
    require(len(frames) == len(allowed), "Incomplete office_1 TRAIN/VAL frames")
    return {key: header[key] for key in ("K", "width", "height")} | {"frames": frames}


class Office1Observations(Observations):
    def __init__(self, archive, train, device):
        path = archive / "pnp_edges_train_val.json"
        receipt = read(archive / "delivery_verification.json")
        verified = receipt["local_artifacts"]["pnp_edges_train_val.json"]
        require(sha(path) == verified, "Historical office_1 PnP archive differs")
        tracks = [r for r in read(path) if (r["scene"], r["split"]) == ("office_1", "train")]
        edges = [dict(edge, GT_used=False) for row in tracks for edge in row["full"]]
        with (archive / "rgbd_edge_audit.csv").open(newline="") as f:
            counts = [row for row in csv.DictReader(f)
                      if (row["scene"], row["split"]) == ("office_1", "train")]
        accepted = [row for row in counts if row["full_accepted"] == "True"]
        require({row["edge_id"] for row in accepted} == {edge["edge_id"] for edge in edges},
                "Office_1 full RGB-D observations disagree with matching receipt")
        self.set_edges(train, device, edges, verified,
                       "Step6B frozen office_1 TRAIN full matches, Step5A ORB and PnP", len(counts))
        self.provenance["quality"] = {
            key: float(np.median([float(row[key]) for row in accepted]))
            for key in ("full_inliers", "full_ratio", "full_rmse")
        }
        self.provenance["connectivity"] = connectivity(train.frames, edges)
        self.provenance["accepted_offset_histogram"] = {
            str(offset): sum(edge["temporal_offset"] == offset for edge in edges) for offset in (1, 2, 3)
        }


def connectivity(frames, edges):
    result = {}
    for track in sorted({row["trajectory_id"] for row in frames}):
        remaining = {row["frame_id"] for row in frames if row["trajectory_id"] == track}
        links = {i: set() for i in remaining}
        for e in edges:
            if e["trajectory_id"] == track:
                i, j = e["frame_i"], e["frame_j"]
                links[i].add(j)
                links[j].add(i)
        sizes = []
        while remaining:
            pending = [remaining.pop()]
            size = 0
            while pending:
                i = pending.pop()
                size += 1
                neighbors = links[i] & remaining
                remaining.difference_update(neighbors)
                pending.extend(neighbors)
            sizes.append(size)
        result[track] = sorted(sizes, reverse=True)
    return result


def office0_receipt(step5a, train, edges):
    archive = read(step5a / "observations/rgbd_edge_manifest.json")
    graph = [r for r in archive["edges"] if r["split"] == "train" and r["accepted"]]
    edges.provenance["connectivity"] = connectivity(train.frames, graph)
    edges.provenance["quality"] = {
        key: float(np.median([row[key] for row in graph]))
        for key in ("pnp_inliers", "inlier_ratio", "reprojection_rmse_px")
    }


def start_hashes(initial, noisy, cfg, count):
    schedule = np.random.default_rng(cfg["seed"] + 91).integers(0, count, size=cfg["iterations"])
    return {"initial_gaussian_digest": state_digest(initial), "initial_cameras_sha256": state_digest({"camera": noisy}),
            "train_schedule_sha256": hashlib.sha256(schedule.tobytes()).hexdigest()}


def check_groups(root, groups, hashes):
    for group in groups:
        lock = read(root / group / "protocol.json")
        require(all(lock[key] == value for key, value in hashes.items()), f"Shared initialization differs in {root}/{group}")
        require((lock["steps"], lock["warmup"]) == (3000, 600), "Different training budget")


def init_scene(core, source, protocol, cfg, scene, device):
    cfg = {**cfg, "scene": scene}
    _, poses, _ = core.load_data()
    train, val = (poses[scene, split] for split in ("train", "val"))
    step5a = source / "6dof/outputs/rgbd_se3_pose_graph_pilot_v1"
    if scene == "office_0":
        data = source / "6dof" / cfg["dataset_dir"]
        manifest = read(step5a / "estimator_input_train_val_rgbd_only.json")
    else:
        cfg["dataset_dir"] = protocol["office_1_dataset"]
        data = source / "6dof" / cfg["dataset_dir"]
        manifest = office1_manifest(data, train, val)
    train_data, val_data = (FrozenReplica(data, manifest, split, poses[scene, split]) for split in ("train", "val"))
    require((len(train_data),len(val_data)) == (210,45) and set(f["split"] for f in manifest["frames"]) == {"train", "val"},
            "Unexpected TRAIN/VAL scope")
    images, gt = train_data.tensors(device)
    val_images, val_gt = val_data.tensors(device)
    intrinsic = torch.tensor(train_data.K, device=device)
    noisy, xi = noisy_cameras(gt, cfg)
    initializer = initialize(train_data, noisy, cfg)
    initial = {key: tensor.detach().clone() for key, tensor in initializer.state_dict().items()}
    shared = {"initial_state": initial, "noise": noisy.cpu(), "xi": xi,
              "frame_ids": [f["frame_id"] for f in train_data.frames]}
    folder = OUTPUTS / scene
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "shared_initialization.pt"
    hashes = start_hashes(initial, noisy, cfg, len(train_data))
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=True)
        require(saved["frame_ids"] == shared["frame_ids"] and
                start_hashes(saved["initial_state"], saved["noise"], cfg, len(train_data)) == hashes,
                "Shared initialization changed")
    else:
        atomic_save(path, shared)
    edges = (Observations(step5a, train_data, device) if scene == "office_0" else
             Office1Observations(source / "6dof" / protocol["office_1_observations"], train_data, device))
    if scene == "office_0":
        office0_receipt(step5a, train_data, edges)
        check_groups(ROOT / "results" / STEP7A, ("G0","G1","G2","G3"), hashes)
        lock = read(ROOT / "results" / STEP7A / "protocol_lock.json")
        require(lock["historical_config"] == cfg and edges.provenance["train_valid_edges"] == 508
                and lock["edge_provenance"]["manifest_sha256"] == edges.provenance["manifest_sha256"],
                "Cannot reuse the Step7A office_0 baselines")
    return cfg, train, train_data, val_data, initializer, edges, hashes, (
        initial, noisy, gt, images, val_images, val_gt, intrinsic
    )


def completed_group(group, out, reports, common, cfg, constraint, train, val, edges, metric):
    if (reports / "complete.json").exists():
        return
    reports.mkdir(parents=True, exist_ok=True)
    run = out / group
    if (run / "training_summary.json").exists():
        result = read(run / "training_summary.json")
        initial = common[0]
        model = GaussianModel(initial["xyz"], initial["color"].sigmoid(), initial["log_scale"].exp())
        weights = torch.load(ROOT / result["checkpoint"], map_location=common[1].device, weights_only=True)
        model.load_state_dict(weights["gaussians"])
    else:
        model, result = run_method(group, *common, cfg, out, pose_constraints=constraint, resumable=True)
    require(result["iterations"] == cfg["iterations"] and result["pose_gradient_nonzero"], "Incomplete paired run")
    val_ids = [f["frame_id"] for f in val.frames]
    rendering = evaluate(model, common[4], common[5], common[6], cfg, metric, val_ids, reports / "examples")
    write_json(reports / "rendering.json", rendering)
    # A failed report can be regenerated from the independently saved optimization state.
    for name in ("train_cameras_noisy.csv", "train_cameras_selected.csv", "train_cameras_final.csv", "pose_metrics.csv"):
        (reports / name).unlink(missing_ok=True)
    step7a_report.archive_group(group, run, reports, result, train, common[2], common[1], edges)
    write_json(reports / "complete.json", {"selected_step": result["selected_step"], "iterations": result["iterations"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--step7a-root", type=Path, required=True, help="Step7A worktree's 6dof directory")
    args = parser.parse_args()
    source = args.asset_root.resolve()
    protocol, step7a = read(CONFIG), read(STEP7A_CONFIG)
    git("merge-base", "--is-ancestor", protocol["baseline"], "HEAD")
    require(git("branch", "--show-current") == protocol["branch"], "Wrong Step7B branch")
    cfg = read(ROOT / "configs" / step7a["base_config"])
    require(torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(), "Set one visible A100")
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda:0")
    RESULTS.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("step7b_frozen_core", source / "6dof/scripts/step6A_relative_sequence_v1/core.py")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    metric, lpips = make_lpips(device, Path.home() / ".cache/torch/hub/checkpoints/vgg16-397923af.pth")
    protocol_record = {"protocol": protocol, "step7a_training": cfg, "calibration": step7a["pose_grad_calibration"],
                       "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
                       "LPIPS": lpips, "precision": "FP32", "val_selection": step7a["selection"]}
    write_json(RESULTS / "protocol_lock.json", protocol_record)
    calibration_archive, observations = {}, {}
    for scene in dict.fromkeys(scene for scene, _ in protocol["cells"]):
        scene_cfg, train, train_data, val_data, initializer, edges, hashes, common = init_scene(
            core, source, protocol, cfg, scene, device
        )
        observations[scene] = edges.provenance
        write_json(RESULTS / "rgbd_observation_summary.json", observations)
        print(scene, edges.provenance["train_valid_edges"], "TRAIN RGB-D edges", flush=True)
        for current, seed in protocol["cells"]:
            if current != scene:
                continue
            cell = Path(scene) / f"seed{seed}"
            reports, out = RESULTS / cell, OUTPUTS / cell
            reports.mkdir(parents=True, exist_ok=True)
            out.mkdir(parents=True, exist_ok=True)
            manifest = ROOT / "results" / C2_CAMPAIGN / "training" / cell / "checkpoint_manifest.json"
            priors, provenance = frozen_priors(core, source, train, scene, seed, device, c2_manifest=manifest)
            receipt = reports / "calibration.json"
            if receipt.exists():
                weights = read(receipt)
                require(weights["priors"] == provenance and weights["start_hashes"] == hashes, "Calibration assets changed")
            else:
                weights = calibration(initializer, common[1], common[3], common[6], scene_cfg, edges, priors, step7a)
                weights.update(priors=provenance, start_hashes=hashes)
                write_json(receipt, weights)
            calibration_archive[str(cell)] = weights
            write_json(RESULTS / "calibration.json", calibration_archive)
            if scene == "office_0":
                baseline = read(ROOT / "results" / STEP7A / "calibration.json")["lambda_geo"]
            else:
                first = RESULTS / scene / "seed101/calibration.json"
                baseline = read(first)["lambda_geo"]
            require(np.isclose(baseline, weights["lambda_geo"], rtol=5e-4), "Physical calibration differs for shared baseline")
            pairs = {name: PoseConstraints(edges, baseline, model, rms, weights["latent"][name]["lambda_latent"])
                     for name, (model, rms) in priors.items()}
            if not (reports / "smoke_report.json").exists():
                smoke = out / "smoke"
                smoke.mkdir(exist_ok=True)
                smoke_cfg = dict(scene_cfg, iterations=step7a["smoke_iterations"], warmup=step7a["smoke_warmup"],
                                 validation_every=step7a["smoke_iterations"])
                for group, constraint in pairs.items():
                    done = smoke / group / "training_summary.json"
                    result = (read(done) if done.exists() else run_method(group, *common, smoke_cfg, smoke,
                              smoke=True, pose_constraints=constraint, resumable=True)[1])
                    require(result["pose_gradient_nonzero"] and not result["nan_or_inf"], f"Smoke failed {cell}/{group}")
                write_json(reports / "smoke_report.json", {"passed": True, "steps": 30, "warmup": 15})
            if scene == "office_1" and seed == 101:
                base_out = OUTPUTS / scene / "baselines"
                base_out.mkdir(exist_ok=True)
                for group, weight in (("G0", 0.), ("G1", baseline)):
                    completed_group(group, base_out, RESULTS / scene / "baselines" / group, common, scene_cfg,
                                    PoseConstraints(edges, weight), train_data, val_data, edges, metric)
                check_groups(base_out, ("G0", "G1"), hashes)
            for group, constraint in pairs.items():
                completed_group(group, out, reports / group, common, scene_cfg, constraint, train_data, val_data, edges, metric)
            check_groups(out, ("G2", "G3"), hashes)
            write_json(reports / "complete.json", {"scene": scene, "prior_seed": seed, **hashes})
            print(f"{scene}/seed{seed} complete", flush=True)
    from step7b_report import summarize

    summarize(protocol, args.step7a_root.resolve())


if __name__ == "__main__":
    main()
