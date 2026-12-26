#!/usr/bin/env python3
"""Run the paired Step7A pilot with the E2 optimizer, frozen TRAIN edges and VAL reporting."""
import argparse
import gc
import importlib.metadata
import importlib.util
from pathlib import Path
import subprocess

from run_po3dgs_6dof import (
    ROOT, ReplicaDataset, atomic_save, evaluate, initialize, make_lpips,
    noisy_cameras, np, pose_errors, render_gaussians, render_loss, run_method, sha,
    state_digest, torch, update_pose, write_json,
)
from src.cameras.se3 import inverse, se3_log
from step6C3_2_c2_paired_baseline_v1.shared import NAME as C2_CAMPAIGN, git, read, require
from step7a_constraints import Observations, PoseConstraints
import step7a_report as report

NAME = "step7A_deeplie_3dgs_pilot_v1"
RESULTS = ROOT / "results" / NAME
OUTPUTS = ROOT / "outputs" / NAME
CONFIG = ROOT / "configs" / NAME / "protocol.json"
A100_REPLAY = "step6C3_2c_historical_a100_replay_v1"


class FrozenReplica(ReplicaDataset):
    """Use the TRAIN/VAL-only estimator manifest and the frozen pose bundle."""
    def __init__(self, root, manifest, split, poses):
        self.root = root
        self.metadata = manifest
        self.K = np.array(manifest["K"], dtype=np.float32)
        self.width, self.height = manifest["width"], manifest["height"]
        self.frames = [frame for frame in manifest["frames"] if frame["split"] == split]
        lookup = dict(zip(poses["id"], zip(poses["T"].numpy(), poses["trajectory"])))
        require(set(lookup) == {f["frame_id"] for f in self.frames}, "Frozen pose and RGB frame IDs differ")
        self.poses = []
        for frame in self.frames:
            pose, trajectory = lookup[frame["frame_id"]]
            require(trajectory == frame["trajectory_id"], "Frozen pose and RGB trajectory IDs differ")
            self.poses.append(pose)

    def camera(self, index):
        return self.poses[index].astype(np.float32)


def norm_grad(loss, delta):
    grad, = torch.autograd.grad(loss, delta)
    require(torch.isfinite(grad).all().item() and grad.norm().item() > 0., "Invalid pose gradient")
    return {"l2": float(grad.norm()), "translation_l2": float(grad[:, :3].norm()),
            "rotation_l2": float(grad[:, 3:].norm())}


def calibration(initializer, noisy, images, intrinsic, cfg, edges, priors, protocol, *, schedule=None):
    rule = protocol["pose_grad_calibration"]
    if schedule is None:
        schedule = np.random.default_rng(cfg["seed"] + 91).integers(0, len(images), size=cfg["iterations"])
    indices = list(dict.fromkeys(schedule.tolist()))[:rule["photo_camera_count"]]
    tangent = torch.zeros((len(noisy), 6), device=noisy.device, requires_grad=True)
    photo = []
    for i in indices:
        camera = update_pose(noisy[i], tangent[i])
        pixels = render_gaussians(initializer.values(), camera, intrinsic, cfg["width"], cfg["height"])[0]
        loss, _ = render_loss(pixels, images[i:i+1], cfg["loss_dssim_weight"])
        photo.append({"train_index": i, **norm_grad(loss, tangent)})
    reference = float(np.median([row["l2"] for row in photo]))
    geo = norm_grad(edges.geo(update_pose(noisy, tangent)), tangent)
    geo_weight = reference * rule["geo_target_fraction"] / geo["l2"]
    fixed = {"photo_pose_gradient": photo, "photo_median_l2": reference, "geo": geo,
             "lambda_geo": geo_weight, "latent": {}, "paired_initialization": True, "validation_used": False}
    for group, (model, rms) in priors.items():
        probes = norm_grad(edges.latent(update_pose(noisy, tangent), model, rms), tangent)
        weight = reference * rule["latent_target_fraction"] / probes["l2"]
        with torch.no_grad():
            ti = noisy[edges.i]
            tj = ti @ edges.z
            left = ti @ edges.z @ inverse(ti)
            direction_error = float((left @ ti - tj).abs().max())
            physical_zero = float(se3_log(edges.z_inverse @ inverse(ti) @ tj).square().sum(-1).sqrt().max())
            require(direction_error < 1e-5 and physical_zero < 1e-5, "Observation/action convention mismatch")
            require(not any(p.requires_grad for p in model.parameters()), "DeepLie parameters must be frozen")
            value = float(edges.latent_at_observed_endpoints(ti, tj, model, rms))
        fixed["latent"][group] = {**probes, "lambda_latent": weight, "train_latent_rms": rms,
                                   "left_action_pose_max_abs": direction_error,
                                   "zero_physical_residual_max": physical_zero,
                                   "latent_loss_at_zero_physical_residual": value}
    return fixed


def frozen_priors(core, source, train, scene, seed, gpu, *, c2_manifest=None):
    relative_c1 = Path("6dof/outputs/MS_SE3_DeepLie/step6A_relative_sequence_v1/formal") / scene / f"seed{seed}/C1/step5000.pt"
    audit = read(ROOT / "results" / C2_CAMPAIGN / "asset_hash_audit.json")["files"]
    c1_expected, = [item["expected"] for path, item in audit.items() if path.endswith(str(relative_c1))]
    c1 = source / relative_c1
    require(sha(c1) == c1_expected, "C1 checkpoint differs from Step6C3-2A receipt")
    paired = c2_manifest is not None
    if c2_manifest is None:
        c2_manifest = ROOT / "results" / A100_REPLAY / "a100/checkpoint_manifest.json"
    c2_receipt = read(c2_manifest)["checkpoints"][-1]
    c2 = Path(c2_receipt["path"]) if paired else (source / "6dof/outputs/MS_SE3_DeepLie" / A100_REPLAY / "checkpoints/step5000.pt")
    require(sha(c2) == c2_receipt["sha256"], "C2 A100 replay checkpoint differs")
    models, provenance = {}, {}
    for group, path, method in (("G2", c1, "C1"), ("G3", c2, "C2-GPU")):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = core.PoseRepresentation("C", **core.normalizer(train))
        norm_before = {key: value.clone() for key, value in model.normalizer.state_dict().items()}
        model.load_state_dict(ck["model"], strict=True)
        require(all(torch.equal(value, model.normalizer.state_dict()[key]) for key, value in norm_before.items()),
                "Checkpoint has a different TRAIN pose normalizer")
        require((ck["scene"], ck["seed"], ck["step"], ck["method"]) == (scene, seed, 5000, method),
                "Wrong DeepLie checkpoint identity")
        model.eval().requires_grad_(False)
        with torch.no_grad():
            latent = model(train["T"].float())
            rms = core.rms((latent - latent.mean(0)).norm(dim=-1))
        require(np.isfinite(rms) and rms > 0, "Invalid TRAIN latent RMS")
        models[group] = (model.to(gpu), rms)
        provenance[group] = {"method": method, "step": 5000, "sha256": sha(path), "train_latent_rms": rms,
                             "supervision": "The frozen encoder was trained using real TRAIN camera poses of this scene."}
    return models, provenance


def comparable_start(directory, groups):
    protocols = [read(directory / method / "protocol.json") for method in groups]
    for key in ("initial_gaussian_digest", "initial_cameras_sha256", "train_schedule_sha256"):
        require(len({item[key] for item in protocols}) == 1, f"Groups have different {key}")
    return {key: protocols[0][key] for key in
            ("initial_gaussian_digest", "initial_cameras_sha256", "train_schedule_sha256")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--vgg-weights", type=Path,
                        default=Path.home() / ".cache/torch/hub/checkpoints/vgg16-397923af.pth")
    parser.add_argument("--resume", action="store_true", help="Continue from a completed Smoke and any completed groups")
    args = parser.parse_args()
    protocol = read(CONFIG)
    require(git("rev-parse", "HEAD") == protocol["baseline"], "Step7A baseline mismatch")
    source = args.asset_root.resolve()
    cfg = read(ROOT / "configs" / protocol["base_config"])
    device = torch.device("cuda:0")
    require(torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(0), "Expected one visible A100")
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    RESULTS.mkdir(parents=True, exist_ok=args.resume)
    OUTPUTS.mkdir(parents=True, exist_ok=args.resume)
    step6a = source / "6dof/scripts/step6A_relative_sequence_v1/core.py"
    spec = importlib.util.spec_from_file_location("step7a_frozen_step6a_core", step6a)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    _, poses, _ = core.load_data()
    train, val = (poses[cfg["scene"], split] for split in ("train", "val"))
    step5a = source / "6dof/outputs/rgbd_se3_pose_graph_pilot_v1"
    manifest_path = step5a / "estimator_input_train_val_rgbd_only.json"
    manifest = read(manifest_path)
    require(not manifest["test_frames_included"] and not manifest["pose_fields_included"]
            and {f["split"] for f in manifest["frames"]} == {"train", "val"}, "TRAIN/VAL-only data required")
    data_root = source / "6dof" / cfg["dataset_dir"]
    train_data = FrozenReplica(data_root, manifest, "train", train)
    val_data = FrozenReplica(data_root, manifest, "val", val)
    require((train_data.width, train_data.height) == (cfg["width"], cfg["height"]), "RGB resolution differs")
    images, gt = train_data.tensors(device)
    val_images, val_gt = val_data.tensors(device)
    intrinsic = torch.tensor(train_data.K, device=device)
    noisy, xi = noisy_cameras(gt, cfg)
    frame_ids = [f["frame_id"] for f in train_data.frames]
    edges = Observations(step5a, train_data, device)
    priors, models = frozen_priors(core, source, train, cfg["scene"], protocol["c2_seed"], device)
    metric, metric_provenance = make_lpips(device, args.vgg_weights)
    if args.resume:
        lock = read(RESULTS / "protocol_lock.json")
        require(read(RESULTS / "smoke_report.json")["passed"] and lock["protocol"] == protocol
                and lock["frozen_priors"] == models and lock["edge_provenance"] == edges.provenance
                and lock["frame_input_manifest_sha256"] == sha(manifest_path),
                "Cannot resume with different inputs or an incomplete Smoke")
        restored = torch.load(OUTPUTS / "noisy_train_cameras.pt", map_location=device, weights_only=True)
        require(restored["frame_ids"] == frame_ids and torch.equal(noisy, restored["T_c2w"]),
                "Noisy TRAIN camera initialization changed")
        initial_state = torch.load(OUTPUTS / "initial_gaussians.pt", map_location=device, weights_only=True)
        require(state_digest(initial_state) == read(RESULTS / "smoke_report.json")["initial_gaussian_digest"],
                "Initial Gaussian checkpoint changed")
        weights = read(RESULTS / "calibration.json")
    else:
        initializer = initialize(train_data, noisy, cfg)
        initial_state = {key: value.detach().clone() for key, value in initializer.state_dict().items()}
        atomic_save(OUTPUTS / "initial_gaussians.pt", initial_state)
        atomic_save(OUTPUTS / "noisy_train_cameras.pt", {"T_c2w": noisy.cpu(), "xi": xi, "frame_ids": frame_ids})
        weights = calibration(initializer, noisy, images, intrinsic, cfg, edges, priors, protocol)
        del initializer
        write_protocol_receipts(cfg, protocol, manifest_path, train_data, val_data, models, edges,
                           weights, metric_provenance, noisy, gt)
    constraints = {
        "G0": PoseConstraints(edges),
        "G1": PoseConstraints(edges, weights["lambda_geo"]),
        **{key: PoseConstraints(edges, weights["lambda_geo"], model, rms,
                                 weights["latent"][key]["lambda_latent"])
           for key, (model, rms) in priors.items()},
    }
    args_common = initial_state, noisy, gt, images, val_images, val_gt, intrinsic
    if not args.resume:
        smoke_campaign(args_common, cfg, protocol, constraints)
    for group in protocol["groups"]:
        report_dir = RESULTS / group
        run_dir = OUTPUTS / group
        report_dir.mkdir(exist_ok=args.resume)
        if args.resume and (report_dir / "training_summary.json").is_file():
            require((report_dir / "train.jsonl").is_file() and (report_dir / "rendering.json").is_file(),
                    f"Incomplete archive for {group}")
            continue
        if args.resume and (run_dir / "training_summary.json").is_file():
            result = read(run_dir / "training_summary.json")
            if not (report_dir / "rendering.json").is_file():
                from run_po3dgs_6dof import GaussianModel
                model = GaussianModel(initial_state["xyz"], initial_state["color"].sigmoid(),
                                      initial_state["log_scale"].exp())
                saved = torch.load(ROOT / result["checkpoint"], map_location=device, weights_only=True)
                model.load_state_dict(saved["gaussians"], strict=True)
            else:
                model = None
        else:
            model, result = run_method(group, *args_common, cfg, OUTPUTS, pose_constraints=constraints[group])
        require(result["pose_gradient_nonzero"] and result["iterations"] == cfg["iterations"], "Incomplete formal run")
        if model is not None:
            val_ids = [f["frame_id"] for f in val_data.frames]
            rendered = evaluate(model, val_images, val_gt, intrinsic, cfg, metric, val_ids, report_dir / "examples")
            write_json(report_dir / "rendering.json", rendered)
        report.archive_group(group, run_dir, report_dir, result, train_data, gt, noisy, edges)
        del model
        gc.collect()
    matched = comparable_start(OUTPUTS, protocol["groups"])
    require(matched["initial_gaussian_digest"] == state_digest(initial_state), "Initialization mutated")
    write_json(RESULTS / "paired_start_verification.json", matched)
    report.summarize(RESULTS, protocol["groups"])


def write_protocol_receipts(cfg, protocol, manifest_path, train_data, val_data, models, edges,
                       weights, metric_provenance, noisy, gt):
    write_json(RESULTS / "calibration.json", weights)
    write_json(RESULTS / "protocol_lock.json", {
        "protocol": protocol, "historical_config": cfg, "edge_provenance": edges.provenance,
        "frozen_priors": models, "lpips": metric_provenance, "renderer": importlib.metadata.version("gsplat"),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                             "--format=csv,noheader"], text=True).splitlines()[0],
        "frame_input_manifest_sha256": sha(manifest_path),
        "train_val_counts": [len(train_data), len(val_data)],
        "noise_metrics": pose_errors(noisy, gt), "test_access": False,
    })


def smoke_campaign(args_common, cfg, protocol, constraints):
    smoke_dir = OUTPUTS / "smoke"
    smoke_dir.mkdir()
    smoke_cfg = {**cfg, "iterations": protocol["smoke_iterations"], "warmup": protocol["smoke_warmup"],
                 "validation_every": protocol["smoke_iterations"]}
    smoke = {}
    for group in protocol["groups"]:
        smoke_model, result = run_method(group, *args_common, smoke_cfg, smoke_dir, smoke=True,
                                        pose_constraints=constraints[group])
        require(result["pose_gradient_nonzero"] and not result["nan_or_inf"], f"{group} Smoke failed")
        smoke[group] = {"iterations": result["iterations"], "pose_gradient_nonzero": True}
        del smoke_model
    write_json(RESULTS / "smoke_report.json", {"passed": True, "groups": smoke,
                                              **comparable_start(smoke_dir, protocol["groups"])})
    print("All four real-RGB-D Smoke runs passed; beginning the formal runs.", flush=True)


if __name__ == "__main__":
    main()
