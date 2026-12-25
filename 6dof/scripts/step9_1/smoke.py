#!/usr/bin/env python3
"""Lock the Step9-1 protocol and execute only office_2/seed401 Smoke."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from common import ROOT, read_config, sha, write_json
from run_po3dgs_6dof import initialize, make_lpips, noisy_cameras, run_method, state_digest
from run_step7a_deeplie_3dgs import calibration
from step9_preflight.prepared import PreparedReplica, load_capture, read_train_edges
from downstream import (
    PairedConstraints, fit_validation_poses, observation_receipt, observation_set, prepare_val_graph,
    validation_report, write_log,
)
from priors import SOURCE_FILES, load_step6a, pretrain

NAME = "step9_deeplie_vs_mlp_structural_validation_v1"
BASE = "9c8e5da575e81d3dcf6fd73ab7666324d7ec9f26"
BASE_REPORT = ROOT / "results/step9_preflight_replica_recovery_v1/train_val_split_manifest.json"
STEP7 = ROOT / "configs/step7A_deeplie_3dgs_pilot_v1/protocol.json"
RESULTS = ROOT / "results" / NAME / "step9_1"
OUTPUTS = ROOT / "outputs" / NAME / "step9_1"
EDGE_COUNTS = {"office_2": 295, "office_3": 319, "office_4": 269}
SEEDS = (401, 502, 603)
KEYS = ("train_noise", "val_noise", "gaussian_init", "train_images", "val_images")
METHODS = ("G1", "C1", "MLP")


def streams(scene, seed):
    random = np.random.SeedSequence([int(scene.split("_")[1]), seed])
    return dict(zip(KEYS, map(int, random.generate_state(len(KEYS)))))


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def freeze_protocol(sources, prior, reference_path):
    train_3dgs = read_config()
    for key in ("replica_root", "dataset_dir", "output_dir", "physical_gpu", "scene", "validation_selection"):
        del train_3dgs[key]
    train_3dgs.update(fixed_final=True, validation_every=300, precision="FP32", tf32=False)
    val = dict(
        input="Noisy VAL cameras and VAL RGB-D image-only measurements, plus frozen TRAIN-optimized Gaussians.",
        controlled_noise="Generated outside estimator from sealed split GT with the Step7 0.05 m / 5 deg protocol. "
                         "This is controlled pose recovery in the same scene coordinate frame.",
        optimizer_inputs=["noisy camera matrices", "VAL RGB", "intrinsics", "observed VAL RGB-D relative edges",
                          "frozen TRAIN Gaussians", "same-cell TRAIN-derived lambda_geo"],
        pose_optimizer="Same right-local Adam, learning rates and correction caps as TRAIN. Camera variables only.",
        objective="L_photo + lambda_geo * L_geo; evaluator shared, no learned prior at validation inference.",
        schedule="Deterministically shuffled full VAL passes; take prefix of fixed length.",
        smoke_steps=30, formal_steps=300,
        rgbd=dict(offsets=[1, 2, 3], step5a_protocol_sha256=sha(reference_path), opencv_rng=0, opencv_threads=2,
                  measurement="ORB mutual ratio + depth unprojection + PnP; frame index stripped of all poses."),
        pose_scoring="World-frame translation and geodesic rotation RMSE and MAE without alignment; all VAL cameras. "
                     "Report per-trajectory scores alongside global errors.",
        rendering_scoring="Same 45 VAL RGB frames and intrinsics for both rendering modes; PSNR, SSIM, VGG LPIPS.",
        gt_inputs_to_optimizer=False, gt_used_for_scoring=True, use_val_for_weight_calibration=False,
        checkpoint_selection="All methods fixed final checkpoints. No VAL-driven tuning.",
        render_outputs=["GT camera rendering", "Estimated camera rendering"], test_access=False,
    )
    architecture = dict(
        latent_dim=16, pose_features="Step6A TRAIN normalization and 12D features (translation + rotation entries)",
        encoder=[12, 64, 64, 16], decoder=[16, 64, 64, 9], motion_predictor=[22, 16, 16],
        activations="SiLU between linear layers; linear outputs", explicit_group_matrices=False,
        motion_input="Concat(z_i, Log(T_i^-1 T_j)) during TRAIN, Concat(z_i, Log(Z_ij)) downstream",
        prediction="Recursive application without intermediate pose re-encoding or intermediate target supervision",
        deep_lie="Original C1 encoder + 120-parameter orthogonal gauge and structured world-left SE(3) action.",
    )
    fairness = dict(
        pretrain_model_seed="Independent 401/502/603 per scene; paired encoder/decoder tensors identical at initialization.",
        same_trajectory_window_ids=True, same_order=True, latent_dim=16,
        sampling="Step6A shared schedule; base 48 adjacent pairs and 16 windows each at k=2,3,5. "
                 "Representation loss uses 96 adjacent pairs, same inherited alignment to long windows.",
        motion_supervision="Same endpoint latent targets; adjacent and multistep per-coordinate MSE averaged equally. "
                           "C1 uses world-left T_next T_prev^-1, MLP uses body-right T_prev^-1 T_next from same poses.",
        c1_downstream="Original Step7 action: T_i Z_ij T_i^-1 applied to z_i.",
        mlp_downstream="Direct h(z_i, Log(Z_ij)); no group representation, no decoder in downstream use.",
        downstream_latent_scaling="Squared L2 per edge, normalized by respective TRAIN centered latent vector L2 RMS² + 1e-8, as in Step7.",
        representation="Identical reconstruction, physical latent metric and variance floor via Step6A shared terms.",
        pretrain_training=prior["training"], collapse_checks=prior["evaluation"]["collapse"],
        parameter_gap_max_fraction=.10, gt_used_to_construct_rgbd_edges=False, test_access=False,
    )
    write_json(RESULTS / "val_pose_evaluation_protocol.json", val)
    write_json(RESULTS / "mlp_architecture.json", architecture)
    write_json(RESULTS / "c1_mlp_fairness_audit.json", fairness)
    all_streams = {scene: {str(seed): streams(scene, seed) for seed in SEEDS} for scene in EDGE_COUNTS}
    write_json(RESULTS / "noise_initialization_manifest.json", {
        "seed_streams": all_streams,
        "generation": "NumPy SeedSequence([office_index, cell_seed]); Step7 Gaussian twist generator uses stream + 1701.",
        "train_pose_initialization": "TRAIN GT right-composed with independent controlled noise; only noisy poses enter loss.",
        "val_pose_initialization": "Same noise magnitude, independently seeded on VAL, shared across methods.",
        "rms_m": .05, "rms_deg": 5., "train_sampler": "Step7 fixed PCG64 integer sampling with replacement",
        "gaussian_initialization": train_3dgs["initialization"],
    })
    write_json(RESULTS / "protocol_lock.json", dict(
        baseline=BASE, phase="Step9-1 Smoke only", smoke_cell=["office_2", 401],
        formal_cells=[dict(scene=scene, seed=seed) for scene in EDGE_COUNTS for seed in SEEDS],
        formal_training_authorized=False, methods=list(METHODS), test_access=False, c2_used=False,
        source_split=dict(path=str(BASE_REPORT.relative_to(ROOT)), sha256=sha(BASE_REPORT)),
        pretrain_source_root=str(sources), pretrain_source_sha256=SOURCE_FILES,
        pretrain=prior["training"], pretrain_checkpoint_rule="Fixed final step 5000; Smoke fixed step 200.",
        downstream=train_3dgs, downstream_checkpoint_rule="Fixed final step 3000, Smoke fixed step 30.",
        downstream_smoke=dict(iterations=30, warmup=15, gaussian_count=24000),
        step7a_calibration=read(STEP7)["pose_grad_calibration"],
        formal_calibration="For each cell, use finalized paired priors, initial TRAIN scene and median pose gradient "
                           "from the first 8 distinct cameras of the fixed TRAIN sampling schedule. Freeze weights before "
                           "its formal downstream runs. No VAL inputs; no measured formal weights in this Smoke phase.",
        val_protocol_sha256=sha(RESULTS / "val_pose_evaluation_protocol.json"),
    ))
    return train_3dgs, val


def load_scenes(reference):
    split = read(BASE_REPORT)
    dataset_index = {}
    observations = {}
    for scene, count in EDGE_COUNTS.items():
        record = split["scenes"][scene]
        root = Path(record["root"])
        receipt = read(root.parents[1] / "capture" / scene / "data_audit.json")
        assert record["transforms_sha256"] == receipt["input_transforms_sha256"]
        assert record["train_edges_sha256"] == receipt["train_edges_sha256"]
        manifest = load_capture(root, receipt)
        data = {name: PreparedReplica(root, manifest, name) for name in ("train", "val")}
        for name, dataset in data.items():
            tracks = {}
            for frame in dataset.frames:
                tracks.setdefault(frame["trajectory_id"], []).append(frame["frame_id"])
            if tracks != record["split"][name]:
                raise ValueError(f"Frozen split IDs differ for {scene}/{name}")
        graph = read_train_edges(root, receipt)
        assert len(graph["edges"]) == count
        train_path = root / "train_rgbd_edges.json"
        val_path = OUTPUTS / "validation_graphs" / scene / "val_rgbd_edges.json"
        val_graph = prepare_val_graph(data["val"], reference, val_path)
        dataset_index[scene] = data, graph, val_graph
        observations[scene] = {
            "train": observation_receipt(data["train"], graph, train_path, "train"),
            "val": observation_receipt(data["val"], val_graph, val_path, "val"),
            "train_frames": len(data["train"]), "val_frames": len(data["val"]),
        }
        print(f"{scene}: {count} frozen TRAIN edges, {len(val_graph['edges'])} independent VAL edges", flush=True)
    write_json(RESULTS / "rgbd_edge_manifest.json", observations)
    return dataset_index, observations


def pose_batches(dataset, device):
    return torch.from_numpy(np.stack([dataset.image(i) for i in range(len(dataset))])).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="6dof directory of the historical source checkout")
    parser.add_argument("--vgg", required=True, type=Path)
    args = parser.parse_args()
    sources = args.source.resolve()
    reference_path = sources / "outputs/rgbd_se3_pose_graph_pilot_v1/protocol_lock.json"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    if "A100" not in torch.cuda.get_device_name(device):
        raise RuntimeError("Step9-1 requires an A100")
    start = time.monotonic()
    h, prior_cfg = load_step6a(sources)
    cfg, val_protocol = freeze_protocol(sources, prior_cfg, reference_path)
    data, observation_receipts = load_scenes(read(reference_path))
    scene, seed = "office_2", 401
    (datasets, train_graph, val_graph) = data[scene]
    train, val = datasets["train"], datasets["val"]
    ids = streams(scene, seed)
    work = OUTPUTS / scene / f"seed{seed}"
    work.mkdir(parents=True, exist_ok=False)
    gt = torch.from_numpy(np.stack([train.camera(i) for i in range(len(train))])).to(device)
    val_gt = torch.from_numpy(np.stack([val.camera(i) for i in range(len(val))])).to(device)
    images, val_images = pose_batches(train, device), pose_batches(val, device)
    noisy, train_twists = noisy_cameras(gt, dict(cfg, seed=ids["train_noise"]))
    val_initial, val_twists = noisy_cameras(val_gt, dict(cfg, seed=ids["val_noise"]))
    initializer = initialize(train, noisy, dict(cfg, seed=ids["gaussian_init"]))
    initial_state = copy.deepcopy(initializer.state_dict())
    intrinsic = torch.as_tensor(train.K, device=device)
    metric, lpips_receipt = make_lpips(device, args.vgg)
    train_edges = observation_set(train, train_graph, observation_receipts[scene]["train"]["sha256"],
                                  "Frozen Step9-Preflight TRAIN RGB-D", device)
    val_edges = observation_set(val, val_graph, observation_receipts[scene]["val"]["sha256"],
                                "Step9-1 independent VAL RGB-D", device)
    cfg.update(width=train.width, height=train.height, seed=seed,
               photometric_schedule_seed=ids["train_images"], log_every=1, record_pose_grad_norm=True,
               check_finite_gradients=True)
    schedule = np.random.default_rng(ids["train_images"]).integers(0, len(train), size=cfg["iterations"])
    random_val = np.random.default_rng(ids["val_images"])
    val_schedule = np.concatenate([random_val.permutation(len(val))
                                   for _ in range((val_protocol["formal_steps"] + len(val) - 1) // len(val))])
    val_schedule = val_schedule[:val_protocol["formal_steps"]]
    smoke_schedule = val_schedule[:val_protocol["smoke_steps"]]
    np.savez_compressed(work / "initialization.npz", noisy_train=noisy.cpu().numpy(), noisy_val=val_initial.cpu().numpy(),
                        train_twists=train_twists.numpy(), val_twists=val_twists.numpy(),
                        train_schedule=schedule, val_schedule=val_schedule)
    manifest_path = RESULTS / "noise_initialization_manifest.json"
    noise = read(manifest_path)
    hashes = dict(train_noisy_cameras=state_digest({"camera": noisy}), val_noisy_cameras=state_digest({"camera": val_initial}),
                  initial_gaussians=state_digest(initial_state), train_schedule_formal_length=digest(schedule),
                  train_schedule_smoke_prefix=digest(schedule[:30]), val_schedule_formal_length=digest(val_schedule),
                  val_schedule_smoke_prefix=digest(smoke_schedule))
    noise["realized_smoke_cell"] = dict(scene=scene, seed=seed, hashes=hashes, initialization_sha256=sha(work / "initialization.npz"))
    write_json(manifest_path, noise)
    priors, prior_report = pretrain(h, prior_cfg, train, val, scene, seed, device, work, RESULTS)
    write_json(RESULTS / "prior_smoke_metrics.json", prior_report)
    weights = calibration(initializer, noisy, images, intrinsic, cfg, train_edges, priors, read(STEP7))
    weights["achieved_geo_fraction"] = weights["lambda_geo"] * weights["geo"]["l2"] / weights["photo_median_l2"]
    for entry in weights["latent"].values():
        entry["achieved_fraction"] = entry["lambda_latent"] * entry["l2"] / weights["photo_median_l2"]
    weights.update(scope="office_2/seed401 Smoke priors only", locked_before_downstream_smoke=True)
    write_json(RESULTS / "gradient_calibration_audit.json", weights)
    print("TRAIN gradient calibration complete", flush=True)
    smoke = dict(cfg, iterations=30, warmup=15, validation_every=30)
    summaries = {}
    for group in METHODS:
        model, rms = priors.get(group, (None, None))
        frozen_hash = state_digest(model.state_dict()) if model is not None else None
        constraint = PairedConstraints(train_edges, weights["lambda_geo"], model, rms,
                                       weights["latent"].get(group, {}).get("lambda_latent", 0.))
        gaussians, result = run_method(group, initial_state, noisy, gt, images, [], [], intrinsic, smoke, work, True, constraint)
        run = work / group
        logs = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines()]
        run_protocol = read(run / "protocol.json")
        train_log = RESULTS / f"{group}_3dgs_train.jsonl"
        write_log(train_log, logs)
        gaussian_hash = state_digest(gaussians.state_dict())
        gaussians_finite = all(torch.isfinite(p).all() for p in gaussians.parameters())
        frozen = model is None or (state_digest(model.state_dict()) == frozen_hash
                                   and all(not p.requires_grad and p.grad is None for p in model.parameters()))
        estimated, val_logs = fit_validation_poses(gaussians, val_initial, val_images, val_edges,
                                                   weights["lambda_geo"], intrinsic, smoke, smoke_schedule)
        torch.save(estimated.cpu(), run / "val_estimated_poses.pt")
        write_log(RESULTS / f"{group}_val_pose_train.jsonl", val_logs)
        val_result = validation_report(gaussians, estimated, val_initial, val_gt, val, val_images, metric,
                                       intrinsic, smoke, RESULTS / f"{group}_val_evaluation.json")
        checks = dict(
            data_loaded=len(train) == 210 and len(val) == 45,
            steps_and_warmup=len(logs) == 30 and all(row["pose_enabled"] == (row["step"] > 15) for row in logs),
            train_pose_gradient=result["pose_gradient_nonzero"] and all(
                row["pose_grad_l2"] > 0 for row in logs if row["pose_enabled"]),
            prior_frozen=frozen, gaussians_updated=gaussian_hash != hashes["initial_gaussians"],
            gaussians_finite=gaussians_finite, finite_losses=not result["nan_or_inf"],
            val_pose_gradient=all(row["pose_grad_l2"] > 0 for row in val_logs),
            val_cameras_updated=not torch.equal(estimated, val_initial),
            initial_assets_matched=run_protocol["initial_gaussian_digest"] == hashes["initial_gaussians"]
                                   and run_protocol["initial_cameras_sha256"] == hashes["train_noisy_cameras"]
                                   and run_protocol["train_schedule_sha256"] == hashes["train_schedule_smoke_prefix"]
                                   and run_protocol["objective"]["edge_manifest_sha256"] == observation_receipts[scene]["train"]["sha256"],
        )
        summaries[group] = dict(training=result, checks=checks, passed=all(checks.values()),
                                frozen_prior_sha256=frozen_hash, final_gaussians_sha256=gaussian_hash,
                                val_schedule_sha256=hashes["val_schedule_smoke_prefix"],
                                val_initial_cameras_sha256=hashes["val_noisy_cameras"],
                                val_edges_sha256=observation_receipts[scene]["val"]["sha256"],
                                val_pose_estimated=val_result["pose_estimated"],
                                gt_camera_rendering=val_result["rendering"]["gt_camera"]["mean"],
                                estimated_camera_rendering=val_result["rendering"]["estimated_camera"]["mean"])
        print(f"{group} downstream and VAL Smoke passed = {summaries[group]['passed']}", flush=True)
    passed = all(group["passed"] for group in summaries.values())
    environment = dict(gpu=torch.cuda.get_device_name(device), torch=torch.__version__, cuda=torch.version.cuda,
                       cudnn=torch.backends.cudnn.version(), gsplat=importlib.metadata.version("gsplat"),
                       python=sys.version.split()[0], tf32=False, amp=False, lpips=lpips_receipt,
                       CUDA_peak_MiB=torch.cuda.max_memory_allocated(device) / 2**20)
    write_json(RESULTS / "smoke_report.json", dict(scene=scene, seed=seed, passed=passed, methods=summaries,
               prior_steps=prior_cfg["training"]["smoke_steps"], total_seconds=time.monotonic() - start,
               environment=environment, test_access=False, formal_started=False))
    write_json(RESULTS / "decision.json", dict(status="PASS" if passed else "BLOCKED",
               formal_started=False, waits_for_formal_instruction=True, remaining_cells_started=0,
               formal_weights_measured=False, evidence_scope="office_2/seed401 short-run functional acceptance"))
    if not passed:
        raise RuntimeError("A downstream Smoke acceptance check failed")


if __name__ == "__main__":
    main()
