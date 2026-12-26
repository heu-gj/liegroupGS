#!/usr/bin/env python3
"""Run the nine locked Step9 formal cells, in order, with checkpoint recovery."""
import argparse
import copy
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS / "step9_1"), str(SCRIPTS)]

import numpy as np
import torch

from common import ROOT, sha, write_json
from downstream import PairedConstraints, fit_validation_poses, observation_set, validation_report, write_log
from priors import MLPPrior, load_step6a, pose_index, pretrain
from run_po3dgs_6dof import initialize, make_lpips, noisy_cameras, run_method, state_digest
from run_step7a_deeplie_3dgs import calibration
from smoke import BASE_REPORT, EDGE_COUNTS, METHODS, NAME, RESULTS as STEP9_1, digest, pose_batches, read, streams
from step7a_report import error_rows
from step9_preflight.prepared import PreparedReplica, load_capture, read_train_edges

BASE = "486e4a9c17bb53e749679937ed374c8f99d13631"
RESULTS = ROOT / "results" / NAME / "step9_2"
OUTPUTS = ROOT / "outputs" / NAME / "step9_2"
FIGURES = ROOT / "figures" / NAME / "step9_2"


def freeze(path, record):
    """Verify committed input facts on resume, or save a new small receipt."""
    canonical = json.loads(json.dumps(record, allow_nan=False))
    if path.exists():
        if read(path) != canonical:
            raise ValueError(f"Run inputs changed: {path}")
    else:
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        write_json(temporary, canonical)
        temporary.replace(path)


def load_data(protocol, scenes=tuple(EDGE_COUNTS)):
    if sha(BASE_REPORT) != protocol["source_split"]["sha256"]:
        raise ValueError("Frozen split manifest differs")
    split = read(BASE_REPORT)["scenes"]
    observed = read(STEP9_1 / "rgbd_edge_manifest.json")
    data = {}
    for scene in scenes:
        count = EDGE_COUNTS[scene]
        record = split[scene]
        root = Path(record["root"])
        receipt = read(root.parents[1] / "capture" / scene / "data_audit.json")
        if (record["transforms_sha256"], record["train_edges_sha256"]) != (
                receipt["input_transforms_sha256"], receipt["train_edges_sha256"]):
            raise ValueError(f"Capture receipt differs for {scene}")
        manifest = load_capture(root, receipt)
        datasets = {name: PreparedReplica(root, manifest, name) for name in ("train", "val")}
        for name, ds in datasets.items():
            tracks = {}
            for row in ds.frames:
                tracks.setdefault(row["trajectory_id"], []).append(row["frame_id"])
            if tracks != record["split"][name]:
                raise ValueError(f"Capture split differs for {scene}/{name}")
        train = read_train_edges(root, receipt)
        val_path = Path(observed[scene]["val"]["path"])
        if sha(val_path) != observed[scene]["val"]["sha256"] or receipt["train_edges_sha256"] != observed[scene]["train"]["sha256"]:
            raise ValueError(f"Locked graph receipt differs for {scene}")
        val = read(val_path)
        if len(train["edges"]) != count or val["test_access"] or val["GT_used"]:
            raise ValueError(f"Unexpected measured graph for {scene}")
        for name, graph in (("train", train), ("val", val)):
            if ([e["edge_id"] for e in graph["edges"]] != observed[scene][name]["edge_ids"]
                    or any(e["split"] != name or e["GT_used"] for e in graph["edges"])):
                raise ValueError(f"Invalid {scene}/{name} edge index")
        data[scene] = (datasets, train, val, observed[scene])
    return data


def progress(cells):
    from csv import DictWriter
    fields = ("scene", "seed", "status", "completed_priors", "completed_methods")
    path = RESULTS / "formal_training_progress.csv"
    temp = path.with_suffix(".tmp")
    lines = []
    for item in cells:
        scene, seed = item["scene"], item["seed"]
        cell = RESULTS / scene / f"seed{seed}"
        priors = [m for m in ("C1", "MLP") if (cell / f"{m}_prior_summary.json").exists()]
        methods = [m for m in METHODS if (cell / m / "completion.json").exists()]
        complete = (cell / "completion.json").exists()
        lines.append(dict(scene=scene, seed=seed, status="COMPLETE" if complete else "RUNNING" if cell.exists() else "PENDING",
                          completed_priors=",".join(priors), completed_methods=",".join(methods)))
    with temp.open("w", newline="") as file:
        writer = DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    temp.replace(path)


def score_group(group, model, rms, weight, cfg, i, inputs, val_protocol, work, report, metric, device):
    train, val, gt, val_gt, images, val_images, noisy, val_init, train_edges, val_edges, k, val_order = inputs
    out = work / group
    rep = report / group
    rep.mkdir(parents=True, exist_ok=True)
    done = rep / "completion.json"
    if done.exists():
        record = read(done)
        for path, digest_expected in record["local_sha256"].items():
            if sha(ROOT / path) != digest_expected:
                raise ValueError(f"Completed artifact changed: {path}")
        return
    torch.cuda.reset_peak_memory_stats(device)
    constraints = PairedConstraints(train_edges, weight["lambda_geo"], model, rms,
                                    weight["latent"].get(group, {}).get("lambda_latent", 0.))
    fixed = state_digest(model.state_dict()) if model is not None else None
    run_cfg = dict(cfg, frozen_prior_sha256=fixed)
    gauss, training = run_method(group, i, noisy, gt, images, [], [], k, run_cfg, work, pose_constraints=constraints, resumable=True)
    train_peak = torch.cuda.max_memory_allocated(device) / 2**20
    checkpoint = ROOT / training["checkpoint"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    protocol = read(out / "protocol.json")
    identity = read(report / "initialization.json")
    if (protocol["initial_gaussian_digest"] != identity["initial_gaussians"]
            or protocol["initial_cameras_sha256"] != identity["train_noisy_cameras"]
            or protocol["train_schedule_sha256"] != identity["train_schedule"]
            or protocol["objective"]["edge_manifest_sha256"] != identity["train_edge_sha256"]):
        raise ValueError(f"Paired initialization failed for {group}")
    final_digest = state_digest(gauss.state_dict())
    if (training["selected_step"] != cfg["iterations"] or not training["pose_gradient_nonzero"]
            or final_digest == identity["initial_gaussians"]
            or not all(torch.isfinite(p).all() for p in gauss.parameters())
            or not torch.isfinite(state["camera_c2w"]).all()
            or (model is not None and (state_digest(model.state_dict()) != fixed
                                       or any(p.requires_grad or p.grad is not None for p in model.parameters())))):
        raise ValueError(f"Downstream formal numerical acceptance failed for {group}")
    torch.cuda.reset_peak_memory_stats(device)
    val_resume = out / "val_resume.pt"
    estimated, val_log = fit_validation_poses(gauss, val_init, val_images, val_edges, weight["lambda_geo"], k, cfg,
                                              val_order, resume_path=val_resume)
    receipt = torch.load(val_resume, map_location="cpu", weights_only=True)
    if (len(val_log) != val_protocol["formal_steps"] or not any(row["pose_grad_l2"] > 0 for row in val_log)
            or set(row["val_index"] for row in val_log) != set(range(len(val)))):
        raise ValueError(f"Incomplete independent VAL estimation for {group}")
    val_peak = torch.cuda.max_memory_allocated(device) / 2**20
    torch.save(estimated.cpu(), out / "val_estimated_cameras.pt")
    examples = out / "examples"
    examples.mkdir(exist_ok=True)
    evaluation = validation_report(gauss, estimated, val_init, val_gt, val, val_images, metric, k, cfg,
                                   rep / "val_evaluation.json", example_root=examples)
    frames = val.frames
    trajectory = [{"id": row["frame_id"], "track": row["trajectory_id"],
                   "noisy": val_init[j, :3, 3].tolist(), "reference": val_gt[j, :3, 3].tolist(),
                   "estimate": estimated[j, :3, 3].tolist()} for j, row in enumerate(frames)]
    write_json(rep / "val_trajectory.json", trajectory)
    train_poses = error_rows(state["camera_c2w"], gt.cpu(), train.frames)
    train_initial = error_rows(noisy.cpu(), gt.cpu(), train.frames)
    write_json(rep / "train_pose.json", {"final": train_poses, "noisy": train_initial})
    write_log(rep / "val_pose_train.jsonl", val_log)
    shutil.copyfile(out / "train.jsonl", rep / "3dgs_train.jsonl")
    shutil.copyfile(out / "protocol.json", rep / "3dgs_protocol.json")
    write_json(done, dict(training=training, training_peak_MiB=train_peak, val_seconds=receipt["seconds"],
                          val_pose_peak_MiB=val_peak, val_steps=len(val_log), val_pose=evaluation["pose_estimated"],
                          rendering={k: v["mean"] for k, v in evaluation["rendering"].items()},
                          local_sha256={str(path.relative_to(ROOT)):sha(path) for path in
                                        (checkpoint, out / "val_estimated_cameras.pt")},
                          final_gaussian_sha256=final_digest, prior_sha256=fixed, shared_initialization=identity,
                          visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "")))


def cell_paths(scene, seed):
    folder = Path(scene) / f"seed{seed}"
    return OUTPUTS / folder, RESULTS / folder


def initial_priors(h, train, scene, seed, device, work, report):
    norm = h.normalizer(pose_index(train))
    priors = {}
    for method in ("C1", "MLP"):
        summary = read(report / f"{method}_prior_summary.json")
        checkpoint = work / f"{method}_prior_step5000.pt"
        if sha(checkpoint) != summary["checkpoint_sha256"] or summary["steps"] != 5000:
            raise ValueError(f"Invalid final prior for {scene}/seed{seed}/{method}")
        model = h.clean_model("C", norm, seed) if method == "C1" else MLPPrior(**norm)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (state["identity"]["scene"], state["identity"]["seed"], state["identity"]["method"], state["step"]) != (
                scene, seed, method, 5000):
            raise ValueError(f"Prior identity disagrees for {scene}/seed{seed}/{method}")
        model.load_state_dict(state["model"])
        rms = summary["curve"][-1]["latent"]["train_centered_L2_rms"]
        priors[method] = (model.to(device).eval().requires_grad_(False), rms)
    return priors


def downstream_inputs(scene, seed, assets, protocol, val, noise_streams, device):
    work, report = cell_paths(scene, seed)
    datasets, train_graph, val_graph, obs = assets
    train, val_ds = datasets["train"], datasets["val"]
    cfg = dict(protocol["downstream"])
    ids = streams(scene, seed)
    if noise_streams[scene][str(seed)] != ids:
        raise ValueError("Seed streams do not match the protocol")
    cfg.update(width=train.width, height=train.height, seed=seed, photometric_schedule_seed=ids["train_images"],
               log_every=50, record_pose_grad_norm=True, check_finite_gradients=True)
    gt, val_gt = (pose_index(ds)["T"].to(device) for ds in (train, val_ds))
    noisy, _ = noisy_cameras(gt, dict(cfg, seed=ids["train_noise"]))
    val_init, _ = noisy_cameras(val_gt, dict(cfg, seed=ids["val_noise"]))
    images, val_images = (pose_batches(ds, device) for ds in (train, val_ds))
    init_snapshot = work / "initial_gaussians.pt"
    i = None
    if init_snapshot.exists():
        i = torch.load(init_snapshot, map_location=device, weights_only=True)
    else:
        initializer = initialize(train, noisy, dict(cfg, seed=ids["gaussian_init"]))
        i = copy.deepcopy(initializer.state_dict())
    k = torch.as_tensor(train.K, device=device)
    train_edges = observation_set(train, train_graph, obs["train"]["sha256"], "Frozen Step9-Preflight TRAIN RGB-D", device)
    val_edges = observation_set(val_ds, val_graph, obs["val"]["sha256"], "Frozen Step9-1 VAL RGB-D", device)
    train_order = np.random.default_rng(ids["train_images"]).integers(0, len(train), size=cfg["iterations"])
    val_random = np.random.default_rng(ids["val_images"])
    val_order = np.concatenate([val_random.permutation(len(val_ds))
                                for _ in range((val["formal_steps"] + len(val_ds) - 1) // len(val_ds))])[:val["formal_steps"]]
    identity = dict(scene=scene, seed=seed, rng_streams=ids, train_noisy_cameras=state_digest({"camera": noisy}),
                    val_noisy_cameras=state_digest({"camera": val_init}), initial_gaussians=state_digest(i),
                    train_schedule=digest(train_order), val_schedule=digest(val_order),
                    train_edge_sha256=obs["train"]["sha256"], val_edge_sha256=obs["val"]["sha256"])
    freeze(report / "initialization.json", identity)
    inputs = (train, val_ds, gt, val_gt, images, val_images, noisy, val_init, train_edges, val_edges, k, val_order)
    return cfg, i, inputs, identity


def calibrate(scene, seed, assets, h, protocol, val, noise, device):
    from run_po3dgs_6dof import atomic_save
    from src.gs.gaussian_model import GaussianModel
    work, report = cell_paths(scene, seed)
    cfg, initial, inputs, identity = downstream_inputs(scene, seed, assets, protocol, val, noise, device)
    snapshot = work / "initial_gaussians.pt"
    if not snapshot.exists():
        atomic_save(snapshot, initial)
    priors = initial_priors(h, inputs[0], scene, seed, device, work, report)
    prior_sha = {m: read(report / f"{m}_prior_summary.json")["checkpoint_sha256"] for m in priors}
    weight_path = report / "calibration.json"
    if weight_path.exists():
        weight = read(weight_path)
        if weight["prior_sha256"] != prior_sha or weight["initialization"] != identity:
            raise ValueError("Calibration provenance changed")
    else:
        initializer = GaussianModel(initial["xyz"], initial["color"].sigmoid(), initial["log_scale"].exp())
        initializer.load_state_dict(initial)
        weight = calibration(initializer, inputs[6], inputs[4], inputs[10], cfg, inputs[8], priors,
                             {"pose_grad_calibration": protocol["step7a_calibration"]})
        weight.update(prior_sha256=prior_sha, initialization=identity, locked_before_3dgs=True)
        freeze(weight_path, weight)


def downstream_worker(scene, seed, method, assets, h, protocol, val, noise, metric, device):
    work, report = cell_paths(scene, seed)
    cfg, i, inputs, identity = downstream_inputs(scene, seed, assets, protocol, val, noise, device)
    weight = read(report / "calibration.json")
    if weight["initialization"] != identity or not weight["locked_before_3dgs"]:
        raise ValueError(f"Invalid locked calibration for {scene}/seed{seed}")
    model, rms = (None, None) if method == "G1" else initial_priors(h, inputs[0], scene, seed, device, work, report)[method]
    print(f"{scene}/seed{seed} {method} downstream on GPU {os.environ.get('CUDA_VISIBLE_DEVICES', '')}", flush=True)
    score_group(method, model, rms, weight, cfg, i, inputs, val, work, report, metric, device)


def workers(args, phase, scene, seed, methods, cells):
    # The parent launches only methods within the current cell. Each process sees one A100.
    from time import sleep
    gpu_ids = args.worker_gpus.split(",")
    for start in range(0, len(methods), len(gpu_ids)):
        processes = {}
        try:
            for method, gpu_id in zip(methods[start:start + len(gpu_ids)], gpu_ids):
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--source", str(args.source.resolve()),
                           "--vgg", str(args.vgg.resolve()), "--worker", phase, scene, str(seed), method]
                processes[method] = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_id))
            while processes:
                for method, process in list(processes.items()):
                    status = process.poll()
                    if status is not None:
                        if status:
                            raise RuntimeError(f"{scene}/seed{seed}/{method} {phase} exited with status {status}")
                        progress(cells)
                        del processes[method]
                if processes:
                    sleep(1)
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
            for process in processes.values():
                process.wait()


def run_cell(scene, seed, assets, h, prior_cfg, protocol, val, noise, metric, device, cells, args):
    work, report = cell_paths(scene, seed)
    work.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    progress(cells)
    print(f"=== {scene}/seed{seed} ===", flush=True)
    datasets = assets[0]
    if args.worker_gpus:
        todo = [m for m in ("C1", "MLP") if not (report / f"{m}_prior_summary.json").exists()]
        workers(args, "prior", scene, seed, todo, cells)
    else:
        _, prior_receipt = pretrain(h, prior_cfg, datasets["train"], datasets["val"], scene, seed,
                                   device, work, report, formal=True)
        freeze(report / "prior_receipt.json", {k: v for k, v in prior_receipt.items() if k != "summary"})
    if args.worker_gpus and not (report / "prior_receipt.json").exists():
        schedule = work / "prior_schedule.npz"
        norm = h.normalizer(pose_index(datasets["train"]))
        freeze(report / "prior_receipt.json", dict(schedule_sha256=sha(schedule), schedule_prefix_shared=True,
               normalization={"center": norm["center"].tolist(), "scale": float(norm["scale"])}))
    progress(cells)
    calibrate(scene, seed, assets, h, protocol, val, noise, device)
    if args.worker_gpus:
        todo = [m for m in METHODS if not (report / m / "completion.json").exists()]
        workers(args, "downstream", scene, seed, todo, cells)
    else:
        for method in METHODS:
            downstream_worker(scene, seed, method, assets, h, protocol, val, noise, metric, device)
            progress(cells)
    freeze(report / "completion.json", dict(scene=scene, seed=seed, methods=list(METHODS),
                                             complete=True, test_access=False))
    progress(cells)
    print(f"COMPLETE {scene}/seed{seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="6dof directory for pinned Step6A training sources")
    parser.add_argument("--vgg", required=True, type=Path)
    parser.add_argument("--through-scene", choices=tuple(EDGE_COUNTS), default="office_4")
    parser.add_argument("--worker-gpus", help="Comma-separated A100 indices for concurrent methods within one cell")
    parser.add_argument("--worker", nargs=4, metavar=("PHASE", "SCENE", "SEED", "METHOD"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_gpus:
        gpus = args.worker_gpus.split(",")
        if len(set(gpus)) != len(gpus) or not all(g.isdecimal() for g in gpus):
            parser.error("--worker-gpus must list distinct numeric GPU indices")
    if args.worker:
        execute(args)
        return
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with (OUTPUTS / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args)


def execute(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    if "A100" not in torch.cuda.get_device_name(device):
        raise ValueError("Expected A100")
    source = args.source.resolve()
    h, prior = load_step6a(source)
    locked_path = STEP9_1 / "protocol_lock.json"
    val_path = STEP9_1 / "val_pose_evaluation_protocol.json"
    protocol, val_protocol = read(locked_path), read(val_path)
    cells = protocol["formal_cells"]
    if (len(cells) != 9 or prior["training"] != protocol["pretrain"] or sha(val_path) != protocol["val_protocol_sha256"]
            or read(STEP9_1 / "decision.json")["status"] != "PASS"
            or protocol["downstream"]["iterations"] != 3000 or val_protocol["formal_steps"] != 300
            or subprocess.run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"], cwd=ROOT).returncode):
        raise ValueError("Step9-1 protocol baseline mismatch")
    data = load_data(protocol)
    noise = read(STEP9_1 / "noise_initialization_manifest.json")["seed_streams"]
    if args.worker:
        phase, scene, seed_text, method = args.worker
        seed = int(seed_text)
        work, report = cell_paths(scene, seed)
        if phase == "prior" and method in {"C1", "MLP"}:
            datasets = data[scene][0]
            pretrain(h, prior, datasets["train"], datasets["val"], scene, seed, device, work, report,
                     formal=True, only=method)
        elif phase == "downstream" and method in METHODS:
            metric, _ = make_lpips(device, args.vgg)
            downstream_worker(scene, seed, method, data[scene], h, protocol, val_protocol, noise, metric, device)
        else:
            raise ValueError("Invalid formal worker")
        return
    metric, lpips = make_lpips(device, args.vgg)
    freeze(RESULTS / "execution_protocol.json", dict(step9_1_commit=BASE, formal_cells=cells,
           step9_1_protocol_sha256=sha(locked_path), step9_1_val_protocol_sha256=sha(val_path),
           frozen_split_sha256=sha(BASE_REPORT), formal_steps=protocol["pretrain"]["steps"],
           downstream=protocol["downstream"], val_steps=val_protocol["formal_steps"], test_access=False,
           gpu=torch.cuda.get_device_name(device), torch=torch.__version__, cuda=torch.version.cuda,
           cudnn=torch.backends.cudnn.version(), gsplat=importlib.metadata.version("gsplat"), python=sys.version.split()[0],
           amp=False, tf32=False, lpips=lpips))
    progress(cells)
    for cell in cells:
        scene, seed = cell["scene"], cell["seed"]
        if scene not in list(EDGE_COUNTS)[:list(EDGE_COUNTS).index(args.through_scene) + 1]:
            break
        if (RESULTS / scene / f"seed{seed}" / "completion.json").exists():
            print(f"ALREADY COMPLETE {scene}/seed{seed}", flush=True)
            continue
        run_cell(scene, seed, data[scene], h, prior, protocol, val_protocol, noise, metric, device, cells, args)


if __name__ == "__main__":
    main()
