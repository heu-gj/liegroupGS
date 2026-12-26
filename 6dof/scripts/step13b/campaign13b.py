"""Paired Replica 3DGS noise experiment with frozen Step12A DeepLie priors."""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS / name) for name in ("step12b", "step9_2", "step9_1")] + [str(SCRIPTS)]

import numpy as np
import torch

from campaign import assert_frozen, gaussian, method_constraints, priors, SCENES, SEEDS, STEP12A, val_rpe
from common import ROOT, sha
from downstream import observation_set
from formal import freeze
from priors import pose_index
from run_po3dgs_6dof import atomic_save, evaluate, initialize, make_lpips, noisy_cameras, run_method, state_digest
from run_step7a_deeplie_3dgs import calibration
from smoke import BASE_REPORT, EDGE_COUNTS, NAME as STEP9, RESULTS as STEP9_1, digest, pose_batches, read, streams
from src.cameras.se3 import pose_errors
from step9_preflight.prepared import PreparedReplica, load_capture, read_train_edges

NAME = "step13B_replica_pose_noise_nvs_v1"
WORK = ROOT / "outputs" / NAME
RESULTS = ROOT / "results" / NAME
STEP12B = "step12B_d1_deeplie_3dgs_downstream_v1"
COMMITS = {"step9": "51b5e9e530e34c38c925e34b4c70e472bf43ef60",
           "step12a": "6aeae08118240e8fbd5d00ee3f2cad1d837e9e53",
           "step12b": "26196f826a2413ef7f8decac73dc0d80958ee14b"}
SCALES = {"N05": 0.5, "N10": 1.0, "N20": 2.0}
METHODS = {"N0": None, "N1": "G1", "N2": "D0", "N3": "D1"}
VGG = Path("/data1/users/zhangqun/.cache/torch/hub/checkpoints/vgg16-397923af.pth")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def data_assets(scene, protocol, paired):
    require(sha(BASE_REPORT) == protocol["source_split"]["sha256"], "Historical split lock differs")
    entries = read(BASE_REPORT)["scenes"][scene]
    root = Path(entries["root"])
    receipt = read(root.parents[1] / "capture" / scene / "data_audit.json")
    manifest = load_capture(root, receipt)
    require(entries["transforms_sha256"] == receipt["input_transforms_sha256"], "Capture hash differs")
    train = PreparedReplica(root, manifest, "train")
    rows = defaultdict(list)
    for frame in train.frames:
        rows[frame["trajectory_id"]].append(frame["frame_id"])
    require(dict(rows) == entries["split"]["train"] and len(train) == 210 and len(rows) == 14,
            f"TRAIN split changed: {scene}")
    graph = read_train_edges(root, receipt)
    locked = read(STEP9_1 / "rgbd_edge_manifest.json")[scene]["train"]
    require(entries["train_edges_sha256"] == receipt["train_edges_sha256"] == locked["sha256"]
            == paired["train_edge_sha256"] and len(graph["edges"]) == EDGE_COUNTS[scene] and
            [x["edge_id"] for x in graph["edges"]] == locked["edge_ids"], "TRAIN observation graph differs")
    return train, graph, entries, root, manifest


def noise_matrices(gt, cfg, stream, historical_sha):
    return_values = {}
    for name, scale in SCALES.items():
        # Replays the same CPU Gaussian draws for every level. The original V(phi)
        # correction gives exact physical translation RMS at each rotation scale.
        camera, xi = noisy_cameras(gt, dict(cfg, seed=stream,
            translation_noise_rms_m=cfg["translation_noise_rms_m"] * scale,
            rotation_noise_rms_deg=cfg["rotation_noise_rms_deg"] * scale))
        values = pose_errors(camera, gt)
        require(abs(values["translation_rmse_m"] - .05 * scale) < 1e-6 and
                abs(values["rotation_geodesic_rmse_deg"] - 5. * scale) < 1e-4, f"Wrong noise RMS at {name}")
        return_values[name] = (camera, xi, values)
    found = state_digest({"camera": return_values["N10"][0]})
    if found != historical_sha:
        raise ValueError(f"N10 SHA-256 mismatch, expected {historical_sha}, got {found}")
    base_xi = return_values["N10"][1]
    for key, scale in SCALES.items():
        xi = return_values[key][1]
        torch.testing.assert_close(xi[:, 3:], base_xi[:, 3:] * scale, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(torch.nn.functional.normalize(xi[:, :3]),
                                   torch.nn.functional.normalize(base_xi[:, :3]), rtol=1e-12, atol=1e-12)
    return return_values


def select_weights(data, models, rule, weights9, weights12, level):
    initializer = gaussian(data["initial"])
    args = (initializer, data["noisy"], data["images"], data["intrinsic"], data["cfg"], data["train_edges"])
    geo = calibration(*args, {}, {"pose_grad_calibration": rule})
    latent = calibration(*args, models, {"pose_grad_calibration": rule}, schedule=data["schedule"])
    if level == "N10":
        for probe, historical in ((geo, weights9), (latent, weights12)):
            require(not historical["validation_used"] and
                    [e["train_index"] for e in probe["photo_pose_gradient"]] ==
                    [e["train_index"] for e in historical["photo_pose_gradient"]], "N10 calibration samples changed")
            np.testing.assert_allclose(probe["photo_median_l2"], historical["photo_median_l2"], rtol=2e-4)
            np.testing.assert_allclose(probe["geo"]["l2"], historical["geo"]["l2"], rtol=2e-4)
        np.testing.assert_allclose(geo["lambda_geo"], weights9["lambda_geo"], rtol=2e-4)
        for m in models:
            np.testing.assert_allclose(latent["latent"][m]["lambda_latent"],
                                       weights12["latent"][m]["lambda_latent"], rtol=2e-4)
        return {"lambda_geo": weights9["lambda_geo"], "latent": weights12["latent"],
                "geo_probe": weights9, "latent_photo_probe": latent["photo_pose_gradient"],
                "latent_photo_median_l2": weights12["photo_median_l2"], "replayed": True}
    return {"lambda_geo": geo["lambda_geo"], "latent": latent["latent"],
            "geo_probe": geo, "latent_photo_probe": latent["photo_pose_gradient"],
            "latent_photo_median_l2": latent["photo_median_l2"], "replayed": False}


def history_group(args, part, label, data, weights, verified, fixed, val_ids, metric_receipt):
    reports12 = args.step12b / "6dof/results" / STEP12B / "cells" / part
    historical = read(reports12 / "completion.json")["groups"][label]
    asset = read(reports12 / "assets.json")
    require(all(asset["initialization"][key] == fixed[key] for key in (
        "train_noisy_cameras", "initial_gaussians", "train_schedule", "train_edge_sha256")),
        "Step12B initialization disagrees")
    historical_cfg = {k: v for k, v in data["cfg"].items()
                      if k not in {"record_component_pose_gradients"}}
    training = historical["training"]
    root = (args.step9 if label == "G1" else args.step12b) / "6dof"
    checkpoint = root / training["checkpoint"]
    if label == "G1":
        reports9 = root / "results" / STEP9 / "step9_2" / part / "G1"
        source = read(reports9 / "completion.json")
        protocol = read(reports9 / "3dgs_protocol.json")
        log_path = reports9 / "3dgs_train.jsonl"
        require(source["training"] == training and asset["G1"]["status"] == "REUSED", "Historical G1 differs")
        require(all(source["shared_initialization"][k] == fixed[k] for k in (
            "train_noisy_cameras", "initial_gaussians", "train_schedule", "train_edge_sha256")),
            "Historical G1 pairing differs")
    else:
        protocol = read(checkpoint.parent / "protocol.json")
        log_path = reports12 / label / "training.jsonl"
        require(asset["priors"][label]["checkpoint_sha256"] == verified[label]["checkpoint_sha256"] and
                asset["priors"][label]["model_sha256"] == verified[label]["model_sha256"],
                "Historical frozen prior differs")
    config = read(checkpoint.parent / "config.json")
    require(all(config.get(k) == v for k, v in historical_cfg.items()) and config["method"] == label,
            f"Historical 3DGS configuration differs: {label}")
    require(config.get("frozen_prior_sha256") == verified.get(label, {}).get("model_sha256"),
            f"Historical trained prior binding differs: {label}")
    require(training["selected_step"] == training["iterations"] == 3000 and
            training["checkpoint_sha256"] == sha(checkpoint) and config["fixed_final"] and
            protocol["selection"] == "fixed final step" and protocol["val_counts"] == 0 and
            protocol["train_counts"] == 210 and protocol["steps"] == 3000 and protocol["warmup"] == 600 and
            protocol["initial_cameras_sha256"] == fixed["train_noisy_cameras"] and
            protocol["initial_gaussian_digest"] == fixed["initial_gaussians"] and
            protocol["train_schedule_sha256"] == fixed["train_schedule"], f"Historical checkpoint differs: {label}")
    require(protocol["objective"] == method_constraints(data, data["models"], weights, label, "train").description(),
            f"Historical training loss differs: {label}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(payload["step"] == 3000 and payload["config"] == {
        k: v for k, v in config.items() if k != "method"}, "Checkpoint config disagrees")
    val_path = reports12 / label / "physical_only.json"
    require(sha(val_path) == historical["evaluations"]["physical_only"]["evaluation_sha256"],
            "Historical VAL score hash mismatch")
    previous_metric = read(args.step12b / "6dof/results" / STEP12B / "lpips_receipt.json")
    val = read(val_path)
    require(state_digest(payload["gaussians"]) == val["frozen_gaussian_sha256"] and
            all(previous_metric[k] == metric_receipt[k] for k in ("metric", "vgg_sha256", "lpips_sha256")),
            "Historical GT rendering map or LPIPS differs")
    rendering = val["rendering"]["gt_camera"]
    require(rendering["camera_mode"] == "gt_camera" and
            [r["frame_id"] for r in rendering["per_view"]] == val_ids and
            all(-1 <= r["SSIM"] <= 1 for r in rendering["per_view"]), "Historical VAL coverage or metrics differ")
    audit = {"status": "REUSED", "from": "Step9 G1 via Step12B" if label == "G1" else "Step12B",
             "checkpoint": str(checkpoint), "checkpoint_sha256": training["checkpoint_sha256"],
             "val_score_sha256": sha(val_path), "gaussian_sha256": val["frozen_gaussian_sha256"]}
    return checkpoint, training, log_path, rendering, audit


def train_one(method, data, weights, verified, out, smoke):
    label = METHODS[method]
    constraint = None if label is None else method_constraints(data, data["models"], weights, label, "train")
    cfg = dict(data["cfg"], frozen_prior_sha256=verified.get(label, {}).get("model_sha256"),
               record_component_pose_gradients=True)
    if smoke:
        cfg.update(iterations=30, warmup=15, validation_every=30, log_every=1)
    summary_path = out / method / "training_summary.json"
    if summary_path.exists():
        summary = read(summary_path)
    else:
        # Provide the noisy cameras to the legacy diagnostic reference slot.
        # The trainer only receives noisy pose, TRAIN RGB and measured TRAIN edges.
        _, summary = run_method(method, data["initial"], data["noisy"], data["noisy"], data["images"],
                                [], [], data["intrinsic"], cfg, out, smoke=smoke,
                                pose_constraints=constraint, resumable=True)
    checkpoint = ROOT / summary["checkpoint"]
    require(summary["selected_step"] == cfg["iterations"] and sha(checkpoint) == summary["checkpoint_sha256"],
            "Fixed terminal checkpoint mismatch")
    protocol = read(out / method / "protocol.json")
    require(protocol["initial_gaussian_digest"] == data["initial_sha"] and protocol["val_counts"] == 0 and
            protocol["initial_cameras_sha256"] == state_digest({"camera": data["noisy"]}) and
            protocol["train_schedule_sha256"] == digest(data["schedule"][:cfg["iterations"]]),
            "3DGS training inputs differ")
    log_path = out / method / "train.jsonl"
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    require(rows[-1]["step"] == cfg["iterations"] and all(np.isfinite(r["loss"]) for r in rows), "Invalid training log")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    final_pose = payload["camera_c2w"]
    checks = {"gaussian_updated": state_digest(payload["gaussians"]) != data["initial_sha"],
              "gaussians_finite": all(torch.isfinite(p).all().item() for p in payload["gaussians"].values()),
              "no_val_in_trainer": protocol["val_counts"] == 0,
              "pose": torch.equal(final_pose, data["noisy"].cpu()) if label is None else
              summary["pose_gradient_nonzero"] and all(
                  r["pose_grad_l2"] > 0 and (label == "G1" or r["latent_loss_pose_grad_l2"] > 0)
                  for r in rows if r["pose_enabled"])}
    require(all(checks.values()), f"{method} failed acceptance: {checks}")
    assert_frozen(data["models"], verified)
    return checkpoint, summary, log_path, {"status": "TRAINED", "checkpoint_sha256": sha(checkpoint), "checks": checks}


def score(checkpoint, val, metric, data, device, example_dir=None):
    package = torch.load(checkpoint, map_location=device, weights_only=True)
    model = gaussian(package["gaussians"]).to(device).eval().requires_grad_(False)
    if example_dir is not None:
        example_dir.mkdir(parents=True, exist_ok=True)
    ids = [frame["frame_id"] for frame in val.frames]
    return evaluate(model, pose_batches(val, device), pose_index(val)["T"].to(device),
                    data["intrinsic"], data["cfg"], metric=metric, ids=ids, example_dir=example_dir)


def run_cell(args, protocol, device):
    part = Path(args.scene) / f"seed{args.seed}"
    stage = "smoke" if args.phase == "smoke" else "formal"
    out = WORK / stage / part
    out.mkdir(parents=True, exist_ok=True)
    reports9 = args.step9 / "6dof/results" / STEP9 / "step9_2" / part
    reports12 = args.step12b / "6dof/results" / STEP12B / "cells" / part
    fixed = read(reports9 / "initialization.json")
    seed = streams(args.scene, args.seed)
    require(seed == fixed["rng_streams"], "Historical Step9 seed streams differ")
    train, graph, splits, root, manifest = data_assets(args.scene, protocol, fixed)
    base_cfg = dict(protocol["downstream"], seed=args.seed, photometric_schedule_seed=seed["train_images"],
                    log_every=50, record_pose_grad_norm=True, check_finite_gradients=True)
    gt = pose_index(train)["T"]
    noise = noise_matrices(gt, base_cfg, seed["train_noise"], fixed["train_noisy_cameras"])
    if args.phase == "noise":
        records = {k: {"camera_sha256": state_digest({"camera": v[0]}), **v[2]} for k, v in noise.items()}
        freeze(out / "noise_replay.json", {"historical_n10_sha256": fixed["train_noisy_cameras"], "levels": records})
        print(f"PASS {part} exact N10 replay", flush=True)
        return
    train_edges = observation_set(train, graph, fixed["train_edge_sha256"], "Frozen Step9 TRAIN RGB-D", device)
    hashes = {(r["scene"], r["seed"], r["method"]): r["sha256"] for r in read(
        args.step12a / "6dof/results" / STEP12A / "checkpoint_hash_audit.json")[
            "verified_continuation_checkpoints"] if r["step"] == 8000}
    models, verified = priors(args.step12a, (args.scene, args.seed), train, device, hashes)
    images = pose_batches(train, device)
    schedule = np.random.default_rng(seed["train_images"]).integers(0, len(train), size=3000)
    require(digest(schedule) == fixed["train_schedule"], "Historical TRAIN sampling order differs")
    weights9, weights12 = read(reports9 / "calibration.json"), read(reports12 / "calibration.json")
    require(weights9["initialization"] == fixed and weights12["lambda_geo"] == weights9["lambda_geo"] and
            weights12["frozen_priors"] == {m: v["model_sha256"] for m, v in verified.items()},
            "Historical calibration source changed")
    freeze(out / "assets.json", {"scene": args.scene, "seed": args.seed, "frozen_priors": verified,
                                 "train_pose_manifest_sha256": splits["transforms_sha256"],
                                 "train_edge_sha256": fixed["train_edge_sha256"],
                                 "train_schedule_sha256": fixed["train_schedule"]})

    metric = metric_info = None
    for level in args.levels:
        folder = out / level
        folder.mkdir(exist_ok=True)
        lock = (folder / "run.lock").open("a")
        with lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (folder / "completion.json").exists():
                continue
            print(f"START {stage} {part}/{level}", flush=True)
            scale = SCALES[level]
            noisy, xi, stats = noise[level]
            noisy = noisy.to(device)
            cfg = dict(base_cfg, translation_noise_rms_m=.05 * scale, rotation_noise_rms_deg=5. * scale)
            init_path = folder / "initial_gaussians.pt"
            if level == "N10":
                legacy = args.step9 / "6dof/outputs" / STEP9 / "step9_2" / part / "initial_gaussians.pt"
                if legacy.exists():
                    initial = torch.load(legacy, map_location=device, weights_only=True)
                elif init_path.exists():
                    initial = torch.load(init_path, map_location=device, weights_only=True)
                else:
                    initial = initialize(train, noisy, dict(cfg, seed=seed["gaussian_init"])).state_dict()
                require(state_digest(initial) == fixed["initial_gaussians"], "N10 historical Gaussian hash differs")
            elif init_path.exists():
                initial = torch.load(init_path, map_location=device, weights_only=True)
            else:
                initial = initialize(train, noisy, dict(cfg, seed=seed["gaussian_init"])).state_dict()
            if not init_path.exists():
                atomic_save(init_path, {k: v.cpu() for k, v in initial.items()})
            noise_path = folder / "train_noisy_cameras.pt"
            if not noise_path.exists():
                atomic_save(noise_path, {"camera": noisy.cpu(), "xi": xi})
            require(state_digest({"camera": torch.load(noise_path, weights_only=True)["camera"]})
                    == state_digest({"camera": noisy}), "Saved noisy cameras differ")
            noise_receipt = {"camera_sha256": state_digest({"camera": noisy}), "file_sha256": sha(noise_path),
                             "initial_gaussian_sha256": state_digest(initial), "source_seed": seed["train_noise"],
                             "multiplier": scale, "historical_n10_sha256": fixed["train_noisy_cameras"], **stats}
            freeze(folder / "noise.json", noise_receipt)
            data = dict(initial=initial, initial_sha=state_digest(initial), cfg=cfg, train_edges=train_edges,
                        schedule=schedule, intrinsic=torch.as_tensor(train.K, device=device), noisy=noisy,
                        images=images, models=models)
            weights = read(folder / "calibration.json") if (folder / "calibration.json").exists() else (
                select_weights(data, models, protocol["step7a_calibration"], weights9, weights12, level))
            freeze(folder / "calibration.json", weights)
            groups, inputs = {}, {}
            if not smoke_or_noise(args) and metric is None:
                metric, metric_info = make_lpips(device, args.vgg)
                freeze(out / "lpips_receipt.json", metric_info)
            val_ids = [fid for track in splits["split"]["val"].values() for fid in track]
            # The bound archive stores VAL frame IDs; held-out pixels and poses are loaded only for scoring.
            for method, label in METHODS.items():
                rendering = None
                rejection = None
                if not smoke_or_noise(args) and level == "N10" and label is not None:
                    try:
                        ck, summary, log, rendering, audit = history_group(
                            args, part, label, data, weights, verified, fixed, sorted(val_ids), metric_info)
                    except (ValueError, KeyError, OSError, RuntimeError) as exc:
                        rejection = str(exc)
                if rendering is None:
                    ck, summary, log, audit = train_one(method, data, weights, verified, folder, args.phase == "smoke")
                    if rejection is not None:
                        audit["historical_rejection"] = rejection
                inputs[method] = (ck, summary, log, rendering, audit)
            if not smoke_or_noise(args):
                val = PreparedReplica(root, manifest, "val")
                tracks = defaultdict(list)
                for frame in val.frames:
                    tracks[frame["trajectory_id"]].append(frame["frame_id"])
                require(dict(tracks) == splits["split"]["val"] and len(val) == 45, "VAL scoring split differs")
            for method, (ck, summary, log, rendering, audit) in inputs.items():
                payload = torch.load(ck, map_location="cpu", weights_only=True)
                camera = payload["camera_c2w"]
                row = {"training_seconds": summary["seconds"], "steps": summary["iterations"],
                       "checkpoint": str(ck), "training_log": str(log), "asset_audit": audit,
                       "train_pose": pose_errors(camera, gt), "train_rpe": val_rpe(camera, gt, train.frames)}
                if not smoke_or_noise(args):
                    examples = folder / "examples" / method if args.seed == 401 else None
                    if rendering is None or examples is not None:
                        fresh = score(ck, val, metric, data, device, examples)
                        if rendering is None:
                            rendering = fresh
                        else:
                            for k in ("PSNR", "SSIM", "LPIPS"):
                                np.testing.assert_allclose(fresh["mean"][k], rendering["mean"][k], atol=2e-4)
                    require(all(-1 <= r["SSIM"] <= 1 and all(np.isfinite(r[k]) for k in ("PSNR", "SSIM", "LPIPS"))
                                for r in rendering["per_view"]), "Invalid NVS metrics")
                    row["rendering"] = rendering
                groups[method] = row
            freeze(folder / "completion.json", {"scene": args.scene, "seed": args.seed, "level": level,
                                                 "phase": stage, "groups": groups})
            print(f"COMPLETE {stage} {part}/{level}", flush=True)


def smoke_or_noise(args):
    return args.phase != "formal"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--phase", choices=("noise", "smoke", "formal"), required=True)
    parser.add_argument("--levels", nargs="+", choices=SCALES, default=list(SCALES))
    parser.add_argument("--vgg", type=Path, default=VGG)
    for name, suffix in (("step9", "step9-2"), ("step12a", "step12a"), ("step12b", "step12b")):
        parser.add_argument(f"--{name}", type=Path, default=ROOT.parent.parent / f"LiePoseGS-{suffix}")
    args = parser.parse_args()
    for name, expected in COMMITS.items():
        path = getattr(args, name)
        require(subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip() == expected,
                f"Historical {name} checkout changed")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cpu" if args.phase == "noise" else "cuda:0")
    if args.phase == "smoke":
        require((args.scene, args.seed) == ("office_2", 401), "Smoke is office_2 / seed401")
    elif args.phase == "formal":
        require(all((WORK / "smoke/office_2/seed401" / level / "completion.json").exists() for level in SCALES),
                "All three Smoke levels must pass before formal training")
    if device.type == "cuda":
        require("A100" in torch.cuda.get_device_name(device), "Step13B requires A100")
    protocol = read(STEP9_1 / "protocol_lock.json")
    require(protocol["downstream"]["fixed_final"] and protocol["downstream"]["iterations"] == 3000 and
            protocol["downstream"]["warmup"] == 600, "Unexpected 3DGS protocol")
    run_cell(args, protocol, device)


if __name__ == "__main__":
    main()
