"""Reopen the single Step9 cell without writing into its checkout."""
import copy
import hashlib
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS / name) for name in ("step9_1", "step9_2")] + [str(SCRIPTS)]
import numpy as np
import torch

from common import ROOT, sha
from formal import initial_priors, load_data
from priors import load_step6a, pose_index
from run_po3dgs_6dof import initialize, make_lpips, noisy_cameras, state_digest
from downstream import observation_set
from smoke import NAME as STEP9_NAME, digest, pose_batches, read

NAME = "step10B_deeplie_pullback_metric_v1"
SCENE = "office_2"
SEED = 401
BASE = "51b5e9e530e34c38c925e34b4c70e472bf43ef60"
RESULTS = ROOT / "results" / NAME
OUTPUTS = ROOT / "outputs" / NAME
FIGURES = ROOT / "figures" / NAME
GROUPS = ("P0", "P1", "P2", "P3", "P4")
MODES = ("physical_only", "method_active")


def load(args, device):
    formal_root = args.history.resolve() / "6dof"
    output = formal_root / "outputs" / STEP9_NAME / "step9_2" / SCENE / f"seed{SEED}"
    report = ROOT / "results" / STEP9_NAME / "step9_2" / SCENE / f"seed{SEED}"
    tracked = ROOT / "results" / STEP9_NAME / "step9_1"
    protocol = read(tracked / "protocol_lock.json")
    val_protocol = read(tracked / "val_pose_evaluation_protocol.json")
    if sha(tracked / "val_pose_evaluation_protocol.json") != protocol["val_protocol_sha256"]:
        raise ValueError("Step9 VAL protocol has changed")
    hist, prior_cfg = load_step6a(args.source.resolve())
    if prior_cfg["training"] != protocol["pretrain"]:
        raise ValueError("Step9 prior protocol mismatch")
    datasets, train_graph, val_graph, obs = load_data(protocol, scenes=(SCENE,))[SCENE]
    train, val = datasets["train"], datasets["val"]
    priors = initial_priors(hist, train, SCENE, SEED, device, output, report)
    manifest = read(report / "initialization.json")
    weights = read(report / "calibration.json")
    if weights["initialization"] != manifest or not weights["locked_before_3dgs"] or weights["validation_used"]:
        raise ValueError("Step9 calibration identity mismatch")
    calibration_prior = weights["prior_sha256"]
    prior_hash = {m: sha(output / f"{m}_prior_step5000.pt") for m in priors}
    if prior_hash != calibration_prior:
        raise ValueError("Prior checkpoints are inconsistent with historical calibration")
    init_cfg = dict(protocol["downstream"])
    init_cfg.update(width=train.width, height=train.height)
    streams = manifest["rng_streams"]
    gt, val_gt = (pose_index(ds)["T"].to(device) for ds in (train, val))
    noisy, _ = noisy_cameras(gt, dict(init_cfg, seed=streams["train_noise"]))
    val_initial, _ = noisy_cameras(val_gt, dict(init_cfg, seed=streams["val_noise"]))
    snapshot = output / "initial_gaussians.pt"
    if snapshot.exists():
        initial = torch.load(snapshot, weights_only=True, map_location=device)
        gaussian_source = str(snapshot)
    else:
        initial = copy.deepcopy(initialize(train, noisy, dict(init_cfg, seed=streams["gaussian_init"])).state_dict())
        gaussian_source = "Exact replay of Step9 RGB-D seed because seed401 has no separate initial_gaussians.pt"
    train_order = np.random.default_rng(streams["train_images"]).integers(0, len(train), size=init_cfg["iterations"])
    rng = np.random.default_rng(streams["val_images"])
    val_steps = val_protocol["formal_steps"]
    val_order = np.concatenate([rng.permutation(len(val)) for _ in range((val_steps+len(val)-1)//len(val))])[:val_steps]
    realized = dict(train_noisy_cameras=state_digest({"camera": noisy}),
                    val_noisy_cameras=state_digest({"camera": val_initial}), initial_gaussians=state_digest(initial),
                    train_schedule=digest(train_order), val_schedule=digest(val_order),
                    train_edge_sha256=obs["train"]["sha256"], val_edge_sha256=obs["val"]["sha256"])
    if any(manifest[k] != v for k, v in realized.items()):
        raise ValueError("Initial cameras, Gaussians, image schedules or observations differ from Step9")
    historical = {}
    for method in ("G1", "C1", "MLP"):
        row = read(report / method / "completion.json")
        if row["shared_initialization"] != manifest:
            raise ValueError(f"Step9 historical {method} did not use the shared initialization")
        for path, expected in row["local_sha256"].items():
            if sha(formal_root / path) != expected:
                raise ValueError(f"Historical checkpoint SHA mismatch: {path}")
        historical[method] = dict(checkpoint_sha256=row["training"]["checkpoint_sha256"],
                                  rendering=row["rendering"], pose=row["val_pose"])
    metric, lpips = make_lpips(device, args.vgg)
    asset_report = dict(scene=SCENE, seed=SEED, gaussian_source=gaussian_source, verified_initialization=realized,
                        step9_prior_receipt_sha256=sha(report / "prior_receipt.json"),
                        step9_calibration_sha256=sha(report / "calibration.json"), prior_checkpoint_sha256=prior_hash,
                        historical_step9=historical, TRAIN_only_weight_source=True, test_access=False,
                        frozen_source=str(formal_root), camera_intrinsics_sha256=hashlib.sha256(train.K.tobytes()).hexdigest(),
                        lpips=lpips)
    return dict(cfg=init_cfg, datasets={"train": train, "val": val}, priors=priors, weights=weights, gaussians=initial,
                gt={"train": gt, "val": val_gt}, initial={"train": noisy, "val": val_initial},
                images={s: pose_batches(ds, device) for s, ds in (("train", train), ("val", val))},
                edges={"train": observation_set(train, train_graph, realized["train_edge_sha256"], "Frozen TRAIN RGB-D", device),
                       "val": observation_set(val, val_graph, realized["val_edge_sha256"], "Frozen VAL RGB-D", device)},
                orders={"train": train_order, "val": val_order}, k=torch.tensor(train.K, device=device),
                report=asset_report, lpips=metric)
