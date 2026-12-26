"""Run the fixed Step11B CPU graph campaign and its frozen 3DGS scoring."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import fcntl
from pathlib import Path
import subprocess
import sys
import time

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS / "step9_2"), str(SCRIPTS / "step9_1"), str(SCRIPTS)]

import numpy as np
import scipy
import torch

from common import ROOT, sha, write_json
from formal import initial_priors, load_data
from graph import CONDITIONS, METHODS, SOLVER, calibrate, graph_row, solve
from evaluation import collect_pose, prediction_eval
from priors import load_step6a, pose_index
from run_po3dgs_6dof import evaluate, make_lpips, noisy_cameras, state_digest
from smoke import NAME as STEP9, read, pose_batches
from src.gs.gaussian_model import GaussianModel

BASE = "e874771d9be0733e3f23ec6e27b379717fe02456"
MODEL_BASE = "51b5e9e530e34c38c925e34b4c70e472bf43ef60"
NAME = "step11B_deeplie_pose_graph_optimization_v1"
RESULTS = ROOT / "results" / NAME
OUTPUTS = ROOT / "outputs" / NAME
FIGURES = ROOT / "figures" / NAME
SEEDS = (401, 502, 603)
MASK_SEEDS = dict(office_2=1102, office_3=1103, office_4=1104)


def atom_json(path, value):
    temp = path.with_suffix(".tmp")
    write_json(temp, value)
    temp.replace(path)


def freeze(path, value):
    if path.exists():
        import json
        if read(path) != json.loads(json.dumps(value, allow_nan=False)):
            raise ValueError(f"Protocol or frozen input changed: {path}")
    else:
        atom_json(path, value)


def groups_and_mask(scene, val, graph):
    tracks = defaultdict(list)
    for i,f in enumerate(val.frames):
        tracks[f["trajectory_id"]].append(i)
    frames = [f["frame_id"] for f in val.frames]
    edges = graph["edges"]
    for track, indices in tracks.items():
        track_ids = {frames[i]: val.frames[i]["trajectory_frame"] for i in indices}
        for e in edges:
            if e["trajectory_id"] == track:
                if track_ids[e["frame_j"]] - track_ids[e["frame_i"]] != e["temporal_offset"]:
                    raise ValueError(f"Edge with invalid horizon or crossing track: {e['edge_id']}")
    local = sorted(e["edge_id"] for e in edges if e["temporal_offset"] == 1)
    rng = np.random.default_rng(MASK_SEEDS[scene])
    drop = sorted(rng.choice(local, size=int(.4*len(local)+.5), replace=False).tolist())
    removed = set(drop)
    keep = [e for e in edges if e["edge_id"] not in removed]
    manifest = dict(seed=MASK_SEEDS[scene], original_local=len(local), removed=len(drop),
                    removed_edge_ids=drop, sparse_edges=[e["edge_id"] for e in keep],
                    full_edges=[e["edge_id"] for e in edges], scope="scene-wide fixed mask, shared by seeds and methods")
    return frames, dict(tracks), dict(full=edges, sparse=keep), manifest


def open_noisy(args, scene, seed, dataset, initialization, cfg):
    expected = initialization["val_noisy_cameras"]
    if (scene,seed) == ("office_2",401):
        root = args.smoke_assets.resolve() / "6dof" / "outputs" / STEP9 / "step9_1"
        path = root / scene / f"seed{seed}" / "initialization.npz"
        provenance = f"Archived Step9-1 noisy matrix: {path}"
        with np.load(path, allow_pickle=False) as archive:
            noisy = torch.from_numpy(archive["noisy_val"].copy())
    else:
        archive = args.noisy_archive.resolve() / scene / f"seed{seed}" / "val_noisy_cameras.npy" if args.noisy_archive else None
        if archive is not None and archive.is_file():
            noisy = torch.from_numpy(np.load(archive, allow_pickle=False))
            provenance = f"Supplied historical VAL noisy matrices: {archive}"
        elif args.replay_val_initialization:
            reference = pose_index(dataset)["T"]
            noisy, _ = noisy_cameras(reference, dict(cfg, seed=initialization["rng_streams"]["val_noise"]))
            provenance = "Authorized replay of Step9 historical GT-plus-noise initialization; verified exact digest"
        else:
            raise FileNotFoundError(f"Missing complete archived VAL noisy matrices for {scene}/seed{seed}")
    if state_digest({"camera": noisy}) != expected:
        raise ValueError(f"Frozen VAL noisy matrices differ from Step9 hash, {scene}/seed{seed}")
    return noisy.double(), provenance


def render_cell(args, path, reference, noisy, estimates, val, cfg, group_receipt, metric, phase):
    device = torch.device("cuda:0")
    if not path.is_file():
        return [], dict(status="MISSING_G1_CHECKPOINT", file=str(path))
    expected = group_receipt["training"]["checkpoint_sha256"]
    try:
        actual = sha(path)
        if actual != expected:
            return [], dict(status="MISSING_VALID_G1_CHECKPOINT", file=str(path), expected=expected, actual=actual)
        state = torch.load(path, map_location=device, weights_only=True)
        if state["step"] != 3000:
            raise ValueError("Checkpoint is not final Step9 G1")
        g = state["gaussians"]
        model = GaussianModel(g["xyz"], g["color"].sigmoid(), g["log_scale"].exp()).eval().requires_grad_(False)
        model.load_state_dict(g)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        return [], dict(status="MISSING_VALID_G1_CHECKPOINT", file=str(path), reason=str(exc))
    fixed = state_digest(model.state_dict())
    out = OUTPUTS / phase / args.scene / f"seed{args.seed}" / "render_examples"
    out.mkdir(parents=True, exist_ok=True)
    indices = list(range(len(val))) if phase != "smoke" else [0, len(val)//2, len(val)-1]
    images = torch.from_numpy(np.stack([val.image(i) for i in indices])).to(device) if phase=="smoke" else pose_batches(val, device)
    intrinsics = torch.from_numpy(val.K).to(device)
    render_cfg = dict(cfg, width=val.width, height=val.height)
    ids = [val.frames[i]["frame_id"] for i in indices]
    rows, views = [], {}
    camera_modes = [("reference","GT",reference), ("reference","Noisy",noisy),
                    *((cond,m,p) for (cond,m),p in estimates.items())]
    for cond, method, cameras in camera_modes:
        examples = out / f"{cond}_{method}" if args.seed == 401 else None
        score = evaluate(model, images, cameras[indices].to(device=device,dtype=torch.float32), intrinsics, render_cfg,
                         metric=metric, ids=ids, example_dir=examples)
        key = f"{cond}/{method}"
        views[key] = dict(camera_source=method, mean=score["mean"], per_view=score["per_view"])
        rows.append(dict(condition=cond, method=method, samples=len(ids), **score["mean"]))
    if state_digest(model.state_dict()) != fixed:
        raise ValueError("Frozen Gaussian changed")
    write_json(out.parent / "per_view_rendering.json", views)
    return rows, dict(status="OK", checkpoint_sha256=expected, gaussian_state_sha256=fixed, file=str(path),
                      frame_ids=ids, alignment="Original noisy-initial gauge; no fitted GT alignment used for rendering")


def run_cell(args, scene, seed, entry, history, cfg, metric, phase):
    data, train_graph, val_graph, obs = entry
    train, val = data["train"], data["val"]
    parent = Path(scene) / f"seed{seed}"
    work = args.history.resolve() / "6dof" / "outputs" / STEP9 / "step9_2" / parent
    prior_report = ROOT / "results" / STEP9 / "step9_2" / parent
    out = OUTPUTS / phase / parent
    out.mkdir(parents=True, exist_ok=True)
    prefix = dict(scene=scene, seed=seed)
    initialization = read(prior_report / "initialization.json")
    if any(initialization[f"{split}_edge_sha256"] != obs[split]["sha256"] for split in ("train", "val")):
        raise ValueError("Frozen Step9 initialization and observation graph mismatch")
    priors = initial_priors(history, train, scene, seed, "cpu", work, prior_report)
    priors = {k:(model.double(), rms) for k,(model,rms) in priors.items()}
    prior_hashes = {k: sha(work / f"{k}_prior_step5000.pt") for k in priors}
    if prior_hashes != read(prior_report / "calibration.json")["prior_sha256"]:
        raise ValueError("Frozen prior SHA is inconsistent with Step9 calibration")
    state = {k: state_digest(m.state_dict()) for k,(m,_) in priors.items()}
    train_index = pose_index(train)
    train_noise, _ = noisy_cameras(train_index["T"], dict(cfg,seed=initialization["rng_streams"]["train_noise"]))
    if state_digest({"camera": train_noise}) != initialization["train_noisy_cameras"]:
        raise ValueError("Historical TRAIN noisy cameras fail receipt")
    noisy, provenance = open_noisy(args, scene, seed, val, initialization, cfg)
    scales = calibrate(train_index["id"].tolist(), train_graph["edges"], train_noise.double(), priors)
    freeze(out / "factor_scale_calibration.json", scales)
    frame_ids, tracks, by_condition, mask = groups_and_mask(scene, val, val_graph)
    if phase == "smoke":
        # One trajectory with local and long edges, chosen by its observed edge count.
        track = max(tracks, key=lambda key: sum(e["trajectory_id"]==key for e in val_graph["edges"]))
        solve_tracks = {track:tracks[track]}
    else:
        solve_tracks = tracks
    graph_rows, optimize_rows, estimate_map = [], [], {}
    for cond, edges in by_condition.items():
        for method in METHODS:
            estimates = noisy.clone()
            for track, indices in solve_tracks.items():
                ids = [frame_ids[i] for i in indices]
                subset = [e for e in edges if e["trajectory_id"] == track]
                v, fit = solve(ids, noisy[indices], subset, method, priors, scales)
                estimates[indices] = v
                row = dict(**prefix, condition=cond, method=method, track=track, **fit)
                optimize_rows.append(row)
                fit_keys = {"seconds", "start_cost", "final_cost", "nfev", "njev", "converged", "status",
                            "jacobian_rank", "variables", "optimality", "pose_changed_nodes"}
                graph_rows.append({key:value for key,value in row.items() if key not in fit_keys})
            estimate_map[cond,method] = estimates
    if any(state_digest(m.state_dict()) != state[k] or any(p.requires_grad or p.grad is not None for p in m.parameters())
           for k,(m,_) in priors.items()):
        raise ValueError("Frozen representation changed")
    torch.save({f"{c}/{m}":v for (c,m),v in estimate_map.items()}, out / "pgo_val_cameras.pt")
    # The graph solver only saw noisy initial poses, RGB-D edges, TRAIN scales and frozen models.
    reference = pose_index(val)["T"].double()
    pose = [dict(**prefix, condition="reference", method="Noisy", **r) for r in collect_pose(noisy, reference, solve_tracks)]
    for (c,m),pred in estimate_map.items():
        pose.extend(dict(**prefix, condition=c, method=m, **r) for r in collect_pose(pred, reference, solve_tracks))
    prediction, path = prediction_eval(frame_ids, reference, tracks, val_graph["edges"], priors, history)
    cfg = dict(cfg)
    if metric is None:
        scores, render_receipt = [], dict(status="RENDER_DISABLED")
    else:
        args.scene, args.seed = scene, seed
        scores, render_receipt = render_cell(args, work / "G1" / "checkpoint_003000.pt", reference, noisy, estimate_map,
                                             val, cfg, read(prior_report / "G1" / "completion.json"), metric, phase)
    trajectories = {track:dict(frame_ids=[frame_ids[i] for i in indices], reference=reference[indices,:3,3].tolist(),
                               noisy=noisy[indices,:3,3].tolist(),
                               estimates={f"{c}/{m}":v[indices,:3,3].tolist() for (c,m),v in estimate_map.items()})
                    for track,indices in solve_tracks.items()}
    graph_stats = [dict(condition=cond, track=t, **graph_row([frame_ids[i] for i in inds],
                    [e for e in edges if e["trajectory_id"]==t]))
                   for cond,edges in by_condition.items() for t,inds in tracks.items()]
    return dict(**prefix, asset=dict(noisy_initialization=provenance, val_noisy_sha256=initialization["val_noisy_cameras"],
                                     train_noisy_sha256=initialization["train_noisy_cameras"],
                                     prior_step5000_sha256=prior_hashes, val_edge_sha256=obs["val"]["sha256"],
                                     train_edge_sha256=obs["train"]["sha256"], rendering=render_receipt,
                                     poses_sha256=sha(out / "pgo_val_cameras.pt")),
                calibration=scales, masks=mask, graph_stats=graph_stats, connectivity=graph_rows,
                optimization=optimize_rows, pose=pose, render=[dict(**prefix, **r) for r in scores],
                prediction=[dict(**prefix, **r) for r in prediction], paths=path, trajectories=trajectories)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "smoke-assets", "source", "vgg"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--phase", choices=("smoke","formal"), required=True)
    p.add_argument("--through-scene", choices=tuple(MASK_SEEDS), default="office_4")
    p.add_argument("--only-first-cell", action="store_true", help="Run only office_2/seed401")
    p.add_argument("--noisy-archive", type=Path)
    p.add_argument("--replay-val-initialization", action="store_true", help="Use only with explicit permission for GT-plus-noise replay")
    p.add_argument("--no-render", action="store_true")
    return p


def main():
    args = parser().parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if subprocess.run(["git","merge-base","--is-ancestor",BASE,"HEAD"],cwd=ROOT).returncode:
        raise ValueError("Wrong Step11B experiment base")
    history, _ = load_step6a(args.source.resolve())
    step9_lock = ROOT / "results" / STEP9 / "step9_1" / "protocol_lock.json"
    step9 = read(step9_lock)
    cfg = step9["downstream"]
    phase = args.phase
    first = phase=="smoke" or args.only_first_cell
    scenes = ("office_2",) if first else tuple(MASK_SEEDS)[:list(MASK_SEEDS).index(args.through_scene)+1]
    seeds = (401,) if first else SEEDS
    if phase == "formal" and not read(RESULTS / "smoke_report.json")["passed"]:
        raise ValueError("Formal run requires a successful smoke")
    read_data = load_data(step9, scenes=scenes)
    metric, lpips = make_lpips("cuda:0", args.vgg) if not args.no_render else (None,None)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUTS / "run.lock").open("a") if phase=="formal" else nullcontext()
    with lock as handle:
        if phase == "formal":
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze(RESULTS/"protocol_lock.json",dict(base=BASE, step9_model_base=MODEL_BASE,
            step9_lock_sha256=sha(step9_lock), methods=METHODS, conditions=CONDITIONS, scenes=list(MASK_SEEDS), seeds=SEEDS,
            track_optimization="Joint right-local T @ Exp(xi), fixed smallest frame ID per actual component",
            local_baseline_graph="Uses retained offset1 only; anchors follow same rule on its actual graph",
            sparse=dict(fraction=.4, scope="scene-wide offset1, PCG64 without replacement; nearest integer, half up",
                        seeds=MASK_SEEDS, retain_offsets=[2,3]),
            calibration="TRAIN-only median per-edge block L2 at historical TRAIN noisy cameras. SE3 uses all offsets; "
                        "C1 and MLP use offsets 2 and 3, with their Step9 TRAIN latent RMS first applied.",
            loss="Identical radial Huber on scaled edge L2, threshold 1. One block per observed edge.",
            solver=SOLVER, scipy=scipy.__version__, optimizer_device="CPU FP64", rendering=lpips,
            metrics="One rigid translation-fit SE3 alignment per complete trajectory for ATE. RPE covers all within-track pairs. "
                    "Render with the original noisy initial gauge, without GT fitted alignment.",
            primary="Both ATE RMSE measures and RPE3/RPE5, report mean signed paired change and wins across 9 cells. "
                    "Scene-level means reported separately. No model selection or hypothesis tests.",
            noisy_initialization="Archived Step9 noisy poses or exact historical replay when explicitly authorized; GT never enters the solver",
            priors_retrained=False, gaussians_retrained=False, test_access=False))
        for scene in scenes:
            for seed in seeds:
                receipt = RESULTS / "cells" / scene / f"seed{seed}.json"
                if phase == "formal" and receipt.exists():
                    print(f"Already complete: {scene}/seed{seed}", flush=True)
                    continue
                now = time.perf_counter()
                result = run_cell(args,scene,seed,read_data[scene],history,cfg,metric,phase)
                result["seconds"] = time.perf_counter()-now
                if phase == "smoke":
                    fits = result["optimization"]
                    passed = len(fits)==8 and all(r["final_cost"] <= r["start_cost"]+1e-8 and r["nfev"]<=100 for r in fits)
                    passed = passed and all(r["pose_changed_nodes"] > 0 for r in fits)
                    atom_json(RESULTS / "smoke_report.json",dict(passed=passed, **result))
                    if not passed:
                        raise RuntimeError("Pose graph smoke did not pass")
                else:
                    atom_json(receipt,result)
                print(f"{phase} {scene}/seed{seed} complete in {result['seconds']:.2f}s, "
                      f"render {result['asset']['rendering']['status']}", flush=True)


if __name__ == "__main__":
    main()
