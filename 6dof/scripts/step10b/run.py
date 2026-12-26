"""Audit, calibrate, smoke, then run the five Step10B method groups."""
import argparse
import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from assets import BASE, GROUPS, MODES, OUTPUTS, RESULTS, load
from common import sha, write_json
from downstream import PairedConstraints, validation_report, write_log
from metric import BETA, DAMPING, FD_STEPS, REFRESH, SCALE, PoseUpdate, numerical_audit, pullback, save_refreshes, solve
from run_po3dgs_6dof import atomic_save, render_gaussians, render_loss, state_digest
from smoke import read
from src.cameras.se3 import pose_errors, update_pose
from src.gs.gaussian_model import GaussianModel

ENCODERS = {"P2": "C1", "P3": "MLP"}


def gaussian(state):
    model = GaussianModel(state["xyz"], state["color"].sigmoid(), state["log_scale"].exp())
    model.load_state_dict(state)
    return model


def objective(data, split, group):
    model, rms = data["priors"]["C1"] if group == "P4" else (None, None)
    weights = data["weights"]
    return PairedConstraints(data["edges"][split], weights["lambda_geo"], model, rms,
                             weights["latent"]["C1"]["lambda_latent"] if group == "P4" else 0.)


def photo_loss(gauss, cameras, data, split, index):
    cfg = data["cfg"]
    pred = render_gaussians(gauss.values(), cameras, data["k"], cfg["width"], cfg["height"])[0]
    photo, _ = render_loss(pred, data["images"][split][index:index+1], cfg["loss_dssim_weight"])
    return photo


def prepare(data):
    indices = list(dict.fromkeys(data["orders"]["train"].tolist()))[:8]
    frames = data["datasets"]["train"].frames
    ids = [frames[i]["frame_id"] for i in indices]
    noisy = data["initial"]["train"]
    scale = noisy.new_tensor(SCALE)
    audit = {}
    for method, (model, _) in data["priors"].items():
        audit[method] = numerical_audit(copy.deepcopy(model), noisy[indices], ids)
    gate = all(row["right_relative_frobenius"]["0.001"] < 1e-5
               and row["right_relative_frobenius"]["0.003"] < 1e-5
               and row["rank"] == 6 and row["symmetric_max_abs"] < 1e-10
               and row["raw_eigenvalues"][0] >= -1e-10 and row["damped_condition"] <= 61.00001
               for rows in audit.values() for row in rows)
    write_json(RESULTS / "jacobian_autograd_fd_audit.json", dict(step_sizes=FD_STEPS, passed=gate,
               relative_error_limit=1e-5, camera_indices=indices, frame_ids=ids, methods=audit))
    if not gate:
        raise ValueError("Right-local Jacobian numerical gate failed")
    initial = gaussian(data["gaussians"]).requires_grad_(False)
    delta = torch.zeros_like(noisy[:, 0, :]).new_zeros((len(noisy), 6), requires_grad=True)
    gradients = []
    for i in indices:
        photo = photo_loss(initial, update_pose(noisy[i], delta[i]), data, "train", i)
        total, _ = objective(data, "train", "P0").loss(photo, noisy, delta)
        physical = torch.autograd.grad(total, delta)[0][i]
        gradients.append(physical)
    gxi = torch.stack(gradients)
    gu = gxi * scale
    rates = noisy.new_tensor([data["cfg"]["pose_translation_lr"]] * 3 + [data["cfg"]["pose_rotation_lr"]] * 3)
    reference = -(gxi / (gxi.abs() + 1e-8)) * rates / scale
    target = float(np.median(reference.norm(dim=-1).tolist()))
    specs = {"P1": gu}
    for group, key in ENCODERS.items():
        factor, _ = pullback(data["priors"][key][0], noisy[indices])
        specs[group] = solve(factor, gu)
    etas, records = {}, {}
    for group, gradient in specs.items():
        first = (1 - BETA) * gradient
        eta = target / float(np.median(first.norm(dim=-1).tolist()))
        step = -eta * first
        directional = (step * gu).sum(-1)
        if not np.isfinite(eta) or not (directional < 0).all():
            raise ValueError(f"Invalid initial calibration step for {group}")
        etas[group] = eta
        records[group] = dict(eta=eta, median_u_norm=float(np.median(step.norm(dim=-1).tolist())),
                              proposed_u=step.tolist(), directional_derivatives=directional.tolist())
    write_json(RESULTS / "optimizer_step_calibration.json", dict(uses_val=False, indices=indices, frame_ids=ids,
               gradients_physical=gxi.tolist(), gradients_dimensionless=gu.tolist(), P0_first_adam_u=reference.tolist(),
               P1_reference_median_u=target, groups=records))
    write_json(RESULTS / "asset_manifest.json", data["report"])
    lock = dict(base=BASE, scope="office_2 / seed401", historical_initialization=data["report"]["verified_initialization"],
                group_definitions=dict(P0="Step9 G1 Adam", P1="Identity momentum", P2="C1 right-local pullback momentum",
                                       P3="MLP right-local pullback momentum", P4="Step9 C1 latent loss + Adam"),
                eta=etas, mu=DAMPING, beta=BETA, scaled_coordinates=SCALE, trace_epsilon=1e-8,
                momentum="EMA of preconditioned gradient with (1-beta) first-step scaling; restart per camera with "
                         "current scaled preconditioned gradient when accumulated momentum is non-descending",
                calibration="Use the first 8 distinct TRAIN photometric cameras and their own blocks of the full "
                            "photo + geo pose gradient. Set P1 reference to first Step9 Adam update median. "
                            "Match both learned methods to P1 median.",
                refresh_every=REFRESH, refresh_rule="At step 1, 26, 51, etc. on the iteration clock, including warmup.",
                gaussian_and_pose_config=data["cfg"], smoke=dict(iterations=30, warmup=15),
                lambda_geo=data["weights"]["lambda_geo"], lambda_C1_P4=data["weights"]["latent"]["C1"]["lambda_latent"],
                val=dict(iterations=300, mode=list(MODES), same_initialization=True, ground_truth_in_loss=False,
                         GT_render_separate=True), precision="FP32 optimization and encoder; FP64 Cholesky and numerical FD audit",
                decision_rule=dict(primary="Method-active VAL translation and rotation RMSE",
                  better="A method improves at least one primary metric beyond its margin and does not worsen either beyond its margin.",
                  close="Both primary differences are within their margins.",
                  margin_translation_m=.0001, margin_rotation_deg=.01,
                  cases="A: P2 better than P1 and P3. B: P2 better than P1 only. C: P2 better than P4 and close to P1. "
                        "D: P2 does not beat a comparator. Other mixes are inconclusive. Single-scene descriptive."),
                test_access=False)
    write_json(RESULTS / "protocol_lock.json", lock)


def optimize(data, group, mode, model, folder, phase):
    split = "train" if mode == "train" else "val"
    training = split == "train"
    method = "P0" if mode == "physical_only" else group
    initial = data["initial"][split]
    pose = initial.detach().clone()
    cfg = data["cfg"]
    budget = 30 if phase == "smoke" else (cfg["iterations"] if training else 300)
    warmup = (15 if phase == "smoke" else cfg["warmup"]) if training else 0
    lock = read(RESULTS / "protocol_lock.json")
    encoder = data["priors"][ENCODERS[method]][0] if method in ENCODERS else None
    updater = PoseUpdate(pose, lock["eta"].get(method), encoder)
    tangent = torch.nn.Parameter(pose.new_zeros((len(pose), 6)))
    adam = torch.optim.Adam([tangent], lr=1.) if method in ("P0", "P4") else None
    opt = torch.optim.Adam(model.groups(cfg)) if training else None
    if not training:
        model.eval().requires_grad_(False)
    model_before = state_digest(model.state_dict())
    constraint = objective(data, split, method)
    clock = time.perf_counter()
    records = []
    start, elapsed = 0, 0.
    checkpoint = folder / f"{mode}_resume.pt"
    peak = 0.
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=False, map_location=pose.device)
        if saved["lock_sha256"] != sha(RESULTS / "protocol_lock.json") or saved["map_input"] != model_before:
            raise ValueError("Resume protocol or starting Gaussian mismatch")
        start, elapsed, peak = saved["step"], saved["seconds"], saved["peak"]
        if opt:
            opt.load_state_dict(saved["gaussian_opt"])
        if adam:
            adam.load_state_dict(saved["adam"])
        model.load_state_dict(saved["model"])
        pose.copy_(saved["pose"])
        updater.velocity.copy_(saved["velocity"])
        updater.factor = saved["factor"]
        updater.refreshes = saved["refreshes"]
        records = saved["logs"]
    torch.cuda.reset_peak_memory_stats(pose.device)
    for step, index in enumerate(data["orders"][split][start:budget], start + 1):
        if opt:
            opt.zero_grad(set_to_none=True)
        if adam:
            adam.zero_grad(set_to_none=True)
        else:
            tangent.grad = None
        updater.refresh(pose, step)
        enabled = step > warmup
        camera = update_pose(pose[index], tangent[index]) if enabled else pose[index]
        photo = photo_loss(model, camera, data, split, index)
        loss, parts = constraint.loss(photo, pose, tangent) if enabled else (photo, {})
        if not torch.isfinite(loss):
            raise ValueError(f"{group} {mode} step {step}: nonfinite loss")
        loss.backward()
        update = {}
        if opt:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        if enabled:
            torch.cuda.synchronize(pose.device)
            pose_clock = time.perf_counter()
            update = updater.step(pose, initial, tangent, cfg, adam=adam)
            update["pose_update_seconds"] = time.perf_counter() - pose_clock
        if opt:
            opt.step()
        row = dict(step=step, index=int(index), photo=float(photo), total=float(loss), pose_enabled=enabled,
                   **{name: float(value) for name, value in parts.items()}, **update)
        if training and (phase == "smoke" or step == 1 or step % 25 == 0):
            row.update(pose_errors(pose, data["gt"]["train"]))
        records.append(row)
        if step % 300 == 0 or step == budget:
            peak = max(peak, torch.cuda.max_memory_allocated(pose.device) / 2**20)
            atomic_save(checkpoint, dict(lock_sha256=sha(RESULTS / "protocol_lock.json"), map_input=model_before,
                 step=step, seconds=elapsed + time.perf_counter() - clock, peak=peak,
                 model=model.state_dict(), gaussian_opt=opt.state_dict() if opt else None,
                 adam=adam.state_dict() if adam else None, pose=pose, factor=updater.factor,
                 velocity=updater.velocity, refreshes=updater.refreshes, logs=records))
            print(f"{phase} {group} {mode} {step}/{budget} loss={float(loss):.6f}", flush=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError(f"Invalid Gaussians after {group} {mode}")
    digest = state_digest(model.state_dict())
    if (digest != model_before) != training:
        raise ValueError("Unexpected Gaussian update status")
    elapsed = elapsed if start == budget else elapsed + time.perf_counter() - clock
    write_log(folder / f"{mode}.jsonl", records)
    frame_ids = [f["frame_id"] for f in data["datasets"][split].frames]
    save_refreshes(folder / f"{mode}_metrics.npz", updater.refreshes, frame_ids)
    return pose, records, dict(seconds=elapsed, peak_allocated_mib=peak, gaussian_sha256=digest,
                                refreshes=len(updater.refreshes), refresh_seconds=sum(r["seconds"] for r in updater.refreshes),
                                pose_update_seconds=sum(r.get("pose_update_seconds", 0.) for r in records))


def run_group(data, group, phase):
    directory = OUTPUTS / phase / group
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "completion.json"
    if done.exists():
        for name, expected in read(done).get("checkpoint_sha256", {}).items():
            if sha(directory / name) != expected:
                raise ValueError(f"{group} corrupt completed checkpoint")
        return
    model = gaussian(data["gaussians"])
    frozen = {k: state_digest(p.state_dict()) for k, (p, _) in data["priors"].items()}
    pose, log, training = optimize(data, group, "train", model, directory, phase)
    if any(state_digest(p.state_dict()) != frozen[k] or any(q.requires_grad or q.grad is not None for q in p.parameters())
           for k, (p, _) in data["priors"].items()):
        raise ValueError("Frozen prior was modified")
    active = [r for r in log if r["pose_enabled"]]
    if phase == "smoke":
        checks = dict(gaussians_updated=True, finite_gradients=True, finite_losses=True,
                      pose_nonzero=all(r["applied_step_u_rms"] > 0 for r in active),
                      no_pose_jumps=all(r["applied_step_translation_max_m"] < .025
                                        and r["applied_step_rotation_max_deg"] < 2.5 for r in active),
                      limits=all(r["cumulative_translation_max_m"] <= .20001 and
                                 r["cumulative_rotation_max_deg"] <= 20.001 for r in active),
                      pullback_pass=training["refreshes"] == (2 if group in ENCODERS else 0),
                      loss_definition=all(("latent_loss" in r) == (group == "P4") for r in active))
        write_json(done, dict(checks=checks, passed=all(checks.values()), train=training,
                              checkpoint_sha256={"train_resume.pt": sha(directory / "train_resume.pt")}))
        if not all(checks.values()):
            raise ValueError(f"{group} failed smoke {checks}")
        return
    results = {}
    for mode in MODES:
        estimated, _, efficiency = optimize(data, group, mode, model, directory, phase)
        mode_dir = directory / mode
        mode_dir.mkdir(exist_ok=True)
        output = mode_dir / "evaluation.json"
        validation_report(model, estimated, data["initial"]["val"], data["gt"]["val"], data["datasets"]["val"],
                          data["images"]["val"], data["lpips"], data["k"], data["cfg"], output, example_root=mode_dir)
        data_path = directory / f"{mode}_pose.pt"
        atomic_save(data_path, estimated.cpu())
        results[mode] = dict(**efficiency, evaluation_sha256=sha(output))
    write_json(done, dict(train=training, val=results,
                          train_pose=pose_errors(pose, data["gt"]["train"]),
                          gpu=torch.cuda.get_device_name(pose.device), visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                          checkpoint_sha256={f"{part}_resume.pt":sha(directory / f"{part}_resume.pt") for part in ("train", *MODES)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "history", "vgg"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--gpus", default="0,1,2")
    parser.add_argument("--worker", nargs=2, metavar=("PHASE", "GROUP"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    if "A100" not in torch.cuda.get_device_name(device):
        raise ValueError("Expected an A100")
    if subprocess.run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"], cwd=OUTPUTS.parents[2]).returncode:
        raise ValueError("Unexpected Step10B base")
    if args.worker:
        phase, group = args.worker
        if phase == "formal" and not read(RESULTS / "smoke_report.json")["passed"]:
            raise ValueError("Formal stage requires passing all five smoke groups")
        run_group(load(args, device), group, phase)
        return
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    gpu_ids = args.gpus.split(",")
    with (OUTPUTS / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (RESULTS / "protocol_lock.json").exists():
            data = load(args, device)
            prepare(data)
            del data
            torch.cuda.empty_cache()
        for phase in ("smoke", "formal"):
            todo = [m for m in GROUPS if not (OUTPUTS / phase / m / "completion.json").exists()
                    or (phase == "smoke" and not read(OUTPUTS / phase / m / "completion.json")["passed"])]
            # Preserve each group's distinct optimizer and initialization. Workers only share read-only assets.
            while todo:
                batch, todo = todo[:len(gpu_ids)], todo[len(gpu_ids):]
                processes = {}
                try:
                    for group, gpu in zip(batch, gpu_ids):
                        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--source", str(args.source.resolve()),
                                   "--history", str(args.history.resolve()), "--vgg", str(args.vgg.resolve()),
                                   "--worker", phase, group]
                        processes[group] = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
                    while processes:
                        for group, process in list(processes.items()):
                            status = process.poll()
                            if status is not None:
                                if status:
                                    raise RuntimeError(f"{phase}/{group} exited with status {status}")
                                del processes[group]
                        time.sleep(.5)
                finally:
                    for process in processes.values():
                        if process.poll() is None:
                            process.terminate()
                        process.wait()
            if phase == "smoke":
                smoke = {m: read(OUTPUTS / phase / m / "completion.json") for m in GROUPS}
                passed = all(v["passed"] for v in smoke.values())
                write_json(RESULTS / "smoke_report.json", dict(passed=passed, groups=smoke))
                if not passed:
                    raise ValueError("Smoke gate failed")


if __name__ == "__main__":
    main()
