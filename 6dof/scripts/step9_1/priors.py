"""Step6A C1 replay and an equal-supervision MLP control."""
import fcntl
import importlib
import os
import json
import sys
import time

import numpy as np
import torch
from torch import nn

from common import sha, write_json
from run_po3dgs_6dof import atomic_save, state_digest
from src.cameras.se3 import se3_log
from src.se3_deeplie_v1.losses import representation_terms
from src.se3_deeplie_v1.representation import PoseNormalizer, relative_right

SOURCE_FILES = {
    "scripts/step6A_relative_sequence_v1/core.py": "33704ba165a399f31a7ad933ba44821be334bfd06be6ce7658face68a7ba9133",
    "scripts/step6A_relative_sequence_v1/run.py": "e13bc0277188a81ae9fd0479215d6ba279c3491325425c41a14114214309c30a",
    "outputs/MS_SE3_DeepLie/step6A_relative_sequence_v1/protocol.json": "24518bc2ef4446a8c2653a09a41a55b6c522555a50c459e60e24ea335694e546",
}


def load_step6a(root):
    for path, digest in SOURCE_FILES.items():
        if sha(root / path) != digest:
            raise ValueError(f"Step6A source/protocol hash differs: {path}")
    sys.path.insert(0, str(root / "scripts/step6A_relative_sequence_v1"))
    try:
        history = importlib.import_module("run")
    finally:
        sys.path.remove(str(root / "scripts/step6A_relative_sequence_v1"))
    if not history.__file__.endswith("step6A_relative_sequence_v1/run.py"):
        raise ValueError("Could not resolve the pinned Step6A training module")
    cfg = json.loads((root / next(reversed(SOURCE_FILES))).read_text())
    return history, cfg


class MLPPrior(nn.Module):
    def __init__(self, center, scale):
        super().__init__()
        self.normalizer = PoseNormalizer(center, scale)
        self.encoder = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 16))
        self.decoder = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 9))
        self.motion = nn.Sequential(nn.Linear(22, 16), nn.SiLU(), nn.Linear(16, 16))

    def forward(self, pose):
        return self.encoder(self.normalizer.features(pose))

    def decode(self, z):
        return self.decoder(z)

    def predict(self, z, right_motion):
        return self.motion(torch.cat((z, se3_log(right_motion)), dim=-1))


def count_model(model, motion):
    total = sum(p.numel() for p in model.parameters())
    encoder = sum(p.numel() for p in model.encoder.parameters())
    decoder = sum(p.numel() for p in model.decoder.parameters())
    return dict(total=total, encoder=encoder, decoder=decoder, motion=motion, downstream_active=encoder + motion)


def pose_index(dataset):
    return dict(T=torch.from_numpy(np.stack([dataset.camera(i) for i in range(len(dataset))])),
                trajectory=np.array([f["trajectory_id"] for f in dataset.frames]),
                id=np.array([f["frame_id"] for f in dataset.frames]))


def propagate_mlp(model, z, sequence):
    for step in sequence.unbind(1):
        z = model.predict(z, step)
    return z


def mlp_losses(model, batch, extra, settings):
    weights = settings["loss_weights"]
    a, b = batch.unbind(1)
    core, parts, zi, zj = representation_terms(model, a, b, weights, settings["variance_floor"])
    base = (model.predict(zi[:48], relative_right(a[:48], b[:48])) - zj[:48]).square().mean()
    errors = []
    for x in extra.values():
        motion = relative_right(x[:, :-1], x[:, 1:])
        prediction = propagate_mlp(model, model(x[:, 0]), motion)
        errors.append((prediction - model(x[:, -1])).square())
    multi = torch.cat(errors).mean()
    return core + weights["lie_equivariance_C_only"] * (base + multi) / 2, parts, base, multi


@torch.no_grad()
def diagnostics(h, model, method, train, val, val_pool, device):
    result = {"latent": {}, "val_window_macro_L2_RMSE": {}}
    for name, data in (("train", train), ("val", val)):
        z = model(data["T"].to(device)).double().cpu()
        eig, rank, _ = h.whitening(z)
        result["latent"].update({f"{name}_rms_per_coordinate": h.rms(z),
                                 f"{name}_centered_L2_rms": h.rms((z - z.mean(0)).norm(dim=-1)),
                                 f"{name}_effective_rank": rank,
                                 f"{name}_trace_covariance": float(eig.sum())})
    rms = result["latent"]["train_centered_L2_rms"]
    for k, (rows, groups) in val_pool.items():
        x = val["T"][rows].to(device)
        z = model(x[:, 0])
        if method == "C1":
            z = h.transport(model, z, h.left_steps(x))
        else:
            z = propagate_mlp(model, z, relative_right(x[:, :-1], x[:, 1:]))
        error = (z - model(x[:, -1])).norm(dim=-1).cpu()
        result["val_window_macro_L2_RMSE"][k] = h.macro(error, groups)
    result["val_window_macro_L2_RMSE_per_TRAIN_centered_L2_RMS"] = {
        k: error / rms for k, error in result["val_window_macro_L2_RMSE"].items()}
    return result


@torch.no_grad()
def group_consistency(h, model, method, val, pools, device):
    """Compare composed and sequential predictions on held-out adjacent increments."""
    result = {}
    for k in (2, 3, 5, 8, 10):
        rows, tracks = pools[k]
        x = val["T"][rows].to(device)
        z = model(x[:, 0])
        if method == "C1":
            recursive = h.transport(model, z, h.left_steps(x))
            direct = model.action(h.relative_left(x[:, 0], x[:, -1]), z)
            no_motion = model.action(torch.eye(4, device=device), z)
        else:
            recursive = propagate_mlp(model, z, relative_right(x[:, :-1], x[:, 1:]))
            direct = model.predict(z, relative_right(x[:, 0], x[:, -1]))
            no_motion = model.predict(z, torch.eye(4, device=device).expand(len(z), 4, 4))
        result[k] = dict(recursive_vs_composed_L2_RMSE=h.macro((recursive - direct).norm(dim=-1).cpu(), tracks),
                         identity_L2_RMSE=h.macro((no_motion - z).norm(dim=-1).cpu(), tracks))
    return result


def pretrain(h, cfg, train_ds, val_ds, scene, seed, device, folder, report, *, formal=False, only=None):
    train, val = pose_index(train_ds), pose_index(val_ds)
    train_pool, val_pool = h.window_pool(train, "train"), h.window_pool(val, "val")
    settings = cfg["training"]
    steps = settings["steps"] if formal else settings["smoke_steps"]
    interval = settings["validate_every"]
    norm = h.normalizer(train)
    c1 = h.clean_model("C", norm, seed)
    mlp = MLPPrior(**norm)
    mlp.encoder.load_state_dict(c1.encoder.state_dict())
    mlp.decoder.load_state_dict(c1.decoder.state_dict())
    shared_initialization = {
        name: {group: state_digest(getattr(model, name).state_dict())
               for group, model in (("C1", c1), ("MLP", mlp))}
        for name in ("encoder", "decoder")
    }
    if any(weights["C1"] != weights["MLP"] for weights in shared_initialization.values()):
        raise ValueError("Unmatched prior encoder or decoder initialization")
    counts = dict(C1=count_model(c1, c1.gauge_upper.numel()),
                  MLP=count_model(mlp, sum(p.numel() for p in mlp.motion.parameters())))
    for field in ("total", "downstream_active"):
        counts[field + "_relative_gap"] = counts["MLP"][field] / counts["C1"][field] - 1
        if abs(counts[field + "_relative_gap"]) > .10:
            raise ValueError(f"Unmatched parameter count for {field}")
    counts_path = report / "parameter_count_comparison.json"
    counts_temp = counts_path.with_suffix(f".{os.getpid()}.tmp")
    write_json(counts_temp, counts)
    counts_temp.replace(counts_path)
    schedule = h.schedule(train_pool, seed, scene, settings["steps"])
    arrays = {k: values for k, values in schedule.items() if k.endswith("_ids")}
    schedule_path = folder / "prior_schedule.npz"
    if formal:
        with schedule_path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if schedule_path.exists():
                with np.load(schedule_path, allow_pickle=False) as saved:
                    if set(saved.files) != set(arrays) or any(not np.array_equal(saved[k], a) for k, a in arrays.items()):
                        raise ValueError("Prior schedule changed")
            else:
                temporary = schedule_path.with_name("prior_schedule.tmp.npz")
                np.savez_compressed(temporary, **arrays)
                temporary.replace(schedule_path)
    else:
        np.savez_compressed(schedule_path, **arrays)
    schedule_sha = sha(schedule_path)
    windows = h.pack(train_pool, train["T"].to(device))
    priors, summaries = {}, {}
    for method, model in (("C1", c1), ("MLP", mlp)):
        if only is not None and method != only:
            continue
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
        clock = time.monotonic()
        first_grads, curve, checkpoint_hashes = {}, [], {}
        log_path = report / f"{method}_prior_train.jsonl"
        start, elapsed, peak = 0, 0., 0.
        init = state_digest(model.state_dict())
        identity = dict(scene=scene, seed=seed, method=method, steps=steps, state_init=init,
                        shared_schedule_sha256=schedule_sha, settings=settings)
        checkpoints = sorted(folder.glob(f"{method}_prior_step[0-9][0-9][0-9][0-9].pt")) if formal else []
        if checkpoints:
            for path in reversed(checkpoints):
                try:
                    progress = torch.load(path, map_location=device, weights_only=True)
                except (RuntimeError, EOFError):
                    print(f"Unreadable checkpoint, trying previous: {path}", flush=True)
                    continue
                if progress["identity"] != identity:
                    raise ValueError(f"Incompatible prior checkpoint: {path}")
                start, elapsed, peak = progress["step"], progress["seconds"], progress["peak_mib"]
                first_grads, curve = progress["first_grads"], progress["curve"]
                checkpoint_hashes = {**progress["earlier_sha256"], str(start): sha(path)}
                for step_id, expected in checkpoint_hashes.items():
                    if sha(folder / f"{method}_prior_step{int(step_id):04}.pt") != expected:
                        raise ValueError(f"Inconsistent prior checkpoint hash: {method}/{step_id}")
                model.load_state_dict(progress["model"])
                optimizer.load_state_dict(progress["optimizer"])
                torch.set_rng_state(progress["cpu_rng"].cpu())
                torch.cuda.set_rng_state(progress["cuda_rng"].cpu(), device)
                break
            else:
                raise ValueError(f"No valid checkpoint for {method}")
        if formal:
            rows = log_path.read_text().splitlines()[:start] if start else []
            if len(rows) != start or (rows and json.loads(rows[-1])["step"] != start):
                raise ValueError(f"Prior checkpoint has no aligned log: {method}/{start}")
            log_path.write_text("".join(row + "\n" for row in rows))
        torch.cuda.reset_peak_memory_stats(device)

        def save_progress(step):
            path = folder / f"{method}_prior_step{step:04}.pt"
            atomic_save(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                                   seconds=elapsed + time.monotonic() - clock,
                                   peak_mib=max(peak, torch.cuda.max_memory_allocated(device) / 2**20),
                                   identity=identity, earlier_sha256=dict(checkpoint_hashes),
                                   first_grads=first_grads, curve=curve, cpu_rng=torch.get_rng_state(),
                                   cuda_rng=torch.cuda.get_rng_state(device)))
            checkpoint_hashes[str(step)] = sha(path)

        if formal and not checkpoints:
            save_progress(0)
        with log_path.open("a" if formal else "w") as log:
            for step in range(start, steps):
                optimizer.zero_grad(set_to_none=True)
                batch = windows[1][arrays["adjacent_ids"][step]]
                extra = {k: windows[k][arrays[f"long_k{k}_ids"][step]] for k in (2, 3, 5)}
                if method == "C1":
                    loss, parts, adjacent, multi = h.losses(model, method, batch, extra, settings)
                else:
                    loss, parts, adjacent, multi = mlp_losses(model, batch, extra, settings)
                if step == 0:
                    for name, term in (("adjacent", adjacent), ("multi", multi)):
                        grads = torch.autograd.grad(term, tuple(model.encoder.parameters()), retain_graph=True)
                        first_grads[name] = float(torch.cat([g.flatten() for g in grads]).norm())
                        if not np.isfinite(first_grads[name]) or first_grads[name] <= cfg["evaluation"]["smoke"]["eq_gradient_min"]:
                            raise ValueError(f"{method} {name} has no valid encoder gradient")
                if not torch.isfinite(loss):
                    raise ValueError(f"{method} nonfinite prior loss at {step + 1}")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip"], error_if_nonfinite=True)
                optimizer.step()
                row = dict(step=step + 1, loss=float(loss), adjacent_motion=float(adjacent), multistep_motion=float(multi),
                           gradient_l2_before_clip=float(grad),
                           **{key: float(parts[key]) for key in ("reconstruction", "metric", "variance_floor", "mean_variance")})
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                collect = (step + 1) % interval == 0 if formal else step + 1 in {1, 100, steps}
                if collect:
                    metrics = diagnostics(h, model, method, train, val, val_pool, device)
                    if formal:
                        row = dict(step=step + 1, **metrics)
                        if step + 1 == steps:
                            for name, subset in (("train", train), ("val", val)):
                                jac = h.jacobian_audit(model, subset["T"])
                                row[f"{name}_jacobian"] = {k: v for k, v in jac.items() if k != "rows"}
                                row[f"{name}_jacobian"]["rank6_fraction"] = float(np.mean([r["rank"] == 6 for r in jac["rows"]]))
                                row[f"{name}_jacobian"]["min_singular_value"] = min(r["min_singular"] for r in jac["rows"])
                            row["group_consistency"] = group_consistency(h, model, method, val, val_pool, device)
                        curve.append(row)
                        save_progress(step + 1)
                        print(f"{scene}/seed{seed} {method} prior {step + 1}/{steps}", flush=True)
                    else:
                        jac = h.jacobian_audit(model, val["T"])
                        curve.append(dict(step=step + 1, **metrics, jacobian={k: v for k, v in jac.items() if k != "rows"}))
        if not formal and (h.eval_collapse(metrics, jac) or jac["fd_max"] > cfg["evaluation"]["smoke"]["jacobian_fd_abs"]):
            raise ValueError(f"{method} failed historical collapse/finite-difference gates: {curve[-1]}")
        metrics = curve[-1]
        model.eval().requires_grad_(False)
        for param in model.parameters():
            param.grad = None
        checkpoint = folder / f"{method}_prior_step{steps:04}.pt"
        if not formal:
            atomic_save(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), steps=steps))
        priors[method] = (model, metrics["latent"]["train_centered_L2_rms"])
        summaries[method] = dict(curve=curve, steps=steps, first_motion_encoder_gradient=first_grads,
                                 checkpoint_sha256=sha(checkpoint), frozen=True)
        if formal:
            summaries[method].update(checkpoint_hashes=checkpoint_hashes, seconds=elapsed if start == steps else elapsed + time.monotonic() - clock,
                                     CUDA_peak_MiB=max(peak, torch.cuda.max_memory_allocated(device) / 2**20),
                                     historical_collapse_flag=h.eval_collapse(metrics, metrics["val_jacobian"]),
                                     visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
            write_json(report / f"{method}_prior_summary.json", summaries[method])
        else:
            print(f"{method} prior Smoke passed at {steps} steps", flush=True)
    return priors, dict(summary=summaries, schedule_sha256=schedule_sha,
                        schedule_prefix_shared=True, shared_initialization=shared_initialization, train_window_counts={k: len(v[0]) for k, v in train_pool.items()},
                        normalization={"center": norm["center"].tolist(), "scale": float(norm["scale"])})
