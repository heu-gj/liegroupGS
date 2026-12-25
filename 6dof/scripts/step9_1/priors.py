"""Step6A C1 replay and an equal-supervision MLP control."""
import importlib
import json
import sys

import numpy as np
import torch
from torch import nn

from common import sha, write_json
from run_po3dgs_6dof import state_digest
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


def pretrain(h, cfg, train_ds, val_ds, scene, seed, device, folder, report):
    train, val = pose_index(train_ds), pose_index(val_ds)
    train_pool, val_pool = h.window_pool(train, "train"), h.window_pool(val, "val")
    settings = cfg["training"]
    steps = settings["smoke_steps"]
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
    write_json(report / "parameter_count_comparison.json", counts)
    schedule = h.schedule(train_pool, seed, scene, settings["steps"])
    arrays = {k: values for k, values in schedule.items() if k.endswith("_ids")}
    np.savez_compressed(folder / "prior_schedule.npz", **arrays)
    windows = h.pack(train_pool, train["T"].to(device))
    priors, summaries = {}, {}
    for method, model in (("C1", c1), ("MLP", mlp)):
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
        first_grads = {}
        curve = []
        with (report / f"{method}_prior_train.jsonl").open("w") as log:
            for step in range(steps):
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
                if step + 1 in {1, 100, steps}:
                    metrics = diagnostics(h, model, method, train, val, val_pool, device)
                    jac = h.jacobian_audit(model, val["T"])
                    curve.append(dict(step=step + 1, **metrics, jacobian={k: v for k, v in jac.items() if k != "rows"}))
        if h.eval_collapse(metrics, jac) or jac["fd_max"] > cfg["evaluation"]["smoke"]["jacobian_fd_abs"]:
            raise ValueError(f"{method} failed historical collapse/finite-difference gates: {curve[-1]}")
        model.eval().requires_grad_(False)
        for param in model.parameters():
            param.grad = None
        checkpoint = folder / f"{method}_prior_step{steps:04}.pt"
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), steps=steps), checkpoint)
        priors[method] = (model, metrics["latent"]["train_centered_L2_rms"])
        summaries[method] = dict(curve=curve, steps=steps, first_motion_encoder_gradient=first_grads,
                                 checkpoint_sha256=sha(checkpoint), frozen=True)
        print(f"{method} prior Smoke passed at {steps} steps", flush=True)
    return priors, dict(summary=summaries, schedule_sha256=sha(folder / "prior_schedule.npz"),
                        schedule_prefix_shared=True, shared_initialization=shared_initialization, train_window_counts={k: len(v[0]) for k, v in train_pool.items()},
                        normalization={"center": norm["center"].tolist(), "scale": float(norm["scale"])})
