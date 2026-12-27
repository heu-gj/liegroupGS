"""Paired TRAIN optimization. The only evaluation API takes unlabelled inputs."""
import copy
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from src.cameras.se3 import inverse, se3_exp, so3_log
from .assets import CELL, SEED, digest, require, sha, write
from .model import Corrector

ARMS = ("B1", "B2", "B3")
BATCH, LR, CLIP = 4, 0.0003, 1.
SMOKE, PILOT = 100, 1000


def tensor(paths, device):
    return torch.as_tensor(np.stack([paths[k] for k in sorted(paths)]), dtype=torch.float32, device=device)


def _norm(tensors):
    return torch.stack([v.detach().square().sum() for v in tensors if v is not None]).sum().sqrt()


def calibrate(model, x, y):
    """One full TRAIN gradient, before the first update, per method.

    Preserve the original hinge even when it is locally inactive, by assigning
    it the calibrated metric coefficient. Pose is the reference unit.
    """
    terms = model.losses(x, y)
    params = tuple(model.parameters())
    norms = {key: float(_norm(torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)))
             for key, term in terms.items()}
    for key, val in norms.items():
        require(math.isfinite(val) and (val > 1e-12 or key == "variance_floor"),
                f"Cannot calibrate {key} on TRAIN: {val}")
    weights = {k: norms["pose"] / (v if v > 1e-12 else norms["metric"]) for k, v in norms.items()}
    return dict(norms=norms, weights=weights, trajectories=len(x), split="TRAIN")


@torch.no_grad()
def equivariance(model, x, trials=8):
    """Test nontrivial global left transforms in the actual inference dtype."""
    y, d = model(x)
    rng = torch.Generator().manual_seed(140401)
    h = se3_exp(torch.randn(trials, len(x), 1, 6, generator=rng).to(x))
    obs = []
    for trans in h:
        out, body = model(trans @ x)
        target = trans @ y
        dt = (out[..., :3, 3] - target[..., :3, 3]).norm(dim=-1)
        dr = so3_log(out[..., :3, :3].transpose(-1, -2) @ target[..., :3, :3]).norm(dim=-1)
        obs.append(torch.stack([dt.max(), dr.max(), (d - body).abs().max()]))
    values = torch.stack(obs).amax(0)
    return dict(max_translation_m=float(values[0]), max_rotation_rad=float(values[1]),
                max_body_delta_component=float(values[2]), transforms_per_path=trials,
                paths=len(x), tolerance=1e-4, passed=bool((values <= 1e-4).all()))


def geometry(model, x):
    """Encoder differential in physical body coordinates at every corrected TRAIN pose."""
    with torch.no_grad():
        pred, delta = model(x)
        q = model.chart(pred).reshape(-1, 4, 4).double().cpu()
        prior = copy.deepcopy(model.prior).cpu().double().eval().requires_grad_(False)
        z = prior(q)
        centered = z - z.mean(0)
        spec = torch.linalg.svdvals(centered).square() / len(q)
        p = spec / spec.sum().clamp_min(1e-30)
        rank = torch.exp(-(p * p.clamp_min(1e-30).log()).sum())
        numeric = (torch.isfinite(pred).all() and torch.isfinite(delta).all()
                   and torch.equal(pred[:, 0], x[:, 0]) and (delta.abs() <= 4 * model.units).all())
        result = dict(train_frames=len(q), latent_rms=float(spec.sum().sqrt()), effective_rank=float(rank),
                      max_translation_twist_m=float(delta[..., :3].norm(dim=-1).max()),
                      max_rotation_twist_rad=float(delta[..., 3:].norm(dim=-1).max()),
                      finite_and_bounded=bool(numeric), noncollapsed=bool(spec.sum() >= 1e-4 and rank > 1.05))
        if model.method != "B1":
            a, b, c = q.reshape(-1, 15, 4, 4)[:, (0, 4, 14)].unbind(1)
            g, h = b @ inverse(a), c @ inverse(b)
            M = prior.motion_matrix
            e = (M(h @ g) - M(h) @ M(g)).abs().max()
            result.update(composition_max_abs=float(e), group_passed=bool(e < 1e-8))
    # Each encoder output depends on just one input. Six JVPs give N independent 16x6 Jacobians.
    def encode(step):
        return prior(q @ se3_exp(step))
    eps = 1e-5
    diff, fd = [], []
    for axis in torch.eye(6, dtype=q.dtype):
        diff.append(torch.autograd.functional.jvp(encode, torch.zeros_like(axis), axis)[1])
        fd.append((encode(eps * axis) - encode(-eps * axis)) / (2 * eps))
    jac = torch.stack(diff, -1)
    err = (jac - torch.stack(fd, -1)).abs().max()
    sv = torch.linalg.svdvals(jac)
    ranks = (sv > sv[:, :1] * 1e-6).sum(1)
    result.update(min_rank=int(ranks.min()), min_singular_value=float(sv.min()), fd_max_abs=float(err),
                  jacobian_passed=bool(ranks.min() == 6 and err < 1e-6))
    return result


def _run_arm(model, x, y, schedule, cal, phase, folder, log, identity):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    initial = digest(model.head.state_dict())
    weights = cal["weights"]
    progress = []
    model.train()
    for step, ids in enumerate(schedule, 1):
        opt.zero_grad(set_to_none=True)
        terms = model.losses(x[ids], y[ids])
        loss = sum(weights[k] * value for k, value in terms.items())
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
        row = torch.stack([loss.detach(), gn, _norm(p.grad for p in model.head.parameters()),
                           _norm(p.grad for p in model.prior.encoder.parameters()),
                           *(v.detach() for v in terms.values())])
        progress.append(row)
        opt.step()
        if step % 100 == 0:
            print(f"{phase} {model.method} {step}/{len(schedule)} loss={float(loss.detach()):.5g}", flush=True)
    data = torch.stack(progress).cpu().numpy()
    cols = ["loss", "gradient_before_clip", "head_gradient", "encoder_gradient", *terms]
    with log.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", *cols])
        writer.writerows([i, *row] for i, row in enumerate(data, 1))
    model.eval()
    geo = geometry(model, x)
    eq = equivariance(model, x)
    gates = dict(finite=bool(np.isfinite(data).all()), gradient=bool((data[:, 1:4] > 0).all()),
                 head_changed=digest(model.head.state_dict()) != initial, equivariance=eq["passed"],
                 **{k: geo[k] for k in ("finite_and_bounded", "noncollapsed", "jacobian_passed", "group_passed")
                    if k in geo})
    stats = dict(passed=all(gates.values()), steps=len(schedule), gates=gates, geometry=geo, equivariance=eq,
                 head_initial_sha256=initial, head_min_gradient=float(data[:, 2].min()),
                 encoder_min_gradient=float(data[:, 3].min()), initial_loss=float(data[0, 0]),
                 last_loss=float(data[-1, 0]), calibration=cal)
    if stats["passed"]:
        file = folder / f"{model.method}_{phase}_step{len(schedule)}.pt"
        require(not file.exists(), "Refusing to overwrite a checkpoint")
        tmp = file.with_suffix(".tmp")
        torch.save(dict(identity=identity, model=model.state_dict(), optimizer=opt.state_dict(),
                        step=len(schedule), method=model.method, calibration=cal), tmp)
        tmp.replace(file)
        stats.update(checkpoint=file.name, sha256=sha(file), model_sha256=digest(model.state_dict()))
    return stats


def train(d1, train_raw, train_gt, out, work, device):
    """Run all smoke arms before any pilot arm. Restart from D1 for the pilot."""
    require(len(train_gt) == 14 and set(train_raw) == set(train_gt), "TRAIN must contain 14 matched paths")
    x, y = tensor(train_raw, device), tensor(train_gt, device)
    rng = np.random.default_rng(SEED)
    ids = np.stack([rng.choice(len(x), BATCH, replace=False) for _ in range(PILOT)]).astype("<i8")
    schedule = torch.from_numpy(ids).to(device)
    identity = dict(cell=CELL, d1_state_sha256=digest(d1.state_dict()),
                    train_schedule_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                    train_paths=sorted(train_raw), train_tensor_sha256=digest({"x": x, "y": y}))
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    np.save(work / "train_schedule.npy", ids)
    result = {}
    for phase, n in (("smoke", SMOKE), ("pilot", PILOT)):
        phase_info = dict(identity=identity, passed=False, arms={})
        for arm in ARMS:
            torch.manual_seed(SEED)
            model = Corrector(arm, d1).to(device)
            cal = calibrate(model, x, y)
            stats = _run_arm(model, x, y, schedule[:n], cal, phase, work,
                             out / f"{arm}_{phase}_training.csv", identity)
            phase_info["arms"][arm] = stats
            write(out / f"{phase}_metrics.json", phase_info)
            require(stats["passed"], f"{phase}/{arm} failed gates: {stats['gates']}")
        require(len({s["head_initial_sha256"] for s in phase_info["arms"].values()}) == 1,
                "Correction head initializations differ")
        phase_info["passed"] = True
        write(out / f"{phase}_metrics.json", phase_info)
        result[phase] = phase_info
    return result


def frozen(d1, result, work, device):
    models = {}
    for arm in ARMS:
        info = result["pilot"]["arms"][arm]
        ck = work / info["checkpoint"]
        require(sha(ck) == info["sha256"], f"Corrupt pilot checkpoint for {arm}")
        state = torch.load(ck, map_location="cpu", weights_only=True)
        require(state["identity"] == result["pilot"]["identity"] and state["step"] == PILOT
                and state["method"] == arm, "Wrong pilot checkpoint identity")
        model = Corrector(arm, d1)
        model.load_state_dict(state["model"], strict=True)
        require(digest(model.state_dict()) == info["model_sha256"], "Frozen reload mismatch")
        models[arm] = model.eval().requires_grad_(False).to(device)
    return models


@torch.inference_mode()
def predict(models, raw, device):
    """No labels. Caller obtains VAL GT only after this returns."""
    x = tensor(raw, device)
    preds, checks = {"B0": raw}, {}
    for arm, model in models.items():
        require(not model.training and not any(p.requires_grad for p in model.parameters()), "Not frozen")
        before = digest(model.state_dict())
        y, _ = model(x)
        checks[arm] = equivariance(model, x)
        require(digest(model.state_dict()) == before and checks[arm]["passed"],
                f"{arm} state changed or equivariance failed")
        preds[arm] = dict(zip(sorted(raw), y.cpu().numpy()))
    return preds, checks
