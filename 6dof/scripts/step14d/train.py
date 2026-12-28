"""Isolated Step14D TRAIN fitter. No capture, depth, label or evaluation loader."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .common import ROOT, RES, W, OUT, RUNS, digest, require, sha, read, write, split

# The root checkout also has a different src.gs namespace.
sys.path.insert(0, str(ROOT))
from src.cameras.se3 import update_pose
from src.gs.gaussian_model import GaussianModel
from src.gs.losses import render_loss
from src.gs.renderer_6dof import render_gaussians

HISTORY = RES / "step13B_replica_pose_noise_nvs_v1/protocol_lock.json"
HISTORY_SHA = "0085ea14730d8bdf3b526ded4402e09ee6b9efc80934a4cb3a3086225791fca1"


def config():
    """Whitelist transferable settings only. All translations use scene units."""
    require(sha(HISTORY) == HISTORY_SHA, "Step13B protocol changed")
    old = read(HISTORY)["gaussian"]
    keys = """width height gaussian_count iterations warmup batch_size xyz_lr
              color_lr scale_lr rotation_lr opacity_lr pose_translation_lr
              pose_rotation_lr pose_max_rotation_correction_deg loss_dssim_weight
              appearance fixed_final precision tf32 amp densification""".split()
    settings = {k: old[k] for k in keys}
    require(
        settings["pose_rotation_lr"] == settings["pose_translation_lr"],
        "Adam learning rate mismatch",
    )
    return dict(
        **settings,
        seed=401,
        gaussian_clip_norm=10.0,
        pose_max_translation_units=old["pose_max_translation_correction_m"],
        pose_update="T_init @ Exp([rho,phi]), cumulative local delta with block norm caps",
        gauge="camera 0 excluded from Adam, bounded per-camera displacement",
        pose_optimizer="Adam on a dense 209 x 6 tensor from step 601 in Joint only",
        optimizer="Adam",
        near=0.05,
        far=30.0,
        background_rgb=[0.03] * 3,
        log_scale_min=-8.0,
        log_scale_max=-1.0,
        prior=False,
        noise=False,
    )


def gaussian(state):
    """Restore the complete historical degree-0 model without reinitialization."""
    m = GaussianModel(state["xyz"], state["color"].sigmoid(), state["log_scale"].exp())
    m.load_state_dict(state, strict=True)
    return m


def _cpu(t):
    return t.detach().cpu().contiguous()


def _state(model):
    return {k: _cpu(t) for k, t in model.state_dict().items()}


def _data(source, method):
    train = split()["split"]["train"]
    ids = np.array([train[name] for name in sorted(train)]).ravel()
    with np.load(source, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"].ravel(), ids)
        images, K, base, schedule = (z[k] for k in ("rgb", "K", method, "schedule"))
    require(
        images.shape == (210, 120, 160, 3) and images.dtype == np.uint8,
        "Expected TRAIN RGB bytes",
    )
    require(
        K.shape == (210, 3, 3) and np.isfinite(K).all(), "Expected per-frame intrinsics"
    )
    require(
        base.shape == (210, 4, 4) and np.isfinite(base).all(),
        "Expected registered cameras",
    )
    require(
        schedule.shape == (3000,)
        and schedule.dtype.kind in "iu"
        and set(schedule) == set(range(210)),
        "Expected complete TRAIN schedule",
    )
    np.testing.assert_allclose(base[0], np.eye(4), atol=1e-6)
    tensors = [
        torch.as_tensor(x, device="cuda", dtype=torch.float32)
        for x in (images, K, base)
    ]
    return tensors[0].div_(255.0), tensors[1], tensors[2], schedule


@torch.no_grad()
def _project(delta, cfg):
    for part, cap in (
        (delta[:, :3], cfg["pose_max_translation_units"]),
        (delta[:, 3:], math.radians(cfg["pose_max_rotation_correction_deg"])),
    ):
        part.mul_(cap / part.norm(dim=1, keepdim=True).clamp_min(cap))
        require(
            (part.norm(dim=1) <= cap + 1e-6).all(),
            "Nonfinite or unbounded camera update",
        )


@torch.no_grad()
def _all(base, delta):
    return torch.cat((base[:1], update_pose(base[1:], delta)), dim=0)


@torch.no_grad()
def _movement(cam, base, delta):
    t = (cam[:, :3, 3] - base[:, :3, 3]).norm(dim=1)
    r = delta[:, 3:].norm(dim=1).rad2deg()
    # Sum includes zero motion for the anchor.
    return dict(
        translation_rms=float(t.square().mean().sqrt()),
        rotation_rms_deg=float((r.square().sum() / len(base)).sqrt()),
        translation_max=float(t.max()),
        rotation_max_deg=float(r.max()),
        changed_cameras=int((cam != base).flatten(1).any(dim=1).sum()),
    )


def _save(path, payload):
    tmp = path.with_suffix(".partial")
    torch.save(payload, tmp)
    check = torch.load(tmp, map_location="cpu", weights_only=True)
    for key in ("c2w", "delta"):
        require(torch.equal(check[key], payload[key]), f"Failed to reload {key}")
    restored = gaussian(check["gaussians"])
    for k, v in restored.state_dict().items():
        require(
            torch.equal(v, payload["gaussians"][k]) and torch.isfinite(v).all(),
            f"Gaussian reload {k}",
        )
    os.replace(tmp, path)


def fit(run):
    require(run in [*RUNS, "smoke", "boundary"], "Unknown run")
    require(not (OUT / "frozen_manifest.json").exists(), "Already frozen")
    ckpt, record = W / f"{run}.pt", W / f"{run}.json"
    require(
        not ckpt.exists() and not record.exists(), "Refuse to overwrite completed run"
    )
    cfg = config()
    case = {"smoke": "F-A0", "boundary": "J-A0"}.get(run, run)
    mode, method = case.split("-")
    steps = {"smoke": 30, "boundary": 602}.get(run, cfg["iterations"])
    optimize_pose = mode == "J"
    require(
        torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(),
        "A100 required",
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(cfg["seed"])
    source, start = W / "scene.npz", W / f"{method[0]}_gaussians.pt"
    source_sha, start_sha = sha(source), sha(start)
    images, K, base, schedule = _data(source, method)
    original, fixed_k = base.clone(), K.clone()
    initial = torch.load(start, map_location="cuda", weights_only=True)
    model = gaussian(initial)
    require(model.xyz.shape == (cfg["gaussian_count"], 3), "Gaussian count")
    require(
        all(torch.equal(initial[k], v) for k, v in model.state_dict().items()),
        "Initializer changed",
    )
    opt = torch.optim.Adam(model.groups(cfg))
    delta = torch.nn.Parameter(base.new_zeros((len(base) - 1, 6)), requires_grad=False)
    po = None
    cameras = base.clone()
    curves, updates, boundary = [], [], {}
    frozen_steps = pose_steps = nonzero = 0
    first_grad = first_movement = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = time.perf_counter()
    for step, index in enumerate(schedule[:steps], 1):
        i = int(index)
        enabled = optimize_pose and step > cfg["warmup"]
        audit = step in (1, 30, 599, 600, 601, 602, steps) or step % 50 == 0
        if enabled and po is None:
            delta.requires_grad_(True)
            po = torch.optim.Adam([delta], lr=cfg["pose_translation_lr"])
            require(
                po.param_groups[0]["params"][0] is delta, "Delta missing from optimizer"
            )
        opt.zero_grad(set_to_none=True)
        if enabled:
            po.zero_grad(set_to_none=True)
            # On anchor frames the image is independent of all poses. Supply an
            # exact zero gradient so the dense Adam moment clock still advances.
            cam = update_pose(base[i], delta[i - 1]) if i else base[0]
        else:
            cam = cameras[i]
        pred = render_gaussians(model.values(), cam, K[i], cfg["width"], cfg["height"])[
            0
        ]
        loss, parts = render_loss(pred, images[i : i + 1], cfg["loss_dssim_weight"])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["gaussian_clip_norm"], error_if_nonfinite=True
        )
        before = model.xyz.detach().clone() if audit else None
        opt.step()
        gt = gr = 0.0
        if enabled:
            if i == 0:
                require(delta.grad is None, "Reference must be independent of delta")
                delta.grad = torch.zeros_like(delta)
            require(
                delta.grad is not None and torch.isfinite(delta.grad).all(),
                f"Invalid camera gradient {step}",
            )
            gt, gr = float(delta.grad[:, :3].norm()), float(delta.grad[:, 3:].norm())
            if gt + gr > 0:
                nonzero += 1
                first_grad = first_grad or step
            po.step()
            _project(delta, cfg)
            pose_steps += 1
            if first_movement is None or audit:
                cameras = _all(base, delta)
                if not torch.equal(cameras, original):
                    first_movement = first_movement or step
        else:
            require(
                po is None
                and not delta.requires_grad
                and delta.grad is None
                and torch.equal(cameras, original)
                and torch.equal(base, original),
                f"Camera changed at {step}",
            )
            frozen_steps += 1
        row = dict(
            step=step,
            idx=i,
            loss=float(loss.detach()),
            l1=float(parts["l1"].detach()),
            dssim=float(parts["dssim"].detach()),
            gaussian_grad=float(grad),
            pose_enabled=enabled,
            pose_grad_t=gt,
            pose_grad_r=gr,
        )
        require(math.isfinite(row["loss"]), f"Invalid loss at {step}")
        curves.append(row)
        if audit:
            moved = _movement(cameras, original, delta)
            require(
                torch.equal(cameras[0], original[0]) and torch.equal(K, fixed_k),
                "Gauge or K changed",
            )
            if run == "boundary" and step in (599, 600, 601, 602):
                boundary[step] = dict(
                    c2w=_cpu(cameras),
                    delta=_cpu(delta),
                    xyz_sha256=digest(_cpu(model.xyz).numpy()),
                )
            updates.append(
                dict(
                    step=step,
                    pose_enabled=enabled,
                    **moved,
                    pose_grad_t=gt,
                    pose_grad_r=gr,
                    gaussian_changed=not torch.equal(before, model.xyz),
                )
            )
        if step in (1, 600, 601, steps) or step % 500 == 0:
            print(run, step, row["loss"], "pose_grad", gt, gr, flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - tic
    peak = torch.cuda.max_memory_allocated() / 2**20
    require(
        torch.equal(original, base)
        and torch.equal(K, fixed_k)
        and torch.isfinite(cameras).all(),
        "Input drift or invalid output",
    )
    require(torch.equal(cameras[0], original[0]), "Gauge drift")
    require(any(u["gaussian_changed"] for u in updates), "No Gaussian update")
    if optimize_pose:
        require(
            frozen_steps == 600
            and pose_steps == steps - 600
            and first_grad
            and first_movement
            and moved["changed_cameras"] > 0
            and any(u["pose_enabled"] and u["gaussian_changed"] for u in updates),
            "Joint checks failed",
        )
        require(
            moved["translation_max"] <= cfg["pose_max_translation_units"] + 1e-5
            and moved["rotation_max_deg"]
            <= cfg["pose_max_rotation_correction_deg"] + 1e-4,
            "Out-of-range pose",
        )
    else:
        require(
            frozen_steps == steps and torch.equal(cameras, original) and po is None,
            "Fixed cameras changed",
        )
    require(
        sha(source) == source_sha and sha(start) == start_sha, "Shared input changed"
    )
    _save(
        ckpt,
        dict(
            gaussians=_state(model),
            boundary=boundary,
            c2w=_cpu(cameras),
            delta=_cpu(delta),
            step=steps,
            run=run,
            config=cfg,
        ),
    )
    report = dict(
        run=run,
        method=method,
        steps=steps,
        optimize_pose=optimize_pose,
        pose_steps=pose_steps,
        frozen_steps=frozen_steps,
        pose_in_optimizer=po is not None,
        pose_grad_nonzero_steps=nonzero,
        first_pose_gradient_step=first_grad,
        first_camera_update_step=first_movement,
        frozen_unchanged=True,
        anchor_unchanged=True,
        reloaded=True,
        initial_sha256=start_sha,
        scene_sha256=source_sha,
        schedule_sha256=digest(schedule),
        checkpoint_sha256=sha(ckpt),
        checkpoint=str(ckpt),
        train_seconds=seconds,
        peak_mib=peak,
        gpu=torch.cuda.get_device_name(),
        device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        trainer_sha256=sha(Path(__file__)),
        initial_camera_sha256=digest(_cpu(original).numpy()),
        final_camera_sha256=digest(_cpu(cameras).numpy()),
        final_loss=curves[-1]["loss"],
        last100_loss=float(np.mean([r["loss"] for r in curves[-100:]])),
        **moved,
        config=cfg,
        curves=curves,
        updates=updates,
    )
    write(record, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=[*RUNS, "smoke", "boundary"])
    fit(parser.parse_args().run)
