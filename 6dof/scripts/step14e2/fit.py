"""E5a degree-zero renderer and Adam loop with a validation-free checkpoint ledger."""

import csv, sys, time, os
import torch
from .common import *
from step14d.train import config, gaussian, _state, _all, _project, _movement
from src.gs.losses import render_loss, psnr
from src.gs.renderer_6dof import render_gaussians
from src.cameras.se3 import update_pose


def train(run):
    require(not (R / "frozen_manifest.json").exists(), "All training frozen")
    pose_seal()
    ids = train_ids()
    replay = run == "replay-F"
    joint = run.endswith("-J") or run == "boundary"
    smoke = run in ["smoke", "boundary"]
    require(smoke or replay or run in RUNS, "Unknown run")
    if not (replay or smoke):
        require(
            (R / "reproduction.json").is_file() and (R / "preflight.json").is_file(),
            "Missing preflights",
        )
        if joint:
            require((R / "fixed.json").is_file(), "Missing Fixed")
    n = {"smoke": 30, "boundary": 602}.get(run, 3000)
    tag = "E5a" if replay else "S0" if smoke else run[:2]
    folder = H if replay else W
    info = read((HR if replay else R) / (tag + "_init.json"))
    scene = folder / (tag + ".npz")
    init = folder / (tag + "_init.pt")
    assert sha(scene) == info["scene_sha"] and sha(init) == info["init_sha"]
    out = W / run
    out.mkdir(exist_ok=False)
    cfg = config()
    cfg["appearance"] = "RGB logits"
    assert cfg == read(HR / "E5a-F_fit.json")["cfg"]
    assert "A100" in torch.cuda.get_device_name()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(401)
    torch.cuda.reset_peak_memory_stats()
    with np.load(scene) as z:
        np.testing.assert_array_equal(z["ids"], train_ids())
        rgb, k, base = [
            torch.as_tensor(z[key], device="cuda", dtype=torch.float32)
            for key in ["rgb", "K", "c2w"]
        ]
        rgb.div_(255)
        order = z["schedule"]
    assert rgb.shape == (210, 120, 160, 3)
    seeds = read(DR / "experiment_protocol.json")["streams"]
    assert digest(order) == seeds["sha256"] == info["schedule_sha"]
    np.testing.assert_array_equal(
        order, np.random.default_rng(seeds["images"]).integers(0, 210, size=3000)
    )
    model = gaussian(torch.load(init, map_location="cuda", weights_only=True))
    assert model.xyz.shape == (24000, 3)
    opt = torch.optim.Adam(model.groups(cfg))
    delta = torch.nn.Parameter(base.new_zeros((209, 6)), requires_grad=False)
    ref = base.clone()
    fixed_k = k.clone()
    po = None
    snapshots = {}
    curves = []
    boundary = {}
    first_grad = first_change = None
    initial_cameras = digest(base.cpu().numpy())
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step, idx in enumerate(order[:n], 1):
        i = int(idx)
        opt.zero_grad(set_to_none=True)
        enabled = joint and step > 600
        if enabled:
            if po is None:
                delta.requires_grad_(True)
                po = torch.optim.Adam([delta], lr=cfg["pose_translation_lr"])
                assert po.param_groups[0]["params"][0] is delta
            po.zero_grad(set_to_none=True)
        else:
            assert (
                po is None
                and delta.grad is None
                and not delta.requires_grad
                and torch.equal(ref, base)
            )
        camera = update_pose(base[i], delta[i - 1]) if i and enabled else base[i]
        pred, alpha, _ = render_gaussians(model.values(), camera, k[i], 160, 120)
        target = rgb[i : i + 1]
        loss, parts = render_loss(pred, target, cfg["loss_dssim_weight"])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["gaussian_clip_norm"], error_if_nonfinite=True
        )
        before = model.xyz.detach().clone() if step in [1, 600, 601, n] else None
        opt.step()
        gt = gr = 0.0
        if enabled:
            if not i:
                assert delta.grad is None
                delta.grad = torch.zeros_like(delta)
            assert torch.isfinite(delta.grad).all()
            gt, gr = float(delta.grad[:, :3].norm()), float(delta.grad[:, 3:].norm())
            if gt + gr > 0:
                first_grad = first_grad or step
            po.step()
            _project(delta, cfg)
            if not first_change and torch.count_nonzero(delta):
                first_change = step
        with torch.no_grad():
            row = dict(
                run=run,
                step=step,
                idx=i,
                frame=int(ids[i]),
                loss=float(loss),
                psnr=float(psnr(pred.clamp(0, 1), target)),
                alpha=float(alpha.mean()),
                blank=int(alpha.max() == 0),
                gradient=float(grad),
                joint=int(enabled),
                pose_grad_t=gt,
                pose_grad_r=gr,
            )
            assert np.isfinite(
                [
                    row[a]
                    for a in [
                        "loss",
                        "psnr",
                        "alpha",
                        "gradient",
                        "pose_grad_t",
                        "pose_grad_r",
                    ]
                ]
            ).all()
            curves.append(row)
            if step in (1, 30, 599, 600, 601, 602, n) or step % 500 == 0:
                cams = _all(base, delta) if enabled else base
                move = _movement(cams, base, delta)
                assert torch.equal(cams[0], ref[0]) and torch.equal(k, fixed_k)
                if not enabled:
                    assert torch.equal(cams, ref)
                boundary[str(step)] = {
                    **move,
                    "joint": enabled,
                    "grad_t": gt,
                    "grad_r": gr,
                    "xyz_changed": (
                        None if before is None else not torch.equal(before, model.xyz)
                    ),
                    "camera_sha": digest(cams.cpu().numpy()),
                }
                if step in (1, 601, n) or step % 1000 == 0:
                    print(run, step, row["loss"], move["changed_cameras"], flush=True)
            if step not in (set(STEPS) if not smoke else {n}):
                continue
            cams = _all(base, delta) if enabled else base
            assert torch.allclose(
                torch.linalg.det(cams[:, :3, :3]), base.new_ones(210), atol=1e-4
            )
            st = _state(model)
            assert all(torch.isfinite(v).all() for v in st.values())
            qnorm = st["quaternion"].norm(dim=-1)
            assert qnorm.min() > 1.0e-8
            path = out / f"{step}.pt"
            with path.open("xb") as f:
                torch.save(
                    dict(
                        run=run,
                        step=step,
                        c2w=cams.cpu(),
                        delta=delta.detach().cpu(),
                        gaussians=st,
                    ),
                    f,
                )
            ck = torch.load(path, map_location="cpu", weights_only=True)
            assert torch.equal(ck["c2w"], cams.cpu()) and all(
                torch.equal(st[k], v) for k, v in ck["gaussians"].items()
            )
            snapshots[str(step)] = dict(
                **artifact(path),
                camera_sha=digest(ck["c2w"].numpy()),
                duration_s=time.perf_counter() - start,
                scale_clipped=float(
                    ((st["log_scale"] < -8) | (st["log_scale"] > -1)).float().mean()
                ),
                alpha_below_001=float(
                    (st["opacity_logit"].sigmoid() < 0.01).float().mean()
                ),
                quat_min_norm=float(qnorm.min()),
                gaussians=len(st["xyz"]),
            )
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    assert (
        torch.equal(ref, base)
        and sha(scene) == info["scene_sha"]
        and sha(init) == info["init_sha"]
    )
    assert move["changed_cameras"] > 0 if joint else torch.equal(cams, base)
    if joint:
        assert (
            first_change == first_grad == 601
            and boundary["601"]["xyz_changed"]
            and boundary["600"]["camera_sha"] == initial_cameras
        )
    table(run + "_curve.csv", curves)
    report = dict(
        run=run,
        steps=snapshots,
        scene_sha=info["scene_sha"],
        init_sha=info["init_sha"],
        schedule_sha=digest(order),
        train_s=duration,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        gpu=torch.cuda.get_device_name(),
        device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        config=cfg,
        trainer_sha=sha(Path(__file__)),
        initial_cameras=initial_cameras,
        first_change=first_change,
        first_gradient=first_grad,
        movement=move,
        checks=boundary,
        zero_grad_updates=sum(
            c["joint"] and c["pose_grad_t"] + c["pose_grad_r"] == 0 for c in curves
        ),
        blank_steps=sum(c["blank"] for c in curves),
        last500_loss=np.mean([c["loss"] for c in curves[-500:]]),
        curve_sha=sha(R / (run + "_curve.csv")),
    )
    write(R / (run + "_fit.json"), report)
    return report


if __name__ == "__main__":
    ids = train_ids()
    for arg in sys.argv[1:]:
        train(arg)
        torch.cuda.empty_cache()
