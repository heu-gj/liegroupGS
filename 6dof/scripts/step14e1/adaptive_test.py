"""Synthetic density-control, separation and CUDA SH regressions. No scene images are involved."""
import argparse
import io
import math

import gsplat
import numpy as np
import torch

from src.gs.gaussian_model import GaussianModel
from src.gs.renderer_6dof import render_gaussians
from .adaptive import Adaptive, C0, degree, position_lr, restore_values
from .paths import R, W, read, sha, split, write


CFG = dict(xyz_lr=0.0005, scale_lr=0.002, color_lr=0.0025, rotation_lr=0.001, opacity_lr=0.01)


def seed(device):
    xyz = torch.tensor([[-0.22, 0.03, 1.0], [0.17, -0.1, 1.2], [0.07, 0.15, 1.5]], device=device)
    colors = torch.tensor([[0.9, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.9]], device=device)
    return GaussianModel(xyz, colors, xyz.new_tensor([[0.007], [0.03], [0.02]]))


def synthetic_update(a, step, weights):
    a.optimizer.zero_grad(set_to_none=True)
    projected = a.xyz[None, :, :2] * 2
    meta = dict(width=64, height=48, n_cameras=1, radii=torch.ones(1, len(a.xyz)), gaussian_ids=None,
                means2d=projected)
    a.pre(step, meta)
    loss = (projected[:, :, 0] * torch.tensor(weights)).sum() + sum(p.sum() * 0 for p in a.parameters())
    loss.backward()
    a.optimizer.step()
    a.post(step, meta)
    for name, param in a.params.items():
        opt = a.optimizer[name]
        assert opt.param_groups[0]["params"][0] is param
        for key in ("exp_avg", "exp_avg_sq"):
            assert opt.state[param][key].shape == param.shape


def test_density():
    assert [degree(i) for i in (1, 749, 750, 1499, 1500, 2249, 2250, 10000)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert position_lr(1., 3000) == 1. and position_lr(1., 10000) == 0.01
    assert math.isclose(position_lr(1., 6500), 0.1)
    reports = {}
    for sh in (False, True):
        m = seed("cpu")
        with torch.no_grad():
            m.opacity_logit[-1] = -10.
        a = Adaptive(m, CFG, 1.0, sh)
        if sh:
            torch.testing.assert_close(a.values(1)["colors"][:, 0] * C0 + 0.5, m.values()["colors"])
        else:
            for key, tensor in m.values().items():
                torch.testing.assert_close(tensor, a.values(1)[key])
        synthetic_update(a, 499, [1., 1., 0.])
        assert not a.events
        synthetic_update(a, 500, [1., 1., 0.])
        ev = a.events[-1]
        assert (ev["duplicated"], ev["split"], ev["pruned"], ev["after"]) == (1, 1, 1, 4), ev
        synthetic_update(a, 1500, [0.] * 4)
        assert a.events[-1]["opacity_reset"] and a.values(1500)["opacities"].max() < 0.01001
        synthetic_update(a, 2500, [0.] * 4)
        synthetic_update(a, 2600, [1.] * 4)
        assert len(a.events) == 3 and len(a.xyz) == 4
        buf = io.BytesIO()
        torch.save(a.state(), buf)
        buf.seek(0)
        saved = torch.load(buf, weights_only=True)
        for key, val in restore_values(saved, 3000).items():
            if key == "sh_degree":
                assert val == (3 if sh else None)
            else:
                torch.testing.assert_close(a.values(3000)[key], val, rtol=0, atol=0)
        reports["sh" if sh else "rgb"] = a.events
    cap = Adaptive(seed("cpu"), CFG, 1., False)
    cap.strategy.max_count = 4
    synthetic_update(cap, 500, [1., 2., 3.])
    assert cap.events[0]["cap_skipped"] == 2 and len(cap.xyz) == 4
    reports["cap"] = cap.events
    return reports


def test_cuda():
    model = seed("cuda")
    a = Adaptive(model, CFG, 1.0, True)
    pose = torch.eye(4, device="cuda")
    K = pose.new_tensor([[80., 0., 32.], [0., 80., 24.], [0., 0., 1.]])
    rgb = render_gaussians(model.values(), pose, K, 64, 48)[0]
    rendered = render_gaussians(a.values(1), pose, K, 64, 48)[0]
    err = float((rgb - rendered).abs().max().item())
    assert err < 1e-6
    gradients = {}
    for step in (1, 500, 750, 1500, 2250, 2500, 3000, 10000):
        a.optimizer.zero_grad(set_to_none=True)
        img, alpha, info = render_gaussians(a.values(step), pose, K, 64, 48)
        assert float(alpha.max()) > 0.
        a.pre(step, info)
        (img * torch.linspace(0., 1., 64, device="cuda")[None, None, :, None]).mean().backward()
        torch.nn.utils.clip_grad_norm_(a.parameters(), 10.0, error_if_nonfinite=True)
        rest = a.params["sh_rest"].grad
        active = (degree(step) + 1) ** 2 - 1
        if active:
            assert rest[:, active - 1, :].abs().sum() > 0
        assert torch.count_nonzero(rest[:, active:, :]) == 0
        gradients[step] = float(rest.abs().sum())
        a.optimizer.step()
        a.post(step, info)
    assert a.optimizer.param_groups[0]["lr"] == 0.01 * CFG["xyz_lr"]
    assert len(a.events) == 3
    return dict(device=torch.cuda.get_device_name(), gsplat=gsplat.__version__, first_frame_rgb_error=err,
                sh_non_dc_grad_norm1=gradients, events=a.events)


def test_highres():
    report = read(R / "highres_capture.json")
    all_ids = set()
    result = {}
    for name, tracks in split()["split"].items():
        expected = np.concatenate([v for _, v in sorted(tracks.items())])
        path = W / f"highres_{name}.npz"
        assert sha(path) == report["output"][name]["sha256"]
        with np.load(path, allow_pickle=False) as arr:
            assert set(arr.files) == {"ids", "K", "rgb"}
            np.testing.assert_array_equal(arr["ids"], expected)
            np.testing.assert_array_equal(arr["K"], report["K"])
            rgb = arr["rgb"]
            assert rgb.shape == (len(expected), 480, 640, 3) and rgb.dtype == np.uint8
            assert all_ids.isdisjoint(expected.tolist())
            all_ids.update(expected.tolist())
        result[name] = len(expected)
    assert all_ids == set(range(255))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args()
    torch.manual_seed(401)
    result = dict(highres_frames=test_highres(), cpu=test_density())
    if args.cuda:
        result["gpu"] = test_cuda()
        write(R / "highres_adaptive_tests.json", result)
    print(result)


if __name__ == "__main__":
    main()
