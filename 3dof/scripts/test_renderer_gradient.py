#!/usr/bin/env python3
"""Check differentiable camera and Gaussian gradients for the renderer path.

The preferred backend is gsplat. When CUDA is unavailable, a small pure
PyTorch reference splat is used only to validate the autograd graph and finite
differences; it does not replace the production gsplat verification.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, Iterable, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cameras.planar_camera import (  # noqa: E402
    CAMERA_HEIGHT,
    CX,
    CY,
    FX,
    FY,
    legacy_c2w_to_renderer,
    pose_to_c2w,
)


WIDTH = 64
HEIGHT = 64
NUM_GAUSSIANS = 64
SEED = 17
FD_STEPS = torch.tensor([1.0e-3, 1.0e-3, 1.0e-2], dtype=torch.float64)

try:
    import gsplat
    from gsplat import rasterization as gsplat_rasterization

    GSPLAT_VERSION = getattr(gsplat, "__version__", "unknown")
    GSPLAT_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - depends on the environment.
    gsplat = None
    gsplat_rasterization = None
    GSPLAT_VERSION = "unavailable"
    GSPLAT_IMPORT_ERROR = repr(exc)


@dataclass
class GradientResult:
    backend: str
    version: str
    camera_gradients: Tensor
    finite_difference_gradients: Tensor
    finite_difference_passed: bool
    gaussian_gradients: Dict[str, float]
    sh_gradient_max_abs: float
    coordinate_conversion: str


def _quat_to_rotmat(quaternions: Tensor) -> Tensor:
    q = F.normalize(quaternions, p=2, dim=-1)
    w, x, y, z = torch.unbind(q, dim=-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(quaternions.shape[:-1] + (3, 3))


def _make_scene(device: torch.device) -> nn.ParameterDict:
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    index = torch.arange(NUM_GAUSSIANS, dtype=torch.float64)
    phase = 0.37 * index

    # An asymmetric, anisotropic scene keeps all camera and Gaussian gradients
    # active instead of creating accidental symmetry.
    xyz = torch.stack(
        (
            0.75 * torch.sin(phase) + 0.08 * torch.randn(NUM_GAUSSIANS, generator=generator, dtype=torch.float64),
            CAMERA_HEIGHT
            + 0.45 * torch.cos(0.71 * phase)
            + 0.06 * torch.randn(NUM_GAUSSIANS, generator=generator, dtype=torch.float64),
            -2.5
            - 0.55 * torch.cos(0.53 * phase)
            - 0.02 * index,
        ),
        dim=-1,
    )
    scale = torch.log(
        torch.expm1(
            torch.tensor([0.11, 0.075, 0.055], dtype=torch.float64)[None, :]
            * (0.85 + 0.25 * torch.rand((NUM_GAUSSIANS, 1), generator=generator, dtype=torch.float64))
        )
    )
    rotation = torch.randn((NUM_GAUSSIANS, 4), generator=generator, dtype=torch.float64)
    rotation[:, 0] += 1.5
    opacity = torch.full((NUM_GAUSSIANS,), 0.9, dtype=torch.float64)
    color = torch.randn((NUM_GAUSSIANS, 3), generator=generator, dtype=torch.float64) * 0.8
    sh = torch.randn((NUM_GAUSSIANS, 1, 3), generator=generator, dtype=torch.float64) * 0.35

    return nn.ParameterDict(
        {
            "xyz": nn.Parameter(xyz.to(device)),
            "scale": nn.Parameter(scale.to(device)),
            "rotation": nn.Parameter(rotation.to(device)),
            "opacity": nn.Parameter(opacity.to(device)),
            "color": nn.Parameter(color.to(device)),
            "sh": nn.Parameter(sh.to(device)),
        }
    )


def _camera_c2w(camera_delta: Tensor) -> Tensor:
    legacy_c2w = pose_to_c2w(
        camera_delta[0],
        camera_delta[1],
        camera_delta[2],
        camera_height=CAMERA_HEIGHT,
    )
    return legacy_c2w_to_renderer(legacy_c2w).unsqueeze(0)


def _camera_intrinsics(device: torch.device, dtype: torch.dtype) -> Tensor:
    return torch.tensor(
        [[[FX / 2.0, 0.0, CX / 2.0], [0.0, FY / 2.0, CY / 2.0], [0.0, 0.0, 1.0]]],
        dtype=dtype,
        device=device,
    )


def _scene_values(scene: nn.ParameterDict) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    scales = F.softplus(scene["scale"]) + 0.015
    opacities = torch.sigmoid(scene["opacity"])
    colors = torch.sigmoid(scene["color"])
    sh = scene["sh"]
    quaternions = scene["rotation"]
    return scene["xyz"], quaternions, scales, opacities, colors, sh


def _render_reference(
    scene: nn.ParameterDict,
    camera_delta: Tensor,
    color_mode: str,
) -> Tensor:
    """Differentiable CPU splat used when CUDA is unavailable."""
    xyz, quaternions, scales, opacities, colors, sh = _scene_values(scene)
    device, dtype = xyz.device, xyz.dtype
    c2w_renderer = _camera_c2w(camera_delta)[0]
    viewmat = torch.linalg.inv(c2w_renderer)
    rotation = _quat_to_rotmat(quaternions)
    covars = (rotation * scales[:, None, :]) @ (rotation * scales[:, None, :]).transpose(-1, -2)

    view_rotation = viewmat[:3, :3]
    means_camera = xyz @ view_rotation.T + viewmat[:3, 3]
    covars_camera = view_rotation @ covars @ view_rotation.T
    depth = means_camera[:, 2].clamp_min(0.05)
    x, y = means_camera[:, 0], means_camera[:, 1]
    means_2d = torch.stack((FX / 2.0 * x / depth + CX / 2.0, FY / 2.0 * y / depth + CY / 2.0), dim=-1)

    jacobian = torch.zeros((NUM_GAUSSIANS, 2, 3), dtype=dtype, device=device)
    jacobian[:, 0, 0] = FX / 2.0 / depth
    jacobian[:, 0, 2] = -(FX / 2.0) * x / depth.square()
    jacobian[:, 1, 1] = FY / 2.0 / depth
    jacobian[:, 1, 2] = -(FY / 2.0) * y / depth.square()
    covars_2d = jacobian @ covars_camera @ jacobian.transpose(-1, -2)
    covars_2d = covars_2d + torch.eye(2, dtype=dtype, device=device)[None] * 0.08
    precision = torch.linalg.inv(covars_2d)

    pixel_y, pixel_x = torch.meshgrid(
        torch.arange(HEIGHT, dtype=dtype, device=device),
        torch.arange(WIDTH, dtype=dtype, device=device),
        indexing="ij",
    )
    offset = torch.stack((pixel_x[None] - means_2d[:, 0, None, None], pixel_y[None] - means_2d[:, 1, None, None]), dim=-1)
    quadratic = torch.einsum("nhwi,nij,nhwj->nhw", offset, precision, offset)
    weights = torch.sigmoid(scene["opacity"])[:, None, None] * torch.exp(-0.5 * quadratic)
    if color_mode == "rgb":
        per_gaussian_color = colors
    elif color_mode == "sh":
        per_gaussian_color = torch.clamp_min(0.5 + 0.2820947917738781 * sh[:, 0], 0.0)
    else:
        raise ValueError(f"Unknown color mode: {color_mode}")
    image = (weights[..., None] * per_gaussian_color[:, None, None, :]).sum(dim=0)
    alpha = 1.0 - torch.exp(-weights.sum(dim=0))
    return image + 0.03 * (1.0 - alpha[..., None])


def _render_gsplat(scene: nn.ParameterDict, camera_delta: Tensor, color_mode: str) -> Tensor:
    if gsplat_rasterization is None:
        raise RuntimeError(f"gsplat import failed: {GSPLAT_IMPORT_ERROR}")
    if not torch.cuda.is_available():
        raise RuntimeError("gsplat requires CUDA, but torch.cuda.is_available() is False")

    xyz, quaternions, scales, opacities, colors, sh = _scene_values(scene)
    c2w_renderer = _camera_c2w(camera_delta)
    viewmats = torch.linalg.inv(c2w_renderer)
    Ks = _camera_intrinsics(xyz.device, xyz.dtype)
    if color_mode == "rgb":
        render_colors, _, _ = gsplat_rasterization(
            xyz,
            quaternions,
            scales,
            opacities,
            colors,
            viewmats,
            Ks,
            WIDTH,
            HEIGHT,
            packed=False,
            backgrounds=torch.full((1, 3), 0.03, dtype=xyz.dtype, device=xyz.device),
        )
    elif color_mode == "sh":
        render_colors, _, _ = gsplat_rasterization(
            xyz,
            quaternions,
            scales,
            opacities,
            sh,
            viewmats,
            Ks,
            WIDTH,
            HEIGHT,
            sh_degree=0,
            packed=False,
            backgrounds=torch.full((1, 3), 0.03, dtype=xyz.dtype, device=xyz.device),
        )
    else:
        raise ValueError(f"Unknown color mode: {color_mode}")
    return render_colors[0]


def _render(scene: nn.ParameterDict, camera_delta: Tensor, color_mode: str, backend: str) -> Tensor:
    if backend == "gsplat":
        return _render_gsplat(scene, camera_delta, color_mode)
    return _render_reference(scene, camera_delta, color_mode)


def _loss_for_values(
    scene: nn.ParameterDict,
    camera_values: Tensor,
    target: Tensor,
    color_mode: str,
    backend: str,
) -> Tensor:
    image = _render(scene, camera_values, color_mode, backend)
    return (image - target).square().mean()


def _finite_difference(
    scene: nn.ParameterDict,
    camera_values: Tensor,
    target: Tensor,
    color_mode: str,
    backend: str,
) -> Tensor:
    estimates = []
    with torch.no_grad():
        for index, step in enumerate(FD_STEPS.to(camera_values.device, camera_values.dtype)):
            plus = camera_values.detach().clone()
            minus = camera_values.detach().clone()
            plus[index] += step
            minus[index] -= step
            loss_plus = _loss_for_values(scene, plus, target, color_mode, backend)
            loss_minus = _loss_for_values(scene, minus, target, color_mode, backend)
            estimates.append((loss_plus - loss_minus) / (2.0 * step))
    return torch.stack(estimates)


def _check_gradient(name: str, gradient: Tensor) -> float:
    if gradient is None:
        raise AssertionError(f"{name}.grad is None")
    if not torch.isfinite(gradient).all():
        raise AssertionError(f"{name}.grad contains non-finite values")
    maximum = float(gradient.detach().abs().max().cpu())
    if maximum <= 1.0e-10:
        raise AssertionError(f"{name}.grad is numerically zero")
    return maximum


def run_test(backend: str, device: torch.device) -> GradientResult:
    scene = _make_scene(device)
    # The production CUDA kernels expect float32; the CPU reference uses float64.
    dtype = torch.float32 if backend == "gsplat" else torch.float64
    scene = scene.to(dtype=dtype)
    true_camera = torch.zeros(3, dtype=dtype, device=device)
    camera = nn.Parameter(torch.tensor([0.075, -0.06, 4.0], dtype=dtype, device=device))

    with torch.no_grad():
        target = _render(scene, true_camera, "rgb", backend).detach()

    for parameter in scene.values():
        parameter.grad = None
    camera.grad = None
    rendered = _render(scene, camera, "rgb", backend)
    loss = (rendered - target).square().mean()
    loss.backward()

    if camera.grad is None:
        raise AssertionError("Camera gradients are missing from the renderer")
    camera_gradients = camera.grad.detach().clone()
    for index, name in enumerate(("delta_x", "delta_z", "delta_yaw")):
        _check_gradient(name, camera.grad[index : index + 1])
    finite_difference_gradients = _finite_difference(scene, camera.detach(), target, "rgb", backend)
    cosine = F.cosine_similarity(camera_gradients[None], finite_difference_gradients[None]).item()
    sign_matches = torch.sign(camera_gradients) == torch.sign(finite_difference_gradients)
    magnitude_matches = torch.isclose(
        camera_gradients, finite_difference_gradients, rtol=0.15, atol=1e-5
    )
    finite_difference_passed = bool(cosine > 0.985 and sign_matches.all() and magnitude_matches.all())
    if not finite_difference_passed:
        raise AssertionError(
            "Camera finite difference mismatch: "
            f"autograd={camera_gradients.tolist()}, finite_difference={finite_difference_gradients.tolist()}, cosine={cosine:.6f}"
        )

    gaussian_gradients = {}
    for name in ("xyz", "scale", "rotation", "opacity", "color"):
        gaussian_gradients[name] = _check_gradient(name, scene[name].grad)

    for parameter in scene.values():
        parameter.grad = None
    camera.grad = None
    with torch.no_grad():
        sh_target = _render(scene, true_camera, "sh", backend).detach()
    sh_loss = (_render(scene, camera, "sh", backend) - sh_target).square().mean()
    sh_loss.backward()
    sh_gradient_max_abs = _check_gradient("sh", scene["sh"].grad)

    version = GSPLAT_VERSION if backend == "gsplat" else "reference_cpu"
    return GradientResult(
        backend=backend,
        version=version,
        camera_gradients=camera_gradients.cpu(),
        finite_difference_gradients=finite_difference_gradients.cpu(),
        finite_difference_passed=finite_difference_passed,
        gaussian_gradients=gaussian_gradients,
        sh_gradient_max_abs=sh_gradient_max_abs,
        coordinate_conversion="legacy c2w -> diag(1,-1,-1) camera basis -> gsplat world-to-camera viewmat",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-gsplat",
        action="store_true",
        help="Fail instead of using the CPU reference when CUDA is unavailable.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if gsplat_rasterization is None:
        raise RuntimeError(f"gsplat import failed: {GSPLAT_IMPORT_ERROR}")

    if torch.cuda.is_available():
        backend = "gsplat"
        device = torch.device("cuda")
    else:
        if args.require_gsplat:
            print("gsplat backend unavailable: torch.cuda.is_available() is False")
            return 2
        backend = "reference_cpu"
        device = torch.device("cpu")
        print("WARNING: CUDA unavailable; running only the CPU autograd reference, not gsplat.")

    result = run_test(backend, device)
    print(f"renderer: gsplat {GSPLAT_VERSION} (preferred)")
    print(f"executed_backend: {result.backend} {result.version}")
    print(f"camera_gradients: {result.camera_gradients.tolist()}")
    print(f"finite_difference_gradients: {result.finite_difference_gradients.tolist()}")
    print(f"finite_difference: {'PASS' if result.finite_difference_passed else 'FAIL'}")
    for name, value in result.gaussian_gradients.items():
        print(f"gaussian_{name}_max_abs_grad: {value:.12g}")
    print(f"gaussian_sh_max_abs_grad: {result.sh_gradient_max_abs:.12g}")
    print(f"coordinate_conversion: {result.coordinate_conversion}")
    if backend != "gsplat":
        print("gsplat_runtime_status: NOT_EXECUTED (CUDA unavailable)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
