"""Differentiable SE(3) operations, xi=[omega(rad),v(m)].

Column vectors, T_c2w. Exp/Log do not intrinsically choose left/right action.
Log has the unavoidable principal SO(3) cut at pi; no derivative is promised
on that cut. Use complete matrices for global actions and matrix roundtrips.
"""
from __future__ import annotations
import math
import torch
from torch import Tensor


def _check(x: Tensor, trailing: tuple[int, ...], name: str) -> None:
    if x.ndim < len(trailing) or tuple(x.shape[-len(trailing):]) != trailing:
        raise ValueError(f'{name} must end in {trailing}, got {tuple(x.shape)}')
    if not x.is_floating_point():
        raise TypeError(f'{name} requires a real floating-point tensor')


def hat3(v: Tensor) -> Tensor:
    _check(v, (3,), 'v')
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(v.shape[:-1] + (3, 3))


def vee3(a: Tensor) -> Tensor:
    _check(a, (3, 3), 'a')
    return torch.stack((a[..., 2, 1], a[..., 0, 2], a[..., 1, 0]), -1)


def hat6(xi: Tensor) -> Tensor:
    _check(xi, (6,), 'xi')
    top = torch.cat((hat3(xi[..., :3]), xi[..., 3:, None]), -1)
    return torch.cat((top, xi.new_zeros(xi.shape[:-1] + (1, 4))), -2)


def vee6(a: Tensor) -> Tensor:
    _check(a, (4, 4), 'a')
    return torch.cat((vee3(a[..., :3, :3]), a[..., :3, 3]), -1)


def _coefficients(omega: Tensor):
    t2 = omega.square().sum(-1)
    # Both branches remain finite at zero, including backward through where.
    theta = t2.clamp_min(torch.finfo(omega.dtype).eps ** 2).sqrt()
    a = torch.sinc(theta / math.pi)
    b = 0.5 * torch.sinc(theta / (2 * math.pi)).square()
    safe_t2 = t2.clamp_min(1e-8)
    c = torch.where(t2 < 1e-4,
                    1 / 6 - t2 / 120 + t2.square() / 5040 - t2 ** 3 / 362880,
                    (1 - a) / safe_t2)
    return a[..., None, None], b[..., None, None], c[..., None, None]


def so3_exp(omega: Tensor) -> Tensor:
    _check(omega, (3,), 'omega')
    a, b, _ = _coefficients(omega)
    w = hat3(omega)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device)
    return eye + a * w + b * (w @ w)


def rotation_quaternion(r: Tensor) -> Tensor:
    """Scalar-first unit quaternion, selected by best-conditioned component.

    q and -q encode the same R; select a nonnegative scalar except at the pi
    sign ambiguity. Piecewise selection is smooth away from branch boundaries.
    """
    _check(r, (3, 3), 'r')
    r00, r11, r22 = r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]
    r01, r02, r10 = r[..., 0, 1], r[..., 0, 2], r[..., 1, 0]
    r12, r20, r21 = r[..., 1, 2], r[..., 2, 0], r[..., 2, 1]
    scores = torch.stack((1 + r00 + r11 + r22, 1 + r00 - r11 - r22,
                          1 - r00 + r11 - r22, 1 - r00 - r11 + r22), -1)
    roots = scores.clamp_min(torch.finfo(r.dtype).eps).sqrt()
    candidates = torch.stack((
        torch.stack((scores[..., 0], r21 - r12, r02 - r20, r10 - r01), -1),
        torch.stack((r21 - r12, scores[..., 1], r01 + r10, r02 + r20), -1),
        torch.stack((r02 - r20, r01 + r10, scores[..., 2], r12 + r21), -1),
        torch.stack((r10 - r01, r02 + r20, r12 + r21, scores[..., 3]), -1)), -2)
    candidates = candidates / (2 * roots[..., :, None])
    idx = scores.argmax(-1)
    q = candidates.gather(-2, idx[..., None, None].expand(idx.shape + (1, 4))).squeeze(-2)
    q = q / q.norm(dim=-1, keepdim=True)
    return torch.where(q[..., :1] < 0, -q, q)


def so3_log(r: Tensor) -> Tensor:
    q = rotation_quaternion(r)
    imag = q[..., 1:]
    n2 = imag.square().sum(-1, keepdim=True)
    n = n2.clamp_min(torch.finfo(r.dtype).eps ** 2).sqrt()
    scale = torch.where(n2 < 1e-8,
                        2 + n2 / 3 + 3 * n2.square() / 20 + 5 * n2 ** 3 / 56,
                        2 * torch.atan2(n, q[..., :1]) / n)
    return imag * scale


def se3_exp(xi: Tensor) -> Tensor:
    _check(xi, (6,), 'xi')
    omega, v = xi[..., :3], xi[..., 3:]
    _, b, c = _coefficients(omega)
    w = hat3(omega)
    V = torch.eye(3, dtype=xi.dtype, device=xi.device) + b * w + c * (w @ w)
    t = (V @ v[..., None]).squeeze(-1)
    return from_rt(so3_exp(omega), t)


def se3_log(t: Tensor) -> Tensor:
    _check(t, (4, 4), 't')
    omega = so3_log(t[..., :3, :3])
    theta2 = omega.square().sum(-1)
    theta = theta2.clamp_min(torch.finfo(t.dtype).eps ** 2).sqrt()
    # The half-angle expression remains well conditioned near pi.
    generic = (1 - (theta / 2) * torch.cos(theta / 2) /
               torch.sin(theta / 2).clamp_min(torch.finfo(t.dtype).eps ** 2)) / theta2.clamp_min(1e-8)
    d = torch.where(theta2 < 1e-4,
                    1 / 12 + theta2 / 720 + theta2.square() / 30240 + theta2 ** 3 / 1209600,
                    generic)
    w = hat3(omega)
    Vinv = torch.eye(3, dtype=t.dtype, device=t.device) - w / 2 + d[..., None, None] * (w @ w)
    v = (Vinv @ t[..., :3, 3, None]).squeeze(-1)
    return torch.cat((omega, v), -1)


def from_rt(r: Tensor, t: Tensor) -> Tensor:
    _check(r, (3, 3), 'r')
    _check(t, (3,), 't')
    batch = torch.broadcast_shapes(r.shape[:-2], t.shape[:-1])
    r = r.expand(batch + (3, 3))
    t = t.expand(batch + (3,))
    top = torch.cat((r, t[..., None]), -1)
    last = top.new_tensor([0., 0., 0., 1.]).expand(batch + (1, 4))
    return torch.cat((top, last), -2)


def inverse(t: Tensor) -> Tensor:
    _check(t, (4, 4), 't')
    r = t[..., :3, :3].transpose(-1, -2)
    return from_rt(r, -(r @ t[..., :3, 3, None]).squeeze(-1))


def compose(a: Tensor, b: Tensor) -> Tensor:
    """a @ b; the rightmost matrix acts first on column points."""
    _check(a, (4, 4), 'a')
    _check(b, (4, 4), 'b')
    return a @ b


def relative_left(t1: Tensor, t2: Tensor) -> Tensor:
    """g = T2 T1^-1, so T2 = g T1."""
    return compose(t2, inverse(t1))


def relative_right(t1: Tensor, t2: Tensor) -> Tensor:
    """h = T1^-1 T2, so T2 = T1 h."""
    return compose(inverse(t1), t2)


def adjoint(t: Tensor) -> Tensor:
    _check(t, (4, 4), 't')
    r = t[..., :3, :3]
    top = torch.cat((r, torch.zeros_like(r)), -1)
    bottom = torch.cat((hat3(t[..., :3, 3]) @ r, r), -1)
    return torch.cat((top, bottom), -2)


def lie_bracket(xi: Tensor, eta: Tensor) -> Tensor:
    _check(xi, (6,), 'xi')
    _check(eta, (6,), 'eta')
    xi, eta = torch.broadcast_tensors(xi, eta)
    w, v, a, b = xi[..., :3], xi[..., 3:], eta[..., :3], eta[..., 3:]
    return torch.cat((torch.linalg.cross(w, a),
                      torch.linalg.cross(w, b) - torch.linalg.cross(a, v)), -1)


def rotation_geodesic(r1: Tensor, r2: Tensor) -> Tensor:
    """SO(3) principal geodesic angle in radians."""
    return so3_log(r1.transpose(-1, -2) @ r2).norm(dim=-1)


def translation_distance(t1: Tensor, t2: Tensor) -> Tensor:
    _check(t1, (4, 4), 't1')
    _check(t2, (4, 4), 't2')
    return (t1[..., :3, 3] - t2[..., :3, 3]).norm(dim=-1)


def swap_twist_order(xi: Tensor) -> Tensor:
    """Explicit involution [omega,v] <-> historical [rho,phi]=[v,omega]."""
    _check(xi, (6,), 'xi')
    return torch.cat((xi[..., 3:], xi[..., :3]), -1)


# Step 1B public names. The underlying Step 1A [omega,v] convention is unchanged.
se3_inverse = inverse
se3_compose = compose
se3_adjoint = adjoint
se3_lie_bracket = lie_bracket


def se3_relative(t_ref: Tensor, t: Tensor, *, action: str = 'right') -> Tensor:
    """Relative T_c2w matrices, no Euler angles or changes of frame.

    action='right': h=T_ref^-1 T, T=T_ref h (default loss residual).
    action='left': g=T T_ref^-1, T=g T_ref (shared representation action).
    Inputs [...,4,4], output [...,4,4]; t in m, rotations in SO(3).
    """
    if action == 'right':
        return relative_right(t_ref, t)
    if action == 'left':
        return relative_left(t_ref, t)
    raise ValueError("action must be 'left' or 'right'")
