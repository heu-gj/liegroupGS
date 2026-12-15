"""Independent Levi-Civita structure constants and homogeneous generators."""
from __future__ import annotations
import torch
from .se3_ops import hat6, hat3

AXES = ('rx', 'ry', 'rz', 'tx', 'ty', 'tz')


def epsilon(i: int, j: int, k: int) -> int:
    if len({i, j, k}) < 3:
        return 0
    return 1 if (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1


def structure_constants(*, dtype=torch.float64, device='cpu'):
    """Build from epsilon, not by reading the tested matrix commutators."""
    c = torch.zeros(6, 6, 6, dtype=dtype, device=device)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                e = epsilon(i, j, k)
                c[i, j, k] = e
                c[i, j + 3, k + 3] = e
                c[i + 3, j, k + 3] = e
    return c


def homogeneous_generators(*, dtype=torch.float64, device='cpu'):
    return hat6(torch.eye(6, dtype=dtype, device=device))


def adjoint_algebra(xi):
    """ad_xi eta = [xi,eta], in [omega,v] order."""
    w, v = hat3(xi[..., :3]), hat3(xi[..., 3:])
    return torch.cat((torch.cat((w, torch.zeros_like(w)), -1),
                      torch.cat((v, w), -1)), -2)


def bracket_defects(generators):
    c = structure_constants(dtype=generators.dtype, device=generators.device)
    commutators = generators[:, None] @ generators[None, :] - generators[None, :] @ generators[:, None]
    return commutators - torch.einsum('ijk,kab->ijab', c, generators)


def relation_errors(generators):
    defects = bracket_defects(generators)
    c = structure_constants(dtype=generators.dtype, device=generators.device)
    return [{'i': i, 'j': j, 'lhs': f'[{AXES[i]},{AXES[j]}]',
             'rhs': [{'axis': AXES[k], 'coefficient': int(c[i, j, k])}
                     for k in range(6) if c[i, j, k] != 0],
             'max_abs_error': float(defects[i, j].detach().abs().max()),
             'frobenius_error': float(defects[i, j].detach().norm())}
            for i in range(6) for j in range(6)]
