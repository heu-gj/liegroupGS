"""Exact analytic actions and fixed differentiable structured blocks.

No learned weights are fitted in Step 1A. All coordinate changes are fixed
fixtures; differentiability is checked without taking an optimizer step.
"""
from __future__ import annotations
import math
import torch
from torch import Tensor
from .se3_ops import inverse
from .lie_generators import homogeneous_generators


def vec(matrix: Tensor) -> Tensor:
    return matrix.transpose(-1, -2).reshape(matrix.shape[:-2] + (-1,))


def unvec(values: Tensor, size: int = 4) -> Tensor:
    if values.shape[-1] != size * size:
        raise ValueError('vec dimension and matrix size disagree')
    return values.reshape(values.shape[:-1] + (size, size)).transpose(-1, -2)


def kron(a: Tensor, b: Tensor) -> Tensor:
    """Kronecker product with broadcasting over all leading dimensions."""
    out = torch.einsum('...ij,...kl->...ikjl', a, b)
    return out.reshape(out.shape[:-4] + (a.shape[-2] * b.shape[-2], a.shape[-1] * b.shape[-1]))


def left_action(g: Tensor) -> Tensor:
    return kron(torch.eye(4, dtype=g.dtype, device=g.device), g)


def right_action(h: Tensor) -> Tensor:
    """Right action is an anti-homomorphism in h, not a left homomorphism."""
    return kron(h.transpose(-1, -2), torch.eye(4, dtype=h.dtype, device=h.device))


def _well_conditioned(a: Tensor, size: int, name: str) -> None:
    if a.shape != (size, size) or not bool(torch.isfinite(a).all()):
        raise ValueError(f'{name} must be finite {size}x{size}')
    sv = torch.linalg.svdvals(a.detach())
    if float(sv[-1]) <= float(sv[0]) * 1e-10:
        raise ValueError(f'{name} must be invertible and numerically well conditioned')


class HomogeneousBlock:
    """rho(g)=Q (I4 kron f(g)) Q^-1, z(T)=Q vec(f(T) C).

    f(g)=phi_ell(g), or phi_ell(g)^-T for the dual representation. Positive
    ell rescales all translations uniformly; rotations are never rescaled.
    C and Q invertible ensure an injective orbit code and rank-six Jacobian.
    """
    dimension = 16

    def __init__(self, ell: float = 1., basis: Tensor | None = None,
                 seed: Tensor | None = None, *, dual: bool = False):
        if not math.isfinite(ell) or ell <= 0:
            raise ValueError('ell must be a finite positive length in meters')
        self.ell = float(ell)
        self.Q = torch.eye(16, dtype=torch.float64) if basis is None else basis
        self.C = torch.eye(4, dtype=self.Q.dtype, device=self.Q.device) if seed is None else seed
        _well_conditioned(self.Q, 16, 'basis Q')
        _well_conditioned(self.C, 4, 'seed C')
        if self.C.dtype != self.Q.dtype or self.C.device != self.Q.device:
            raise ValueError('Q and C must share dtype/device')
        self.dual = bool(dual)

    def phi(self, t: Tensor) -> Tensor:
        scale = t.new_tensor([[1., 1., 1., 1 / self.ell],
                              [1., 1., 1., 1 / self.ell],
                              [1., 1., 1., 1 / self.ell], [1., 1., 1., 1.]])
        return t * scale

    def group_map(self, t: Tensor) -> Tensor:
        p = self.phi(t)
        return inverse(p).transpose(-1, -2) if self.dual else p

    def rho(self, t: Tensor) -> Tensor:
        d = left_action(self.group_map(t))
        qd = self.Q @ d
        # (Q D) Q^-1 computed with a right-side solve, including batch dims.
        return torch.linalg.solve(self.Q.T, qd.transpose(-1, -2)).transpose(-1, -2)

    def encode(self, t: Tensor) -> Tensor:
        values = vec(self.group_map(t) @ self.C)
        return (self.Q @ values[..., None]).squeeze(-1)

    def generators(self) -> Tensor:
        h = homogeneous_generators(dtype=self.Q.dtype, device=self.Q.device)
        scaling = h.new_tensor([1., 1., 1., 1 / self.ell, 1 / self.ell, 1 / self.ell])
        h = h * scaling[:, None, None]
        if self.dual:
            h = -h.transpose(-1, -2)
        d = kron(torch.eye(4, dtype=h.dtype, device=h.device), h)
        return torch.linalg.solve(self.Q.T, (self.Q @ d).transpose(-1, -2)).transpose(-1, -2)

    def canonical_encode(self, t: Tensor) -> Tensor:
        """Remove Q before covariance diagnostics; C/ell remain stated."""
        return vec(self.group_map(t) @ self.C)
