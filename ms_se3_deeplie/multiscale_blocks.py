"""Three mathematically distinct constructions, without training."""
from __future__ import annotations
import math
import torch
from .se3_ops import from_rt, hat3


def batch_block_diag(blocks):
    if not blocks:
        raise ValueError('at least one block is required')
    batch = torch.broadcast_shapes(*(b.shape[:-2] for b in blocks))
    total = sum(b.shape[-1] for b in blocks)
    rows, offset = [], 0
    for b in blocks:
        n = b.shape[-1]
        if b.shape[-2] != n:
            raise ValueError('each block must be square')
        rows.append(torch.nn.functional.pad(b.expand(batch + (n, n)), (offset, total - offset - n)))
        offset += n
    return torch.cat(rows, -2)


class DirectSum:
    def __init__(self, blocks):
        if not blocks:
            raise ValueError('at least one representation block is required')
        self.blocks = tuple(blocks)
        self.dimension = sum(b.dimension for b in self.blocks)

    def rho(self, t):
        return batch_block_diag([b.rho(t) for b in self.blocks])

    def encode(self, t):
        return torch.cat([b.encode(t) for b in self.blocks], -1)

    def generators(self):
        groups = [b.generators() for b in self.blocks]
        return torch.stack([batch_block_diag([g[i] for g in groups]) for i in range(6)])


class SE3Automorphism:
    """Phi(R,t)=(S R S^T, a S t + (I-S R S^T)b), a!=0.

    dPhi(omega,v)=(S omega, a S v + b cross (S omega)). This
    includes changing origin, orientation and a common translation scale.
    No arbitrary rotation-frequency scaling is a member of this family.
    """
    def __init__(self, scale: float = 1., rotation=None, origin=None):
        if not math.isfinite(scale) or scale == 0:
            raise ValueError('automorphism translation scale must be finite and nonzero')
        self.scale = float(scale)
        self.S = torch.eye(3, dtype=torch.float64) if rotation is None else rotation
        self.b = self.S.new_zeros(3) if origin is None else origin
        if self.S.shape != (3, 3) or self.b.shape != (3,):
            raise ValueError('S is 3x3 and b is 3')
        if not bool(torch.isfinite(self.S).all() and torch.isfinite(self.b).all()):
            raise ValueError('S/b must be finite')
        eye = torch.eye(3, dtype=self.S.dtype, device=self.S.device)
        if not torch.allclose(self.S.T @ self.S, eye, atol=1e-10, rtol=1e-10) or abs(float(torch.det(self.S)) - 1) > 1e-10:
            raise ValueError('S must be in SO(3)')

    def group(self, t):
        r = self.S @ t[..., :3, :3] @ self.S.T
        v = self.scale * (self.S @ t[..., :3, 3, None]).squeeze(-1)
        v = v + self.b - (r @ self.b[..., None]).squeeze(-1)
        return from_rt(r, v)

    def algebra_matrix(self):
        zero = torch.zeros_like(self.S)
        return torch.cat((torch.cat((self.S, zero), -1),
                          torch.cat((hat3(self.b) @ self.S, self.scale * self.S), -1)), -2)


def shared_metric(ell: float, theta_rad: float, *, dtype=torch.float64, device='cpu'):
    """SPD W on vec_c(T); right pullback diag(1/theta^2,1/ell^2).

    Rotation entries use 1/(2 theta^2) since ||hat(omega)||_F^2=2||omega||^2.
    Homogeneous constant entries get unit weight, irrelevant to tangent J.
    """
    if not math.isfinite(ell) or not math.isfinite(theta_rad) or ell <= 0 or theta_rad <= 0:
        raise ValueError('metric lengths/angles must be finite and positive')
    weights = torch.ones(4, 4, dtype=dtype, device=device)
    weights[:3, :3] = 1 / (2 * theta_rad ** 2)
    weights[:3, 3] = 1 / ell ** 2
    return torch.diag(weights.T.reshape(16))


def metric_coordinate_block(ell: float, theta_rad: float):
    """Optional 16D branch with ||B dz||^2=dz^T W dz, B=chol(W)^T.

    A coordinate change must transform the entire group representation:
    rho_branch=B rho B^-1, G_branch=B G B^-1. Multiplying six generators
    individually is not this construction. Three branches can be concatenated
    as a legal direct sum, with no new physical information versus shared z.
    """
    from .motion_representation import HomogeneousBlock
    w = shared_metric(ell, theta_rad)
    return HomogeneousBlock(basis=torch.linalg.cholesky(w).T)
