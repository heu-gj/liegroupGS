"""Keep Jacobian entropy rank and data-covariance entropy rank separate."""
from __future__ import annotations
import torch
from .se3_ops import se3_exp
from .lie_generators import AXES


def _entropy_rank(energy):
    total = energy.sum()
    if float(total.detach()) <= torch.finfo(energy.dtype).tiny:
        return None
    p = energy / total
    nonzero = p > 0
    return float(torch.exp(-(p[nonzero] * p[nonzero].log()).sum()).detach())


def right_jacobian(encode, t, *, create_graph=False):
    if t.shape != (4, 4):
        raise ValueError('right_jacobian expects a single pose')
    x = t.new_zeros(6)
    return torch.autograd.functional.jacobian(lambda u: encode(t @ se3_exp(u)), x,
                                              create_graph=create_graph)


def _metric(w, dimension):
    if w.shape != (dimension, dimension) or not bool(torch.isfinite(w).all()):
        raise ValueError('W must be a finite DxD matrix')
    if not torch.allclose(w, w.T, atol=1e-12, rtol=1e-12):
        raise ValueError('W must be symmetric')
    return torch.linalg.cholesky(w)


def pullback(j, w):
    _metric(w, j.shape[0])
    return j.T @ w @ j


def jacobian_statistics(j, w=None, coordinate_scales=None, rtol=1e-7, atol=1e-12):
    """Entropy ranks of s and s^2 are both named; neither equals numeric rank.

    weighted_scaled matrix = chol(W)^T J diag(coordinate_scales).
    Returned condition is a Jacobian condition; cond(J^T W J) is its square.
    """
    if j.ndim != 2 or j.shape[1] != 6 or not bool(torch.isfinite(j).all()):
        raise ValueError('J must be a finite Dx6 tensor')
    a = j
    if w is not None:
        a = _metric(w, j.shape[0]).T @ a
    if coordinate_scales is not None:
        if coordinate_scales.shape != (6,) or not bool((coordinate_scales > 0).all()):
            raise ValueError('coordinate scales must be six positive values')
        a = a * coordinate_scales
    sv = torch.linalg.svdvals(a)
    cutoff = max(atol, rtol * float(sv[0].detach()))
    rank = int((sv > cutoff).sum().detach())
    cond = float((sv[0] / sv[-1]).detach()) if rank == 6 else None
    gram = a.T @ a
    denominator = gram.diagonal()[:3].sum().sqrt() * gram.diagonal()[3:].sum().sqrt()
    coupling = float((gram[:3, 3:].norm() / denominator.clamp_min(1e-30)).detach())
    return {'shape': list(j.shape), 'numeric_rank': rank, 'rank_rtol': rtol, 'rank_atol': atol,
            'rank_cutoff': cutoff, 'singular_values': sv.detach().tolist(),
            'singular_value_entropy_effective_rank': _entropy_rank(sv),
            'squared_singular_value_entropy_effective_rank': _entropy_rank(sv.square()),
            'jacobian_condition_number': cond,
            'pullback_condition_number': cond ** 2 if cond is not None else None,
            'axis_order': list(AXES), 'axis_response_norms': a.norm(dim=0).detach().tolist(),
            'dimensionless_rotation_translation_cross_ratio': coupling,
            'effective_rank_ge6_engineering_target': _entropy_rank(sv.square()) is not None and _entropy_rank(sv.square()) >= 6 - 1e-10,
            'condition_le1000_engineering_target': cond is not None and cond <= 1000,
            'targets_are_theorems': False}


def covariance_statistics(z, rtol=1e-10, atol=1e-14):
    if z.ndim != 2 or z.shape[0] < 2 or not bool(torch.isfinite(z).all()):
        raise ValueError('z must be a finite NxD tensor, N>=2')
    # Subtract a reference first so nonzero constant codes remain exactly zero.
    offset = z - z[:1]
    centered = offset - offset.mean(0)
    cov = centered.T @ centered / (z.shape[0] - 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(0)
    total = float(eig.sum().detach())
    cutoff = max(atol, rtol * float(eig[-1].detach()))
    return {'sample_count': z.shape[0], 'latent_dimension': z.shape[1],
            'total_centered_variance': total, 'eigenvalues': eig.detach().tolist(),
            'numeric_covariance_rank': int((eig > cutoff).sum().detach()),
            'entropy_effective_rank_from_covariance_eigenvalues': _entropy_rank(eig),
            'zero_variance_degenerate': total <= torch.finfo(z.dtype).tiny,
            'rank_cutoff': cutoff, 'interpretation': 'Distribution dependent; not local six-DOF Jacobian rank.'}


def generator_gram(generators, w):
    """Operator Gram, not the actual code pullback metric."""
    _metric(w, generators.shape[-1])
    return torch.einsum('iab,ac,jcb->ij', generators, w, generators)


def state_generator_jacobian(generators, z):
    return torch.einsum('iab,b->ai', generators, z)
