"""Positive metrics live in a dimensionless residual space, not generators."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class PositiveDefiniteMetric(nn.Module):
    """W=L L^T+epsilon I; packed triangular parameters avoid unused entries.

    diag(L)=softplus(raw_diag)+diag_floor. Metrics are initialized exactly
    to init_matrix (identity by default), and may be frozen or learnable.
    No claim of bounded upper eigenvalues under future optimization is made.
    """
    def __init__(self,dimension=6,*,init_matrix=None,epsilon=1e-6,diag_floor=1e-4,learnable=True):
        super().__init__()
        if not 0 < epsilon < 1 or not 0 < diag_floor < 1:
            raise ValueError('require 0<epsilon,diag_floor<1')
        matrix=torch.eye(dimension,dtype=torch.float64) if init_matrix is None else torch.as_tensor(init_matrix,dtype=torch.float64)
        if matrix.shape!=(dimension,dimension) or not torch.isfinite(matrix).all() or not torch.allclose(matrix,matrix.T,atol=1e-12,rtol=1e-12):
            raise ValueError('initial metric must be finite symmetric DxD')
        chol=torch.linalg.cholesky(matrix-epsilon*torch.eye(dimension,dtype=matrix.dtype))
        indices=torch.tril_indices(dimension,dimension)
        diag=indices[0]==indices[1]
        packed=chol[indices[0],indices[1]].clone()
        positive=packed[diag]-diag_floor
        if not bool((positive>0).all()):raise ValueError('initial Cholesky diagonal below floor')
        # Stable inverse softplus, including metrics with large initial entries.
        packed[diag]=positive+torch.log(-torch.expm1(-positive))
        self.raw_lower=nn.Parameter(packed,requires_grad=learnable)
        self.register_buffer('rows',indices[0]);self.register_buffer('cols',indices[1])
        self.register_buffer('diagonal_mask',diag)
        self.dimension=dimension;self.epsilon=float(epsilon);self.diag_floor=float(diag_floor)

    def cholesky_factor(self):
        values=torch.where(self.diagonal_mask,F.softplus(self.raw_lower)+self.diag_floor,self.raw_lower)
        return self.raw_lower.new_zeros(self.dimension,self.dimension).index_put((self.rows,self.cols),values)

    def forward(self):
        l=self.cholesky_factor()
        return l@l.T+self.epsilon*torch.eye(self.dimension,dtype=l.dtype,device=l.device)

    def whitening_factor(self):
        """B^T B=W; use a true factor of W including its epsilon I term."""
        return torch.linalg.cholesky(self()).T


def pseudo_huber(q,delta=1.):
    """2 delta^2(sqrt(1+q/delta^2)-1), cancellation-free near q=0.

    For q=u^T W u>=0 this is C-infinity in u. The principal SE(3) Log
    feeding u still has an unavoidable chart cut at pi.
    """
    if not math.isfinite(delta) or delta<=0:raise ValueError('delta must be finite positive')
    return 2*q/(torch.sqrt(1+q/(delta*delta))+1)


def quadratic(x,matrix):
    return torch.einsum('...i,ij,...j->...',x,matrix,x)
