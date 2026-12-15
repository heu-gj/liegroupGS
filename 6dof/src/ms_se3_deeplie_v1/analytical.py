"""Shared exact 16D representation, not a fitted neural network."""
import torch
from torch import nn
from .se3_ops import se3_relative
from .lie_generators import homogeneous_generators


def vec(matrix):
    """Column vec: [...,m,n] -> [...,mn], first index changes fastest."""
    return matrix.transpose(-1,-2).reshape(matrix.shape[:-2]+(-1,))


def unvec(values):
    if values.shape[-1] != 16:
        raise ValueError('a homogeneous vec must have 16 entries')
    return values.reshape(values.shape[:-1]+(4,4)).transpose(-1,-2)


def kron(a,b):
    p=torch.einsum('...ij,...kl->...ikjl',a,b)
    return p.reshape(p.shape[:-4]+(a.shape[-2]*b.shape[-2],a.shape[-1]*b.shape[-1]))


class AnalyticalSE3Representation(nn.Module):
    """z(T)=vec_c(T), L(g)=I4 kron g, R(h)=h^T kron I4.

    L(g1 g2)=L(g1)L(g2). R(h1 h2)=R(h2)R(h1).
    Coordinates T_c2w, column vectors; shape [...,4,4] <-> [...,16].
    """
    latent_dim=16

    def encode(self,t):
        return vec(t)

    def forward(self,t):
        return self.encode(t)

    def decode(self,z):
        return unvec(z)

    def motion_matrix(self,g,*,action='left'):
        eye=torch.eye(4,dtype=g.dtype,device=g.device)
        if action=='left':return kron(eye,g)
        if action=='right':return kron(g.transpose(-1,-2),eye)
        raise ValueError('action must be left or right')

    def act(self,g,z,*,action='left'):
        return (self.motion_matrix(g,action=action)@z[...,None]).squeeze(-1)

    def relative_from_codes(self,z_ref,z,*,action='right'):
        return se3_relative(self.decode(z_ref),self.decode(z),action=action)

    def generators(self,*,dtype=torch.float64,device='cpu'):
        return kron(torch.eye(4,dtype=dtype,device=device),homogeneous_generators(dtype=dtype,device=device))
