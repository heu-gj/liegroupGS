"""Globally continuous, faithful SO(3) matrix features, without Euler angles.

Phi_R(R)=row_major_vec(R)/sqrt(2). Its right-trivialized Jacobian has
J^T J=I_3. Principal Log still has its unavoidable branch cut at pi; the
encoding does not use Log and is continuous there.
"""
import math
import torch
from torch import nn
from .se3_interface import check_tensor,hat3,_ops

def rotation_matrix_validation(R,atol=None):
    check_tensor(R,(3,3),'R');tol=atol if atol is not None else (1e-5 if R.dtype==torch.float32 else 1e-9)
    return ((R.transpose(-1,-2)@R-torch.eye(3,dtype=R.dtype)).abs().amax(dim=(-2,-1))<=tol)&((torch.linalg.det(R)-1).abs()<=tol)

def so3_exp(omega):
    check_tensor(omega,(3,),'omega');return _ops.so3_exp(omega)

def so3_log(R):
    if not rotation_matrix_validation(R).all():raise ValueError('SO(3) Log requires a proper rotation')
    return _ops.so3_log(R)

def geodesic_distance(R1,R2):return so3_log(R1.transpose(-1,-2)@R2).norm(dim=-1)
def relative_rotation(R_i,R_j):
    check_tensor(R_i,(3,3),'R_i');check_tensor(R_j,(3,3),'R_j');return R_i.transpose(-1,-2)@R_j

def rotation_encoding(R):
    if not rotation_matrix_validation(R).all():raise ValueError('rotation encoding requires a proper rotation')
    return R.flatten(-2)/math.sqrt(2)

class RotationEncoding(nn.Module):
    output_dim=9
    def forward(self,R):return rotation_encoding(R)
    def right_jacobian(self,R):
        check_tensor(R,(3,3),'R');basis=hat3(torch.eye(3,dtype=R.dtype))
        return (R[...,None,:,:]@basis).flatten(-2).transpose(-1,-2)/math.sqrt(2)
    def left_action(self,Q):
        if not rotation_matrix_validation(Q).all():raise ValueError('Q must be SO(3)')
        return torch.einsum('...ij,ab->...iajb',Q,torch.eye(3,dtype=Q.dtype)).reshape(Q.shape[:-2]+(9,9))
