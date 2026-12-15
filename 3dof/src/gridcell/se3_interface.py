"""Explicit omega-v adapter to the frozen, Step00-audited SE(3) implementation.

T_c2w acts on column points; right_update(T,xi)=T Exp(xi). All tensors are CPU.
This wrapper neither edits nor vendors the historical implementation.
"""
from pathlib import Path
import importlib.util
import torch

_PATH=Path(__file__).resolve().parents[3]/'6dof/src/ms_se3_deeplie_v1/se3_ops.py'
_SPEC=importlib.util.spec_from_file_location('_gridcell_frozen_ms_se3_ops',_PATH)
_ops=importlib.util.module_from_spec(_SPEC);_SPEC.loader.exec_module(_ops)

def check_tensor(x,shape,name='tensor'):
    if not isinstance(x,torch.Tensor) or tuple(x.shape[-len(shape):])!=tuple(shape):raise ValueError(f'{name} must end in {shape}')
    if not x.is_floating_point():raise TypeError(f'{name} must be floating point')
    if x.device.type!='cpu':raise ValueError('Step01 mathematical prototype is CPU only')
    if not torch.isfinite(x).all():raise ValueError(f'{name} must be finite')

def omega_v_to_v_omega(xi):
    check_tensor(xi,(6,),'xi_omega_v');return torch.cat((xi[...,3:],xi[...,:3]),-1)

def v_omega_to_omega_v(xi):
    check_tensor(xi,(6,),'xi_v_omega');return torch.cat((xi[...,3:],xi[...,:3]),-1)

def twist_permutation(*,dtype=torch.float64):
    return torch.eye(6,dtype=dtype)[[3,4,5,0,1,2]]

def covariance_to_other_twist_order(cov):
    check_tensor(cov,(6,6),'covariance');p=twist_permutation(dtype=cov.dtype);return p@cov@p.T

def validate_pose(T,atol=None):
    check_tensor(T,(4,4),'T_c2w');tol=atol if atol is not None else (1e-5 if T.dtype==torch.float32 else 1e-9)
    R=T[...,:3,:3];eye=torch.eye(3,dtype=T.dtype)
    return ((R.transpose(-1,-2)@R-eye).abs().amax(dim=(-2,-1))<=tol)&((torch.linalg.det(R)-1).abs()<=tol)&((T[...,3,:]-T.new_tensor([0,0,0,1])).abs().amax(-1)<=tol)

def se3_exp(xi):
    check_tensor(xi,(6,),'xi_omega_v');return _ops.se3_exp(xi)

def se3_log(T):
    check_tensor(T,(4,4),'T_c2w')
    if not validate_pose(T).all():raise ValueError('SE(3) Log requires a valid rigid transform')
    return _ops.se3_log(T)

def adjoint(T):
    check_tensor(T,(4,4),'T_c2w');return _ops.adjoint(T)

def compose_pose(T1,T2):
    check_tensor(T1,(4,4),'T1');check_tensor(T2,(4,4),'T2');return T1@T2

def inverse_pose(T):
    check_tensor(T,(4,4),'T_c2w');return _ops.inverse(T)

def relative_pose(T_i,T_j):
    return compose_pose(inverse_pose(T_i),T_j)

def relative_pose_left(T_i,T_j):
    return compose_pose(T_j,inverse_pose(T_i))

def right_update(T,xi):return compose_pose(T,se3_exp(xi))
def left_update(T,xi):return compose_pose(se3_exp(xi),T)
def from_rt(R,t):
    check_tensor(R,(3,3),'R');check_tensor(t,(3,),'t');return _ops.from_rt(R,t)

def hat3(v):
    check_tensor(v,(3,),'v');return _ops.hat3(v)

def hat6(xi):
    check_tensor(xi,(6,),'xi');return _ops.hat6(xi)

def lie_bracket(xi,eta):
    check_tensor(xi,(6,),'xi');check_tensor(eta,(6,),'eta');return _ops.lie_bracket(xi,eta)
