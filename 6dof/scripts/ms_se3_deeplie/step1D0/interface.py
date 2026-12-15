"""Read-only SE3 constraint interface; no camera objects, optimizer, image encoder, or 3DGS."""
from candidates import feature,ph,se3_exp,inverse,adjoint,D,torch

def constraint_residual(Ti_c2w,Tj_c2w,Oij):
    """Oij maps camera-j points into camera-i; E=Oij^-1 Ti^-1 Tj, identity at agreement."""
    return inverse(Oij)@inverse(Ti_c2w)@Tj_c2w

def constraint_feature(name,Ti_c2w,Tj_c2w,Oij):
    return feature(name,constraint_residual(Ti_c2w,Tj_c2w,Oij))

def constraint_score(name,Ti_c2w,Tj_c2w,Oij):
    return ph(constraint_feature(name,Ti_c2w,Tj_c2w,Oij).square().sum(-1))

def right_perturb_omega_v(T,delta_omega_v):
    return T@se3_exp(delta_omega_v)

def legacy_rho_phi_to_omega_v(delta):
    return torch.cat((delta[...,3:],delta[...,:3]),-1)
