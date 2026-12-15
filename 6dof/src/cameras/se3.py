"""Column vectors, T_c2w, xi=[rho(m),phi(rad)], right-local updates T @ Exp(xi).
No Euler-angle optimization. Log uses the principal rotation in [0, pi].
"""
import math
import torch


def hat(v):
    x,y,z=v.unbind(-1);o=torch.zeros_like(x)
    return torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(v.shape[:-1]+(3,3))


def vee(m):
    return torch.stack((m[...,2,1],m[...,0,2],m[...,1,0]),-1)


def _coeff(phi):
    t2=(phi*phi).sum(-1); t=t2.clamp_min(1e-16).sqrt()
    a=torch.sinc(t/math.pi)
    b=0.5*torch.sinc(t/(2*math.pi)).square()
    c=torch.where(t2<1e-6,1/6-t2/120+t2.square()/5040,(1-a)/t2.clamp_min(1e-16))
    return a[...,None,None],b[...,None,None],c[...,None,None]


def so3_exp(phi):
    a,b,_=_coeff(phi);w=hat(phi);i=torch.eye(3,dtype=phi.dtype,device=phi.device)
    return i+a*w+b*(w@w)


def _matrix_quaternion(r):
    """Stable best-conditioned scalar-first quaternion branch, including pi."""
    r00,r01,r02=r[...,0,0],r[...,0,1],r[...,0,2]
    r10,r11,r12=r[...,1,0],r[...,1,1],r[...,1,2]
    r20,r21,r22=r[...,2,0],r[...,2,1],r[...,2,2]
    v=torch.stack((1+r00+r11+r22,1+r00-r11-r22,1-r00+r11-r22,1-r00-r11+r22),-1)
    qabs=v.clamp_min(torch.finfo(r.dtype).eps).sqrt()
    cand=torch.stack((torch.stack((v[...,0],r21-r12,r02-r20,r10-r01),-1),
                      torch.stack((r21-r12,v[...,1],r10+r01,r02+r20),-1),
                      torch.stack((r02-r20,r10+r01,v[...,2],r12+r21),-1),
                      torch.stack((r10-r01,r20+r02,r21+r12,v[...,3]),-1)),-2)
    cand=cand/(2*qabs[...,None])
    idx=qabs.argmax(-1); q=cand.gather(-2,idx[...,None,None].expand(idx.shape+(1,4))).squeeze(-2)
    q=q/torch.linalg.vector_norm(q,dim=-1,keepdim=True)
    return torch.where(q[...,:1]<0,-q,q)


def so3_log(r):
    q=_matrix_quaternion(r); v=q[...,1:]; n2=v.square().sum(-1,keepdim=True);n=n2.clamp_min(1e-16).sqrt()
    factor=torch.where(n2<1e-8,2+n2/3+3*n2.square()/20,2*torch.atan2(n,q[...,:1])/n)
    return factor*v


def se3_exp(xi):
    rho,phi=xi[...,:3],xi[...,3:];_,b,c=_coeff(phi);w=hat(phi)
    v=torch.eye(3,dtype=xi.dtype,device=xi.device)+b*w+c*(w@w)
    t=(v@rho.unsqueeze(-1)).squeeze(-1);r=so3_exp(phi)
    top=torch.cat((r,t[...,None]),-1)
    last=xi.new_tensor([0.,0.,0.,1.]).expand(xi.shape[:-1]+(1,4))
    return torch.cat((top,last),-2)


def se3_log(t):
    phi=so3_log(t[...,:3,:3]); theta2=phi.square().sum(-1);theta=theta2.clamp_min(1e-16).sqrt()
    coeff=torch.where(theta2<1e-6,1/12+theta2/720+theta2.square()/30240,
                      (1-0.5*theta*torch.cos(theta/2)/torch.sin(theta/2).clamp_min(1e-16))/theta2.clamp_min(1e-16))
    w=hat(phi);vinv=torch.eye(3,dtype=t.dtype,device=t.device)-0.5*w+coeff[...,None,None]*(w@w)
    rho=(vinv@t[...,:3,3,None]).squeeze(-1)
    return torch.cat((rho,phi),-1)


def inverse(t):
    r=t[...,:3,:3].transpose(-1,-2);trans=-(r@t[...,:3,3,None])
    top=torch.cat((r,trans),-1);last=t.new_tensor([0.,0.,0.,1.]).expand(t.shape[:-2]+(1,4))
    return torch.cat((top,last),-2)


def compose(a,b): return a@b

def relative_pose(a,b): return inverse(a)@b

def update_pose(t,xi): return t@se3_exp(xi)

def rotation_geodesic(a,b):
    return torch.linalg.vector_norm(so3_log(a.transpose(-1,-2)@b),dim=-1)

def translation_error(a,b): return torch.linalg.vector_norm(a[...,:3,3]-b[...,:3,3],dim=-1)

def pose_errors(a,b):
    t=translation_error(a,b);r=rotation_geodesic(a[...,:3,:3],b[...,:3,:3])*180/math.pi
    return {'translation_rmse_m':float(t.square().mean().sqrt()),'translation_mae_m':float(t.mean()),
            'rotation_geodesic_rmse_deg':float(r.square().mean().sqrt()),'rotation_geodesic_mae_deg':float(r.mean())}
