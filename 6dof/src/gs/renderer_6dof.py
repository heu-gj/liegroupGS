"""gsplat 1.4 interface: OpenCV camera +x right,+y down,+z forward; T_c2w."""
import torch
from src.cameras.se3 import inverse

def project_points(points,t_c2w,k):
    cam=points@t_c2w[:3,:3]+inverse(t_c2w)[:3,3]
    pixels=cam@k.T
    return pixels[...,:2]/pixels[...,2:],cam[...,2]

def render_gaussians(values,t_c2w,k,width,height):
    from gsplat import rasterization
    if not t_c2w.is_cuda:raise RuntimeError('Formal gsplat rendering requires CUDA; no CPU replacement is accepted')
    if t_c2w.ndim==2:t_c2w=t_c2w[None]
    if k.ndim==2:k=k[None].expand(len(t_c2w),-1,-1)
    out,alpha,meta=rasterization(**values,viewmats=inverse(t_c2w),Ks=k,width=width,height=height,
                                  packed=False,near_plane=0.05,far_plane=30.0,
                                  backgrounds=t_c2w.new_full((len(t_c2w),3),0.03),render_mode='RGB')
    return out,alpha,meta
