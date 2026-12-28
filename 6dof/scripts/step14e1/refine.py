"""Global visual bundle refinement, using only TRAIN feature matches and VGGT geometry."""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.cameras.se3 import so3_exp
from step14d.registration import sample_depth
from .paths import W, R, read, write, sha, train_ids
from .prepare import materialize
from .geometry import errors


def tensor(x, dtype=torch.float32):
    return torch.as_tensor(x,device='cuda',dtype=dtype)


def radius(centres):
    return centres.square().sum(-1).mean().sqrt()


def optimise(key):
    """E4 optimizes one common focal. Controls freeze median K or sensor K."""
    tick = time.perf_counter()
    src = {'E4':'E3b','E4b':'E3b','E4K':'E3c'}[key]
    assert sha(W/f'{src}.npz')==read(R/f'{src}_init.json')['scene_sha']
    assert sha(W/'matches.npz')==read(R/'matches.json')['sha']
    with np.load(W/f'{src}.npz') as z, np.load(W/'matches.npz') as a:
        np.testing.assert_array_equal(z['ids'],train_ids())
        m=a['m'][~a['held']]
        c,d,k=z['c2w'],z['depth'],z['K']
    assert np.all(k==k[0]) and np.min(d)>0
    # Exclude accidental distant correspondences; the hold-out set is never gated this way.
    pixel,logz,ok,_=errors(c,d,k,m)
    mask=ok & (pixel<32.) & (logz<.5)
    m=m[mask]
    n,h,w=d.shape
    torch.cuda.reset_peak_memory_stats()
    i=tensor(m[:,:2],torch.long)
    uv=tensor(m[:,2:].reshape(-1,2,2))
    z=tensor(sample_depth(m,d))
    base=tensor(c)
    fbase=tensor(k[0,[0,1],[0,1]])
    centre=tensor(k[0,:2,2])
    r0=radius(base[:,:3,3])
    t=torch.nn.Parameter(base.new_zeros((n-1,3)))
    rot=torch.nn.Parameter(torch.zeros_like(t))
    field=torch.nn.Parameter(base.new_zeros((n,1,4,5)))
    gain=torch.nn.Parameter(base.new_zeros((n,)))
    logf=torch.nn.Parameter(base.new_zeros(()),requires_grad=key=='E4')
    params=[dict(params=[t],lr=.004),dict(params=[rot],lr=.002),dict(params=[gain],lr=.003),
            dict(params=[field],lr=.003),dict(params=[logf],lr=.0018)]
    opt=torch.optim.Adam(params)
    rounds=650
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=rounds,eta_min=1.e-5)
    # Precompute the four bilinear coefficients per feature. Align corners=False.
    xy=(uv/uv.new_tensor([w,h])*uv.new_tensor([5,4])-.5).clamp_min(0)
    xy=torch.minimum(xy,uv.new_tensor([3.99999,2.99999]))
    x,y=xy.long().unbind(-1)
    a,b=(xy-xy.floor()).unbind(-1)
    ids=(i*20+y*5+x).unsqueeze(-1)+i.new_tensor([0,1,5,6])
    weights=torch.stack(((1-a)*(1-b),a*(1-b),(1-a)*b,a*b),-1)
    per_frame=torch.bincount(i.flatten(),minlength=n).float().clamp_min(10)
    importance=per_frame[i].prod(-1).pow(-.25)
    importance=importance/importance.mean()

    def current():
        r=torch.cat([base[:1,:3,:3],base[1:,:3,:3]@so3_exp(rot)],0)
        pos=torch.cat([base[:1,:3,3],base[1:,:3,3]+t],0)
        pos=pos*(r0/radius(pos))
        focal=fbase.mean().expand(2)*logf.exp() if key=='E4' else fbase
        return r,pos,focal

    log=[]
    for iteration in range(rounds):
        opt.zero_grad(set_to_none=True)
        r,pos,focal=current()
        bias=(field.flatten()[ids]*weights).sum(-1)+gain[i]
        adj=z*bias.exp()
        ray=torch.cat(((uv-centre)/focal,torch.ones_like(uv[:,:,:1])),-1)
        rr=r[i]
        cc=pos[i]
        world=(rr @ (ray*adj[...,None])[...,None]).squeeze(-1)+cc
        local=(rr.transpose(-1,-2) @ (world.flip(1)-cc)[...,None]).squeeze(-1)
        dz=local[...,2].clamp_min(.05)
        diff=local[...,:2]*focal/dz[...,None]+centre-uv
        # Decreasing Cauchy bandwidth, metric in low-resolution pixel equivalents.
        sigma=1.2+4.8*max(0.,1-iteration/400)
        squared=diff.square().sum(-1)+(35*(dz.log()-adj.log())).square()
        data=(importance*torch.log1p(squared/(sigma*sigma)).mean(1)).mean()
        smooth=field.diff(dim=2).square().mean()+field.diff(dim=3).square().mean()
        penalty=(.015*((pos-base[:,:3,3])/.16).square().mean()+.012*(rot/.08).square().mean()
                 +.01*(gain/.16).square().mean()+.02*(field/.10).square().mean()
                 +.04*smooth/.08**2+.005*(logf/.3).square())
        loss=data+penalty
        loss.backward()
        opt.step()
        scheduler.step()
        if iteration%50==0 or iteration==rounds-1:
            log.append(dict(step=iteration+1,loss=float(loss.detach()),data=float(data.detach()),
                            reg=float(penalty.detach()),fx=float(focal[0].detach()),sigma=sigma))
            print(key,log[-1],flush=True)
    with torch.no_grad():
        r,pos,focal=current()
        camera=c.copy()
        camera[:,:3,:3]=r.cpu().numpy()
        camera[:,:3,3]=pos.cpu().numpy()
        camera[0]=np.eye(4)
        assert abs(float(radius(pos)/r0)-1)<1e-5
        intr=k.copy()
        intr[:,[0,1],[0,1]]=focal.cpu().numpy()
        correction=F.interpolate(field,(h,w),mode='bilinear',align_corners=False)[:,0]+gain[:,None,None]
        depth=d*correction.exp().cpu().numpy()
        assert np.isfinite(depth).all() and np.isfinite(camera).all()
        post=errors(camera,depth,intr,m)
        details=dict(method=key,source=src,shared_f=key=='E4',known_k=key=='E4K',solver_steps=rounds,
                     train_pair_matches=int(mask.sum()),candidate_matches=len(mask),cameras=int(np.unique(m[:,:2]).size),
                     fit_px_start=np.percentile(pixel[mask],[50,90]).tolist(),
                     fit_px_end=np.percentile(post[0][post[2]],[50,90]).tolist(),
                     fx_start=k[0,0,0],fx_end=intr[0,0,0],fy_end=intr[0,1,1],depth_ratio=np.percentile(depth/d,[5,50,95]).tolist(),
                     shift_rms=float((pos-base[:,:3,3]).square().sum(1).mean().sqrt()),
                     rotation_rms_deg=float(rot.square().sum(1).mean().sqrt().rad2deg()),
                     radius_before=float(r0),radius_after=float(radius(pos)),anchor=0,
                     duration_s=time.perf_counter()-tick,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                     gpu=os.getenv('CUDA_VISIBLE_DEVICES'))
    write(R/f'{key}_refine.json',details)
    pd.DataFrame(log).to_csv(R/f'{key}_refine.csv',index=False,mode='x')
    materialize(key,camera,depth,intr,read(R/f'{src}_init.json')['scale'],f'Visual refinement of {src}')
    print(details,flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('runs',nargs='+',choices=['E4','E4b','E4K'])
    torch.backends.cuda.matmul.allow_tf32=False
    for name in args.parse_args().runs:
        optimise(name)
