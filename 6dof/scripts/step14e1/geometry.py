"""Independent projection diagnostics at 160x120. No pose fitting or VAL input."""
import argparse
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

from step14d.registration import points, sample_depth
from .paths import D, DR, W, R, read, write, sha, train_ids, exclusive
from .prepare import KNOWN_K, historical

def load_scene(name):
    if name[0:2] in ('F-','J-'):
        state = torch.load(D/f'{name}.pt',map_location='cpu',weights_only=True)
        _,d,k = historical(name[2])
        return state['c2w'].numpy(), d, k
    if '-' not in name:
        key = name
    else:
        key = read(R/f'{name}_fit.json')['scene']
    with np.load(W/f'{key}.npz') as z:
        np.testing.assert_array_equal(z['ids'],train_ids())
        c,d,k = z['c2w'], z['depth'], z['K']
        k[:,:2] *= 160/z['rgb'].shape[2]
    if '-' in name:
        state = torch.load(W/f'{name}.pt',map_location='cpu',weights_only=True)
        c = state['c2w'].numpy()
    return c,d,k


def errors(cam,depth,k,m):
    z = sample_depth(m,depth)
    world = points(cam,k,m,z)
    ij = m[:,:2].astype(int)
    pose = cam[ij]
    remote = np.einsum('...ji,...j->...i',pose[...,:3,:3],world[:,::-1]-pose[...,:3,3])
    p = np.einsum('...ij,...j->...i',k[ij],remote)
    uv = p[...,:2] / np.maximum(p[...,2:],1e-6)
    valid = (np.minimum(z,p[...,2])>1e-6).all(axis=1)
    err = np.linalg.norm(uv-m[:,2:].reshape(-1,2,2),axis=-1).mean(axis=1)
    logz = abs(np.log(np.maximum(p[...,2],1e-6)/np.maximum(z,1e-6))).mean(axis=1)
    return err,logz,valid,world


def loops(cam,world,m):
    # Fit independent relative rigid transforms to each pair of local point sets.
    # Products of absolute camera poses alone would give zero loop residual by construction.
    ij = m[:,:2].astype(int)
    pose = cam[ij]
    local = np.einsum('...ji,...j->...i',pose[...,:3,:3],world-pose[...,:3,3])
    edge = ij[:,0]*len(cam)+ij[:,1]
    starts = np.r_[0,np.flatnonzero(np.diff(edge))+1,len(edge)]
    edges,neighbors = {},defaultdict(set)
    for start,end in zip(starts,starts[1:]):
        i,j = ij[start]
        p,q = local[start:end].transpose(1,0,2)
        if len(p)<10:
            continue
        a,b = p.mean(0),q.mean(0)
        u,s,vt=np.linalg.svd((p-a).T@(q-b))
        if s[1]<1e-7:
            continue
        rot = vt.T @ np.diag([1.,1.,np.sign(np.linalg.det(vt.T@u.T))]) @ u.T
        tf=np.eye(4)
        tf[:3,:3]=rot
        tf[:3,3]=b-rot@a
        edges[i,j]=tf
        neighbors[i].add(j)
    cycles=[np.linalg.inv(edges[i,k])@edges[j,k]@edges[i,j]
            for i,j in edges for k in sorted(neighbors[i]&neighbors[j])]
    v=np.array(cycles)
    return dict(triangles=len(v),loop_rot_deg=np.median(np.rad2deg(Rotation.from_matrix(v[:,:3,:3]).magnitude())),
                loop_t_over_depth=np.median(np.linalg.norm(v[:,:3,3],axis=1))/np.median(local[...,2]))


def intrinsics(k):
    u=k[:,[0,1,0,1],[0,1,2,2]]
    truth=KNOWN_K[[0,1,0,1],[0,1,2,2]]
    fov=lambda a:np.rad2deg(2*np.arctan([80,60]/a[...,:2]))
    v,g = np.column_stack([u,fov(u)]),np.r_[truth,fov(truth)]
    return {f'{key}_{lab}':float(fn(v[:,j],g[j]))
            for j,key in enumerate(('fx','fy','cx','cy','hfov','vfov'))
            for lab,fn in [('mean',lambda x,y:x.mean()),('bias',lambda x,y:x.mean()-y),
                           ('mae',lambda x,y:abs(x-y).mean()),('rmse',lambda x,y:np.sqrt(np.mean((x-y)**2)))]}


def main(group,names):
    assert sha(W/'matches.npz')==read(R/'matches.json')['sha']
    with np.load(W/'matches.npz') as z:
        m,hold,cross=z['m'],z['held'],z['cross']
    rows,all_err=[],{}
    for name in names:
        c,d,k=load_scene(name)
        err,depth,ok,world=errors(c,d,k,m)
        all_err[name]=np.where(ok[hold],err[hold],np.nan).astype('f')
        loop=loops(c,world,m)
        for part,mask in [('hold',hold),('fit',~hold),('cross_hold',cross&hold),('within_hold',~cross&hold)]:
            keep = mask&ok
            within=keep&(err<5)
            row = dict(method=name,part=part,associations=int(mask.sum()),valid=int(keep.sum()),
                       invalid=int((mask&~ok).sum()),within5=int(within.sum()),camera_coverage=len(np.unique(m[within,:2])),
                       median_px=np.median(err[keep]),p90_px=np.percentile(err[keep],90),
                       median_abs_log_z=np.median(depth[keep]),p90_abs_log_z=np.percentile(depth[keep],90),
                       **loop,**intrinsics(k))
            if part=='hold':
                print(name,row['median_px'],row['p90_px'],row['median_abs_log_z'],row['camera_coverage'],flush=True)
            rows.append(row)
    pd.DataFrame(rows).to_csv(R/f'geometry_{group}.csv',index=False,mode='x')
    exclusive(W/f'errors_{group}.npz',**all_err)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group')
    p.add_argument('names',nargs='+')
    args=p.parse_args()
    main(args.group,args.names)
