"""Materialize TRAIN-only scenes. Real poses are accessible only through the E0 entry."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from step14d.initialize import project
from step14d.train import GaussianModel, digest
from .paths import W, R, D, DR, train_ids, split, read, write, sha, exclusive

STREAM = read(DR/'experiment_protocol.json')['streams']
KNOWN_FOCAL = 80 / np.tan(np.deg2rad(40))
KNOWN_K = np.array([[KNOWN_FOCAL,0,80.],[0,KNOWN_FOCAL,60.],[0,0,1.]])
SOURCES = ['E0','Oracle','E1n','E2','E3b','E3c','E5a','E5b']


def reference(oracle):
    s = split()
    root = Path(s['root'])
    assert sha(root/'transforms.json') == s['transforms_sha256']
    capture = read(root/'transforms.json')
    rows = {r['frame_id']:r for r in capture['frames'] if r['split']=='train'}
    frames = [rows[i] for i in train_ids()]
    cams = np.stack([r['T_c2w'] for r in frames])
    cams = np.linalg.inv(cams[0]) @ cams
    np.testing.assert_allclose(capture['K'],KNOWN_K,atol=1e-10)
    if oracle:
        for f in frames:
            assert sha(root/f['depth']) == f['depth_sha256']
        depth = np.stack([np.load(root/f['depth']) for f in frames])
    else:
        # B0 visual depth in the archived radius baseline's estimated metres.
        depth = historical('B')[1]
    return cams,depth, np.broadcast_to(KNOWN_K,(len(cams),3,3))


def historical(family):
    with np.load(D/'scene.npz') as z:
        c,k = z[family+'0'],z['K']
    with np.load(D/'vision.npz') as v, np.load(D/'cloud.npz') as a:
        d = (v['depth']*a[family+'_factors'][:,None,None,None]).reshape(-1,120,160)
    return c,d,k


def visual(key):
    if key=='E1n':
        c,d,k = historical('A')
    else:
        cache = W/('vggt_high160.npz' if key.startswith('E5') else 'vggt_low.npz')
        with np.load(cache) as z:
            np.testing.assert_array_equal(train_ids(),z['ids'])
            c,d,k = z['c2w'],z['depth'],z['K']
        if key=='E3b':
            k = np.broadcast_to(np.median(k,axis=0),k.shape).copy()
        if key=='E3c':
            k = np.broadcast_to(KNOWN_K,k.shape).copy()
    # One numeric gauge per prediction volume. No calibration to physical units.
    c = np.linalg.inv(c[0]) @ c
    scale = float(2./np.median(d[d>0]))
    c[:,:3,3] *= scale
    return c,d*scale,k,scale


def materialize(key, c, depth, k, scale, origin):
    tick = time.perf_counter()
    path, init = W/f'{key}.npz', W/f'{key}_init.pt'
    if path.exists() or init.exists():
        raise FileExistsError(key)
    with np.load(D/'scene.npz') as old:
        schedule, rgb, ids = old['schedule'],old['rgb'],old['ids']
    np.testing.assert_array_equal(ids,train_ids())
    assert digest(schedule)==STREAM['sha256'] and depth.shape==(len(ids),120,160)
    assert np.max(np.abs(c[0]-np.eye(4)))<1e-5 and np.isfinite(c).all()
    np.testing.assert_allclose(np.linalg.det(c[:,:3,:3]),1,atol=1e-5)
    if key.startswith('E5'):
        if key=='E5b':
            # Identical start as E5a; only change the training pixel grid.
            from shutil import copyfile
            primary = W/'E5a_init.pt'
            assert sha(primary)==read(R/'E5a_init.json')['init_sha']
            copyfile(primary,init)
            with np.load(W/'highres_train.npz') as hi:
                np.testing.assert_array_equal(hi['ids'],ids)
                rgb = hi['rgb']
            k = k.copy()
            k[:,:2] *= 4
        else:
            assert key=='E5a'
    if key!='E5b':
        i,y,x = np.mgrid[:len(ids),2:120:5,2:160:5].reshape(3,-1)
        z = depth[i,y,x]
        valid = np.isfinite(z)&(z>.05)&(z<30)
        take = np.random.default_rng(STREAM['gaussians']).choice(np.flatnonzero(valid),24000,replace=False)
        i,y,x = i[take],y[take],x[take]
        xyz = project(k,depth,c,i,y,x)
        sigma = (1.3*depth[i,y,x]/k[i,0,0])[:,None]
        color = rgb[i,y,x]/255.
        assert len(np.unique(i))==len(ids) and np.isfinite(xyz).all()
        model = GaussianModel(*(torch.as_tensor(a,dtype=torch.float32) for a in (xyz,color,sigma)))
        with init.open('xb') as f:
            torch.save(model.state_dict(),f)
        extra = dict(min_sigma=sigma.min(),max_sigma=sigma.max(),
                     sigma_clip_fraction=float((np.abs(np.log(sigma).clip(-8,-1)-np.log(sigma))>0).mean()),
                     eligible=float(valid.mean()),sample_indices_sha=digest(take),sample_cameras=len(np.unique(i)))
    else:
        extra = dict(identical_initial_gaussians='E5a')
    exclusive(path,ids=ids,c2w=c,depth=depth.astype('f'),K=k,rgb=rgb,schedule=schedule)
    meta = dict(key=key,origin=origin,scale=scale,scene_sha=sha(path),init_sha=sha(init),schedule_sha=digest(schedule),
                train_frames=len(ids),depth_grid='160x120',rgb_shape=rgb.shape,K=k.mean(0).tolist(),
                xyz_units='metres' if key in ('Oracle','E0') else 'visual',gaussians=24000,
                depth_quantiles=np.nanpercentile(depth,[0,10,50,90,100]).tolist(),**extra,
                duration_s=time.perf_counter()-tick)
    write(R/f'{key}_init.json',meta)
    print(key,meta['depth_quantiles'],meta['K'],flush=True)


def prepare(key):
    if key in ('E0','Oracle'):
        c,d,k = reference(key=='Oracle')
        materialize(key,c,d,k,1.,'GT camera and K, '+('GT depth Oracle' if key=='Oracle' else 'B0 estimated depth'))
    else:
        c,d,k,scale = visual(key)
        origin = {'E1n':'A0', 'E3b':'median TRAIN K', 'E3c':'Known-K'}.get(key,'per-frame predicted K')
        materialize(key,c,d,k,scale,origin)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('keys',nargs='+',choices=SOURCES)
    for name in parser.parse_args().keys:
        prepare(name)
