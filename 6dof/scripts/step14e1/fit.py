"""Isolated TRAIN loop. Only consumes prepared training scenes, no capture reader."""
import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from src.gs.losses import render_loss, psnr
from src.gs.renderer_6dof import render_gaussians
from src.cameras.se3 import update_pose
from step14d.train import config, gaussian, _state, _all, _project, _movement, digest
from .paths import W, R, DR, read, write, sha, train_ids


def scene_key(run):
    key = run.split('-')[0]
    return 'E5b' if key in ('E5c','E5d','E5e') else key


def train(run):
    primary = run.split('-')[0]
    scene = scene_key(run)
    joint = run.endswith('-J')
    enhanced = primary in ('E5c','E5d')
    assert primary!='E5e' and run.endswith(('-F','-J')) and not (joint and enhanced)
    scene_path, init_path = W/f'{scene}.npz', W/f'{scene}_init.pt'
    info = read(R/f'{scene}_init.json')
    assert sha(scene_path)==info['scene_sha'] and sha(init_path)==info['init_sha']
    assert not (W/f'{run}.pt').exists() and not (R/f'{run}_curve.csv').exists()
    cfg = config()
    cfg['iterations'] = 10000 if primary=='E5d' else 3000
    cfg['densification'] = enhanced
    cfg['appearance'] = 'SH 0..3' if primary=='E5d' else 'RGB logits'
    assert 'A100' in torch.cuda.get_device_name()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(401)
    torch.cuda.reset_peak_memory_stats()
    with np.load(scene_path) as z:
        np.testing.assert_array_equal(z['ids'],train_ids())
        rgb,k,base = [torch.as_tensor(z[n],device='cuda',dtype=torch.float32) for n in ('rgb','K','c2w')]
        rgb.div_(255)
        schedule = z['schedule']
    n,h,w,_ = rgb.shape
    cfg.update(width=w,height=h)
    assert (n,h,w) in [(210,120,160),(210,480,640)] and base.shape==(210,4,4)
    seeds = read(DR/'experiment_protocol.json')['streams']
    indices = np.random.default_rng(seeds['images']).integers(0,n,size=cfg['iterations'])
    np.testing.assert_array_equal(indices[:3000],schedule)
    assert digest(schedule)==seeds['sha256']
    model = gaussian(torch.load(init_path,map_location='cuda',weights_only=True))
    extent = float((base[:,:3,3]-base[:,:3,3].mean(0)).norm(dim=1).max())
    if enhanced:
        from .adaptive import Adaptive
        bank = Adaptive(model,cfg,extent,primary=='E5d')
        opt = bank.optimizer
    else:
        opt = torch.optim.Adam(model.groups(cfg))
    delta = torch.nn.Parameter(base.new_zeros((n-1,6)),requires_grad=False)
    pose_optimizer = None
    curves = []
    start = time.perf_counter()
    snapshots = {}
    for step,i0 in enumerate(indices,1):
        i = int(i0)
        opt.zero_grad(set_to_none=True)
        enabled = joint and step>cfg['warmup']
        if enabled:
            if pose_optimizer is None:
                delta.requires_grad_(True)
                pose_optimizer = torch.optim.Adam([delta],lr=cfg['pose_translation_lr'])
            pose_optimizer.zero_grad(set_to_none=True)
        cam = update_pose(base[i],delta[i-1]) if i and enabled else base[i]
        if enhanced and step>3000:
            for group in bank.optimizer.param_groups:
                if group['params'][0] is bank.params['means']:
                    group['lr'] = cfg['xyz_lr']*math.exp(math.log(.01)*(step-3000)/7000)
        values = bank.values(step) if enhanced else model.values()
        pred,alpha,meta = render_gaussians(values,cam,k[i],w,h)
        if enhanced:
            bank.pre(step,meta)
        target = rgb[i:i+1]
        loss,parts = render_loss(pred,target,cfg['loss_dssim_weight'])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_((bank if enhanced else model).parameters(),
                                               cfg['gaussian_clip_norm'],error_if_nonfinite=True)
        opt.step()
        if enhanced:
            bank.post(step,meta)
        if enabled:
            if i==0:
                assert delta.grad is None
                delta.grad = torch.zeros_like(delta)
            pose_optimizer.step()
            _project(delta,cfg)
        elif delta.grad is not None or delta.requires_grad:
            raise ValueError('Camera update during warmup or Fixed')
        count = len(bank.params['means']) if enhanced else len(model.xyz)
        with torch.no_grad():
            curves.append(dict(step=step,idx=i,loss=float(loss),psnr=float(psnr(pred.clamp(0,1),target)),
                               alpha=float(alpha.mean()),gradient=float(grad),gaussians=count,
                               sh_degree=values.get('sh_degree',0),joint=int(enabled)))
        if step%500==0 or step in (1,601):
            print(run,step,round(time.perf_counter()-start,1),count,curves[-1]['loss'],flush=True)
        if step not in (600,1500,3000,5000,10000):
            continue
        torch.cuda.synchronize()
        duration = time.perf_counter()-start
        cams = _all(base,delta) if enabled else base
        movement = _movement(cams,base,delta)
        assert torch.equal(cams[0],base[0]) and (bool(movement['changed_cameras'])==enabled)
        name = 'E5e-F' if step==10000 else run
        final = step in (3000,10000)
        out = W/(f'{name}.pt' if final else f'{run}_s{step}.pt')
        payload = dict(c2w=cams.cpu(),delta=delta.detach().cpu(),step=step,run=name)
        if enhanced:
            payload['adaptive'] = bank.state()
        else:
            payload['gaussians'] = _state(model)
        with out.open('xb') as f:
            torch.save(payload,f)
        check = torch.load(out,map_location='cpu',weights_only=True)
        assert torch.equal(check['c2w'],payload['c2w'])
        snapshots[str(step)] = dict(path=out.name,sha256=sha(out),gaussians=count,duration_s=duration)
        if final:
            with (R/f'{name}_curve.csv').open('x') as f:
                writer = csv.DictWriter(f,fieldnames=list(curves[0]),lineterminator='\n')
                writer.writeheader()
                writer.writerows(curves)
            report = dict(method=name,scene=scene,scene_sha=info['scene_sha'],init_sha=info['init_sha'],
                          cfg=dict(cfg,iterations=step),schedule_sha=digest(indices[:step]),
                          checkpoint=out.name,checkpoint_sha=sha(out),steps=step,gaussians=count,extent=extent,
                          train_seconds=duration,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                          gpu=os.getenv('CUDA_VISIBLE_DEVICES'),gpu_name=torch.cuda.get_device_name(),
                          movement=movement,snapshots=snapshots,events=bank.events if enhanced else [],
                          source_sha=sha(Path(__file__)),last_loss=curves[-1]['loss'])
            write(R/f'{name}_fit.json',report)
    assert sha(scene_path)==info['scene_sha'] and sha(init_path)==info['init_sha']


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+')
    for run_id in parser.parse_args().runs:
        train(run_id)
        torch.cuda.empty_cache()
