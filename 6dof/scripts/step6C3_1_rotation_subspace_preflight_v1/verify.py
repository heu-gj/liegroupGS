"""Verify the archived decomposition and independently check the auxiliary VJP."""
from c3r_diagnostic import (C30, CPU, GPU, LABELS, OUT, PREV_RESULTS, RAW, ROOT, SIX, c2,
                   read, rotation_aux, sha, table, write)
import gzip
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch


def independent_spot_check():
    torch.set_num_threads(2)
    train,val=c2.historical.usable_data(read(CPU/'protocol_lock.json'))
    requested={(str(val['id'][i]),axis,str(k)) for i in (0,8,16,24,32,40) for axis in 'xyz'
               for k in (0,77,261,419)}
    selected={'B':{},'D':{}}
    with gzip.open(RAW/'perturbation_instances.csv.gz','rt',newline='') as file:
        for row in csv.DictReader(file):
            key=(row['base_pose_id'],row['axis'],row['motion_id'])
            if key in requested and row['mode'] in selected:
                selected[row['mode']][key]=row
    assert all(set(k)==requested for k in selected.values())
    base_index={str(n):i for i,n in enumerate(val['id'])}
    keys=sorted(requested)
    T=torch.stack([val['T'][base_index[key[0]]] for key in keys])
    paths=read(C30/PREV_RESULTS/'asset_hash_audit.json')['checkpoints']
    maximum=0.
    with np.load(RAW/'latent_responses.npz',allow_pickle=False) as arrays:
        for label in LABELS:
            model,_=c2.model_from(Path('/shares2/zhangqun/LiePoseGS')/paths[label],train)
            model=model.double().eval().requires_grad_(False)
            for mode,mapping in selected.items():
                target,g,h=(torch.tensor(np.asarray([json.loads(mapping[k][f]) for k in keys]),dtype=torch.double)
                            for f in ('target_pose','g_left','h_right'))
                z=model(T); e=model(target)
                predictions={'left':torch.einsum('bij,bj->bi',model.motion_matrix(g),z),
                             'right':torch.einsum('bij,bj->bi',model.right_motion_matrix(h),z)}
                for side,pred in predictions.items():
                    residual=(pred-e).norm(dim=-1).numpy()
                    saved=arrays[f'{label}__{mode}__{side}_residual']
                    expected=np.array([saved[base_index[b],'xyz'.index(a),int(n)] for b,a,n in keys])
                    maximum=max(maximum,float(np.max(np.abs(expected-residual))))
    assert maximum<1e-10
    return dict(samples_per_side_mode_model=len(keys),max_residual_delta=maximum)


def independent_gradient():
    train,_=c2.historical.usable_data(read(CPU/'protocol_lock.json'))
    lookup={int(id):i for i,id in enumerate(train['id'])}
    manifest=[r for r in table(OUT/'rotation_aux_sampling_manifest.csv') if int(r['batch_step'])==1]
    T=torch.stack([train['T'][lookup[int(r['frame_id'])]] for r in manifest])
    theta=torch.tensor([float(r['theta']) for r in manifest],dtype=torch.double)
    axes=torch.tensor([[float(r[k]) for k in ('ax','ay','az')] for r in manifest],dtype=torch.double)
    model,_=c2.model_from(GPU/'checkpoints/step5000.pt',train)
    model=model.double().eval()
    params=dict(model.named_parameters())
    path='encoder.0.weight'
    param=params[path]
    eps=1e-5
    grad=torch.autograd.grad(rotation_aux(model,T,theta,axes,.1)[2],param)[0]
    # Parameter-free perturbation of the forward map via functional_call leaves the checkpoint and module untouched.
    from torch.func import functional_call
    class Objective(torch.nn.Module):
        def __init__(self,m):
            super().__init__()
            self.m=m
        def forward(self):
            return rotation_aux(self.m,T,theta,axes,.1)[2]
    objective=Objective(model)
    unit=torch.linspace(-1,1,param.numel(),dtype=param.dtype).reshape_as(param)
    unit=unit/unit.norm()
    with torch.no_grad():
        plus=functional_call(objective,{'m.'+path:param+eps*unit},())
        minus=functional_call(objective,{'m.'+path:param-eps*unit},())
    ad=float((grad*unit).sum())
    fd=float((plus-minus)/(2*eps))
    assert abs(ad-fd)<1e-9
    return dict(parameter=path,autograd_directional=ad,finite_difference=fd,abs_error=abs(ad-fd),eps=eps)


def main():
    import hashlib
    torch.set_num_threads(2)
    result=read(OUT/'gradient_calibration.json')
    assert result['updates']==0 and all(v['identical'] for v in result['parameter_digests'].values())
    saved=table(OUT/'gradient_calibration.csv')
    assert len(saved)==3*12*3*5*5 and all(r['finite']=='True' for r in saved)
    assert all(float(r['aux_grad_norm'])==0 for r in saved if r['scope']=='decoder')
    assert len(table(OUT/'checkpoint_availability.csv'))==6
    axes=table(OUT/'rotation_axis_decomposition.csv')
    assert len(axes)==24
    for r in axes:
        v=math.prod(float(r[k]) for k in ('residual_factor','inverse_displacement_factor','dependence_factor'))
        assert abs(v-float(r['ratio_factor']))<1e-12
    required=('protocol_lock.json','protocol.sha256','corrected_action_side_audit.json','corrected_action_side_audit.md',
        'rotation_axis_reanalysis.csv','rotation_axis_decomposition.csv','rotation_axis_reanalysis.md',
        'checkpoint_availability.csv','data_availability_audit.json','gradient_calibration.csv','gradient_calibration.json',
        'asset_hash_audit.json','diagnosis.md','protection_verification.json','decision.json')
    assert all((OUT/k).is_file() for k in required)
    img=SIX/'figures'/OUT.name/'gradient_calibration.png'
    assert img.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    protected=read(OUT/'protection_verification.json')['sha256']
    assert all(sha(Path(p))==h for p,h in protected.items())
    checks=independent_spot_check()
    vjp=independent_gradient()
    artifacts={str(p.relative_to(ROOT)):sha(p) for folder in (OUT,img.parent,SIX/'configs'/OUT.name,SIX/'scripts'/OUT.name)
               for p in folder.iterdir() if p.is_file()}
    write('delivery_verification.json',dict(required=list(required),independent_residual_replay=checks,
         independent_gradient_validation=vjp,archived_sha256=artifacts,historical_hashes_reverified=len(protected),updates=0))
    print(checks,vjp)


if __name__=='__main__':
    main()
