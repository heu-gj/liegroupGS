"""Shared data provenance, fixed schedules and evaluation for Step6A."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

SIX=Path(__file__).resolve().parents[2]
ROOT=SIX.parent
NAME='step6A_relative_sequence_v1'
OUT=SIX/'outputs/MS_SE3_DeepLie'/NAME
CONF=SIX/'configs'/NAME
PRE=SIX/'outputs/se3_deeplie_pretrain_v1'
sys.path.insert(0,str(SIX))
from src.cameras.se3 import inverse, se3_exp, rotation_geodesic
from src.se3_deeplie_v1.representation import PoseRepresentation, physical_embedding, relative_left
from src.se3_deeplie_v1.losses import representation_loss
from src.se3_deeplie_pretrain_v1.inference import load_representation

LENGTHS=(1,2,3,5,8,10)
WHITEN=(1e-5,1e-4,1e-3)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def as_json(v):
    if isinstance(v,np.generic):
        return v.item()
    if isinstance(v,np.ndarray):
        return v.tolist()
    if isinstance(v,torch.Tensor):
        return as_json(v.detach().cpu().numpy())
    raise TypeError(type(v))


def read(p):
    return json.loads(Path(p).read_text())


def write(p,v):
    with Path(p).open('x') as f:
        json.dump(v,f,indent=2,default=as_json,allow_nan=False)
        f.write('\n')


def protocol():
    p=OUT/'protocol.json'
    assert sha(p)==sha(CONF/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    return read(p)


def load_data():
    assert sha(PRE/'frozen_data.pt')==read(PRE/'protocol_freeze.json')['data_sha256']
    raw=torch.load(PRE/'frozen_data.pt',map_location='cpu',weights_only=True)
    assert set(raw)=={'train','val','bounds','normalization','training_only'}
    metadata=read(PRE/'data_sampling_manifest.json')
    index={}
    for split in ('train','val'):
        for scene,x in raw[split].items():
            y=metadata['split_lists'][scene][split]
            assert x['frame_ids']==y['frame_ids'] and sorted(set(x['trajectory_ids']))==y['trajectory_ids']
            assert len(x['poses'])=={'train':210,'val':45}[split]
            index[scene,split]={'T':x['poses'].double(),'id':np.array(x['frame_ids']),
                                 'trajectory':np.array(x['trajectory_ids'])}
    return raw,index,metadata


def normalizer(train):
    p=train['T'][:,:3,3]
    center=p.mean(0)
    scale=(p-center).square().sum(1).mean().sqrt()
    return dict(center=center,scale=scale)


def window_pool(x,split):
    windows={}
    for k in ((1,2,3,5) if split=='train' else LENGTHS):
        ids=[]
        names=[]
        for t in sorted(set(x['trajectory'])):
            ix=np.flatnonzero(x['trajectory']==t)
            ix=ix[np.argsort(x['id'][ix])]
            assert len(ix)==15 and np.all(np.diff(x['id'][ix])==1)
            for i in range(len(ix)-k):
                ids.append(ix[i:i+k+1])
                names.append(t)
        windows[k]=(np.stack(ids),np.array(names))
    return windows


def manifest_rows(scene,split,x,pools):
    return [dict(scene=scene,split=split,trajectory=tr,frames=x['id'][ids].tolist(),
                 window_id=f'{scene}/{split}/k{k}/{i}',length=k,source='Replica captured continuous trajectory')
            for k,(rows,names) in pools.items() for i,(ids,tr) in enumerate(zip(rows,names))]


def schedule(pools,seed,scene,steps):
    rng=np.random.default_rng(seed+600101+1000*int(scene[-1]))
    adjacent=pools[1][0]
    start_to_pair={v[0]:j for j,v in enumerate(adjacent)}
    shared=rng.integers(len(adjacent),size=(steps,48))
    long={k:rng.integers(len(pools[k][0]),size=(steps,16)) for k in (2,3,5)}
    extra=np.concatenate([np.vectorize(start_to_pair.__getitem__)(pools[k][0][long[k],0]) for k in (2,3,5)],axis=1)
    return dict(adjacent_ids=np.concatenate([shared,extra],axis=1),
                long_k2_ids=long[2],long_k3_ids=long[3],long_k5_ids=long[5],
                rng_after_sampling=rng.bit_generator.state)


def historical_audit(raw):
    entries=read(PRE/'checkpoint_manifest.json')['entries']
    output={}
    for seed in (101,202,303):
        folder=PRE/f'seed{seed}'
        schedule_tensor=torch.load(folder/'training_schedule.pt',map_location='cpu',weights_only=True)['sample_indices']
        assert schedule_tensor.shape==(5000,96)
        ids=schedule_tensor.numpy().ravel()
        schedule_hash=hashlib.sha256(ids.tobytes()).hexdigest()
        offset=0
        scenes={}
        for scene,x in raw['train'].items():
            tr=x['trajectory_ids']
            fps=x['frame_ids']
            p=x['pairs'].numpy()
            cat=['cross_trajectory' if tr[i]!=tr[j] else f"same_trajectory_k{abs(fps[i]-fps[j])}" for i,j in p]
            bins=cat+[f'synthetic_type{int(t)}' for t in x['type'][len(p):]]
            counts=Counter(int(n-offset) for n in ids[(ids>=offset)&(ids<offset+len(bins))])
            exposure=Counter()
            for i,n in counts.items():
                exposure[bins[i]]+=n
            offset+=len(bins)
            scenes[scene]=dict(exposure=dict(exposure),total=sum(counts.values()),unique_directed_pairs=len(counts),
                repeated_exposure=sum(counts.values())-len(counts),largest_repeat=max(counts.values()),
                exact_step_sequence_loss=False)
        methods={}
        for e in (r for r in entries if r['seed']==seed):
            m=e['kind']
            root=folder/m
            logs=[json.loads(l) for l in (root/'training.jsonl').read_text().splitlines()]
            assert logs[-1]['step']==5000
            for name in ('best','final'):
                path=SIX/e[f'{name}_path']
                assert sha(path)==e[f'{name}_sha256']
                k=torch.load(path,map_location='cpu',weights_only=True)
                assert k['schedule_sha256']==schedule_hash
            methods[m]=dict(best_step=e['best_step'],final_step=logs[-1]['step'],num_logs=len(logs),
                training_seconds=logs[-1]['seconds'],validation_selection_loss=e['validation_selection_loss'],
                checkpoint_best_sha256=e['best_sha256'],checkpoint_final_sha256=e['final_sha256'],
                all_pairs_enter_eq_loss=m=='C')
        output[str(seed)]=dict(scenes=scenes,methods=methods,schedule_sha256=schedule_hash)
    return output


def left_steps(T):
    return relative_left(T[:, :-1],T[:,1:])


def transport(model,z,steps):
    for j in range(steps.shape[1]):
        z=model.action(steps[:,j],z)
    return z


def matrix_check(index):
    out={}
    for scene in ('office_0','office_1'):
        x=index[scene,'train']
        n=normalizer(x)
        m=PoseRepresentation('C',**n).double()
        with torch.no_grad():
            m.gauge_upper.copy_(torch.linspace(-.16,.15,len(m.gauge_upper),dtype=torch.float64))
        seq=x['T'][window_pool(x,'train')[5][0][::7]]
        L=left_steps(seq)
        product=L[:,0]
        for j in range(1,L.shape[1]):
            product=L[:,j]@product
        direct=relative_left(seq[:,0],seq[:,-1])
        z=m(seq[:,0])
        a=transport(m,z,L)
        b=m.action(direct,z)
        M=m.motion_matrix(L[:,0])
        for j in range(1,L.shape[1]):
            M=m.motion_matrix(L[:,j])@M
        C=PoseRepresentation('A',**n).double()
        Aerr=(transport(C,C(seq[:,0]),L)-C(seq[:,-1])).abs().max()
        J=torch.autograd.functional.jacobian(lambda v:m(seq[0,0]@se3_exp(v)),torch.zeros(6,dtype=torch.float64))
        axes=torch.eye(6,dtype=torch.float64)*1e-6
        fd=((m(seq[0,0]@se3_exp(axes))-m(seq[0,0]@se3_exp(-axes)))/(2e-6)).T
        out[scene]=dict(transform_order_max=float((product-direct).abs().max()),
            action_composition_max=float((a-b).detach().abs().max()),
            matrix_composition_max=float((M-m.motion_matrix(direct)).detach().abs().max()),
            physical_orbit_max=float(Aerr.abs().max()),fd_abs=float((J-fd).detach().abs().max()))
    numerics=protocol()['evaluation']['smoke']
    assert all(all(v<=numerics['math_max_abs'] for k,v in d.items() if k!='fd_abs') and d['fd_abs']<=numerics['jacobian_fd_abs'] for d in out.values())
    return out


def whitening(z):
    centered=z-z.mean(0)
    covariance=centered.T@centered/(len(z)-1)
    eig,V=torch.linalg.eigh(covariance)
    eig=eig.clamp_min(0)
    P=eig/eig.sum().clamp_min(1e-20)
    maps={}
    for reg in WHITEN:
        r=reg*eig.mean().clamp_min(1e-20)
        maps[reg]=(V*(eig+r).rsqrt())@V.T
    return eig,float(torch.exp(-(P*P.clamp_min(1e-20).log()).sum())),maps


def rms(v):
    return float(v.square().mean().sqrt())


def macro(values,groups):
    return float(np.mean([rms(values[np.flatnonzero(groups==k)]) for k in sorted(set(groups))]))


def pose_metrics(m,T):
    decoded=m.reconstruct_pose(m(T))
    t=(decoded[:,:3,3]-T[:,:3,3]).norm(dim=-1)
    r=rotation_geodesic(decoded[:,:3,:3],T[:,:3,:3])*180/np.pi
    R=decoded[:,:3,:3]
    return dict(translation_rmse_m=rms(t),translation_mae_m=float(t.mean()),
                rotation_rmse_deg=rms(r),rotation_mae_deg=float(r.mean()),
                orthogonality_max=float((R.transpose(-1,-2)@R-torch.eye(3,device=R.device,dtype=R.dtype)).abs().max()),
                det_error_max=float((torch.linalg.det(R)-1).abs().max()))


@torch.no_grad()
def evaluate(m,train,val,windows,full=False):
    device=next(m.parameters()).device
    dtype=next(m.parameters()).dtype
    tr=train['T'].to(device=device,dtype=dtype)
    T=val['T'].to(device=device,dtype=dtype)
    z=m(tr)
    center=z.mean(0)
    eig,er,W=whitening(z.double())
    scale=rms((z-center).norm(dim=1))
    ph=physical_embedding(m.normalizer,tr)
    ph_scale=rms((ph-ph.mean(0)).norm(dim=1))
    if full:
        u,_,vh=torch.linalg.svd(ph.double().T@z.double())
        S=(u@vh).T.to(dtype)
    rows=[]
    for k,(indices,names) in windows.items():
        seq=T[indices]
        g=left_steps(seq)
        zi,zj=m(seq[:,0]),m(seq[:,-1])
        p=transport(m,zi,g)
        delta=(p-zj)
        d=dict(k=k,n=len(seq),raw_l2_rmse=macro(delta.norm(dim=1),names),
               normalized_rmse=macro(delta.norm(dim=1),names)/max(scale,1e-12),
               common_physical_norm_rmse=macro(delta.norm(dim=1),names)/ph_scale)
        for reg,mat in W.items():
            d[f'white_{reg:g}']=macro((delta.double()@mat).norm(dim=1),names)/4
        if full:
            left=relative_left(seq[:,0],seq[:,-1])
            direct=m.action(left,zi)
            aligned=m.normalizer.left(left)
            ref=(zi@S).reshape(-1,4,4)
            calibrated=((aligned[:,None]@ref[...,None]).squeeze(-1).flatten(1)@S.T)
            reverse=transport(m,zj,inverse(g.flip(1)))
            loop=transport(m,p,inverse(g.flip(1)))
            t=(seq[:,-1,:3,3]-seq[:,0,:3,3]).norm(dim=1)
            ang=rotation_geodesic(seq[:,0,:3,:3],seq[:,-1,:3,:3])*180/np.pi
            coupled=(t>.05)&(ang>5)
            near=(t<=.05)&(ang<=5)&(k>=5)
            d.update(calibrated_rmse=macro((calibrated-zj).norm(dim=1),names)/max(scale,1e-12),
                     inverse_rmse=macro((reverse-zi).norm(dim=1),names)/max(scale,1e-12),
                     composed_vs_direct_l2=rms((p-direct).norm(dim=1)),
                     analytical_retraced_loop_l2=rms((loop-zi).norm(dim=1)),
                     encoded_turnaround_loop_rmse=macro((reverse-zi).norm(dim=1),names)/max(scale,1e-12),
                     motion_translation_mean=float(t.mean()),motion_rotation_mean_deg=float(ang.mean()),
                     coupled_count=int(coupled.sum()),
                     coupled_normalized_rmse=rms(delta[coupled].norm(dim=1))/max(scale,1e-12) if coupled.any() else None,
                     natural_near_loop_count=int(near.sum()),
                     natural_near_loop_normalized_rmse=rms(delta[near].norm(dim=1))/max(scale,1e-12) if near.any() else None,
                     per_trajectory={name:dict(normalized_rmse=rms(delta[names==name].norm(dim=1))/max(scale,1e-12),
                         raw_l2_rmse=rms(delta[names==name].norm(dim=1))) for name in sorted(set(names))})
        rows.append(d)
    info=dict(train_centered_latent_rms=scale,train_trace_covariance=float(eig.sum()),train_effective_rank=er,
              train_spectrum=eig.tolist(),train_raw_condition=float(eig.max()/eig.min()) if eig.min()>0 else None,
              train_ridge_condition={str(reg):float((eig.max()+reg*eig.mean())/(eig.min()+reg*eig.mean())) for reg in WHITEN})
    ev,erv,_=whitening(m(T).double())
    info.update(val_trace_covariance=float(ev.sum()),val_effective_rank=erv,val_spectrum=ev.tolist())
    return dict(pose=pose_metrics(m,T),train_pose=pose_metrics(m,tr),latent=info,windows=rows)


def jacobian_audit(model,T):
    import copy
    m=copy.deepcopy(model).cpu().double().requires_grad_(False)
    axes=torch.eye(6,dtype=torch.float64)
    results=[]
    for t in T.cpu().double():
        J=torch.autograd.functional.jacobian(lambda x:m(t@se3_exp(x)),torch.zeros(6,dtype=torch.float64))
        s=torch.linalg.svdvals(J)
        fd=((m(t@se3_exp(axes*1e-6))-m(t@se3_exp(-axes*1e-6)))/(2e-6)).T
        results.append(dict(rank=int((s>s[0]*1e-7).sum()), min_singular=float(s[-1]),singular_values=s.tolist(),
                            condition=float(s[0]/s[-1]) if s[-1]>0 else None,fd=float((J-fd).abs().max())))
    return dict(min_rank=min(r['rank'] for r in results),fd_max=max(r['fd'] for r in results),rows=results)
