"""C3-R mathematical and gradient preflight. No updates or new checkpoints."""
import csv
import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SIX=ROOT/'6dof'
OUT=SIX/'results'/HERE.name
SOURCE=Path('/shares2/zhangqun/LiePoseGS')
C30=Path('/home/zhangqun/.codex/worktrees/step6c3-0/LiePoseGS')
PREV='step6C3_0_rotation_center_disentanglement_v1'
PREV_RESULTS=Path('6dof/results')/PREV
RAW=C30/'6dof/outputs/MS_SE3_DeepLie'/PREV
CPU=SOURCE/'6dof/outputs/MS_SE3_DeepLie/step6B_C2_office0_seed101_paired_v1'
GPU=SOURCE/'6dof/outputs/MS_SE3_DeepLie/step6B_C2_office0_seed101_gpu_reproduction_v1'
A6=SOURCE/'6dof/outputs/MS_SE3_DeepLie/step6A_relative_sequence_v1'
sys.path.insert(0,str(SOURCE/'6dof/results/step6C2_local_pullback_metric_audit_v1'))
spec=importlib.util.spec_from_file_location('c2_audit',SOURCE/'6dof/results/step6C2_local_pullback_metric_audit_v1/audit.py')
c2=importlib.util.module_from_spec(spec)
spec.loader.exec_module(c2)
from paired_stats import PairedBootstrap, confidence
from core import normalizer, window_pool, physical_embedding, physical_embedding as embed
from src.cameras.se3 import inverse,se3_exp,so3_exp,so3_log
from augmentation import orient_windows
historic=c2.historical.historic_run
LABELS=c2.LABELS


def sha(p):
    return c2.sha(p)


def read(p):
    return json.loads(p.read_text())


def write(name,value):
    with (OUT/name).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')


def rows(name,records):
    keys=list(dict.fromkeys(k for r in records for k in r))
    with (OUT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,keys,lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def table(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def inventory(root):
    res={}
    for parent in (root/'3dof',root/'6dof'):
        for folder,dirs,files in os.walk(parent):
            dirs[:]=[d for d in dirs if d not in ('.git','__pycache__')]
            for file in files:
                if file.endswith('.pyc'): continue
                p=Path(folder)/file
                s=p.lstat()
                res[str(p.relative_to(root))]=(s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino)
    return res


def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()


def validate():
    prior=read(C30/PREV_RESULTS/'delivery_verification.json')['archived_assets']
    checked={}
    for p,h in prior.items():
        assert sha(C30/p)==sha(ROOT/p)==h,p
        checked[str(C30/p)]=h
    for p,h in read(C30/PREV_RESULTS/'asset_hash_audit.json')['sha256'].items():
        assert sha(SOURCE/p)==h,p
        checked[str(SOURCE/p)]=h
    decision=read(C30/PREV_RESULTS/'decision.json')
    for p,h in decision['raw_files'].items():
        assert sha(RAW/p)==h,p
        checked[str(RAW/p)]=h
    history=read(CPU/'historical_input_manifest.json')['sha256']
    for p in (SOURCE/'6dof/scripts/step6A_relative_sequence_v1/run.py',
              SOURCE/'6dof/scripts/step6A_relative_sequence_v1/core.py',
              SOURCE/'6dof/src/se3_deeplie_v1/losses.py',SOURCE/'6dof/src/se3_deeplie_v1/representation.py',
              SOURCE/'6dof/src/cameras/se3.py',A6/'protocol.json',A6/'formal/office_0/seed101/sample_schedule.npz',
              A6/'formal/office_0/seed101/C1/step0000.pt'):
        h=history[str(p.relative_to(SOURCE))]
        assert sha(p)==h,p
        checked[str(p)]=h
    paths=read(CPU/'checkpoint_manifest.json')['checkpoints']
    for r in (paths[-1],read(GPU/'checkpoint_manifest.json')['checkpoints'][-1]):
        p=SOURCE/r['path']; assert sha(p)==r['sha256']; checked[str(p)]=r['sha256']
    for p in ('augmentation_schedule.csv','training_log.csv'):
        path=CPU/p
        expected=(read(CPU/'augmentation_exposure.json')['schedule_sha256'] if p.startswith('augmentation') else
          read(SOURCE/'6dof/results/step6B_C2_office0_seed101_paired_v1/delivery_verification.json')['archived_sha256'][f'6dof/results/step6B_C2_office0_seed101_paired_v1/{p}'])
        assert sha(path)==expected
        checked[str(path)]=expected
    imported=Path(historic.losses.__code__.co_filename)
    assert imported==SOURCE/'6dof/scripts/step6A_relative_sequence_v1/run.py'
    assert Path(historic.representation_loss.__code__.co_filename)==SOURCE/'6dof/src/se3_deeplie_v1/losses.py'
    # The CPU and GPU C2 entrypoints explicitly use historic_run.losses with C1.
    for name in ('step6B_C2_office0_seed101_paired_v1/train.py','step6B_C2_office0_seed101_gpu_reproduction_v1/replay_gpu.py'):
        rel='6dof/scripts/'+name
        assert "historic_run.losses(model,'C1',batch,extra,params)" in (SOURCE/rel).read_text()
        assert sha(SOURCE/rel)==sha(ROOT/rel)
        checked[str(SOURCE/rel)]=sha(ROOT/rel)
    write('asset_hash_audit.json',dict(sha256=checked,historical_loss_source=str(imported),all_match=True))
    return checked


def action_audit():
    error={}
    totals=0
    grouped={}
    # Verify the actual saved matrices and targets, not only reported aggregates.
    with gzip.open(RAW/'perturbation_instances.csv.gz','rt',newline='') as f:
        for row in csv.DictReader(f):
            if row['mode'] not in ('B','D'):
                continue
            key=(row['base_pose_id'],row['axis'],row['motion_id'])
            values=[np.asarray(json.loads(row[x])) for x in ('target_pose','g_left','h_right')]
            if row['mode']=='B':
                grouped[key]=values
            else:
                old=grouped.pop(key)
                for name,a,b in zip(('target_pose','g_left','h_right'),old,values):
                    error[name]=max(error.get(name,0.),float(np.max(np.abs(a-b))))
                totals+=1
    assert not grouped and totals==45*3*420 and max(error.values())<1e-8
    output=[]
    comparisons={}
    with np.load(RAW/'latent_responses.npz',allow_pickle=False) as z:
        for m in LABELS:
            get=lambda mode,k:z[f'{m}__{mode}__{k}']
            diffs={k:float(np.max(np.abs(get('B',k)-get('D',k)))) for k in
                ('left_ratio','right_ratio','left_residual','right_residual','actual_displacement')}
            assert max(diffs.values())<1e-10
            native=dict(B=float(np.max(np.abs(get('B','residual')-get('B','left_residual')))),
                        D=float(np.max(np.abs(get('D','residual')-get('D','right_residual')))))
            assert max(native.values())==0
            comparisons[m]=dict(same_side_max_abs=diffs,native_side_residual_error=native)
            for j,a in enumerate('xyz'):
                for side in ('left','right'):
                    output.append(dict(model=m,axis=a,side=side,B_raw=float(get('B',side+'_residual')[:,j].mean()),
                        D_raw=float(get('D',side+'_residual')[:,j].mean()),B_ratio=float(get('B',side+'_ratio')[:,j].mean()),
                        D_ratio=float(get('D',side+'_ratio')[:,j].mean())))
    write('corrected_action_side_audit.json',dict(geometry_pairs=totals,geometry_max_abs=error,
        per_model=comparisons,comparison=output,history_training_side='left only',
        rationale='B/D are same target and same operators. Native comparison is left-versus-right learned equivariance, no physical change.'))
    return output


def reanalysis():
    rs=table(C30/PREV_RESULTS/'paired_bootstrap_ci.csv')
    sensitivity=table(C30/PREV_RESULTS/'directional_group_comparison.csv')
    # Compute an exact mean-of-ratios decomposition including a residual-motion
    # dependence factor: E[r/d]=(E[r]/E[d])*K, rather than assuming ratio of means.
    details=[]; factors=[]
    with np.load(RAW/'latent_responses.npz',allow_pickle=False) as z:
        geom=table(C30/PREV_RESULTS/'base_pose_manifest.csv')
        tags=np.asarray([x['trajectory'] for x in geom])
        for tid in ('all',*sorted(set(tags))):
            sel=np.ones(len(tags),bool) if tid=='all' else tags==tid
            for j,axis in enumerate('xyz'):
                v={}
                for label in LABELS:
                    arr=lambda name:z[f'{label}__B__{name}'][sel,j]
                    r=float(arr('left_residual').mean()); d=float(arr('actual_displacement').mean()); q=float(arr('left_ratio').mean())
                    v[label]=(r,d,q)
                    for rr in rs:
                        if (rr['model'],rr['trajectory'],rr['mode'],rr['axis'],rr['metric'])==(label,tid,'B',axis,'ratio'):
                            details.append(dict(rr,raw_residual=r,latent_displacement=d,ratio=q,side='left',
                                                **{f'sensitivity_{k}':x[k] for x in sensitivity for k in ('point','low','high')
                                                   if (x['model'],x['trajectory'],x['mode'],x['axis'])==(label,tid,'B',axis)}))
                    if label==LABELS[0]: continue
                    r0,d0,q0=v[LABELS[0]]
                    ratio=r/r0; inv=d0/d; dependence=(q*d/r)/(q0*d0/r0)
                    assert abs(ratio*inv*dependence-q/q0)<1e-12
                    factors.append(dict(model=label,trajectory=tid,axis=axis,residual_factor=ratio,inverse_displacement_factor=inv,
                        dependence_factor=dependence,ratio_factor=q/q0,log_residual=float(np.log(ratio)),log_inverse_displacement=float(np.log(inv)),
                        log_dependence=float(np.log(dependence))))
    rows('rotation_axis_reanalysis.csv',details)
    rows('rotation_axis_decomposition.csv',factors)
    return factors


def availability(checked):
    meta=read(SOURCE/'6dof/outputs/se3_deeplie_pretrain_v1/data_sampling_manifest.json')
    frozen=SOURCE/'6dof/outputs/se3_deeplie_pretrain_v1/frozen_data.pt'
    expected=read(frozen.parent/'protocol_freeze.json')['data_sha256']
    assert sha(frozen)==expected
    raw=torch.load(frozen,map_location='cpu',weights_only=True)
    assert set(raw)=={'train','val','bounds','normalization','training_only'}
    inventory={}; output=[]
    history=read(A6/'training_summary.json')['runs']
    for scene in ('office_0','office_1'):
        inventory[scene]={}
        for split in ('train','val'):
            group=raw[split][scene]
            expected=meta['split_lists'][scene][split]
            assert group['frame_ids']==expected['frame_ids']
            inventory[scene][split]=dict(poses=len(group['poses']),trajectories=sorted(set(group['trajectory_ids'])),
                                         source=meta['sources'][scene]['path'])
        for seed in (101,202,303):
            record=history.get(f'{scene}/{seed}/C1')
            c1=A6/record['path']/'step5000.pt' if record else None
            exists=c1 is not None and c1.is_file()
            if exists:
                digest=record['checkpoint_hashes']['5000']
                assert sha(c1)==digest
                checked[str(c1)]=digest
            c2_paths=[str(folder/'checkpoints/step5000.pt') for folder in (CPU,GPU)] if (scene,seed)==('office_0',101) else []
            assert all(Path(p).is_file() for p in c2_paths)
            output.append(dict(scene=scene,seed=seed,C1_status='verified' if exists else ('record_only' if record else 'unavailable'),
                C1_path=str(c1) if c1 else '',C2_status='verified_CPU_GPU_same_seed' if c2_paths else 'no_trained_chart_augmented_baseline',
                C2_paths='|'.join(c2_paths),train_poses=inventory[scene]['train']['poses'],val_poses=inventory[scene]['val']['poses']))
    rows('checkpoint_availability.csv',output)
    write('data_availability_audit.json',dict(pose_bundle_verified=True,scenes=inventory,
           scope='Pose-only train/val inventory; office_1 not evaluated. Existing office_1 graph blocker unchanged.',
           paired_seed_scene_cells=1,required_cells=6,available_C1=6,available_C2=1))
    return output


def rotation_aux(model,T,theta,axis,w_metric):
    Q=so3_exp(theta[:,None]*axis)
    t=T[:,:3,3]
    g=torch.eye(4,dtype=T.dtype).repeat(len(T),1,1)
    g[:,:3,:3]=Q
    g[:,:3,3]=t-(Q@t[...,None]).squeeze(-1)
    target=g@T
    z,zr=model(T),model(target)
    eq=(model.action(g,z)-zr).square().sum(-1).mean()
    dl=(zr-z).square().sum(-1)
    dp=(embed(model.normalizer,target)-embed(model.normalizer,T)).square().sum(-1)
    met=torch.nn.functional.smooth_l1_loss(dl,dp)
    return eq,met,eq+w_metric*met


def flat_grad(loss,params):
    g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return [v.detach().double() if v is not None else torch.zeros_like(p,dtype=torch.double) for v,p in zip(g,params)]


def grad_metrics(base,aux,indices,lam):
    a=torch.cat([base[i].flatten() for i in indices]); b=torch.cat([aux[i].flatten() for i in indices])
    x,y=float(a.norm()),float(b.norm())
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    cosine=float(torch.dot(a,b)/(x*y)) if x>0 and y>0 else None
    return dict(base_grad_norm=x,aux_grad_norm=y,weighted_aux_grad_norm=lam*y,
        weighted_to_base=lam*y/x if x>0 else None,cosine=cosine,conflict=cosine is not None and cosine<0,
        finite=True)


def calibration(cfg):
    train,val=c2.historical.usable_data(read(CPU/'protocol_lock.json'))
    params=read(A6/'protocol.json')['training']
    assert params==read(CPU/'asset_hash_audit.json')['training_from_historical_protocol']
    assert cfg['batch_steps'][0]==1 and params['loss_weights']['metric']==.1
    base=A6/'formal/office_0/seed101'
    with np.load(base/'sample_schedule.npz',allow_pickle=False) as store:
        ids={k:store[k] for k in store.files}
    q=np.array([[int(v) for v in r.values()] for r in table(CPU/'augmentation_schedule.csv')])
    assert q.shape==(5000,97) and np.array_equal(q[:,0],np.arange(1,5001))
    q=q[:,1:]
    pool=window_pool(train,'train')
    tensor=historic.pack(pool,train['T'].float())
    H=c2.historical.prior.chart_transforms(normalizer(train)['center']).float()
    angles=np.array([float(r['angle_rad']) for r in table(C30/PREV_RESULTS/'perturbation_manifest.csv')
                     if (r['mode'],r['axis'])==('A','x')])
    assert len(angles)==420 and (angles>0).all()
    rng=np.random.default_rng(cfg['seed'])
    batches=[]
    manifest=[]
    geom=[]
    for step in cfg['batch_steps']:
        k=step-1
        batch=orient_windows(tensor[1][ids['adjacent_ids'][k]],H,q[k])
        extra={v:orient_windows(tensor[v][ids[f'long_k{v}_ids'][k]],H,q[k,48+i*16:64+i*16])
               for i,v in enumerate((2,3,5))}
        b=rng.choice(len(train['T']),48,replace=False)
        axes=rng.normal(size=(48,3))
        axes/=np.linalg.norm(axes,axis=1,keepdims=True)
        idx=rng.integers(len(angles),size=48)
        theta=angles[idx]
        ind=np.tile(b,2)
        axes=np.concatenate((axes,-axes))
        theta=np.tile(theta,2)
        T=train['T'][ind]
        aa=torch.tensor(axes,dtype=torch.double)
        th=torch.tensor(theta,dtype=torch.double)
        Q=so3_exp(aa*th[:,None]); t=T[:,:3,3]
        g=torch.eye(4,dtype=torch.double).repeat(len(T),1,1)
        g[:,:3,:3]=Q; g[:,:3,3]=t-(Q@t[...,None]).squeeze(-1)
        xi=torch.cat((torch.linalg.cross(t,aa),aa),dim=1)*th[:,None]
        target=g@T
        checks=dict(step=step,fixed_center=float((target[:,:3,3]-t).abs().max()),
                     angle_error=float((so3_log(Q).norm(dim=1)-th).abs().max()),
                     exp_error=float((se3_exp(xi)-g).abs().max()),
                     inverse_antithetic=float((g[:48]@g[48:]-torch.eye(4,dtype=torch.double)).abs().max()))
        assert max(v for n,v in checks.items() if n!='step')<1e-10
        geom.append(checks)
        for i in range(96):
            manifest.append(dict(batch_step=step,frame_id=int(train['id'][ind[i]]),motion_id=int(idx[i%48]),
               theta=float(theta[i]),ax=float(axes[i,0]),ay=float(axes[i,1]),az=float(axes[i,2]),antithetic_index=(i+48)%96))
        batches.append((step,batch,extra,T.float(),th.float(),aa.float()))
    rows('rotation_aux_sampling_manifest.csv',manifest)
    coverage=np.array([[r['ax'],r['ay'],r['az']] for r in manifest])
    write('rotation_aux_geometry.json',dict(geometry=geom,axis_mean=coverage.mean(0).tolist(),
        axis_second_moment=(coverage**2).mean(0).tolist(),mean_angle=float(np.mean([r['theta'] for r in manifest])),
        sampler='uniform unit vectors, paired +/-',train_only=True))
    models={'C1-init':base/'C1/step0000.pt','C2-GPU-final':GPU/'checkpoints/step5000.pt','C2-CPU-final':CPU/'checkpoints/step5000.pt'}
    out=[]; digests={}; initial_record={}
    for tag,p in models.items():
        model,ck=c2.model_from(p,train)
        model.eval()
        # Eval leaves MLP behavior unchanged; all parameters must permit autograd.
        model.requires_grad_(True)
        before=historic.digest_state(model.state_dict())
        names,plist=zip(*model.named_parameters())
        scopes={k:[j for j,n in enumerate(names) if n.startswith(prefix)] for k,prefix in
                (('encoder','encoder'),('decoder','decoder'),('gauge','gauge'))}
        scopes['all']=list(range(len(names)))
        scopes['encoder_gauge']=scopes['encoder']+scopes['gauge']
        for step,batch,extra,T,theta,axis in batches:
            loss,parts,eq0,eq1=historic.losses(model,'C1',batch,extra,params)
            eq_hist=(eq0+eq1)*.5
            expected=parts['reconstruction']+.1*parts['metric']+.1*parts['variance_floor']+eq_hist
            assert torch.allclose(loss,expected,rtol=1e-7,atol=1e-8)
            if tag=='C1-init' and step==1:
                archived=table(CPU/'training_log.csv')[0]
                fields={'loss':loss,'reconstruction':parts['reconstruction'],'metric':parts['metric'],
                    'variance_floor':parts['variance_floor'],'base_eq':eq0,'extra_eq':eq1}
                initial_record={key:dict(computed=float(value.detach()),archived=float(archived[key]),
                    abs_delta=abs(float(value.detach())-float(archived[key]))) for key,value in fields.items()}
                assert max(v['abs_delta'] for v in initial_record.values())<5e-6
            eq,metric,aux=rotation_aux(model,T,theta,axis,params['loss_weights']['metric'])
            base_grad=flat_grad(loss,plist)
            hist_eq_grad=flat_grad(eq_hist,plist)
            for term,value in (('rot_eq',eq),('rot_metric',metric),('rot_aux',aux)):
                g=flat_grad(value,plist)
                for scope,indices in scopes.items():
                    assert indices
                    for lam in cfg['lambda_rot']:
                        info=grad_metrics(base_grad,g,indices,lam)
                        h=grad_metrics(hist_eq_grad,g,indices,lam)
                        out.append(dict(model=tag,batch_step=step,term=term,scope=scope,lambda_rot=lam,
                            base_loss=float(loss.detach()),base_eq_loss=float(eq_hist.detach()),aux_loss=float(value.detach()),
                            **info,cosine_with_original_eq=h['cosine'],
                            ratio_to_original_eq_gradient=h['weighted_to_base']))
        after=historic.digest_state(model.state_dict())
        assert before==after
        assert all(p.grad is None for p in model.parameters())
        digests[tag]=dict(path=str(p),before=before,after=after,identical=True)
        print(tag,'calibrated',flush=True)
    rows('gradient_calibration.csv',out)
    stats=[]
    for model in models:
        for scope in ('all','encoder','decoder','gauge','encoder_gauge'):
            for lam in cfg['lambda_rot']:
                rec=[r for r in out if (r['model'],r['scope'],r['lambda_rot'],r['term'])==(model,scope,lam,'rot_aux')]
                ratio=[r['weighted_to_base'] for r in rec if r['weighted_to_base'] is not None]
                cos=[r['cosine'] for r in rec if r['cosine'] is not None]
                eqcos=[r['cosine_with_original_eq'] for r in rec if r['cosine_with_original_eq'] is not None]
                stats.append(dict(model=model,scope=scope,lambda_rot=lam,batches=len(rec),
                    median_ratio=float(np.median(ratio)),p95_ratio=float(np.quantile(ratio,.95)),
                    mean_cosine=float(np.mean(cos)) if cos else None,conflict_batches=sum(x<0 for x in cos),
                    eq_mean_cosine=float(np.mean(eqcos)) if eqcos else None,eq_conflict_batches=sum(x<0 for x in eqcos)))
    qualified=[lam for lam in cfg['lambda_rot'] if all(r['median_ratio']<=.25 and r['p95_ratio']<=1 for r in stats
                 if r['scope'] in ('all','encoder_gauge') and r['lambda_rot']==lam)]
    write('gradient_calibration.json',dict(initial_historical_loss_reproduction=initial_record,
        exact_loss_function=str(Path(historic.losses.__code__.co_filename)),metric_weight=.1,
        aux_eq_reduction='mean of squared L2 (sum over 16)',historical_eq_reduction='mean over samples and 16 coordinates',
        summaries=stats,qualified_lambdas=qualified,parameter_digests=digests,updates=0,observations=len(out)))
    return qualified,stats


def main():
    start=time.perf_counter()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    cfg=read(OUT/'protocol_lock.json')
    assert sha(OUT/'protocol_lock.json')==(OUT/'protocol.sha256').read_text().strip()==sha(SIX/'configs'/HERE.name/'protocol_lock.json')
    assert git(ROOT,'rev-parse','HEAD')==cfg['baseline']
    histories={str(p):dict(head=git(p,'rev-parse','HEAD'),status=git(p,'status','--porcelain=v1'),metadata=inventory(p))
               for p in (SOURCE,C30)}
    checked=validate()
    action=action_audit()
    decomposition=reanalysis()
    inv=availability(checked)
    print('B/D geometry and asset inventory verified',flush=True)
    qualified,stats=calibration(cfg)
    assert all(sha(Path(p))==h for p,h in checked.items())
    for name,v in histories.items():
        p=Path(name)
        assert inventory(p)==v['metadata'] and git(p,'rev-parse','HEAD')==v['head'] and git(p,'status','--porcelain=v1')==v['status']
    write('protection_verification.json',dict(historical_sha256_verified=len(checked),sha256=checked,
        original_file_counts={k:len(v['metadata']) for k,v in histories.items()},original_heads={k:v['head'] for k,v in histories.items()},
        parameter_digests_unchanged=True,optimizer_updates=0,test_opened=False,history_unchanged=True))
    write('decision.json',dict(outcome='B',rotation_aux_smoke_candidates=qualified,
         paired_baseline_cells=1,needed_paired_cells=6,formal_training_recommended=False,
         next_step='complete matched C2 baselines before formal C3 comparison',
         seconds=time.perf_counter()-start,device='CPU',torch=torch.__version__,gpu_used=False,updates=0,test_opened=False))
    print('Preflight done. Smoke-weight candidates:',qualified,flush=True)


if __name__=='__main__':
    main()
