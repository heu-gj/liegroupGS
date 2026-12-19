"""Read-only reproduction and latent scale auditing of three frozen office_0 models."""
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
ROOT = SIX.parent
GPU_NAME = 'step6B_C2_office0_seed101_gpu_reproduction_v1'
sys.path.insert(0,str(SIX/'scripts'/GPU_NAME))
from gpu_common import BASE, CPU, OUT as GPU, historical as historical, verify_inputs
from shared import evaluate, model_from, normalizer, read, sha, window_pool, historic_run
from core import macro, rms, transport, left_steps, whitening
from src.cameras.se3 import inverse, rotation_geodesic

LABELS=('C1-GPU','C2-CPU','C2-GPU')
KINDS=('translation_dominant','rotation_dominant','coupled','both_small')


def write(name,obj):
    with (HERE/name).open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def table(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('x',newline='') as f:
        w=csv.DictWriter(f,keys,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def read_table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def inventory():
    excluded=(HERE.name,'__pycache__','.git')
    records={}
    for top in (ROOT/'3dof',SIX):
        for folder,dirs,files in os.walk(top):
            dirs[:]=[d for d in dirs if d not in excluded]
            for f in files:
                p=Path(folder)/f
                if p.suffix!='.pyc':
                    s=p.lstat()
                    records[str(p.relative_to(ROOT))]=(s.st_size,s.st_mtime_ns,s.st_mode,s.st_ino)
    return records


def asset_inputs(cfg):
    files,_=verify_inputs(read(GPU/'protocol_lock.json'))
    receipt=read(SIX/'results'/GPU_NAME/'delivery_verification.json')
    for path,expected in receipt['archive_sha256'].items():
        p=ROOT/path
        if p.suffix in ('.json','.csv','.py'):
            files[path]=expected
            local=GPU/p.name
            if 'results/' in path and local.is_file() and p.name!='gpu_environment.json':
                files[str(local.relative_to(ROOT))]=expected
    c1_manifest=read(BASE/'C1/summary.json')['checkpoint_hashes']
    paths={LABELS[0]:{int(k):(BASE/'C1'/f'step{int(k):04d}.pt',h) for k,h in c1_manifest.items()}}
    for label,folder in zip(LABELS[1:],(CPU,GPU)):
        paths[label]={e['step']:(ROOT/e['path'],e['sha256']) for e in read(folder/'checkpoint_manifest.json')['checkpoints']}
    for label,key in zip(LABELS,('c1_final','c2_cpu_final','c2_gpu_final')):
        assert paths[label][5000][1]==cfg['historical_assets'][key]
        for p,h in paths[label].values():
            files[str(p.relative_to(ROOT))]=h
    assert files[str((BASE/'sample_schedule.npz').relative_to(ROOT))]==cfg['historical_assets']['training_schedule']
    for p in (BASE/'C1/summary.json',GPU/'checkpoint_manifest.json',GPU/'protocol_lock.json',CPU/'checkpoint_manifest.json',
              SIX/'scripts/step6A_relative_sequence_v1/core.py',SIX/'scripts'/GPU_NAME/'compare.py'):
        rel=str(p.relative_to(ROOT))
        files.setdefault(rel,sha(p))
    for path,h in files.items():
        assert sha(ROOT/path)==h,path
    write('asset_hash_audit.json',dict(sha256=files,total=len(files),
        checkpoints_by_model={label:{k:str(p.relative_to(ROOT)) for k,(p,_) in group.items()} for label,group in paths.items()},
        office_1_evaluated=False,test_opened=False))
    return files,paths


def check_history(final,cfg):
    """Verify Step6A results, both histories as replayed in GPU, and CPU-pair primary tables."""
    tol=cfg['historical_absolute_tolerance']
    history=read_table(GPU/'multistep_equivariance.csv')
    cpu_pair=read_table(CPU/'c1_vs_c2_equivariance.csv')
    hist_pose={r['metric']:r for r in read_table(GPU/'c1_c2_cpu_gpu_comparison.csv')}
    historic_cpu_latents=read(CPU/'jacobian_audit.json')
    historic_gpu_latents=read(GPU/'jacobian_audit.json')
    summary=read(BASE/'C1/summary.json')['final']
    cpu_curve=read(CPU/'validation_curve.json')[-1]
    gpu_curve=read(GPU/'validation_curve.json')[-1]
    checked=[]
    def eq(value,reference,source,field,label):
        delta=abs(float(value)-float(reference))
        if not math.isfinite(delta) or delta>=tol:
            raise ValueError(f'{source} {label} {field}: computed {value}, archived {reference}, delta {delta}')
        checked.append(dict(source=source,model=label,field=field,computed=value,archived=float(reference),
                            absolute_delta=delta))
    for label,archive in zip(LABELS,(summary,cpu_curve,gpu_curve)):
        a=final[label]
        for source,reference in [('historical_curve',archive),('GPU_replay',historic_gpu_latents[label])]:
            for k in ('train_centered_latent_rms','train_trace_covariance','train_effective_rank'):
                eq(a['latent'][k],reference['latent'][k],source,k,label)
        for k in ('translation_rmse_m','rotation_rmse_deg'):
            eq(a['pose'][k],archive['pose'][k],'historical_curve',k,label)
            eq(a['pose'][k],hist_pose[k][label],'GPU_replay',k,label)
        if label!='C2-GPU':
            for k in ('train_centered_latent_rms','train_trace_covariance'):
                eq(a['latent'][k],historic_cpu_latents[label.split('-')[0]]['latent'][k],'paired_CPU',k,label)
        w={r['k']:r for r in a['windows']}
        for r in archive['windows']:
            for k in ('raw_l2_rmse','normalized_rmse'):
                eq(w[r['k']][k],r[k],'historical_curve',f'k{r["k"]}_{k}',label)
        for ref,source,tag in ((history,'GPU_replay',label),(cpu_pair,'paired_CPU',label.split('-')[0])):
            if source=='paired_CPU' and label=='C2-GPU':
                continue
            for r in ref:
                if r['method']!=tag:
                    continue
                actual=w[int(r['k'])]
                if r['trajectory']!='all':
                    actual=actual['per_trajectory'][r['trajectory']]
                for k in ('raw_l2_rmse','normalized_rmse'):
                    eq(actual[k],r[k],source,f'k{r["k"]}_{r["trajectory"]}_{k}',label)
    table('metric_reproduction.csv',checked)
    return dict(values_checked=len(checked),maximum_absolute_difference=max(r['absolute_delta'] for r in checked),
                historical_absolute_tolerance=tol)


def latent_stats(z,label,split):
    n=len(z)
    z=z.double()
    Y=z-z.mean(0)
    spectrum,rank,_=whitening(z)
    s=torch.linalg.svdvals(Y)
    valid=s>s[0]*1e-7
    tr=float(spectrum.sum())
    centered=rms(Y.norm(dim=1))
    assert abs(centered**2-tr*(n-1)/n)<1e-12
    return dict(model=label,split=split,n=n,latent_mean=json.dumps(z.mean(0).tolist()),
                centered_latent_rms=centered,per_dim_sample_std=json.dumps(z.std(0,unbiased=True).tolist()),
                covariance_trace=tr,covariance_eigenvalues_ascending=json.dumps(spectrum.tolist()),
                effective_rank=rank,pc1_fraction=float(spectrum[-1]/tr),pc1_pc2_fraction=float(spectrum[-2:].sum()/tr),
                min_effective_singular_value=float(s[valid].min()),centered_sample_numerical_rank=int(valid.sum()))


def motion_type(t,angle,cfg):
    b=cfg['motion_boundaries']
    t_active=t>b['translation_threshold_m']
    r_active=angle>b['rotation_threshold_deg']
    return np.select([t_active&r_active,t_active,r_active],['coupled','translation_dominant','rotation_dominant'],
                     default='both_small')


def trace_windows(model,val,windows,cfg):
    T=val['T'].float()
    result={}
    for k,(ix,tags) in windows.items():
        seq=T[ix]
        a,b=model(seq[:,0]),model(seq[:,-1])
        p=transport(model,a,left_steps(seq))
        t=(seq[:,-1,:3,3]-seq[:,0,:3,3]).norm(dim=1).numpy()
        rot=(rotation_geodesic(seq[:,0,:3,:3],seq[:,-1,:3,:3])*180/np.pi).numpy()
        result[k]=dict(tags=tags,first=val['id'][ix[:,0]],last=val['id'][ix[:,-1]],t=t,rot=rot,
                       types=motion_type(t,rot,cfg),raw=(p-b).norm(dim=1).numpy(),
                       displacement=(b-a).norm(dim=1).numpy(),action_displacement=(p-a).norm(dim=1).numpy())
    return result


def summary_rows(traces,final,cfg):
    floor=cfg['displacement']['near_zero_floor_latent_l2']
    ref=final[LABELS[0]]['latent']['train_centered_latent_rms']
    errs,common,by_type,signal,raw,ratios=[],[],[],[],[],[]
    for k in cfg['horizons']:
        base=traces[LABELS[0]][k]
        tags=base['tags']
        all_valid=np.logical_and.reduce([traces[label][k]['displacement']>floor for label in LABELS])
        trajectory_pool=[('all',np.ones(len(tags),dtype=bool)),*((tid,tags==tid) for tid in sorted(set(tags)))]
        for tid,track in trajectory_pool:
            for typ in ('all',*KINDS):
                mask=track if typ=='all' else track&(base['types']==typ)
                key=dict(k=k,trajectory=tid,motion_type=typ,n=int(mask.sum()))
                cohort={}
                for label in LABELS:
                    a=traces[label][k]
                    own=final[label]['latent']['train_centered_latent_rms']
                    d=a['raw'][mask]
                    # Within each non-empty bucket, retain the trajectory-macro convention.
                    raw_macro=macro(torch.from_numpy(d),tags[mask]) if len(d) else None
                    row=dict(model=label,**key,raw_l2_rmse=raw_macro,model_centered_latent_rms=own,
                             normalized_rmse=raw_macro/max(own,1e-12) if len(d) else None)
                    c=dict(row,common_centered_latent_rms=ref,common_scale_rmse=raw_macro/ref if len(d) else None)
                    cohort[label]=c
                    common.append(c)
                    if typ=='all':
                        errs.append(row)
                    else:
                        by_type.append(dict(c,translation_mean_m=float(a['t'][mask].mean()) if len(d) else None,
                                            translation_max_m=float(a['t'][mask].max()) if len(d) else None,
                                            rotation_mean_deg=float(a['rot'][mask].mean()) if len(d) else None,
                                            rotation_max_deg=float(a['rot'][mask].max()) if len(d) else None))
                    local_valid=a['displacement']>floor
                    for scope,valid in (('model_local',local_valid),('shared_valid_windows',all_valid)):
                        sel=mask&valid
                        count=int(sel.sum())
                        bl=dict(model=label,**key,valid_scope=scope,valid_n=count,excluded_n=int(mask.sum())-count,
                                model_near_zero_n=int((mask&~local_valid).sum()))
                        if count:
                            obs=a['displacement'][sel]
                            err=a['raw'][sel]
                            rr=err/obs
                            rrms=float(np.sqrt(np.mean(err**2)))
                            drms=float(np.sqrt(np.mean(obs**2)))
                            bl.update(residual_rms=rrms,latent_displacement_rms=drms,
                                      action_displacement_rms=float(np.sqrt(np.mean(a['action_displacement'][sel]**2))),
                                      residual_displacement_ratio=rrms/drms,
                                      per_window_ratio_median=float(np.median(rr)),per_window_ratio_p95=float(np.quantile(rr,.95)))
                        signal.append(bl)
                if typ=='all' and mask.any():
                    r=cohort[LABELS[0]]
                    for label in LABELS[1:]:
                        c=cohort[label]
                        raw_ratio=c['raw_l2_rmse']/r['raw_l2_rmse']
                        denom=r['model_centered_latent_rms']/c['model_centered_latent_rms']
                        normalized_ratio=c['normalized_rmse']/r['normalized_rmse']
                        assert abs(raw_ratio*denom-normalized_ratio)<1e-14
                        ratios.append(dict(model=label,**key,raw_ratio=raw_ratio,inverse_rms_ratio=denom,
                                           normalized_ratio=normalized_ratio,log_raw=math.log(raw_ratio),
                                           log_inverse_rms=math.log(denom),log_normalized=math.log(normalized_ratio)))
        for label in LABELS:
            a=traces[label][k]
            own=final[label]['latent']['train_centered_latent_rms']
            for i,tid in enumerate(tags):
                raw.append(dict(model=label,k=k,trajectory=tid,frame_i=int(a['first'][i]),frame_j=int(a['last'][i]),
                      motion_type=a['types'][i],translation_m=float(a['t'][i]),rotation_deg=float(a['rot'][i]),
                      raw_l2=float(a['raw'][i]),normalized_l2=float(a['raw'][i])/own,
                      common_scale_l2=float(a['raw'][i])/ref,displacement_l2=float(a['displacement'][i]),
                      action_displacement_l2=float(a['action_displacement'][i]),near_zero=bool(a['displacement'][i]<=floor)))
    return errs,common,signal,by_type,raw,ratios


def group_audit(models,val,windows):
    T=val['T']
    eye=torch.eye(16,dtype=T.dtype)
    result={}
    for label,m in models.items():
        m.double()
        S=m.gauge()
        groups={}
        for k,(ix,tags) in windows.items():
            seq=T[ix]
            motions=left_steps(seq)
            g=seq[:,-1]@inverse(seq[:,0])
            direct=m.motion_matrix(g)
            operators=m.motion_matrix(motions)
            composed=eye.expand(len(ix),16,16)
            for A in operators.unbind(dim=1):
                composed=A@composed
            inv=m.motion_matrix(inverse(g))
            z0,z1=m(seq[:,0]),m(seq[:,-1])
            prediction=transport(m,z0,motions)
            retraced=transport(m,prediction,inverse(motions.flip(1)))
            reversed_z=transport(m,z1,inverse(motions.flip(1)))
            eig=torch.linalg.eigvals(direct)
            sv=torch.linalg.svdvals(direct)
            # Identity under uniform global rescaling of a linear action.
            alpha=.5
            residual=prediction-z1
            scaled=transport(m,alpha*z0,motions)-alpha*z1
            gauge_canonical=S.T@direct@S
            max_abs=lambda x:float(x.abs().max())
            groups[str(k)]=dict(n=len(ix),eigenvalue_modulus_min=float(eig.abs().min()),
                 eigenvalue_modulus_max=float(eig.abs().max()),singular_value_min=float(sv.min()),
                 singular_value_max=float(sv.max()),spectral_condition_max=float((sv[:,0]/sv[:,-1]).max()),
                 determinant_error_max=max_abs(torch.linalg.det(direct)-1),
                 operator_orthogonality_error=max_abs(direct.transpose(-2,-1)@direct-eye),
                 composition_matrix_max=max_abs(composed-direct),
                 inverse_matrix_error_max=max_abs(inv@direct-eye),
                 inverse_retrace_latent_rms=rms((retraced-z0).norm(dim=1)),
                 inverse_from_encoded_target_rms=rms((reversed_z-z0).norm(dim=1)),
                 direct_vs_step_latent_rmse=rms((prediction-m.action(g,z0)).norm(dim=1)),
                 raw_learned_equivariance_macro=macro(torch.linalg.vector_norm(residual,dim=1),tags),
                 scalar_action_commutation_error_max=max_abs(scaled-alpha*residual),
                 latent_start_rms=rms(z0.norm(dim=1)),latent_acted_rms=rms(prediction.norm(dim=1)),
                 latent_target_rms=rms(z1.norm(dim=1)),
                 latent_start_centered_rms=rms((z0-z0.mean(0)).norm(dim=1)),
                 latent_acted_centered_rms=rms((prediction-prediction.mean(0)).norm(dim=1)),
                 latent_target_centered_rms=rms((z1-z1.mean(0)).norm(dim=1)),
                 canonical_operator_max_difference_to_c1=max_abs(gauge_canonical-canonical[k]) if label!=LABELS[0] else 0.)
            if label==LABELS[0]:
                if k==next(iter(windows)):
                    canonical={}
                canonical[k]=gauge_canonical
        result[label]=dict(gauge_orthogonality_max=float((S.T@S-eye).abs().max()),
            gauge_determinant=float(torch.linalg.det(S)),identity_error_max=float((m.motion_matrix(torch.eye(4,dtype=T.dtype))-eye).abs().max()),
            horizons=groups)
    return result


def progression(paths,train,val,windows):
    progress=[]
    methods={'C1-GPU':'C1','C2-CPU':'C2','C2-GPU':'C2-GPU'}
    for label,entries in paths.items():
        for step,(path,expected) in sorted(entries.items()):
            model,ck=model_from(path,train)
            assert (ck['scene'],ck['seed'],ck['step'],ck['method'])==('office_0',101,step,methods[label])
            model.eval().requires_grad_(False)
            a=evaluate(model,train,val,windows,full=False)
            latent=a['latent']
            progress.append(dict(model=label,step=step,checkpoint_sha256=expected,
                translation_rmse_m=a['pose']['translation_rmse_m'],rotation_rmse_deg=a['pose']['rotation_rmse_deg'],
                latent_rms=latent['train_centered_latent_rms'],covariance_trace=latent['train_trace_covariance'],
                train_effective_rank=latent['train_effective_rank'],val_effective_rank=latent['val_effective_rank'],
                **{f'k{r["k"]}_{v}':r[v] for r in a['windows'] for v in ('raw_l2_rmse','normalized_rmse')}))
    return progress


@torch.no_grad()
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    cfg=read(HERE/'protocol_lock.json')
    assert sha(HERE/'protocol_lock.json')==(HERE/'protocol.sha256').read_text().strip()
    before=inventory()
    try:
        files,paths=asset_inputs(cfg)
        train,val=historical.usable_data(read(CPU/'protocol_lock.json'))
        windows=window_pool(val,'val')
        assert list(windows)==cfg['horizons']
        assert sorted(set(val['trajectory']))==cfg['validation_trajectories']
        models={}
        final={}
        for label in LABELS:
            model,ck=model_from(paths[label][5000][0],train)
            assert ck['scene']=='office_0' and ck['seed']==101 and ck['step']==5000
            model.eval().requires_grad_(False)
            models[label]=model
            final[label]=evaluate(model,train,val,windows,full=True)
        reproduction=check_history(final,cfg)
    except (AssertionError,ValueError,FileNotFoundError) as exc:
        write('decision.json',dict(outcome='C',stopped=True,reason=str(exc),optimizer_updates=0))
        raise
    print('History reproduced:',reproduction,flush=True)
    scale=[]
    de_gauged_covs={}
    for label,model in models.items():
        for split,x in (('train',train),('val',val)):
            z=model(x['T'].float())
            scale.append(latent_stats(z,label,split))
            Y=(z.double()-z.double().mean(0))@model.gauge().double()
            Q=Y.T@Y
            de_gauged_covs[label,split]=Q/torch.trace(Q)
    for r in scale:
        r['ungauged_trace_normalized_cov_fro_to_c1']=float(torch.linalg.matrix_norm(
            de_gauged_covs[r['model'],r['split']]-de_gauged_covs[LABELS[0],r['split']]))
    tr={label:trace_windows(model,val,windows,cfg) for label,model in models.items()}
    errs,common,signal,by_type,raw,ratios=summary_rows(tr,final,cfg)
    # Match the new per-window decomposition back to original aggregates for every trajectory.
    for row in errs:
        label=row['model']
        saved=next(r for r in final[label]['windows'] if r['k']==row['k'])
        if row['trajectory']!='all':
            saved=saved['per_trajectory'][row['trajectory']]
        assert all(abs(saved[k]-row[k])<1e-8 for k in ('raw_l2_rmse','normalized_rmse')),row
    table('raw_vs_normalized_error.csv',errs)
    table('latent_scale_statistics.csv',scale)
    table('common_scale_comparison.csv',common)
    table('motion_displacement_analysis.csv',signal)
    table('trajectory_breakdown.csv',[r for r in common if r['trajectory']!='all' and r['motion_type']=='all'])
    table('motion_type_breakdown.csv',by_type)
    table('window_metrics.csv',raw)
    table('ratio_decomposition.csv',ratios)
    groups=group_audit(models,val,windows)
    write('group_action_audit.json',groups)
    stages=progression(paths,train,val,windows)
    table('checkpoint_scale_progression.csv',stages)
    key_ratios=[r for r in ratios if r['trajectory']=='all' and r['k'] in (3,5)]
    pass_a=all(r['raw_ratio']<1<r['normalized_ratio'] for r in key_ratios)
    assert all(sha(ROOT/path)==h for path,h in files.items())
    assert inventory()==before
    write('decision.json',dict(outcome='A' if pass_a else 'B',history_reproduction=reproduction,
         primary_motion_ratios=key_ratios,common_scale_denominator=final[LABELS[0]]['latent']['train_centered_latent_rms'],
         checkpoint_counts={model:len(values) for model,values in paths.items()},
         unavailable_C1_steps=[k for k in sorted(paths['C2-GPU']) if k not in paths['C1-GPU']],
         ordered_historical_asset_sha256_verified=len(files),historical_file_metadata_verified=len(before),
         history_unchanged=True,optimizer_updates=0,test_opened=False,office_1_evaluated=False))
    print('Analysis complete', 'A' if pass_a else 'B',flush=True)


if __name__=='__main__':
    main()
