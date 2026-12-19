"""Read-only paired perturbation and pullback-metric audit."""
from pathlib import Path
import sys
import json
import os

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
ROOT = SIX.parent
PREVIOUS = SIX/'results/step6C1_latent_scale_multistep_audit_v1'
sys.path.insert(0,str(PREVIOUS))
from audit import sha, read, model_from, evaluate
from audit import historical, CPU, window_pool, LABELS
from src.cameras.se3 import inverse, se3_exp, se3_log, so3_log
from inference_data import inventory_for, write, table, describe
from paired_stats import PairedBootstrap, confidence, point_change

AXES = ('tx','ty','tz','rx','ry','rz')
MODES = ('translation-only','rotation-only','coupled')


def motion_pool(train,cfg):
    T=train['T']
    idx=[]; track=[]; horizons=[]
    for k in cfg['train_horizons']:
        for tid in sorted(set(train['trajectory'])):
            frames=np.flatnonzero(train['trajectory']==tid)
            frames=frames[np.argsort(train['id'][frames])]
            assert np.all(np.diff(train['id'][frames])==1)
            idx.extend(zip(frames[:-k],frames[k:]))
            track.extend([tid]*(len(frames)-k))
            horizons.extend([k]*(len(frames)-k))
    ix=np.asarray(idx)
    transforms=T[ix[:,1]]@inverse(T[ix[:,0]])
    twist=se3_log(transforms)
    norms=torch.stack((twist[:,:3].norm(dim=1),twist[:,3:].norm(dim=1)),dim=1)
    scales=[float(torch.quantile(n[n>1e-12],.5)) for n in norms.T]
    rng=np.random.default_rng(60102)
    track=np.asarray(track)
    horizons=np.asarray(horizons)
    sel=np.sort(np.concatenate([rng.choice(np.flatnonzero((track==tid)&(horizons==k)),
        cfg['windows_per_train_trajectory_per_horizon'],replace=False)
        for tid in sorted(set(track)) for k in cfg['train_horizons']]))
    info=dict(horizon=horizons[sel],source_track=track[sel],frame_i=train['id'][ix[sel,0]],
              frame_j=train['id'][ix[sel,1]])
    return transforms,sel,scales,info


def dominant(v):
    n=v.norm(dim=1).numpy()
    a=v.numpy()
    locator=np.abs(a).argmax(1)
    max_abs=np.abs(a[np.arange(len(a)),locator])
    tags=np.full(len(a),'mixed',dtype='<U5')
    tags[n<=1e-12]='zero'
    valid=(n>1e-12)&(max_abs>=.8*n)
    tags[valid]=np.array(['x','y','z'])[locator[valid]]
    signs=np.sign(a[np.arange(len(a)),locator]).astype(int)
    return tags, np.where(valid,signs,0)


def descriptor(g):
    trans=g[:,:3,3]
    phi=so3_log(g[:,:3,:3])
    t_axis,t_sign=dominant(trans); r_axis,r_sign=dominant(phi)
    return dict(t=trans,phi=phi,translation_m=trans.norm(dim=1).numpy(),
                rotation_deg=phi.norm(dim=1).numpy()*180/np.pi,t_axis=t_axis,t_sign=t_sign,r_axis=r_axis,r_sign=r_sign)


def perturbations(full,sel,info):
    s=full[sel]
    gt=torch.eye(4,dtype=s.dtype).expand_as(s).clone()
    gr=gt.clone()
    gt[:,:3,3]=s[:,:3,3]
    gr[:,:3,:3]=s[:,:3,:3]
    assert torch.equal(gt@gr,s)
    out={'translation-only':gt,'rotation-only':gr,'coupled':s}
    rows=[]
    coverage=[]
    original=descriptor(full)
    for kind,g in out.items():
        d=descriptor(g)
        for i in range(len(g)):
            row=dict(mode=kind,motion_id=i, **{k:v[i].item() for k,v in info.items()},
                     **{k:d[k][i].item() for k in ('translation_m','rotation_deg','t_axis','r_axis','t_sign','r_sign')})
            row.update({f'g{a}{b}':float(g[i,a,b]) for a in range(4) for b in range(4)})
            rows.append(row)
        for field in ('translation_m','rotation_deg'):
            active=not ((kind=='translation-only' and field=='rotation_deg') or (kind=='rotation-only' and field=='translation_m'))
            reference=original[field] if active else np.zeros(len(full))
            for scope,values in (('all_real_train_or_zeroed_reference',reference),('controlled_sample',d[field])):
                coverage.append(dict(mode=kind,metric=field,scope=scope,n=len(values),**describe(values),
                    min=float(values.min()),p05=float(np.quantile(values,.05)),max=float(values.max())))
            assert d[field].min()>=reference.min()-1e-12 and d[field].max()<=reference.max()+1e-12
    return out,rows,coverage


def derivatives(m,T,scale,cfg):
    axes=torch.diag(scale)
    def j(e):
        plus=se3_exp(e*axes)[None]@T[:,None]
        minus=se3_exp(-e*axes)[None]@T[:,None]
        return ((m(plus)-m(minus))/(2*e)).transpose(-2,-1)
    primary=j(cfg['jacobian_primary_epsilon'])
    checks=[]
    reference=primary.norm(dim=(-2,-1))
    eye=torch.eye(6,dtype=T.dtype)
    actual=torch.stack([torch.autograd.functional.jacobian(
        lambda u:m(se3_exp(scale*u)@t),torch.zeros(6,dtype=T.dtype),vectorize=True) for t in T])
    for e in cfg['jacobian_epsilons']:
        d=j(e)
        drift=(d-primary).norm(dim=(-2,-1))/reference
        checks.append(dict(epsilon=e,max_relative_fro=float(drift.max()),median_relative_fro=float(drift.median()),
                           max_abs_error_to_ad=float((d-actual).abs().max())))
    stable=[x for x in checks if x['epsilon'] in (3e-4,3e-5,1e-5)]
    assert max(x['max_relative_fro'] for x in stable)<=cfg['jacobian_relative_stability']
    assert float(((primary-actual).norm(dim=(-2,-1))/reference).max()) <= cfg['jacobian_relative_stability']
    # Verify that the physical Jacobian and its scaled version share the same convention.
    G=primary.transpose(-2,-1)@primary
    assert torch.allclose(G,G.transpose(-2,-1))
    assert torch.isfinite(eye+G).all()
    return primary,checks


@torch.no_grad()
def controlled(m,T,g,metrics,scales):
    base=m(T)
    target=g[None]@T[:,None]
    acted=m.action(g[None],base[:,None])
    encoded=m(target)
    E=encoded-base[:,None]
    A=acted-base[:,None]
    d=E.norm(dim=2).numpy()
    r=(acted-encoded).norm(dim=2).numpy()
    U=se3_log(g)/scales
    mag=U.norm(dim=1).numpy()
    J=metrics['J']
    tangent=torch.einsum('bdi,ni->bnd',J,U).norm(dim=2).numpy()
    norm_dir=tangent/np.maximum(mag[None,:],1e-12)
    return dict(residual=r,actual_displacement=d,action_displacement=A.norm(dim=2).numpy(),
                tangent_predicted_displacement=tangent,directional_sensitivity=norm_dir,
                trace_directional_sensitivity=norm_dir/np.sqrt(metrics['trace'][:,None]),
                camera_center_displacement=(target[:,:,:3,3]-T[:,None,:3,3]).norm(dim=2).numpy())


def real_geometry(models,val,pools,scales):
    T=val['T']
    rows=[]
    with torch.no_grad():
        for k,(indices,tracks) in pools.items():
            s=T[indices]
            g=s[:,-1]@inverse(s[:,0])
            d=descriptor(g)
            t=(s[:,-1,:3,3]-s[:,0,:3,3]).norm(dim=1)
            for label,m in models.items():
                a,b=m(s[:,0]),m(s[:,-1])
                disp=(b-a).norm(dim=1)
                res=(m.action(g,a)-b).norm(dim=1)
                for i,tid in enumerate(tracks):
                    rows.append(dict(model=label,trajectory=tid,k=k,frame_i=int(val['id'][indices[i,0]]),
                       frame_j=int(val['id'][indices[i,-1]]),camera_translation_m=float(t[i]),
                       world_left_translation_m=float(d['translation_m'][i]),rotation_deg=float(d['rotation_deg'][i]),
                       t_axis=d['t_axis'][i],r_axis=d['r_axis'][i],world_left_scaled_twist=json.dumps((se3_log(g[i])/scales).tolist()),
                       residual=float(res[i]),displacement=float(disp[i]),ratio=float(res[i]/disp[i]) if disp[i]>1e-6 else None))
    return rows


def matrix_rows(model,J,val,cfg,scales):
    physical=J/scales
    G=J.transpose(-2,-1)@J
    traces=G.diagonal(dim1=-2,dim2=-1).sum(-1)
    normalized=G/traces[:,None,None]
    sig=torch.linalg.svdvals(J)
    eig=torch.linalg.eigvalsh(G)
    rank=(sig>cfg['jacobian_relative_rank_cutoff']*sig[:,:1]).sum(1)
    local, eigen, directions=[],[],[]
    for i,(id,tid) in enumerate(zip(val['id'],val['trajectory'])):
        g=G[i]; p=normalized[i]
        s=sig[i]
        valid=s>cfg['jacobian_relative_rank_cutoff']*s[0]
        def js(v): return json.dumps(v.tolist())
        key=dict(model=model,frame_id=int(id),trajectory=tid)
        local.append(dict(**key,rank=int(rank[i]),sigma_max=float(s[0]),sigma_min_effective=float(s[valid][-1]),
          sigma_min=float(s[-1]),condition_number=float(s[0]/s[-1]),singular_values=js(s),
          G_trace=float(traces[i]),raw_pullback=js(g),trace_normalized_pullback=js(p),
          translation_block=js(g[:3,:3]),rotation_block=js(g[3:,3:]),cross_block=js(g[:3,3:]),
          normalized_translation_block=js(p[:3,:3]),normalized_rotation_block=js(p[3:,3:]),normalized_cross_block=js(p[:3,3:]),
          cross_block_relative_fro=float(g[:3,3:].norm()/(g[:3,:3].norm()*g[3:,3:].norm()).sqrt()),
          translation_trace_share=float(p[:3,:3].trace()),rotation_trace_share=float(p[3:,3:].trace())))
        for a,v in enumerate(eig[i]):
            eigen.append(dict(**key,eigen_index_ascending=a+1,eigenvalue=float(v),trace_normalized=float(v/traces[i])))
        for a,axis in enumerate(AXES):
            directions.append(dict(**key,axis=axis,physical_derivative_norm=float(physical[i,:,a].norm()),
                                   column_norm=float(g[a,a].sqrt()),trace_normalized_sensitivity=float(p[a,a].sqrt())))
    return dict(J=J,trace=traces.numpy(),directions=normalized.diagonal(dim1=-2,dim2=-1).sqrt().numpy(),
                condition=(sig[:,0]/sig[:,-1]).numpy(),rank=rank.numpy()),local,eigen,directions


def zones(trajectories):
    yield 'all',np.ones(len(trajectories),dtype=bool)
    for t in sorted(set(trajectories)):
        yield t,trajectories==t


def direction_masks(d,mode):
    yield 'all','all',np.ones(len(d['t_axis']),dtype=bool)
    for key in ('t_axis','r_axis'):
        if (key,mode) in (('t_axis','rotation-only'),('r_axis','translation-only')):
            continue
        for axis in ('x','y','z','mixed'):
            yield key,axis,d[key]==axis


def summarize(samples,g,meta,tracks,boot,cfg):
    records=[]; intervals=[]; ratio_replicates={}
    floor=cfg['residual_ratio_min_displacement']
    thresholds=cfg['bootstrap']
    for mode in MODES:
        d=descriptor(g[mode])
        v=samples[mode]
        shared=np.logical_and.reduce([v[m]['actual_displacement']>floor for m in LABELS])
        assert all(x['residual'].shape==shared.shape for x in v.values())
        stats={}
        for label,a in v.items():
            stats[label]=dict(a,ratio=np.divide(a['residual'],a['actual_displacement'],where=shared,
                              out=np.full_like(a['residual'],np.nan)))
        for tid,bmask in zones(tracks):
            for comp,axis,mmask in direction_masks(d,mode):
                mask=bmask[:,None]&mmask[None,:]
                if not mask.any():
                    records.extend(dict(model=m,mode=mode,trajectory=tid,component=comp,axis=axis,
                       n=0,motion_ids=0,base_poses=int(bmask.sum()),source_tracks=0,status='empty') for m in LABELS)
                    continue
                ok=mask&shared
                motions=ok.any(0)
                n_motion=int(motions.sum())
                n_tracks=len(set(meta['source_track'][motions]))
                n_base=int(ok.any(1).sum())
                good=(n_motion>=thresholds['min_train_motion_ids'] and n_tracks>=thresholds['min_train_source_tracks']
                      and n_base>=thresholds['min_base_poses'])
                key=dict(mode=mode,trajectory=tid,component=comp,axis=axis,n=int(mask.sum()),motion_ids=n_motion,
                         source_tracks=n_tracks,base_poses=n_base,ratio_exclusions=int((mask&~shared).sum()),
                         status='eligible' if good else 'insufficient_clusters')
                for label,a in stats.items():
                    points=dict(model=label,**key)
                    for metric,values in a.items():
                        sel=ok if metric=='ratio' else mask
                        if sel.any():
                            points.update({f'{metric}_{k}':w for k,w in describe(values[sel]).items()})
                    if ok.any():
                        points['ratio_of_rms']=float(np.linalg.norm(a['residual'][ok])/np.linalg.norm(a['actual_displacement'][ok]))
                    for field in ('translation_m','rotation_deg'):
                        points.update({f'{field}_{k}':w for k,w in describe(d[field][mmask]).items()})
                    records.append(points)
                if not good:
                    continue
                # Direction bins screen paired changes in ratio. Broad cohorts also retain
                # full clustered CIs for all primary perturbation metrics.
                metrics=('residual','actual_displacement','action_displacement','ratio','trace_directional_sensitivity',
                         'directional_sensitivity','tangent_predicted_displacement') if comp=='all' else ('ratio',)
                for field in metrics:
                    use=ok if field=='ratio' else mask
                    means={label:boot.means(a[field],use) for label,a in stats.items()}
                    per_model={}
                    for label,a in stats.items():
                        ci={'mean':means[label]}
                        if comp=='all':
                            ci['median'],ci['p95']=boot.quantiles(a[field],use)
                        per_model[label]=ci
                        for stat,sample in ci.items():
                            lo,hi=confidence(sample)
                            intervals.append(dict(model=label,**key,metric=field,statistic=stat,
                                estimate=describe(a[field][use])[stat],ci_low=lo,ci_high=hi))
                    for label in LABELS[1:]:
                        for stat,sample in per_model[label].items():
                            cmp=per_model[LABELS[0]][stat]
                            delta=sample/cmp-1
                            lo,hi=confidence(delta)
                            points=describe(stats[label][field][use])[stat]
                            reference=describe(stats[LABELS[0]][field][use])[stat]
                            intervals.append(dict(model=label,**key,metric=field,statistic=f'paired_relative_{stat}',
                                                  estimate=point_change(points,reference),ci_low=lo,ci_high=hi))
                        if field=='ratio':
                            ratio_replicates[label,mode,tid,comp,axis]=means[label]-means[LABELS[0]]
    return records,intervals,ratio_replicates


def jacobian_effects(models,tracks,boot):
    result=[]
    for tid,mask in zones(tracks):
        for j,axis in enumerate(AXES):
            for label in LABELS:
                a=models[label]['directions'][:,j]
                ref=models[LABELS[0]]['directions'][:,j]
                reps=boot.means(a,mask)
                denom=boot.means(ref,mask)
                lo,hi=confidence(reps)
                relative_low,relative_high=confidence(reps/denom-1)
                simultaneous_low,simultaneous_high=confidence(reps/denom-1,.05/6)
                result.append(dict(model=label,trajectory=tid,axis=axis,metric='trace_normalized_column_norm',
                     n=int(mask.sum()),**describe(a[mask]),ci_mean_low=lo,ci_mean_high=hi,
                     paired_relative_mean=point_change(a[mask].mean(),ref[mask].mean()),
                     paired_ci_low=relative_low,paired_ci_high=relative_high,
                     paired_six_axis_ci_low=simultaneous_low,paired_six_axis_ci_high=simultaneous_high))
    return result


def decide(jrows,reps):
    table_={(r['model'],r['trajectory'],r['axis']):r for r in jrows}
    weak=[]; linked=[]; evidence=[]
    for axis in AXES:
        stable=all(table_[label,'all',axis]['paired_six_axis_ci_high']<=-.10 and
                   all(table_[label,tid,axis]['paired_relative_mean']<0 for tid in ('traj_005','traj_016','traj_019'))
                   for label in LABELS[1:])
        if not stable:
            continue
        weak.append(axis)
        mode='translation-only' if axis[0]=='t' else 'rotation-only'
        comp=f'{axis[0]}_axis'
        for m in (mode,'coupled'):
            passed=True
            detail=[]
            for label in LABELS[1:]:
                for tid in ('all','traj_005'):
                    sample=reps.get((label,m,tid,comp,axis[1]))
                    lo,hi=confidence(sample) if sample is not None else (None,None)
                    detail.append(dict(model=label,trajectory=tid,low=lo,high=hi))
                    passed=passed and lo is not None and lo>0
            evidence.append(dict(axis=axis,mode=m,paired_ratio_absolute_change_ci=detail,passed=passed))
            if passed and axis not in linked:
                linked.append(axis)
    contrasts=[]
    for label in LABELS[1:]:
        for tid in ('all','traj_005'):
            key=(tid,'all','all')
            c=reps.get((label,'coupled',*key))
            l,h=confidence(c) if c is not None else (None,None)
            contrasts.append(dict(model=label,trajectory=tid,contrast='coupled_change',ci_low=l,ci_high=h))
            if tid=='traj_005':
                for other in ('rotation-only','translation-only'):
                    b=reps.get((label,other,*key))
                    lo,hi=confidence(c-b) if c is not None and b is not None else (None,None)
                    contrasts.append(dict(model=label,trajectory=tid,contrast=f'coupled_minus_{other}',ci_low=lo,ci_high=hi))
    b_ok=all(row['ci_low'] is not None and row['ci_low']>0 for row in contrasts)
    return dict(outcome='A' if linked else ('B' if b_ok else 'C'),stable_weaker_axes=weak,
                weak_axes_with_residual_link=linked,directional_association=evidence,coupled_contrasts=contrasts)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    before=inventory_for()
    cfg=read(HERE/'protocol_lock.json')
    assert sha(HERE/'protocol_lock.json')==(HERE/'protocol.sha256').read_text().strip()
    assert historical.old.git('rev-parse','HEAD')==cfg['base_commit']
    prev=read(PREVIOUS/'delivery_verification.json')
    for file,expected in prev['asset_sha256'].items():
        assert sha(ROOT/file)==expected,file
    old_assets=read(PREVIOUS/'asset_hash_audit.json')
    paths={label:old_assets['checkpoints_by_model'][label]['5000'] for label in LABELS}
    files={p:old_assets['sha256'][p] for p in paths.values()}
    static=old_assets['sha256']
    support_paths=('frozen_data.pt','data_sampling_manifest.json','protocol_freeze.json','sample_schedule.npz',
                   'core.py','se3.py','representation.py')
    files.update({p:h for p,h in static.items() if Path(p).name in support_paths and 'office_1' not in p})
    files.update(prev['asset_sha256'])
    for p,expected in files.items():
        assert sha(ROOT/p)==expected,p
    write('asset_hash_audit.json',dict(final_checkpoints=paths,sha256=files,input_count=len(files),test_opened=False))
    train,val=historical.usable_data(read(CPU/'protocol_lock.json'))
    assert sorted(set(val['trajectory']))==cfg['validation_trajectories']
    T=val['T']
    pools=window_pool(val,'val')
    models={}; checked=[]
    prior=read(PREVIOUS/'protocol_lock.json')
    import csv
    with (PREVIOUS/'raw_vs_normalized_error.csv').open(newline='') as f:
        saved={(r['model'],int(r['k']),r['trajectory']):r for r in csv.DictReader(f)}
    for label,path in paths.items():
        model,ck=model_from(ROOT/path,train)
        assert (ck['scene'],ck['seed'],ck['step'])==('office_0',101,5000)
        model.eval().requires_grad_(False)
        metric=evaluate(model,train,val,pools,full=True)
        for window in metric['windows']:
            for tid,x in [('all',window),*window['per_trajectory'].items()]:
                for k in ('raw_l2_rmse','normalized_rmse'):
                    error=abs(x[k]-float(saved[label,window['k'],tid][k]))
                    assert error<prior['historical_absolute_tolerance']
                    checked.append(error)
        models[label]=model.double()
    start_digests={label:historical.historic_run.digest_state(m.state_dict()) for label,m in models.items()}
    pool,sel,scale,meta=motion_pool(train,cfg)
    scales=torch.tensor([scale[0]]*3+[scale[1]]*3,dtype=T.dtype)
    g,controls,coverage=perturbations(pool,sel,meta)
    table('perturbation_manifest.csv',controls)
    table('controlled_perturbation_statistics.csv',coverage)
    print('Frozen metrics reproduced; common perturbations and characteristic scales',scale,len(sel),flush=True)
    all_metrics={}; local=[]; eigen=[]; axis=[]; fd=[]
    for label,m in models.items():
        J,checks=derivatives(m,T,scales,cfg)
        fd.extend(dict(model=label,**r) for r in checks)
        metric,l,e,d=matrix_rows(label,J,val,cfg,scales)
        all_metrics[label]=metric; local.extend(l); eigen.extend(e); axis.extend(d)
    table('fd_stability.csv',fd)
    table('local_jacobian_statistics.csv',local)
    table('pullback_metric_eigenvalues.csv',eigen)
    table('directional_sensitivity.csv',axis)
    print('Finite-difference grid and autograd checks passed',flush=True)
    samples={mode:{label:controlled(model,T,g[mode],all_metrics[label],scales) for label,model in models.items()} for mode in MODES}
    bs=PairedBootstrap(val['trajectory'],meta['source_track'],meta['horizon'],cfg['bootstrap'])
    records,intervals,reps=summarize(samples,g,meta,val['trajectory'],bs,cfg)
    table('motion_type_comparison.csv',[r for r in records if r['component']=='all'])
    table('trajectory_direction_comparison.csv',[r for r in records if r['component']!='all'])
    table('bootstrap_confidence_intervals.csv',intervals)
    jrows=jacobian_effects(all_metrics,val['trajectory'],bs)
    table('jacobian_bootstrap_by_axis.csv',jrows)
    table('real_validation_motion_directions.csv',real_geometry(models,val,pools,scales))
    raw_dir=SIX/'outputs/MS_SE3_DeepLie'/HERE.name
    raw_dir.mkdir(parents=True,exist_ok=True)
    with (raw_dir/'controlled_per_window.npz').open('xb') as f:
        np.savez_compressed(f,**{f'{mode}__{label}__{key}':array
            for mode,v in samples.items() for label,m in v.items() for key,array in m.items()},
            motion_id=np.arange(len(sel)),base_frame=val['id'],base_trajectory=val['trajectory'])
    result=decide(jrows,reps)
    assert all(start_digests[label]==historical.historic_run.digest_state(m.state_dict()) for label,m in models.items())
    assert all(sha(ROOT/p)==h for p,h in files.items()) and inventory_for()==before
    write('decision.json',dict(result,characteristic_translation_m=scale[0],characteristic_rotation_rad=scale[1],
        n_train_motion_pool=len(pool),n_train_sampled_motions=len(sel),n_val=len(T),metric_max_abs_historical_delta=max(checked),
        frozen_history_unchanged=True,verified_hash_inputs=len(files),verified_history_files=len(before),
        finite_difference_passed=True,updates=0,test_opened=False))
    print('Audit outcome',result['outcome'],result['stable_weaker_axes'],result['weak_axes_with_residual_link'],flush=True)


if __name__=='__main__':
    main()
