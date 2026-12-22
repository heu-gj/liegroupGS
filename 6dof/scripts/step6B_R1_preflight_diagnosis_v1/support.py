"""Reproduce frozen Step6B nearest-neighbor support at the sample level."""
from collections import defaultdict
from itertools import product

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def quantify(a):
    a=np.asarray(a)
    return dict(min=float(a.min()),p05=float(np.quantile(a,.05)),median=float(np.median(a)),
                p95=float(np.quantile(a,.95)),max=float(a.max()),mean=float(a.mean()))


def degrees_twist(T, a, se3_log, inverse):
    xyz=T[:,:3,3].numpy()
    phi=se3_log(inverse(a)@T)[:,3:].numpy()*180/np.pi
    return np.column_stack([xyz,phi])


def reproduce(old, idx, groups, models, graphs, anchor, reference, old_domain, pose_features,
              step5a, inverse, se3_log):
    ref,angle=reference()
    rotation_scale=np.deg2rad(angle)
    entries=old['entries']
    result={}
    data=[]; point_rows=[]; sample={}
    decisions={}
    axes=('x_m','y_m','z_m','rx_deg','ry_deg','rz_deg')
    rel_axes=('rho_x_m','rho_y_m','rho_z_m','phi_x_deg','phi_y_deg','phi_z_deg')
    for scene in ('office_0','office_1'):
        by_split=defaultdict(list)
        cover={}
        for (s,split,tid),obs in graphs.items():
            if s!=scene:
                continue
            es=obs['A']
            chain=step5a.chain(groups[s,split,tid],es)
            cover[split,tid]=len(chain)/len(groups[s,split,tid])
            for e in es:
                i,j=e['frame_i'],e['frame_j']
                if i in chain and j in chain:
                    ui=anchor@torch.from_numpy(chain[i])
                    uj=anchor@torch.from_numpy(chain[j])
                    z=torch.tensor(e['T_ij_obs'],dtype=torch.float64)
                    by_split[split].append((tid,e['edge_id'],e['temporal_offset'],ui,uj,ui@z,z))
        tr=idx[scene,'train']['T']
        reference_six=degrees_twist(tr,anchor,se3_log,inverse)
        track_tags=idx[scene,'train']['trajectory']
        real_rel={}
        for k in (1,2,3):
            pairs=[]
            for tid in sorted(set(track_tags)):
                frame=np.flatnonzero(track_tags==tid)
                ids=idx[scene,'train']['id'][frame]
                frame=frame[np.argsort(ids)]
                pairs.append(inverse(tr[frame[:-k]])@tr[frame[k:]])
            rr=se3_log(torch.cat(pairs)).numpy()
            rr[:,3:]*=180/np.pi
            real_rel[k]=rr
        sample[scene]={'reference':reference_six}
        for seed,kind in product((101,202,303),('C0','C1','2B-C')):
            model=models[scene if kind!='2B-C' else 'joint',seed,kind]
            r=ref[scene]
            if kind!='2B-C':
                r=dict(r,synthetic=r['synthetic'][:0],synthetic_groups=r['synthetic_groups'][:0])
            domain=old_domain(r,model.normalizer,rotation_scale)
            name=f'{scene}/{seed}/{kind}'
            historic=entries[name]
            assert abs(historic['calibration']['joint_nn_threshold']-domain.support_threshold)<1e-12
            result[name]=dict(radius=domain.support_threshold,unchanged_floor=.90,cohorts={},missing_observed_cohorts=[])
            for split,records in by_split.items():
                tags=np.array([r[0] for r in records])
                Z=torch.stack([r[6] for r in records])
                rr=se3_log(Z).numpy()
                rr[:,3:]*=180/np.pi
                offsets=np.array([r[2] for r in records])
                if seed==101 and kind=='C1':
                    sample[scene][split+'_right']=rr
                    for k,v in real_rel.items():
                        for label,b in [('real_train_same_offset',v),('observed_endpoint_motion',rr[offsets==k])]:
                            if len(b):
                                for j,axis in enumerate(rel_axes):
                                    data.append(dict(scene=scene,seed=seed,model=kind,split='train_reference' if label.startswith('real') else split,
                                                     endpoint=label,offset=k,axis=axis,n=len(b),**quantify(b[:,j])))
                for stage,slot in [('source',3),('initial_target',4),('observed_target',5)]:
                    T=torch.stack([r[slot] for r in records])
                    _,_,Q=pose_features(T,model.normalizer,rotation_scale)
                    distances=np.empty(len(T))
                    xyz_nn=np.empty(len(T)); rotation_nn=np.empty(len(T))
                    for tag in sorted(set(tags)):
                        mask=tags==tag
                        distances[mask],xyz_nn[mask],rotation_nn[mask]=domain.nearest(Q[mask],tag if split=='train' else None)
                    ok=distances<=domain.support_threshold
                    six=degrees_twist(T,anchor,se3_log,inverse)
                    for t in sorted(set(tags)) + ['pooled']:
                        mask=np.ones(len(tags),bool) if t=='pooled' else tags==t
                        n=int(mask.sum())
                        ns=int(ok[mask].sum())
                        key=f'{split}/{t}/{stage}'
                        mmd=domain.mmd(Q[mask],t if split=='train' and t!='pooled' else None)
                        info=dict(total=n,supported=ns,unsupported=n-ns,rate=ns/n,joint_distance=quantify(distances[mask]),
                                  mmd=mmd,mmd_threshold=domain.mmd_threshold,chain_fraction=cover.get((split,t)))
                        if f'A/{key}' in historic['rows']:
                            base=historic['rows'][f'A/{key}']
                            assert base['count']==n and abs(base['support']-ns/n)<1e-14 and abs(base['mmd']-mmd)<1e-12,key
                            info['historical_exact_match']=True
                        result[name]['cohorts'][key]=info
                    if stage=='observed_target':
                        for label,b in [('real_train_reference',reference_six),('observed_all',six),('observed_supported',six[ok]),
                                        ('observed_unsupported',six[~ok])]:
                            if len(b):
                                for j,axis in enumerate(axes):
                                    data.append(dict(scene=scene,seed=seed,model=kind,split=split,endpoint=label,axis=axis,n=len(b),**quantify(b[:,j])))
                        if seed==101:
                            sample[scene][f'{split}_{kind}']=(six,distances.copy(),ok.copy())
                            sample[scene][f'{kind}_radius']=domain.support_threshold
                        for n,(tid,eid,offset,*_) in enumerate(records):
                            point_rows.append(dict(scene=scene,seed=seed,model=kind,split=split,trajectory=tid,
                                edge_id=eid,offset=offset,radius=domain.support_threshold,supported=bool(ok[n]),
                                joint_distance=distances[n],position_nn=xyz_nn[n],rotation_nn=rotation_nn[n],
                                physical_translation_m=float(torch.linalg.vector_norm(Z[n,:3,3])),
                                rotation_deg=float(np.linalg.norm(rr[n,3:])),
                                **dict(zip(axes,six[n])),**dict(zip(rel_axes,rr[n]))))
                missing=[t for ss,t in cover if ss==split and t not in set(tags)]
                result[name]['missing_observed_cohorts'].extend(f'{split}/{t}' for t in missing)

        # Quantify associations for the frozen C1, seed-independent geometry. Missing cohorts are excluded.
        for split in ('train','val'):
            cohort=[r for r in point_rows if (r['scene'],r['split'],r['seed'],r['model'])==(scene,split,101,'C1')]
            tags=sorted({r['trajectory'] for r in cohort})
            cov=[cover[split,t] for t in tags]
            support=[result[f'{scene}/101/C1']['cohorts'][f'{split}/{t}/observed_target']['rate'] for t in tags]
            def rho(x,y):
                return float(spearmanr(x,y).statistic) if len(x)>2 and len(set(x))>1 and len(set(y))>1 else None
            factors={axis:rho([abs(r[axis]) for r in cohort],[r['joint_distance'] for r in cohort]) for axis in axes+rel_axes+('physical_translation_m','rotation_deg','offset')}
            raw=np.asarray([[r[k] for k in axes] for r in cohort])
            rstd=reference_six.std(axis=0).clip(1e-8)
            good=np.asarray([r['supported'] for r in cohort])
            if good.any() and (~good).any():
                shift=np.abs((raw[~good].mean(axis=0)-raw[good].mean(axis=0))/rstd)
                shift=dict(zip(axes,map(float,shift)))
            else:
                shift=None
            decisions[f'{scene}/{split}']=dict(scored_routes=len(tags),
                per_route=[dict(trajectory=t,chain_fraction=c,support=s) for t,c,s in zip(tags,cov,support)],
                routes_without_endpoints=[t for ss,t in cover if ss==split and t not in tags],
                descriptive_chain_support_spearman=rho(cov,support),
                descriptive_abs_axis_distance_spearman=factors,
                supported_vs_unsupported_axis_mean_delta_in_train_sd=shift,
                caveat='Correlated edges and small number of trajectories; descriptive only. Zero coverage is missing support, not zero support.')
    t=result['office_0/101/C1']['cohorts']['train/pooled/observed_target']
    assert t['historical_exact_match'] and round(100*t['rate'],2)==89.53
    return result,data,point_rows,sample,decisions
