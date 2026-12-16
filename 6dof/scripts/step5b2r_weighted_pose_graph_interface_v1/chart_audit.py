"""Compare frozen-input pose charts with train-only 2B absolute pose references."""
from collections import defaultdict
from itertools import product

import numpy as np
import torch
from scipy.spatial.distance import cdist

from weighted_solver import pilot
from src.cameras.se3 import inverse, rotation_geodesic, se3_exp

RULE = {
    'threshold_quantile':.95, 'minimum_support_fraction':.90, 'minimum_edge_coverage_per_split':.90,
    'minimum_empirical_group_size':10,
    'gate_slices':'train pooled and every validation trajectory, separately for each chart endpoint',
    'joint_features':'normalized xyz and row-major R divided by sqrt(2) times 2B historical train median angle in radians',
    'joint_support':'nearest pose among other train trajectories in office_0 real+synthetic endpoints. Threshold is pooled leave-trajectory-out 95th percentile of real train query distances.',
    'joint_distribution':'biased RBF MMD with bandwidth equal to median pairwise distance among office_0 real train poses. Threshold is 95th percentile across leave-one-train-trajectory-out MMD on real queries versus remaining real poses.',
    'reference_limit':'Finite empirical diagnostic for direct reuse. No graph, localization score or validation GT is used to select a chart.'
}


def describe(x):
    a=np.asarray(x)
    assert len(a)>0 and np.isfinite(a).all()
    return dict(mean=a.mean(axis=0).tolist(), rms=np.sqrt(np.mean(np.square(a),axis=0)).tolist(),
                quantiles={str(q):np.quantile(a,q,axis=0).tolist() for q in (0,.05,.25,.5,.75,.95,1)})


def read_reference():
    directory=pilot.PRE
    path=directory/'frozen_data.pt'
    freeze=pilot.read_json(directory/'protocol_freeze.json')
    assert pilot.sha256(path)==freeze['data_sha256']
    # The freeze builder serializes train and val only. This diagnostic consumes train only.
    frozen=torch.load(path,map_location='cpu',weights_only=True)
    assert set(frozen)=={'train','val','bounds','normalization','training_only'}
    train={}
    for scene,group in frozen['train'].items():
        real=group['poses'].double()
        typ=group['type']
        synthetic=group['pair_T'][typ>0,1].double()
        ids=np.array(group['trajectory_ids'])
        train[scene]=dict(real=real,synthetic=synthetic,real_groups=ids,
                          synthetic_groups=ids[group['synthetic_anchor_index'].numpy()])
    assert set(train)=={'office_0','office_1'} and all(len(g['real'])==210 for g in train.values())
    return train, float(frozen['bounds']['r_median_deg'])


def pose_features(T,normalizer,rotation_scale):
    norm=normalizer.pose(T)
    xyz=norm[:, :3,3].numpy()
    rot=norm[:, :3,:3].reshape(-1,9).numpy()
    return xyz, rot, np.column_stack([xyz,rot/(np.sqrt(2)*rotation_scale)])


class TrainDomain:
    def __init__(self,ref,normalizer,rotation_scale):
        real=ref['real']
        self.norm=normalizer
        self.rotation_scale=rotation_scale
        _,_,self.real=pose_features(real,self.norm,rotation_scale)
        _,_,syn=pose_features(ref['synthetic'],self.norm,rotation_scale)
        self.real_groups=ref['real_groups']
        self.all=np.vstack([self.real,syn])
        self.all_groups=np.concatenate([self.real_groups,ref['synthetic_groups']])
        real_dist=cdist(self.real,self.real)
        self.bandwidth=float(np.median(real_dist[np.triu_indices(len(self.real),1)]))
        assert self.bandwidth>0
        nearest=[]
        nearest_position=[]
        nearest_rotation=[]
        per_group={}
        for tid in sorted(set(self.real_groups)):
            same=self.real_groups==tid
            nd,pd,rd=self.nearest(self.real[same],str(tid))
            nearest.extend(nd)
            nearest_position.extend(pd)
            nearest_rotation.extend(rd)
            per_group[str(tid)]=self.mmd(self.real[same],str(tid))
        q=RULE['threshold_quantile']
        self.support_threshold=float(np.quantile(nearest,q))
        self.position_threshold=float(np.quantile(nearest_position,q))
        self.rotation_threshold=float(np.quantile(nearest_rotation,q))
        self.mmd_threshold=float(np.quantile(list(per_group.values()),q))
        self.calibration=dict(bandwidth=self.bandwidth,joint_nn_threshold=self.support_threshold,
            position_nn_threshold=self.position_threshold,rotation_nn_threshold=self.rotation_threshold,
            mmd_threshold=self.mmd_threshold,calibration_mmd_by_trajectory=per_group,
            reference_real_count=len(self.real),reference_real_and_synthetic_count=len(self.all))

    def nearest(self,X,excluded):
        rows=self.all if excluded is None else self.all[self.all_groups!=excluded]
        d=cdist(X,rows).min(axis=1)
        p=cdist(X[:,:3],rows[:,:3]).min(axis=1)
        r=cdist(X[:,3:],rows[:,3:]).min(axis=1)
        return d,p,r

    def mmd(self,X,excluded=None):
        ref=self.real if excluded is None else self.real[self.real_groups!=excluded]
        k=lambda a,b:float(np.exp(-cdist(a,b,metric='sqeuclidean')/(2*self.bandwidth**2)).mean())
        return float(np.sqrt(max(k(X,X)+k(ref,ref)-2*k(X,ref),0.)))

    def diagnose(self,T,tracks,is_train):
        xyz,rot,X=pose_features(T,self.norm,self.rotation_scale)
        nd=np.zeros(len(X)); pd=nd.copy(); rd=nd.copy()
        tlist=sorted(set(tracks))
        for tid in tlist:
            keep=tracks==tid
            nd[keep],pd[keep],rd[keep]=self.nearest(X[keep],tid if is_train else None)
        mmd=self.mmd(X, tlist[0] if is_train and len(tlist)==1 else None)
        support=nd<=self.support_threshold
        marginal_ood=(pd>self.position_threshold)|(rd>self.rotation_threshold)
        return dict(joint_nn_distance=describe(nd),support_fraction=float(support.mean()),
                    joint_ood_but_both_marginals_close_fraction=float((~support & ~marginal_ood).mean()),
                    mmd_to_train_real=mmd, joint_distribution_pass=mmd<=self.mmd_threshold,
                    support_pass=float(support.mean())>=RULE['minimum_support_fraction'])


def pose_report(T,normalizer,anchor):
    xyz=normalizer.pose(T)[:,:3,3].numpy()
    theta=(rotation_geodesic(anchor[:3,:3],T[:,:3,:3]).numpy()*180/np.pi)
    rot=T[:,:3,:3].numpy()
    radial=np.linalg.norm(xyz,axis=1)
    paired=np.column_stack([xyz,rot.reshape(-1,9)])
    corr=float(np.corrcoef(radial,theta)[0,1]) if radial.std()>1e-14 and theta.std()>1e-14 else None
    return dict(count=len(T),translation_xyz_normalized=describe(xyz),translation_radius_normalized=describe(
        np.linalg.norm(xyz,axis=1)),rotation_angle_to_anchor_deg=describe(theta),
        camera_forward_axis=describe(rot[:,:,2]),camera_up_axis=describe(-rot[:,:,1]),
        xyz_by_row_major_R_cross_covariance=(np.cov(paired,rowvar=False)[:3,3:].tolist() if len(T)>1 else None),
        radius_angle_pearson=corr)


def load_models():
    ref=pilot.read_json(pilot.SIX/'results/step5b1a_latent_geometry_audit_v1/protocol_lock.json')['teacher_assets']
    cfg=pilot.read_json(pilot.SIX/'results/step5b_deep_lie_pose_graph_v1/training_config.json')['teacher_entries']
    lock=pilot.read_json(pilot.PRE/'checkpoint_manifest.json')['entries']
    official={(e['seed'],e['kind']):e for e in lock}
    models={}
    assets={}
    for seed,(method,k) in product(pilot.SEEDS,(('P1','C'),('P2','B'))):
        key=f'{seed}_{method}'
        entry=cfg[f'{seed}/{k}']
        assert entry['best_path']==ref[key]['path']==official[seed,k]['best_path']
        assert entry['best_sha256']==ref[key]['sha256']==official[seed,k]['best_sha256']
        model,d=pilot.teacher(entry)
        assert not any(p.requires_grad for p in model.parameters())
        assets[key]=dict(path=entry['best_path'],sha256=entry['best_sha256'],best_step=d['step'],
                         latent_dim=model.latent_dim,parameters=model.parameter_counts())
        models[key]=model
    centers=[m.normalizer.center for m in models.values()]
    scales=[m.normalizer.scale for m in models.values()]
    assert len(models)==6 and all(torch.equal(x,centers[0]) for x in centers)
    assert all(torch.equal(x,scales[0]) for x in scales)
    return models,assets


def make_charts(groups,graphs,edges,anchor):
    grouped=defaultdict(list)
    for e in edges:
        grouped[e['split'],e['trajectory_id']].append(e)
    blocks=defaultdict(list)
    coverage=[]
    for key,(ids,chain,_) in graphs.items():
        by={i:chain[k] for k,i in enumerate(ids)}
        assert torch.equal(chain[0],torch.eye(4,dtype=chain.dtype))
        es=grouped[key]
        Z=pilot.tensors(es)
        mask=np.array([e['frame_i'] in by for e in es],dtype=bool)
        both=sum(e['frame_i'] in by and e['frame_j'] in by for e in es)
        blocks[key+('A_target',)] = (anchor@Z,Z)
        if mask.any():
            Xi=torch.stack([by[e['frame_i']] for e,ok in zip(es,mask) if ok])
            source=anchor@Xi
            blocks[key+('B_source',)] = (source,Z[mask])
            blocks[key+('B_target',)] = (source@Z[mask],Z[mask])
        coverage.append(dict(split=key[0],trajectory=key[1],chain_frames=len(ids),
            original_frames=len(groups[key]),A_edges=len(es),B_edges=int(mask.sum()),
            B_both_on_chain_edges=both,B_edge_fraction=float(mask.mean())))
    return blocks,coverage


def latent_report(z,reference):
    eig=np.linalg.eigvalsh(np.cov(z,rowvar=False)).clip(0)
    mass=eig/max(eig.sum(),1e-20)
    radius=np.linalg.norm(reference-reference.mean(0),axis=1)
    return dict(latent_norm=describe(np.linalg.norm(z,axis=1)),latent_mean=z.mean(0).tolist(),
                latent_covariance_eigenvalues=eig.tolist(),
                effective_rank=float(np.exp(-(mass*np.log(np.maximum(mass,1e-20))).sum())),
                mean_shift_relative_to_train_centered_rms=float(
                    np.linalg.norm(z.mean(0)-reference.mean(0))/np.sqrt(np.mean(radius**2))))


def audit(groups,graphs,edges):
    models,assets=load_models()
    first=models['101_P1']
    normalizer=first.normalizer
    # Reuse the Step5B chart definition and historical train-only scale calibration.
    historical=pilot.Latent(first,pilot.tensors([e for e in edges if e['split']=='train']))
    anchor=historical.anchor
    train,median_angle=read_reference()
    rotation_scale=np.deg2rad(median_angle)
    domain=TrainDomain(train['office_0'],normalizer,rotation_scale)
    reference={s:{k:pose_report(v[k],normalizer,anchor) for k in ('real','synthetic')} for s,v in train.items()}
    blocks,coverage=make_charts(groups,graphs,edges,anchor)
    train_tracks=defaultdict(list)
    orbit=[]
    mismatch=[]
    plot={}
    for (split,traj,name),(T,Z) in blocks.items():
        if name.startswith('B_') and name=='B_target':
            source=blocks[split,traj,'B_source'][0]
            mismatch.append(float((inverse(source)@T-Z).abs().max()))
        train_tracks[split,name].append((traj,T))
    max_mismatch=max(mismatch)
    assert max_mismatch<1e-10
    raw_summary={}
    for (split,name),poses in sorted(train_tracks.items()):
        T=torch.cat([v for _,v in poses])
        tr=np.concatenate([np.repeat(t,len(v)) for t,v in poses])
        plot[(split,name)]=T
        summary=dict(pose_report(T,normalizer,anchor),**domain.diagnose(T,tr,split=='train'))
        trajectory={}
        for tid,tt in poses:
            trajectory[tid]=dict(pose_report(tt,normalizer,anchor),**domain.diagnose(
                tt,np.repeat(tid,len(tt)),split=='train'))
        raw_summary[f'{split}/{name}']=dict(pooled=summary,per_trajectory=trajectory)
    gauge=se3_exp(torch.tensor([.2,-.12,.11,.07,.25,-.13],dtype=torch.float64))
    # Verify re-anchoring removes a common upstream gauge. Changing A itself generally changes latent.
    reanchor_error=max(float((inverse(gauge@c[0])@(gauge@c)-c).abs().max()) for _,c,_ in graphs.values())
    assert reanchor_error<1e-10
    for k,m in models.items():
        ztrain=m(train['office_0']['real']).numpy()
        zsynthetic=m(train['office_0']['synthetic']).numpy()
        for (split,name),T in plot.items():
            z=m(T).numpy()
            changed=m(gauge@T).numpy()-z
            rec=latent_report(z,ztrain)
            rec.update(seed_method=k,split=split,chart_endpoint=name,
                shifted_world_chart_delta=describe(np.linalg.norm(changed,axis=1)),
                historical_real_train_latent_norm=describe(np.linalg.norm(ztrain,axis=1)),
                historical_synthetic_train_latent_norm=describe(np.linalg.norm(zsynthetic,axis=1)))
            if name=='B_target':
                src=plot[split,'B_source']
                zi=m(src)
                zj=torch.from_numpy(z)
                rec['source_to_target_latent_change']=describe((zj-zi).norm(dim=1).numpy())
                if m.kind=='C':
                    action=m.action(T@inverse(src),zi)
                    rec['C_left_action_relative_closure']=float((action-zj).norm()/(zj-zi).norm())
            orbit.append(rec)
    gates={}
    for method,names in [('A',('A_target',)),('B',('B_source','B_target'))]:
        evidence=[]
        for split in ('train','val'):
            c=[r for r in coverage if r['split']==split]
            edge_fraction=sum(r[f'{method}_edges'] for r in c)/sum(r['A_edges'] for r in c)
            for name in names:
                results=raw_summary[f'{split}/{name}']
                report={'pooled':results['pooled']} if split=='train' else results['per_trajectory']
                cohorts=['pooled'] if split=='train' else [r['trajectory'] for r in c]
                for key in cohorts:
                    stats=report.get(key,{})
                    n=stats.get('count',0)
                    passes=(n>=RULE['minimum_empirical_group_size'] and stats['support_pass']
                            and stats['joint_distribution_pass'])
                    evidence.append(dict(split=split,chart_endpoint=name,trajectory=key,count=n,passes=bool(passes),
                        edge_coverage_pass=edge_fraction>=RULE['minimum_edge_coverage_per_split'],
                        support_fraction=stats.get('support_fraction'),mmd=stats.get('mmd_to_train_real')))
        adequate=all(x['count']>=RULE['minimum_empirical_group_size'] for x in evidence)
        passed=all(x['passes'] and x['edge_coverage_pass'] for x in evidence)
        gates[method]=dict(decision='PASS' if passed else ('FAIL' if adequate else 'INCONCLUSIVE'),groups=evidence)
    outcome=('PASS' if any(g['decision']=='PASS' for g in gates.values()) else
             'FAIL' if all(g['decision']=='FAIL' for g in gates.values()) else 'INCONCLUSIVE')
    return dict(decision=outcome, candidates=gates, chart_anchor=anchor.tolist(),
        input_pose_coordinate='OpenCV T_c2w with A defining per-trajectory pseudo-world; Z maps j to i',
        mapping_uses_GT=False, optimized_trajectory_used=False,
        gauge='Chain starts at I for each trajectory. Canonical re-anchoring cancels common left changes upstream. Changing A/restarting at a different frame generally changes absolute latent coordinates even though the relative edge is invariant.',
        reanchor_invariance_max_abs=reanchor_error,chart_B_relative_reconstruction_max_abs=max_mismatch,
        radius_and_orientation_reference=reference, train_calibration=domain.calibration,
        raw_pose_distributions=raw_summary,model_diagnostics=orbit,checkpoints=assets,policy=RULE),coverage,plot,train,anchor,normalizer
