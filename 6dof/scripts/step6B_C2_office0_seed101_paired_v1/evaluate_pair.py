"""Evaluate paired C1/C2 on the same three frozen office_0 validation trajectories."""
import math
from shared import *
from src.cameras.se3 import se3_log
from train import action_audit


def stats(a):
    a = np.asarray(a)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
                p95=float(np.quantile(a,.95)),maximum=float(a.max()))


def subsets(tags):
    yield 'all', np.ones(len(tags),dtype=bool)
    for tag in sorted(set(tags)):
        yield tag, tags == tag


def pose_stats(estimate,T):
    xyz = (estimate[:,:3,3]-T[:,:3,3])
    # Axis components use the principal SO(3) log of the world-frame rotation error.
    diff = torch.eye(4,dtype=T.dtype).repeat(len(T),1,1)
    diff[:,:3,:3] = estimate[:,:3,:3] @ T[:,:3,:3].transpose(-1,-2)
    phi = se3_log(diff)[:,3:] * (180/math.pi)
    deg = rotation_geodesic(estimate[:,:3,:3],T[:,:3,:3]) * (180/math.pi)
    return dict(n=len(T),translation_rmse_m=rms(xyz.norm(dim=1)),rotation_rmse_deg=rms(deg),
                **{f'{axis}_rmse_m':rms(xyz[:,j]) for j,axis in enumerate('xyz')},
                **{f'r{axis}_rmse_deg':rms(phi[:,j]) for j,axis in enumerate('xyz')})


@torch.no_grad()
def collect(method,m,train,val,windows,cfg,H_double):
    T = val['T'].float()
    tags = val['trajectory']
    base = evaluate(m,train,val,windows,full=True)
    est = m.reconstruct_pose(m(T))
    eq, motion, chart, poses = [],[],[],[]
    for tid, sel in subsets(tags):
        poses.append(dict(method=method,chart='original',trajectory=tid,k=0,measure='absolute',
                          **pose_stats(est[sel],T[sel])))
    for window in base['windows']:
        k = window['k']
        if k not in (1,3,5,8,10):
            continue
        idx, paths = windows[k]
        seq = T[idx]
        error = (transport(m,m(seq[:,0]),left_steps(seq))-m(seq[:,-1])).norm(dim=1)
        ratios = (error/base['latent']['train_centered_latent_rms']).numpy()
        span_m = (seq[:,-1,:3,3]-seq[:,0,:3,3]).norm(dim=1)
        span_deg = rotation_geodesic(seq[:,0,:3,:3],seq[:,-1,:3,:3])*180/math.pi
        prediction = est[idx]
        gt_motion = inverse(seq[:,0])@seq[:,-1]
        predicted_motion = inverse(prediction[:,0])@prediction[:,-1]
        for j, tid in enumerate(paths):
            motion.append(dict(method=method,k=k,trajectory=tid,start_frame=int(val['id'][idx[j,0]]),
                end_frame=int(val['id'][idx[j,-1]]),translation_span_m=float(span_m[j]),
                rotation_span_deg=float(span_deg[j]),normalized_orbit_error=ratios[j]))
        for tid,sel in subsets(paths):
            ref = window if tid=='all' else window['per_trajectory'][tid]
            eq.append(dict(method=method,k=k,trajectory=tid,normalized_rmse=ref['normalized_rmse'],
                raw_l2_rmse=ref['raw_l2_rmse'], **stats(ratios[sel]),
                composed_vs_direct_l2=window['composed_vs_direct_l2'] if tid=='all' else None,
                analytical_retraced_loop_l2=window['analytical_retraced_loop_l2'] if tid=='all' else None,
                encoded_turnaround_loop_rmse=window['encoded_turnaround_loop_rmse'] if tid=='all' else None))
            poses.append(dict(method=method,chart='original',trajectory=tid,k=k,measure='relative_motion',
                              **pose_stats(predicted_motion[sel],gt_motion[sel])))
            poses.append(dict(method=method,chart='original',trajectory=tid,k=k,measure='absolute_endpoint',
                              **pose_stats(prediction[sel,-1],seq[sel,-1])))
    # Compute the new discrete chart metric in float64 to minimize numerical
    # representation error in the identity and group actions.
    m = m.double()
    X = val['T']
    Z = m(X)
    values, restored = [], []
    eye = torch.eye(4,dtype=X.dtype)
    identities = (H_double==eye).flatten(1).all(1).numpy()
    eps = cfg['evaluation']['chart_relative_error_epsilon']
    for q,H in enumerate(H_double):
        targets = H @ X
        mapped = m.action(H,Z)
        error = ((m(targets)-mapped).norm(dim=1)/(mapped.norm(dim=1)+eps)).numpy()
        values.append(error)
        restored.append(inverse(H)@m.reconstruct_pose(m(targets)))
        for tid,sel in subsets(tags):
            chart.append(dict(method=method,trajectory=tid,orientation=q,identity=bool(identities[q]),**stats(error[sel])))
    data = np.stack(values)
    restore = torch.stack(restored)
    per_pose = [dict(method=method,orientation=int(i),frame=int(f),trajectory=t,error=float(value))
                for i,vals in enumerate(data) for f,t,value in zip(val['id'],tags,vals)]
    for label,mask in (('all24',np.ones(len(H_double),dtype=bool)),('nonidentity23',~identities)):
        for tid,sel in subsets(tags):
            chart.append(dict(method=method,trajectory=tid,orientation=label,identity=False,
                              **stats(data[np.ix_(mask,sel)].ravel())))
            poses.append(dict(method=method,chart=label,trajectory=tid,k=0,measure='absolute_chart_restored',
                **pose_stats(restore[mask][:,sel].flatten(0,1),X[sel].repeat(int(mask.sum()),1,1))))
    return base,eq,motion,chart,per_pose,poses


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    cfg = read(CONFIG)
    assert read(OUT/'smoke_report.json')['pass_gate']
    assets = read(OUT/'checkpoint_manifest.json')['checkpoints']
    assert [e['step'] for e in assets]==cfg['checkpoints']
    assert all(sha(ROOT/e['path'])==e['sha256'] for e in assets)
    train,val=usable_data(cfg)
    H=prior.chart_transforms(normalizer(train)['center'])
    windows=window_pool(val,'val')
    models={kind:model_from(path,train)[0].eval().requires_grad_(False) for kind,path in (
        ('C1',BASE/'C1/step5000.pt'),('C2',ROOT/assets[-1]['path']))}
    outputs = {}
    jacobian = {}
    settings=read(old.A6/'protocol.json')
    for kind,model in models.items():
        jacobian[kind]=jacobian_audit(model,val['T'])
        model.float()
        outputs[kind] = collect(kind,model,train,val,windows,cfg,H)
        jacobian[kind]['latent']=outputs[kind][0]['latent']
        jacobian[kind]['algebra']=action_audit(model,train,settings)
    for i,name in enumerate(('c1_vs_c2_equivariance.csv','equivariance_per_window.csv',
                            'c1_vs_c2_global_chart_equivariance.csv','global_chart_per_pose.csv',
                            'c1_vs_c2_pose_recovery.csv'),1):
        rows(name,outputs['C1'][i]+outputs['C2'][i])
    write('jacobian_audit.json',jacobian)
    support=read(PREFLIGHT/'support_rate_reproduction.json')
    write('support_rate_comparison.json',support)
    original_c1 = read(BASE/'C1/summary.json')['final']
    c0=read(BASE/'C0/summary.json')['final']
    c1,c2=(outputs[k][0] for k in ('C1','C2'))
    historical = {w['k']:w['normalized_rmse'] for w in original_c1['windows']}
    assert all(abs(w['normalized_rmse']-historical[w['k']])<5e-6 for w in c1['windows'])
    assert all(abs(c1['pose'][k]-original_c1['pose'][k])<5e-6 for k in ('translation_rmse_m','rotation_rmse_deg'))
    km = {kind:{w['k']:w['normalized_rmse'] for w in d['windows']} for kind,d in [('C0',c0),('C1',c1),('C2',c2)]}
    relative = {q:1-float(np.mean([km[q][k] for k in (3,5)])/np.mean([km['C0'][k] for k in (3,5)])) for q in ('C1','C2')}
    old_thresholds=settings['evaluation']['pass']
    chart = {kind:{r['trajectory']:r for r in collect[3] if r['orientation']=='all24'} for kind,collect in outputs.items()}
    assert set(chart['C1'])==set(chart['C2'])=={'all',*cfg['evaluation']['validation_trajectories']}
    pose_change = {k:c2['pose'][k]/c1['pose'][k]-1 for k in ('translation_rmse_m','rotation_rmse_deg')}
    eval_checks = dict(
        support_fixed_reference=support['augmented_reference_primary_gate'],
        chart_improvement=all(chart['C2'][t]['mean']<chart['C1'][t]['mean'] for t in chart['C1'])
            and chart['C2']['all']['p95']<chart['C1']['all']['p95'],
        k3k5_retention=all(km['C2'][k]<=km['C1'][k]<km['C0'][k] for k in (3,5)),
        historical_k3k5_gain_at_least_five_percent=relative['C2']>=old_thresholds['k3_k5_mean_gain'],
        k1_nondegradation=km['C2'][1]<=km['C1'][1]*(1+old_thresholds['mean_k1_non_degradation']),
        pose_nondegradation=all(v<=old_thresholds['mean_pose_rmse_non_degradation'] for v in pose_change.values()),
        geometry=all(j['min_rank']==6 and j['fd_max']<=settings['evaluation']['smoke']['jacobian_fd_abs'] for j in jacobian.values()),
        noncollapse=not historic_run.eval_collapse(c2,jacobian['C2']),
        validation_trajectories_complete=True)
    # B captures observed aggregate benefits that fail the stricter A gate.
    # Keep the every-trajectory chart requirement identical for A.
    aggregate_chart_gain = (chart['C2']['all']['mean'] < chart['C1']['all']['mean']
                            and chart['C2']['all']['p95'] < chart['C1']['all']['p95'])
    clearly_degraded_pose = not eval_checks['pose_nondegradation']
    outcome = 'A' if all(eval_checks.values()) else ('C' if clearly_degraded_pose or not aggregate_chart_gain else 'B')
    write('decision.json',dict(outcome=outcome,checks=eval_checks,paired_motion=km,
        historical_gain_vs_paired_C0=relative, chart_aggregate_mean_and_p95_improve=aggregate_chart_gain,pose_rmse={kind:outputs[kind][0]['pose'] for kind in outputs},
        paired_pose_relative_change=pose_change,global_chart_equal_pose_weighted=chart,
        updates=5000,advance_to_three_seeds_recommended=outcome=='A',
        office0_multiview_authorized=False,test_opened=False))
    history=read(OUT/'historical_input_manifest.json')['sha256']
    assert all(sha(ROOT/p)==h for p,h in history.items())
    assert inventory()==read(OUT/'history_metadata_before.json')
    write('protection_verification.json',dict(sha256_verified=len(history),metadata_verified=len(inventory()),
        history_unchanged=True,test_opened=False,office1_run=False))
    print('Paired evaluation done',outcome,eval_checks,flush=True)


if __name__=='__main__':
    main()
