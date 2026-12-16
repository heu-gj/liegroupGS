"""Post-hoc evaluation of sealed Step5B pose states."""
from collections import defaultdict
import math

from pilot import *

METRICS = ('translation_ATE_RMSE_m','rotation_ATE_RMSE_deg','RPE_translation_RMSE_m','RPE_rotation_RMSE_deg')


def rmse(v):
    return float(np.sqrt(np.mean(np.square(v))))


def trajectory_scores(sealed,og,poses):
    rows=[]
    offsets=[]
    reference=np.load(STEP5A/'observations/trajectory_results.npz',allow_pickle=False)
    old={(r['split'],r['trajectory_id']):r for r in read_csv(STEP5A/'pose_graph_trajectory_metrics.csv')}
    base_errors=[]
    for (seed,method),state in sealed.items():
        for (split,traj),graph in og.items():
            record=state[traj]
            ids,init,edges=graph
            assert record['ids']==ids and record['edge_ids']==[e['edge_id'] for e in edges]
            assert np.array_equal(init.numpy(),record['initial'])
            X=np.asarray(record['poses'])
            info=record['optimizer']
            metric=step5a.metrics(method,split,traj,ids,X,poses[split])
            if method=='P0':
                base_errors.append(float(np.max(np.abs(X-reference[f'{split}_{traj}_pose_graph']))))
                assert np.allclose(X,reference[f'{split}_{traj}_pose_graph'],atol=1e-6,rtol=0),traj
                for k in METRICS:
                    if metric[k] is not None:
                        assert abs(metric[k]-float(old[split,traj][k]))<1e-5,(traj,k)
            rows.append(dict(seed=seed,**metric,success=info['success'],status=info['status'],
                seconds=info['seconds'],nfev=info['nfev'],graph_rank=info.get('rank'),graph_columns=info.get('columns')))
            ids_to_idx={n:k for k,n in enumerate(ids)}
            accepted={(e['frame_i'],e['frame_j']) for e in edges}
            gt=np.stack([poses[split][i] for i in ids])
            for offset in (1,2,3):
                if len(ids)<=offset:
                    continue
                pair_ids=list(zip(ids,ids[offset:]))
                GP=step5a.np_relative(gt[:-offset],gt[offset:])
                PP=step5a.np_relative(X[:-offset],X[offset:])
                err=step5a.np_log(step5a.np_inv(GP)@PP)
                rot=step5a.rot_error_deg(GP[:,:3,:3],PP[:,:3,:3])
                for index,(i,j) in enumerate(pair_ids):
                    offsets.append(dict(seed=seed,method=method,split=split,trajectory_id=traj,offset=offset,
                        frame_i=i,frame_j=j,observed_edge_in_solver=(i,j) in accepted,
                        translation_rpe_m=float(np.linalg.norm(err[index,:3])),rotation_rpe_deg=float(rot[index])))
    return rows,offsets,max(base_errors)


def representation_scores(poses):
    lat,eq={},{}
    all_edges=read_json(OBS)['edges']
    for seed in SEEDS:
        c=models(seed)
        for method,lc in c.items():
            lat[f'{seed}/{method}']={}
            eq[f'{seed}/{method}']={}
            model=lc.model
            for split,data in poses.items():
                T=torch.from_numpy(np.stack(list(data.values())))
                stats=spectrum(model,T)
                sampled=torch.linspace(0,len(T)-1,8).long()
                jac=[]
                for ix in sampled:
                    J=torch.autograd.functional.jacobian(lambda v:model(T[ix]@se3_exp(v)),torch.zeros(6,dtype=T.dtype))
                    sv=torch.linalg.svdvals(J)
                    sv_scaled=torch.linalg.svdvals(J*SCALE)
                    jac.append(dict(frame_id=list(data)[int(ix)],rank=int((sv>1e-7).sum()),
                                    singular=sv.tolist(),scaled_condition=float(sv_scaled[0]/sv_scaled[-1]),
                                    column_norm=J.norm(dim=0).tolist()))
                lat[f'{seed}/{method}'][split]=dict(**stats,jacobians=jac,train_calibration_scale=lc.scale)
                sub={}
                for off in (0,1,2,3):
                    e=[v for v in all_edges if v['split']==split and (off==0 or v['temporal_offset']==off)]
                    Ti=torch.from_numpy(np.stack([data[v['frame_i']] for v in e]))
                    Tj=torch.from_numpy(np.stack([data[v['frame_j']] for v in e]))
                    zi,zj=model(Ti),model(Tj)
                    diff=model.action(Tj@inverse(Ti),zi)-zj
                    obs=tensors(e)
                    chart=model(lc.anchor@obs)
                    chart_delta=chart-model(lc.anchor)
                    chart_resid=lc.act(obs)-chart
                    norm=lambda x:float(x.square().sum(-1).mean().sqrt())
                    sub[str(off)]=dict(count=len(e),gt_endpoint_action_relative=norm(diff)/norm(zj-zi),
                        gt_endpoint_absolute_rmse_per_coordinate=norm(diff)/4,
                        rgbd_chart_action_relative=norm(chart_resid)/norm(chart_delta),
                        rgbd_chart_closure_in_train_scale=norm(chart_resid)/lc.scale,
                        comparison='same archived formal action diagnostic on B and C. B action excluded from graph and its historical loss.')
                eq[f'{seed}/{method}'][split]=sub
    return lat,eq


def aggregate(rows,offsets):
    seeds=[]
    offset_summary=[]
    for seed in SEEDS:
        for method in METHODS:
            for split in ('train','val'):
                subset=[r for r in rows if (r['seed'],r['method'],r['split'])==(seed,method,split)]
                solvable=[r for r in subset if r['recovered_frames']>1]
                values={m:float(np.mean([r[m] for r in subset if r[m] is not None])) for m in METRICS}
                seeds.append(dict(seed=seed,method=method,split=split,**values,
                    trajectories=len(subset),successful_solves=sum(r['success'] for r in subset),
                    attempted_solves=len(solvable),seconds=sum(r['seconds'] for r in subset),
                    p0_shared_timing=method=='P0'))
                for offset in (1,2,3):
                    by=defaultdict(list)
                    for r in offsets:
                        if (r['seed'],r['method'],r['split'],r['offset'])==(seed,method,split,offset):
                            by[r['trajectory_id']].append(r)
                    offset_summary.append(dict(seed=seed,method=method,split=split,offset=offset,trajectories=len(by),
                        evaluated_pairs=sum(map(len,by.values())),
                        observed_edges=sum(q['observed_edge_in_solver'] for group in by.values() for q in group),
                        translation_rpe_rmse_m=float(np.mean([rmse([q['translation_rpe_m'] for q in g]) for g in by.values()])),
                        rotation_rpe_rmse_deg=float(np.mean([rmse([q['rotation_rpe_deg'] for q in g]) for g in by.values()]))))
    comparison=[]
    values={}
    for method in METHODS:
        for split in ('train','val'):
            group=[r for r in seeds if r['method']==method and r['split']==split]
            base=[r for r in seeds if r['method']=='P0' and r['split']==split]
            normal=[r for r in seeds if r['method']=='P2' and r['split']==split]
            for k in METRICS:
                x=np.array([r[k] for r in group])
                y=np.array([r[k] for r in base])
                b=np.array([r[k] for r in normal])
                comparison.append(dict(split=split,method=method,metric=k,mean=x.mean(),seed_sd=x.std(ddof=1),
                    delta_vs_p0_mean=(x-y).mean(),delta_vs_p0_sd=(x-y).std(ddof=1),
                    delta_vs_p2_mean=(x-b).mean(),delta_vs_p2_sd=(x-b).std(ddof=1)))
                values[split,method,k]=x
    return seeds,comparison,values,offset_summary


def decision(values,rows,eq,protocol):
    rule=protocol['decision']
    t,r=METRICS[:2]
    comparisons={}
    for ref in ('P0','P2'):
        gains={k:1-values['val','P1',k]/values['val',ref,k] for k in (t,r)}
        eligible={}
        for primary,other in ((t,r),(r,t)):
            hits=int(np.sum((gains[primary]>=rule['gain_min'])&(gains[other]>=-rule['other_ate_max_degradation'])))
            eligible[primary]=dict(qualifies=bool(hits>=2 and gains[primary].mean()>=rule['gain_min']
                and gains[other].mean()>=-rule['other_ate_max_degradation']),passing_seed_count=hits)
        comparisons[ref]=dict(gains={k:v.tolist() for k,v in gains.items()},criteria=eligible,
                              passed=any(v['qualifies'] for v in eligible.values()))
    improved_eq=sum(eq[f'{s}/P1']['val']['0']['gt_endpoint_action_relative'] <
                    eq[f'{s}/P2']['val']['0']['gt_endpoint_action_relative'] for s in SEEDS)
    severe=any(r['split']=='val' and (not r['success'] or r['graph_rank']!=r['graph_columns']) for r in rows)
    severe |= any(np.mean(gain)<-rule['severe_ate_degradation_fraction'] for gain in comparisons['P0']['gains'].values())
    if severe:
        code='D'
    elif comparisons['P0']['passed']:
        code='A' if comparisons['P2']['passed'] else 'B'
    else:
        code='C' if improved_eq>=2 else 'D'
    return dict(code=code,comparisons=comparisons,representation_eq_wins=improved_eq,severe=bool(severe))


def main():
    protocol=verified()
    lock=read_json(OUT/'optimization_lock.json')
    assert lock['frozen_before_validation_GT'] and sha256(OUT/'checkpoint_manifest.json')==lock['checkpoint_manifest_sha256']
    sealed={}
    for name,entry in read_json(OUT/'checkpoint_manifest.json').items():
        p=OUT/'checkpoints'/f'{name}.json'
        assert sha256(p)==entry['sha256']
        x=read_json(p)
        sealed[x['seed'],x['method']]=x['graphs']
    assert set(sealed)=={(s,m) for s in SEEDS for m in METHODS}
    groups,graphs=inputs()
    poses={split:allowed_gt(groups,split) for split in ('train','val')}
    rows,offsets,parity=trajectory_scores(sealed,graphs,poses)
    seeds,comp,values,offset_summary=aggregate(rows,offsets)
    lat,eq=representation_scores(poses)
    outcome=decision(values,rows,eq,protocol)
    for path,data in [('per_trajectory_results.csv',rows),('per_pair_rpe.csv',offsets),
                      ('offset_comparison.csv',offset_summary),('seed_summary.csv',seeds),('main_comparison.csv',comp)]:
        write_csv(OUT/path,data)
    write_json(OUT/'latent_diagnostics.json',lat)
    write_json(OUT/'equivariance_diagnostics.json',eq)
    write_json(OUT/'summary.json',dict(outcome=outcome,step5a_p0_max_pose_element_delta=parity,
        validation=[r for r in comp if r['split']=='val'],
        optimization_lock_sha256=sha256(OUT/'optimization_lock.json'),
        training_graph_notes='Step5A baseline limits: 3 incomplete chains included in matched train metrics, including one anchor-only trajectory. Successful validation graph counts reported per seed.'))
    lines=['# Step5B 诊断','',f"预注册结论 **{outcome['code']}**。三条 office_0 验证轨迹等权平均。",'',
           '|组|平移 ATE m|旋转 ATE °|平移 RPE m|旋转 RPE °|','|---|---:|---:|---:|---:|']
    for m in METHODS:
        formatted=[f"{values['val',m,k].mean():.6f} ± {values['val',m,k].std(ddof=1):.6f}" for k in METRICS]
        lines.append('|'+m+'|'+'|'.join(formatted)+'|')
    lines.extend(['',f'P0 复算与 Step5A 原始轨迹的矩阵逐元素最大差 {parity:.2e}。',
        '三组使用同一链前缀、相同 RGB-D 边及第一帧锚定。Train 中历史三条断链继续按原覆盖报告，包含仅有锚点的轨迹。验证三条轨迹均按 15 帧评价。',
        f"相同 GT 端点几何探针上，C 的归一化等变误差低于 B 的配对种子数为 {outcome['representation_eq_wins']}/3。",
        '模型等变误差与图中的定位误差分别统计。P1 的群作用闭合误差可在物理残差为零时产生梯度，P2 的重编码在此时闭合。若定位未达门槛，这一偏差是一个可检验的解释，当前实验没有独立识别其因果贡献。',
        'B/C 效果差异同时来自历史训练的等变监督和运行时群作用。本实验只有一个场景和三条验证轨迹，三个种子共享同一个物理基线。',
        '本轮结束于 pose graph，Step5C 和 3DGS 状态为未启动。'])
    (OUT/'diagnosis.md').write_text('\n'.join(lines)+'\n')
    verified()
    required=['protocol_lock.json','implementation_audit.md','smoke_report.md','training_config.json','training_logs',
              'checkpoints','per_trajectory_results.csv','seed_summary.csv','main_comparison.csv','latent_diagnostics.json',
              'equivariance_diagnostics.json','diagnosis.md','checkpoint_manifest.json','offset_comparison.csv']
    assert all((OUT/p).exists() for p in required)
    write_json(OUT/'delivery_verification.json',dict(passed=True,required_artifacts=required,
        protected_source_files=len(read_json(OUT/'source_hashes.json')),historical_inputs_changed=[],
        checkpoints_verified=len(sealed),test_records_decoded=False,test_image_depth_reads=0,
        validation_GT_use='diagnostic only after optimization seal',network_updates=0,GPU=False,
        frozen_edge_sha256=EDGE_SHA,step5a_p0_max_pose_element_delta=parity))
    print(outcome,flush=True)


if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    main()
