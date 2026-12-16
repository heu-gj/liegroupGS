"""Solve frozen validation weights first, then read val GT once for scoring."""
from collections import defaultdict
from itertools import product
import math
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from fit_heads import (
    BASE, METHODS, NAME, OUT, ROOT, SEEDS, SIX, WeightedPoseGraph, energies, os,
    pilot, sealed_heads, stat_inventory, table, verify_sources, write,
)

METRICS=('translation_ATE_RMSE_m','rotation_ATE_RMSE_deg','RPE_translation_RMSE_m','RPE_rotation_RMSE_deg')
PRIMARY,SECONDARY=METRICS[:2]


def locked_predictions():
    manifest=sealed_heads()
    lock=pilot.read_json(OUT/'prediction_lock.json')
    assert pilot.sha256(OUT/'heads_lock.json')==lock['head_lock_sha256']
    assert pilot.sha256(OUT/'variance_predictions.csv')==lock['predictions_sha256']
    assert not lock['validation_GT_read']
    predictions=pilot.read_csv(OUT/'variance_predictions.csv')
    assert len(predictions)==999
    out={}
    for r in predictions:
        seed=int(r['seed'])
        name=f"{seed}_{r['method']}"
        assert r['head_sha256']==manifest[name]['sha256']
        key=(seed,r['method'],r['edge_id'])
        assert key not in out
        v,w=float(r['predicted_variance']),float(r['edge_weight'])
        assert np.isfinite(v) and np.isfinite(w) and v>0 and w>0 and w==1/v
        out[key]=(v,w)
    return out


def geometry():
    return pilot.inputs()


def solve(weights,graphs):
    baseline=pilot.STEP5A
    gold_cost={r['trajectory_id']:float(r['cost']) for r in pilot.read_csv(baseline/'jacobian_observability.csv') if r['split']=='val'}
    states=[]
    audit=[]
    parity=[]
    with np.load(baseline/'observations/trajectory_results.npz',allow_pickle=False) as frozen:
        for seed,method in [(0,'P0'),*product(SEEDS,METHODS)]:
            for (split,traj),(ids,initial,edges) in graphs.items():
                if split!='val':
                    continue
                start=time.perf_counter()
                obs=[dict(e,edge_weight=1. if method=='P0' else weights[seed,method,e['edge_id']][1]) for e in edges]
                graph=WeightedPoseGraph(dict(zip(ids,initial.numpy())),obs)
                assert graph.ids==ids and [e['edge_id'] for e in graph.used]==[e['edge_id'] for e in edges]
                try:
                    X,fit=graph.solve()
                    assert fit.success and np.isfinite(fit.jac).all() and np.isfinite(X).all()
                    assert np.array_equal(X[0],np.eye(4))
                    R=X[:,:3,:3]
                    assert np.max(np.abs(R.transpose(0,2,1)@R-np.eye(3)))<1e-8
                    assert np.max(np.abs(np.linalg.det(R)-1))<1e-8
                    cost0=graph.objective(graph.zero)
                    cost=graph.objective(fit.x)
                    assert cost<=cost0+1e-12 and abs(cost-fit.cost)<1e-9*max(cost,1.)
                    before=graph.residual(graph.zero).reshape(-1,6)
                    after=graph.residual(fit.x).reshape(-1,6)
                    sv=np.linalg.svd(fit.jac,compute_uv=False)
                    rank=int(np.linalg.matrix_rank(fit.jac))
                    assert rank==fit.jac.shape[1]
                    if method=='P0':
                        gold=frozen[f'val_{traj}_pose_graph']
                        delta=float(np.max(np.abs(X-gold)))
                        cost_diff=abs(cost-gold_cost[traj])/abs(gold_cost[traj])
                        parity.append(dict(traj=traj,pose_matrix_abs_delta=delta,cost_relative_delta=cost_diff))
                        assert delta<=1e-6 and cost_diff<=1e-6
                    states.append(dict(seed=seed,method=method,trajectory=traj,ids=ids,poses=X.tolist()))
                    audit.append(dict(seed=seed,method=method,trajectory=traj,nodes=len(ids),edges=len(edges),edge_ids=[e['edge_id'] for e in edges],
                        anchor_frame=ids[0],converged=True,status=fit.status,function_evaluations=fit.nfev,jacobian_evaluations=fit.njev,
                        normalized_unweighted_initial_rmse=float(np.sqrt(np.mean(before**2))),
                        normalized_unweighted_final_rmse=float(np.sqrt(np.mean(after**2))),
                        physical_initial_residual=before.tolist(),physical_final_residual=after.tolist(),
                        initial_weighted_cost=cost0,final_weighted_cost=cost,weighted_jacobian_rank=rank,
                        weighted_jacobian_cols=fit.jac.shape[1],weighted_jacobian_condition=float(sv[0]/sv[-1]),
                        seconds=time.perf_counter()-start))
                except Exception as err:
                    write('solver_stopped.json',dict(trajectory=traj,method=method,seed=seed,reason=repr(err),
                        completed=audit,validation_GT_read=False))
                    raise
            print(seed,method,'all three trajectories solved',flush=True)
    write('graph_solutions.json',states)
    write('solver_audit.json',dict(solves=audit,baseline_pose_and_cost_parity=parity,all_converged=True))
    write('solve_lock.json',dict(states_sha256=pilot.sha256(OUT/'graph_solutions.json'),
        audit_sha256=pilot.sha256(OUT/'solver_audit.json'),prediction_lock_sha256=pilot.sha256(OUT/'prediction_lock.json'),
        validation_GT_read=False))


def uncertainty(weights,groups):
    edges=[e for e in pilot.read_json(pilot.OBS)['edges'] if e['split']=='val']
    y=energies(groups,edges,'val')
    tids=np.array([e['trajectory_id'] for e in edges])
    manifest=sealed_heads()
    constant=pilot.read_json(OUT/'heads_lock.json')['train_constant_variance']
    rows=[]
    calibr=[]
    distrib=[]
    per_edge=[]
    for seed,method in [(0,'TrainConstant'),*product(SEEDS,METHODS)]:
        if method=='TrainConstant':
            v=np.full(len(edges),constant)
        else:
            v=np.asarray([weights[seed,method,e['edge_id']][0] for e in edges])
        w=1/v
        nll=.5*(y/v+6*np.log(v))
        bins=np.zeros(len(v),int) if method=='TrainConstant' else np.digitize(v,manifest[f'{seed}_{method}']['bins'])
        for t in ['all',*sorted(set(tids))]:
            mask=np.ones(len(v),bool) if t=='all' else tids==t
            corr=spearmanr(v[mask],y[mask]).statistic if method!='TrainConstant' else None
            rows.append(dict(seed=seed,method=method,trajectory=t,edge_count=int(mask.sum()),
                nll=float(np.mean(nll[mask])),spearman=float(corr) if corr is not None and np.isfinite(corr) else None,
                mean_predicted_variance=float(np.mean(v[mask])),mean_target_variance=float(np.mean(y[mask]/6))))
            if method in METHODS:
                q=np.quantile(w[mask],[0,.05,.5,.95,1])
                distrib.append(dict(seed=seed,method=method,trajectory=t,edge_count=int(mask.sum()),
                    min=q[0],p05=q[1],median=q[2],p95=q[3],max=q[4],mean=w[mask].mean()))
            for i in range(1 if method=='TrainConstant' else 5):
                selected=mask&(bins==i)
                n=int(selected.sum())
                calibr.append(dict(seed=seed,method=method,trajectory=t,bin=i,edge_count=n,
                    mean_predicted_variance=float(np.mean(v[selected])) if n else None,
                    mean_target_variance=float(np.mean(y[selected]/6)) if n else None))
        for e,vv,ee,nn in zip(edges,v,y,nll):
            per_edge.append(dict(seed=seed,method=method,edge_id=e['edge_id'],trajectory=e['trajectory_id'],
                predicted_variance=vv,target_variance=ee/6,energy=ee,nll=nn))
    table('uncertainty_by_trajectory.csv',rows)
    table('uncertainty_calibration.csv',calibr)
    table('edge_weight_distribution.csv',distrib)
    table('variance_evaluation_per_edge.csv',per_edge)
    return rows,calibr


def pose_scores(groups):
    lock=pilot.read_json(OUT/'solve_lock.json')
    assert not lock['validation_GT_read']
    assert pilot.sha256(OUT/'graph_solutions.json')==lock['states_sha256']
    assert pilot.sha256(OUT/'solver_audit.json')==lock['audit_sha256']
    assert pilot.sha256(OUT/'prediction_lock.json')==lock['prediction_lock_sha256']
    gt=pilot.allowed_gt(groups,'val')
    frozen={r['trajectory_id']:r for r in pilot.read_csv(pilot.STEP5A/'pose_graph_trajectory_metrics.csv') if r['split']=='val'}
    rows=[]
    parity=[]
    for g in pilot.read_json(OUT/'graph_solutions.json'):
        traj=g['trajectory']
        result=pilot.step5a.metrics(g['method'],'val',traj,g['ids'],np.asarray(g['poses']),gt)
        row=dict(seed=g['seed'],trajectory=traj,**result)
        rows.append(row)
        if g['method']=='P0':
            diffs={k:abs(row[k]-float(frozen[traj][k])) for k in METRICS}
            assert all(d<=1e-6 for d in diffs.values())
            parity.append(dict(trajectory=traj,absolute_delta=diffs))
    write('unit_weight_score_parity.json',dict(passed=True,rows=parity))
    table('per_trajectory_results.csv',rows)
    return rows


def summaries(pos,unc):
    seeds=[]
    macro=[]
    for m in ('P0',*METHODS,'TrainConstant'):
        arr=[]
        for s in ((0,) if m in ('P0','TrainConstant') else SEEDS):
            p=[r for r in pos if r['method']==m and r['seed']==s]
            u=[r for r in unc if r['method']==m and r['seed']==s and r['trajectory']!='all']
            row=dict(seed=s,method=m)
            for k in (*METRICS,'nll','spearman','mean_predicted_variance','mean_target_variance'):
                values=[r[k] for r in (p if k in METRICS else u) if r.get(k) is not None]
                row[k]=float(np.mean(values)) if values else None
            arr.append(row)
            seeds.append(row)
        row=dict(method=m)
        for k in (*METRICS,'nll','spearman','mean_predicted_variance','mean_target_variance'):
            x=[r[k] for r in arr if r[k] is not None]
            row[k]=float(np.mean(x)) if x else None
            row[k+'_sd']=float(np.std(x,ddof=1)) if len(x)>1 else None
        macro.append(row)
    return seeds,macro


def decide(pos,unc,seeds):
    ps={(r['seed'],r['method'],r['trajectory']):r for r in pos}
    ts=sorted({r['trajectory'] for r in pos})
    data={(r['seed'],r['method']):r for r in seeds}
    def contrast(method,ref,threshold):
        seed_gain=[]
        route_gain=[]
        for s in SEEDS:
            seed_gain.append({k:1-data[s,method][k]/data[s if ref!='P0' else 0,ref][k] for k in (PRIMARY,SECONDARY)})
        for t in ts:
            route_gain.append({k:1-np.mean([ps[s,method,t][k] for s in SEEDS])/
                np.mean([ps[s if ref!='P0' else 0,ref,t][k] for s in SEEDS]) for k in (PRIMARY,SECONDARY)})
        mean={k:float(np.mean([r[k] for r in seed_gain])) for k in (PRIMARY,SECONDARY)}
        nseed=sum(r[PRIMARY]>0 for r in seed_gain)
        nroute=sum(r[PRIMARY]>0 for r in route_gain)
        good=(mean[PRIMARY]>=threshold and mean[PRIMARY]>0 and mean[SECONDARY]>=-.02 and
              nseed>=2 and nroute>=2 and all(r[SECONDARY]>=-.02 for r in seed_gain+route_gain))
        return dict(qualified=bool(good),seed_gains=dict(zip(map(str,SEEDS),seed_gain)),trajectory_gains=dict(zip(ts,route_gain)),
                    average_relative_gain=mean,positive_seed_count=nseed,positive_trajectory_count=nroute)
    comparisons={f'{m}_vs_P0':contrast(m,'P0',.05) for m in METHODS}
    for m,r in [('M3','M2'),('M3','M1'),('M2','M1')]:
        comparisons[f'{m}_vs_{r}']=contrast(m,r,0.)
    uq={}
    for m,ref in [*[(m,'TrainConstant') for m in METHODS],('M2','M1'),('M3','M2'),('M3','M1')]:
        diffs=[data[s,m]['nll']-data[s if ref!='TrainConstant' else 0,ref]['nll'] for s in SEEDS]
        uq[f'{m}_vs_{ref}']=dict(mean_nll_delta=float(np.mean(diffs)),nll_seed_wins=sum(x<0 for x in diffs),
                                paired_advantage=bool(np.mean(diffs)<0 and sum(x<0 for x in diffs)>=2))
    a=all(comparisons[f'M3_vs_{ref}']['qualified'] for ref in ('P0','M1','M2'))
    b=any(comparisons[f'{m}_vs_P0']['qualified'] for m in METHODS)
    code='A' if a else 'B' if b else 'C' if uq['M3_vs_M2']['paired_advantage'] else 'D'
    return dict(decision=code,localization=comparisons,uncertainty=uq,primary=PRIMARY,secondary=SECONDARY)


def figures(pos,weights,calibr,seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figures=OUT/'figures'
    figures.mkdir()
    mm=('P0',*METHODS)
    colors=dict(P0='0.45',M1='#1b8a79',M2='#375b9f',M3='#9f437a')
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(figures/f'{name}.png',dpi=160)
        plt.close(fig)

    fig,axs=plt.subplots(1,3,figsize=(12,3.8))
    for a,m in zip(axs,METHODS):
        subset=[r for r in calibr if r['method']==m and r['trajectory']=='all' and r['edge_count']]
        limits=[v for r in subset for v in (r['mean_predicted_variance'],r['mean_target_variance'])]
        low,high=min(limits)*.75,max(limits)*1.3
        a.plot([low,high],[low,high],'k:',label='Perfect calibration')
        for s in SEEDS:
            data=[r for r in subset if r['seed']==s]
            a.plot([r['mean_predicted_variance'] for r in data],[r['mean_target_variance'] for r in data],'o-',label=f'Seed {s}')
        a.set(xscale='log',yscale='log',xlabel='Predicted variance',ylabel='Mean squared error per DOF',title=m)
        a.legend(fontsize=7)
    save(fig,'uncertainty_calibration')

    fig,a=plt.subplots(figsize=(8,4))
    for method in METHODS:
        for i,s in enumerate(SEEDS):
            v=np.sort([w for (seed,m,_),(var,w) in weights.items() if seed==s and m==method])
            a.plot(v,np.arange(1,len(v)+1)/len(v),color=colors[method],linestyle=('-', '--', ':')[i],
                   label=f'{method} seed{s}')
    a.set(xscale='log',xlabel='Edge precision (inverse variance)',ylabel='Empirical CDF')
    a.legend(ncol=3,fontsize=7)
    save(fig,'edge_weight_distribution')

    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for a,key,unit in zip(axes,(PRIMARY,SECONDARY),('m','deg')):
        vals=[[x[key] for x in seeds if x['method']==m] for m in mm]
        a.bar(mm,[np.mean(v) for v in vals],yerr=[np.std(v,ddof=1) if len(v)>1 else 0 for v in vals],
              color=[colors[m] for m in mm],capsize=4)
        for x,v in enumerate(vals):
            a.scatter(np.full(len(v),x),v,s=10,c='black')
        a.set_ylabel(f"Validation {'translation' if key==PRIMARY else 'rotation'} ATE RMSE ({unit})")
    save(fig,'validation_ate_comparison')

    fig,axes=plt.subplots(2,3,figsize=(12,6),sharey='row')
    names=sorted({r['trajectory'] for r in pos})
    for i,(k,u) in enumerate(((PRIMARY,'m'),(SECONDARY,'deg'))):
        for j,t in enumerate(names):
            ax=axes[i,j]
            for n,m in enumerate(mm):
                p=[r[k] for r in pos if r['method']==m and r['trajectory']==t]
                ax.scatter(n+np.linspace(-.09,.09,len(p)),p,color=colors[m],s=27)
                ax.scatter(n,np.mean(p),color='k',marker='_',s=100)
            ax.set(xticks=range(4),xticklabels=mm,title=t,ylabel=f'ATE RMSE ({u})')
    save(fig,'per_trajectory_ate')

    fig,axes=plt.subplots(1,2,figsize=(9,3.8))
    for a,k,u in zip(axes,(PRIMARY,SECONDARY),('m','deg')):
        for m in METHODS:
            a.plot(SEEDS,[r[k] for r in seeds if r['method']==m],'o-',color=colors[m],label=m)
        a.axhline(next(r[k] for r in seeds if r['method']=='P0'),color=colors['P0'],linestyle=':',label='P0')
        a.set(xticks=SEEDS,xlabel='Paired seed',ylabel=f'Validation macro ATE RMSE ({u})')
        a.legend(fontsize=8)
    save(fig,'seed_stability')


def report(d,macro,unc):
    rows=['# Step5B-2V 诊断','',f"预注册判定 **{d['decision']}**。平移 ATE 为预注册主轴。三条 office_0 验证轨迹等权，学习方法再对三个种子等权。",'',
          '|组|平移 ATE m|旋转 ATE °|平移 RPE m|旋转 RPE °|NLL|Spearman|','|---|---:|---:|---:|---:|---:|---:|']
    for row in macro:
        formatted=['—' if row[k] is None else f"{row[k]:.5f}" for k in (*METRICS,'nll','spearman')]
        rows.append('|'+row['method']+'|'+'|'.join(formatted)+'|')
    rows.extend(['','配对对照中的百分比为改善量。','',
                 '|对照|平移 ATE 改善|旋转 ATE 改善|平移改善种子/轨迹|通过锁定判据|',
                 '|---|---:|---:|---:|---|'])
    for name,x in d['localization'].items():
        g=x['average_relative_gain']
        rows.append(f"|{name}|{g[PRIMARY]:+.2%}|{g[SECONDARY]:+.2%}|{x['positive_seed_count']}/3、{x['positive_trajectory_count']}/3|{'是' if x['qualified'] else '否'}|")
    rows.extend(['','|不确定性对照|NLL 配对差值|改善种子|','|---|---:|---:|'])
    for k,x in d['uncertainty'].items():
        rows.append(f"|{k}|{x['mean_nll_delta']:+.5f}|{x['nll_seed_wins']}/3|")
    best_nll=min((r for r in macro if r['method'] in METHODS),key=lambda r:r['nll'])['method']
    best_t=min((r for r in macro if r['method'] in ('P0',*METHODS)),key=lambda r:r[PRIMARY])['method']
    best_r=min((r for r in macro if r['method'] in ('P0',*METHODS)),key=lambda r:r[SECONDARY])['method']
    rows.extend(['',f'验证宏平均 NLL 最低组为 {best_nll}，最低平移 ATE 为 {best_t}，最低旋转 ATE 为 {best_r}。',
        'NLL 省略共同加性常数，数值可为负。TrainConstant 用训练边平均误差能量除以六作为同方差参照。Spearman 对常数预测无定义。校准箱边界使用各头训练预测的五分位，验证只用于计数及评价。',
        '所有 30 个验证图求解都用相同 Chain、111 条观测、首帧锚定和物理目标。头和预测权重、图解逐阶段封存。P0 的数值与历史基线一致。各方法加权总代价的量纲和权重分布不同，定位比较使用 GT 后评分的同一 ATE/RPE。',
        '三种子和三条轨迹来自同一办公场景。各边和轨迹内相机相关，配对描述统计不能代替新场景验证。',
        {'A':'支持安排独立的更广泛复核。后续 3DGS 仍需单独审批和实验。',
         'B':'保留产生定位收益的质量加权方法。当前证据不足以把收益归因于 Deep Lie。',
         'C':'保留不确定性预测改善的结果。本轮没有达到预设的定位收益，建议停在观测加权验证阶段。',
         'D':'未得到达到门槛的定位收益或 M3 对 M2 的配对 NLL 改善。建议停止当前观测感知集成分支。'}[d['decision']],
        '本轮停止在 Pose Graph Pilot。Deep Lie 编码器保持冻结，未读取 test 或运行 3DGS。'])
    (OUT/'diagnosis.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    start=time.perf_counter()
    protocol=verify_sources()
    weights=locked_predictions()
    groups,graphs=geometry()
    solve(weights,graphs)
    pos=pose_scores(groups)
    unc,calibr=uncertainty(weights,groups)
    seeds,macro=summaries(pos,unc)
    decision=decide(pos,unc,seeds)
    table('seed_comparison.csv',seeds)
    table('main_comparison.csv',macro)
    write('decision.json',decision)
    write('summary.json',dict(decision=decision,macro=macro,seed_scores=seeds))
    figures(pos,weights,calibr,seeds)
    report(decision,macro,unc)
    verify_sources()
    sealed_heads()
    locked_predictions()
    before=pilot.read_json(OUT/'protected_metadata_before.json')
    after=stat_inventory()
    changed=[p for p in before.keys()|after.keys() if before.get(p)!=after.get(p)]
    assert not changed,changed
    required=['protocol_lock.json','protocol_addendum.md','feature_mapping_audit.json','training_supervision_audit.json',
        'head_checkpoint_manifest.json','variance_predictions.csv','edge_weight_distribution.csv','uncertainty_calibration.csv',
        'per_trajectory_results.csv','seed_comparison.csv','main_comparison.csv','solver_audit.json','decision.json','diagnosis.md']
    assert all((OUT/p).is_file() for p in required) and len(list((OUT/'figures').glob('*.png')))==5
    artifacts=[x for x in OUT.rglob('*') if x.is_file()]
    write('delivery_verification.json',dict(passed=True,protection_metadata_count=len(after),
        protected_sha256_count=len(protocol['source_hashes']),historical_changes=changed,
        test_pose_records_decoded=0,test_data_files_opened=0,encoder_updates=0,head_checkpoints=9,
        predicted_weights_verified=len(weights),cpu_threads=2,eval_wall_seconds=time.perf_counter()-start,
        artifacts={str(x.relative_to(OUT)):pilot.sha256(x) for x in artifacts}))
    print('DECISION',decision['decision'],flush=True)


if __name__=='__main__':
    main()
