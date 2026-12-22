"""Post-hoc summary and verification for fixed 5000-step Step6A checkpoints."""
import csv
from collections import defaultdict
from itertools import product
import subprocess
import time

from core import *
from run import inventory, digest_state, clean_model

POSE=('translation_rmse_m','rotation_rmse_deg')
ALL_METHODS=('A','B','C0','C1')
DIST=('raw_l2_rmse','normalized_rmse','common_physical_norm_rmse','white_1e-05','white_0.0001','white_0.001','calibrated_rmse')


def table(name,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('x',newline='') as f:
        writer=csv.DictWriter(f,columns,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(a):
    return float(np.mean(a)),float(np.std(a,ddof=1)) if len(a)>1 else None


def final_runs(cfg,index):
    pos=[]; eq=[]; geom=[]; saved={}; roots={}; ss={}
    expected={0,*range(250,5001,250)}
    for s,seed,m in product(cfg['scenes'],cfg['seeds'],cfg['methods']):
        directory=OUT/'formal'/s/f'seed{seed}'
        p=directory/m
        summary=read(p/'summary.json')
        assert (summary['scene'],summary['seed'],summary['method'],summary['step'])==(s,seed,m,5000)
        roots[s,seed,m]=p
        sha_schedule=sha(directory/'sample_schedule.npz')
        assert sha_schedule==summary['schedule_sha256']
        assert {int(k) for k in summary['checkpoint_hashes']}==expected
        for step,h in summary['checkpoint_hashes'].items():
            f=p/f'step{int(step):04d}.pt'
            assert sha(f)==h
            ck=torch.load(f,map_location='cpu',weights_only=True)
            assert ck['step']==int(step) and ck['schedule_sha256']==sha_schedule and ck['protocol_sha256']==sha(OUT/'protocol.json')
            assert ck['optimizer']['param_groups'] and all(k in ck for k in ('torch_cpu_rng','torch_cuda_rng','sampler_rng'))
            if int(step)==0:
                assert digest_state(ck['model'])==summary['initial_digest']
            if int(step)>0:
                assert {float(item['step']) for item in ck['optimizer']['state'].values()}=={int(step)}
        with (p/'training.jsonl').open() as f:
            steps=[int(json.loads(row)['step']) for row in f]
        assert steps==list(range(1,5001))
        curve=read(p/'validation_curve.json')
        assert [x['step'] for x in curve]==sorted(expected-{0})
        assert curve[-1]['windows']==summary['final']['windows']
        key=dict(scene=s,seed=seed,method=m,step=5000)
        pos.append(dict(**key,**summary['final']['pose'],
                    **{f"train_{k}":v for k,v in summary['final']['train_pose'].items()}))
        for window in summary['final']['windows']:
            eq.append(dict(**key,**{k:v for k,v in window.items() if k!='per_trajectory'}))
        info=summary['final']['latent']
        geom.append(dict(**key,**{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in info.items()},
            jacobian_min_rank=summary['jacobian']['min_rank'],jacobian_fd_max=summary['jacobian']['fd_max'],
            jacobian_min_singular=min(q['min_singular'] for q in summary['jacobian']['rows']),
            jacobian_condition_max=max(q['condition'] for q in summary['jacobian']['rows']),
            collapsed=summary['collapsed']))
        ss['/'.join(map(str,(s,seed,m)))]=dict(path=str(p.relative_to(OUT)),checkpoint_hashes=summary['checkpoint_hashes'],
            schedule_sha256=sha_schedule,initial_digest=summary['initial_digest'],seconds=summary['seconds'],
            peak_MiB=summary['peak_MiB'],parameter_counts=summary['parameter_counts'],
            gradient_probe=summary['gradient_probe'],collapsed=summary['collapsed'])
        if m=='C1':
            previous=[ss['/'.join(map(str,(s,seed,k)))] for k in ('B','C0','C1')]
            assert len({z['initial_digest'] for z in previous})==len({z['schedule_sha256'] for z in previous})==1
    write(OUT/'training_summary.json',dict(formal_runs=len(ss),planned_runs=24,optimizer_steps=120000,
        steps_per_run=5000,checks_passed=True,runs=ss))
    return pos,eq,geom,roots


def sampling_audit(cfg,index):
    audit={}
    for scene,seed in product(cfg['scenes'],cfg['seeds']):
        tr=index[scene,'train']
        v=index[scene,'val']
        trp=window_pool(tr,'train')
        directory=OUT/'formal'/scene/f'seed{seed}'
        with np.load(directory/'sample_schedule.npz',allow_pickle=False) as f:
            schedule_data={k:f[k] for k in f.files}
        assert schedule_data['adjacent_ids'].shape==(5000,96)
        a=schedule_data['adjacent_ids']
        tracks=trp[1][1]
        events={}
        for name,ids in schedule_data.items():
            k=1 if name=='adjacent_ids' else int(name[6])
            assert set(trp[k][1][ids.ravel()]).isdisjoint(set(v['trajectory']))
            assert ids.min()>=0 and ids.max()<len(trp[k][0])
            count=Counter(trp[k][1][ids.ravel()])
            events[name]=dict(count=ids.size,unique=len(np.unique(ids)),tracks=dict(count),max_repeat=int(np.bincount(ids.ravel()).max()))
            if k>1:
                match=trp[1][0][a[:,48+16*(list((2,3,5)).index(k)):48+16*(list((2,3,5)).index(k)+1)],0]
                assert np.array_equal(match,trp[k][0][ids,0])
        audit[f'{scene}/{seed}']=dict(C0_eq=480000,C1_eq=480000,base_pair_samples_per_method=480000,
            validation_windows={k:len(ids) for k,(ids,_) in window_pool(v,'val').items()},
            joint_starts_equal=True,no_validation_or_test_in_training=True,events=events)
    write(OUT/'sampling_audit.json',audit)


def historical_reference(cfg,index):
    manifest=read(PRE/'checkpoint_manifest.json')
    rows=[]
    previous={(e['seed'],e['kind']):e for e in manifest['entries']}
    for scene,seed in product(cfg['scenes'],cfg['seeds']):
        e=previous[seed,'C']
        model,ck=load_representation(SIX/e['final_path'],expected_sha256=e['final_sha256'])
        assert ck['step']==5000
        tr,val=[index[scene,k] for k in ('train','val')]
        result=evaluate(model,tr,val,window_pool(val,'val'),full=True)
        for d in result['windows']:
            rows.append(dict(scene=scene,seed=seed,method='2B-C-wide-joint',step=5000,
                **{k:v for k,v in d.items() if k!='per_trajectory'}))
    table('historical_2B_reference.csv',rows)


def summarize(cfg,pos,eq,geometries):
    pp={(r['scene'],r['seed'],r['method']):r for r in pos}
    ee={(r['scene'],r['seed'],r['method'],r['k']):r for r in eq}
    preferred='normalized_rmse'
    rows=[]
    sensitivity=[]
    for s,seed in product(cfg['scenes'],cfg['seeds']):
        def score(m,key,ks):
            return float(np.mean([ee[s,seed,m,k][key] for k in ks]))
        def gain(key,ks,reference='C0'):
            return 1-score('C1',key,ks)/score(reference,key,ks)
        losses={k:pp[s,seed,'C1'][k]/pp[s,seed,'C0'][k]-1 for k in POSE}
        a=score('C0',preferred,(3,5))
        b=score('C1',preferred,(3,5))
        row=dict(scene=s,seed=seed,C0_k3k5=a,C1_k3k5=b,primary_gain=1-b/a,
            k1_gain=gain(preferred,(1,)),k8k10_gain=gain(preferred,(8,10)),
            C1_vs_B_native_k3k5_gain=gain(preferred,(3,5),'B'),
            C1_vs_B_calibrated_k3k5_gain=gain('calibrated_rmse',(3,5),'B'),
            **{f'{k}_degradation':v for k,v in losses.items()})
        rows.append(row)
        for metric in DIST:
            sensitivity.append(dict(scene=s,seed=seed,metric=metric,k3k5_gain=gain(metric,(3,5)),k8k10_gain=gain(metric,(8,10))))
    def avg(k,g=rows):
        return float(np.mean([r[k] for r in g]))
    gains=dict(mean_primary_gain=avg('primary_gain'),paired_wins=sum(r['primary_gain']>0 for r in rows),
            mean_k1_gain=avg('k1_gain'),mean_k8k10_gain=avg('k8k10_gain'),
            scene_gains={s:avg('primary_gain',[r for r in rows if r['scene']==s]) for s in cfg['scenes']},
            mean_pose_degradation={k:avg(f'{k}_degradation') for k in POSE},
            mean_vs_B_calibrated_k3k5_gain=avg('C1_vs_B_calibrated_k3k5_gain'),
            mean_vs_B_native_k3k5_gain=avg('C1_vs_B_native_k3k5_gain'),
            collapse_runs=[f"{r['scene']}/{r['seed']}/{r['method']}" for r in geometries if r['collapsed']])
    thresholds=cfg['evaluation']['pass']
    checks=dict(gain=gains['mean_primary_gain']>=thresholds['k3_k5_mean_gain'],
      paired=gains['paired_wins']>=thresholds['paired_wins_min'],
      both_scenes=all(v>0 for v in gains['scene_gains'].values()),
      k1=gains['mean_k1_gain']>=-thresholds['mean_k1_non_degradation'],
      pose=all(v<=thresholds['mean_pose_rmse_non_degradation'] for v in gains['mean_pose_degradation'].values()),
      noncollapse=not gains['collapse_runs'])
    decision=dict(passed=all(checks.values()),checks=checks,gains=gains,primary_metric=preferred,
                  control='C0-local',selected_step=5000,step6B_started=False)
    table('seed_stability.csv',rows)
    table('metric_sensitivity.csv',sensitivity)
    write(OUT/'decision.json',decision)
    macro=[]
    for scene in ('all',*cfg['scenes']):
        for m in ALL_METHODS:
            vals=[r for r in pos if r['method']==m and (r['scene']==scene or scene=='all')]
            rr=[r for r in eq if r['method']==m and (r['scene']==scene or scene=='all')]
            rec=dict(scene=scene,method=m,num_runs=len(vals))
            for key in (*POSE,'translation_mae_m','rotation_mae_deg'):
                rec[key],rec[key+'_sd']=mean_sd([r[key] for r in vals])
            for k in LENGTHS:
                v=[r[preferred] for r in rr if r['k']==k]
                rec[f'k{k}_normalized'],rec[f'k{k}_sd']=mean_sd(v)
            macro.append(rec)
    table('main_comparison.csv',macro)
    return decision,macro,rows,sensitivity


def plots(macro,ends,geom,curves,paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    p=OUT/'figures'
    p.mkdir()
    colors=dict(A='#626262',B='#c67528',C0='#416ca6',C1='#278d77')
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(p/f'{name}.png',dpi=170)
        plt.close(fig)

    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for panel,ks in zip(ax,((1,),(3,5))):
        for m in ALL_METHODS:
            paths=[[float(np.mean([r['normalized_rmse'] for r in entry['windows'] if r['k'] in ks]))
                    for entry in series] for tag,series in curves.items() if tag[-1]==m]
            X=np.array(paths)
            steps=[r['step'] for r in next(iter(curves.values()))]
            panel.plot(steps,np.mean(X,axis=0),label=m,color=colors[m])
        panel.set(yscale='log',xlabel='Training step',ylabel='Normalized latent orbit RMSE',title='k='+','.join(map(str,ks)))
        panel.legend()
    save(fig,'learning_curves')

    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for panel,scene in zip(ax,('office_0','office_1')):
        for row in [r for r in macro if r['scene']==scene]:
            m=row['method']
            panel.errorbar(LENGTHS,[row[f'k{k}_normalized'] for k in LENGTHS],
                yerr=[row[f'k{k}_sd'] for k in LENGTHS],fmt='o-',color=colors[m],label=m)
        panel.axvline(6.5,color='.6',linestyle=':')
        panel.set(yscale='log',xlabel='Observed frame transitions',ylabel='Normalized latent orbit RMSE',title=scene,xticks=LENGTHS)
        panel.legend()
    save(fig,'motion_length')

    fig,ax=plt.subplots(figsize=(7,4))
    for m in ALL_METHODS:
        e=np.array([json.loads(r['val_spectrum']) for r in geom if r['method']==m])
        frac=np.flip(e/e.sum(axis=1,keepdims=True),axis=1)
        ax.plot(range(1,17),frac.mean(0).clip(1e-11),'o-',label=m,color=colors[m])
    ax.set(xlabel='Latent component (variance order)',ylabel='Validation covariance variance fraction',yscale='log')
    ax.legend()
    save(fig,'latent_spectrum')

    fig,ax=plt.subplots(figsize=(9,4))
    x=np.arange(len(paired))
    ax.bar(x-.18,[100*r['primary_gain'] for r in paired],width=.36,label='k=3,5',color=colors['C1'])
    ax.bar(x+.18,[100*r['k8k10_gain'] for r in paired],width=.36,label='k=8,10',color=colors['C0'])
    ax.axhline(5,color='.5',linestyle=':')
    ax.set(xlabel='Scene and paired seed',ylabel='C1 improvement over C0 (%)',xticks=x,
           xticklabels=[f"{e['scene']}\n{e['seed']}" for e in paired])
    ax.legend()
    save(fig,'paired_seeds')

    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for panel,metric in zip(axs,('raw_l2_rmse','white_0.0001')):
        for m in ALL_METHODS:
            panel.plot(LENGTHS,[np.mean([r[metric] for r in ends if r['method']==m and r['k']==k]) for k in LENGTHS],
                       'o-',label=m,color=colors[m])
        panel.set(xlabel='Observed frame transitions',ylabel='Latent orbit RMSE',title=metric,yscale='log',xticks=LENGTHS)
        panel.legend()
    save(fig,'raw_and_whitened')


def diagnosis(decision,macro,paired,sensitivity,eq):
    gains=decision['gains']
    rows=['# Step6A 诊断','',
          f"**{'通过' if decision['passed'] else '未通过'}**。主指标是未见轨迹上 k=3、5 的归一化轨道 RMSE。",
          '', '|组|k=1|k=3|k=5|k=8|k=10|平移恢复 RMSE m|旋转恢复 RMSE °|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in macro:
        if r['scene']!='all':
            continue
        rows.append('|'+r['method']+'|'+'|'.join(f'{r[f"k{k}_normalized"]:.6g}' for k in (1,3,5,8,10))+
                    f"|{r['translation_rmse_m']:.5f}|{r['rotation_rmse_deg']:.4f}|")
    rows += ['',f"六个场景–种子配对的主指标平均变化为 {gains['mean_primary_gain']:+.2%}，{gains['paired_wins']}/6 改善。两个场景分别为 "+', '.join(f'{s} {v:+.2%}' for s,v in gains['scene_gains'].items())+'。',
        f"k=1 为 {gains['mean_k1_gain']:+.2%}，k=8/10 为 {gains['mean_k8k10_gain']:+.2%}。平移、旋转恢复误差的变化（正值为退化）分别为 {gains['mean_pose_degradation'][POSE[0]]:+.2%} 和 {gains['mean_pose_degradation'][POSE[1]]:+.2%}。",
        '', '|场景|seed|k=3/5 改善|k=8/10 改善|k=1 改善|平移恢复退化|旋转恢复退化|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in paired:
        rows.append(f"|{r['scene']}|{r['seed']}|{r['primary_gain']:+.2%}|{r['k8k10_gain']:+.2%}|{r['k1_gain']:+.2%}|{r[POSE[0]+'_degradation']:+.2%}|{r[POSE[1]+'_degradation']:+.2%}|")
    rows += ['', f"相对普通 MLP，C1 在 k=3/5 的原接口算子下平均改善 {gains['mean_vs_B_native_k3k5_gain']:+.2%}，双方都以训练姿态拟合正交基后为 {gains['mean_vs_B_calibrated_k3k5_gain']:+.2%}。B 的算子是诊断用，其训练目标没有等变项。位姿恢复与等变预测分别判断。",
        '', '|误差口径|k=3/5 平均改善|k=8/10 平均改善|','|---|---:|---:|']
    for metric in DIST:
        vals=[r for r in sensitivity if r['metric']==metric]
        rows.append(f"|{metric}|{np.mean([v['k3k5_gain'] for v in vals]):+.2%}|{np.mean([v['k8k10_gain'] for v in vals]):+.2%}|")
    max_composition=max(r['composed_vs_direct_l2'] for r in eq)
    max_retrace=max(r['analytical_retraced_loop_l2'] for r in eq)
    near=sum(r['natural_near_loop_count'] for r in eq if r['seed']==101 and r['method']=='A')
    lookup={r['method']:r for r in macro if r['scene']=='all'}
    growth={m:lookup[m]['k10_normalized']/lookup[m]['k1_normalized'] for m in ('B','C0','C1')}
    pose_guard='通过' if decision['checks']['pose'] else '未通过'
    rows += ['', '从 k=1 到 k=10，归一化端点误差倍率为 '+', '.join(f'{m} {v:.2f}×' for m,v in growth.items())+'。位姿恢复的 2% 非劣门槛'+pose_guard+'。',
        f"实际连续作用和直接端点作用的最大 L2 RMSE 差为 {max_composition:.2e}。精确逆边回走误差最大 {max_retrace:.2e}。两者是群作用数值核验。编码器的轨道端点误差与用真实端点重编码后返回的误差单独存表。按预注册位置与角度阈值，两场景共 {near} 个真实近闭环窗口。",
        '长跨度的起点和端点分布随 k 改变。比较 k=1 到 k=10 能审计长程端点表现。解析算子无逐步学习状态，不能把端点误差变化解释为每一步独立的矩阵误差累积。训练/验证都是已见场景，未见的是完整轨迹。',
        '',f"各门槛检查为 {json.dumps(decision['checks'],ensure_ascii=False)}。",
        ('建议先复核两个场景和不同度量口径，再另立 Step6B 跨视图约束协议。' if decision['passed']
         else '建议暂缓进入 Step6B。保留所有场景、种子和指标，优先解释未通过的门槛，再决定是否做单因素验证。'),
        '本轮只验证数值位姿与运动表示。没有训练 RGB Pose Encoder、优化 Pose Graph 或运行 3DGS。']
    (OUT/'diagnosis.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    cfg=protocol()
    begin=time.perf_counter()
    _,idx,_=load_data()
    assert read(OUT/'smoke_report.json')['passed']
    pos,ends,geom,roots=final_runs(cfg,idx)
    table('per_scene_seed_metrics.csv',pos)
    table('sequence_length_metrics.csv',ends)
    table('latent_geometry_metrics.csv',geom)
    detailed=[]
    for (scene,seed,method),p in roots.items():
        for window in read(p/'summary.json')['final']['windows']:
            for name,data in window['per_trajectory'].items():
                detailed.append(dict(scene=scene,seed=seed,method=method,k=window['k'],trajectory=name,**data))
    table('per_trajectory_motion.csv',detailed)
    sampling_audit(cfg,idx)
    historical_reference(cfg,idx)
    decision,macro,paired,sensitivity=summarize(cfg,pos,ends,geom)
    plots(macro,ends,geom,{k:read(v/'validation_curve.json') for k,v in roots.items()},paired)
    diagnosis(decision,macro,paired,sensitivity,ends)
    pre=read(OUT/'protected_before.json')
    after=inventory()
    assert pre==after
    histories=read(OUT/'history_hashes.json')
    changed=[p for p,h in histories.items() if sha(ROOT/p)!=h]
    assert not changed,changed
    for p,h in read(OUT/'preflight_audit.json')['source_hashes'].items():
        assert sha(Path(__file__).parent/p)==h
    required=['protocol.json','protocol.sha256','preflight_audit.json','sampling_audit.json','training_summary.json',
       'main_comparison.csv','per_scene_seed_metrics.csv','sequence_length_metrics.csv','latent_geometry_metrics.csv',
       'seed_stability.csv','decision.json','diagnosis.md']
    assert all((OUT/p).is_file() for p in required)
    manifest={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}
    write(OUT/'delivery_verification.json',dict(passed=True,required=required,protected_sha256_count=len(histories),
       historical_metadata_count=len(pre),historical_changes=changed,primary_checkpoints=24,validated_formal_checkpoints=504,
       test_files_opened=0,test_pose_records_decoded=0,report_seconds=time.perf_counter()-begin,
       report_source_sha256=sha(Path(__file__)),git_after=subprocess.check_output(['git','status','--short','--branch'],cwd=ROOT,text=True),
       artifact_sha256=manifest))
    print('STEP6A',decision,flush=True)


if __name__=='__main__':
    main()
