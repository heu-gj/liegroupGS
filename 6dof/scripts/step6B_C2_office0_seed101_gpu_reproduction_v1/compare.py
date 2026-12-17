"""Evaluate all checkpoints using the archived CPU evaluator and match history."""
import csv
from gpu_common import BASE, CONFIG, OUT, ROOT, CPU, historical as h, verify_inputs, write, inventory
from shared import np, torch, old, read, sha, window_pool, normalizer, model_from, jacobian_audit, historic_run
from evaluate_pair import collect
from train import action_audit


def table(name,rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open('x',newline='') as f:
        writer=csv.DictWriter(f,cols,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def archived(name,model):
    with (CPU/name).open(newline='') as file:
        return [r for r in csv.DictReader(file) if r['method']==model]


def crosscheck(got,want,label):
    assert len(got)==len(want)
    for a,b in zip(got,want):
        for key,value in a.items():
            if key=='method':
                continue
            if isinstance(value,(bool,int,str)) or value is None:
                assert ('' if value is None else str(value))==b[key],(label,key,value,b[key])
            else:
                assert abs(float(value)-float(b[key]))<5e-6,(label,key,value,b[key])


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    cfg=read(CONFIG)
    files,_=verify_inputs(cfg)
    previous=read(CPU/'protocol_lock.json')
    settings=read(old.A6/'protocol.json')
    assert read(OUT/'smoke_report.json')['passed']
    manifest=read(OUT/'checkpoint_manifest.json')['checkpoints']
    assert [r['step'] for r in manifest]==previous['checkpoints']
    for r in manifest:
        assert r['sha256']==sha(ROOT/r['path']) and r['standalone_reload']
    train,val=h.usable_data(previous)
    windows=window_pool(val,'val')
    H=h.prior.chart_transforms(normalizer(train)['center'])
    out={}
    geometry={}
    labels=('C1-GPU','C2-CPU','C2-GPU')
    old_columns=((1,'c1_vs_c2_equivariance.csv'),(3,'c1_vs_c2_global_chart_equivariance.csv'),(5,'c1_vs_c2_pose_recovery.csv'))
    for tag,path,source in zip(labels,(BASE/'C1/step5000.pt',CPU/'checkpoints/step5000.pt',ROOT/manifest[-1]['path']),('C1','C2',None)):
        model,_=model_from(path,train)
        model.eval().requires_grad_(False)
        jac=jacobian_audit(model,val['T'])
        a=collect(tag,model,train,val,windows,previous,H)
        if source:
            for i,filename in old_columns:
                crosscheck(a[i],archived(filename,source),filename)
        jac.update(latent=a[0]['latent'],algebra=action_audit(model,train,settings))
        geometry[tag]=jac
        out[tag]=a
    for i,filename in enumerate(('multistep_equivariance.csv','equivariance_per_window.csv','global_chart_equivariance.csv',
                                 'global_chart_per_pose.csv','pose_recovery.csv'),1):
        table(filename,[r for label in labels for r in out[label][i]])
    write('jacobian_audit.json',geometry)
    report={}
    for label in labels:
        a=out[label]
        eq={r['k']:r['normalized_rmse'] for r in a[1] if r['trajectory']=='all'}
        chart={r['trajectory']:r for r in a[3] if r['orientation']=='all24'}
        pose=a[0]['pose']
        keys=('translation_rmse_m','rotation_rmse_deg')
        report[label]=dict(**{k:pose[k] for k in keys},
            **{f'k{k}':eq[k] for k in (1,3,5,8,10)},
            **{f'chart_{key}':chart['all'][key] for key in ('mean','median','p95','maximum')},
            **{f'chart_mean_{tid}':r['mean'] for tid,r in chart.items() if tid!='all'},
            jacobian_rank=geometry[label]['min_rank'],
            condition_max=max(r['condition'] for r in geometry[label]['rows']),
            singular_min=min(r['min_singular'] for r in geometry[label]['rows']),
            jacobian_fd_max=geometry[label]['fd_max'],
            motion_composition_max=max(r['composed_vs_direct_l2'] for r in a[1] if r['trajectory']=='all'),
            validation_effective_rank=geometry[label]['latent']['val_effective_rank'])
    keys=('translation_rmse_m','rotation_rmse_deg','k3','k5','chart_mean','chart_p95')
    relative={k:report['C2-GPU'][k]/report['C2-CPU'][k]-1 for k in keys}
    hist=report['C1-GPU']
    def conclusions(d):
        return dict(pose_improves=all(d[k]<hist[k] for k in keys[:2]),
            both_k3k5_degrade=all(d[k]>hist[k] for k in ('k3','k5')),
            chart_global_mean_and_p95_improve=all(d[k]<hist[k] for k in ('chart_mean','chart_p95')),
            chart_each_trajectory_improves=all(d[k]<hist[k] for k in hist if k.startswith('chart_mean_traj_')))
    cpu_conclusions=conclusions(report['C2-CPU'])
    gpu_conclusions=conclusions(report['C2-GPU'])
    numerical={}
    for label,jac in geometry.items():
        math=max(jac['algebra']['maximum_absolute_errors'].values())
        smoke=settings['evaluation']['smoke']
        numerical[label]=jac['min_rank']==6 and jac['fd_max']<=smoke['jacobian_fd_abs'] and math<=smoke['math_max_abs']
    assert all(numerical.values()),'Final numerical evaluation failed'
    outcome='A' if cpu_conclusions==gpu_conclusions and all(abs(v)<=.05 for v in relative.values()) else 'B'
    rows=[dict(metric=k,**{label:report[label][k] for label in labels},gpu_vs_cpu_relative_delta=relative.get(k))
          for k in hist]
    table('c1_c2_cpu_gpu_comparison.csv',rows)
    progress=[]
    for label,folder in (('C2-CPU',CPU),('C2-GPU',OUT)):
        for r in read(folder/'validation_curve.json'):
            k={x['k']:x['normalized_rmse'] for x in r['windows']}
            progress.append(dict(model=label,step=r['step'],translation_rmse_m=r['pose']['translation_rmse_m'],
                rotation_rmse_deg=r['pose']['rotation_rmse_deg'],k3=k[3],k5=k[5]))
    table('checkpoint_progression.csv',progress)
    write('decision.json',dict(outcome=outcome,metrics=report,gpu_vs_cpu_relative_delta=relative,
        C2_CPU_vs_C1=cpu_conclusions,C2_GPU_vs_C1=gpu_conclusions,
        numerical_checks_passed=numerical,evaluation_device='CPU common to all checkpoints',
        exact_history_recheck_with_tolerance_passed=True,
        gpu_training_updates=5000,read_test=False))
    assert all(sha(ROOT/p)==d for p,d in files.items())
    before=read(OUT/'history_metadata_before.json')
    assert inventory()==before
    write('protection_verification.json',dict(sha256_verified=len(files),history_metadata_verified=len(before),unchanged=True))
    print(outcome,relative,cpu_conclusions,gpu_conclusions,flush=True)


if __name__=='__main__':
    run()
