"""One locked test evaluation; raw predictions and paired statistics preserved."""
import csv,json,math,time,traceback
import torch
from .common import setup,config,OUT,ROOT,write,save,sha,values,check_lock,peak_mb
from .data import generate,load,persist,leakage_report,ID_GROUPS,features
from .model import Predictor
from .metrics import evaluate,errors,aggregate,residual
from .losses import Aggregation

def selected_model(cfg,seed,name):
    p=OUT/'formal'/f'seed_{seed}'/name/'selected.pt'
    state=torch.load(p,map_location='cpu',weights_only=False);m=Predictor(cfg,seed);m.load_state_dict(state['model']);return m,state

def main():
    setup();check_lock();cfg=config();lock=json.loads((OUT/'selection_lock.json').read_text())
    assert all(sha(OUT/p)==h for p,h in lock['checkpoints'].items())
    test=generate(cfg,cfg['data']['test_groups'],cfg['data']['test_per_group'],cfg['data']['test_seed'],'test')
    persist(OUT/'datasets','test',test)
    datasets={k:load(OUT/'datasets'/f'{k}.pt') for k in ['train','val']};datasets['test']=test
    write(OUT/'full_data_leakage.json',leakage_report(datasets))
    results={};per_errors={};flat=[];inference=[];profiles=[]
    for seed in cfg['seeds']:
        results[str(seed)]={};per_errors[seed]={}
        for name in cfg['models']:
            model,state=selected_model(cfg,seed,name);summary,pred,e=evaluate(model,test)
            results[str(seed)][name]=summary;per_errors[seed][name]=e
            folder=OUT/'evaluation'/f'seed_{seed}'/name
            save(folder/'predictions.pt',dict(predicted=pred,true=test['target'],errors=e,selected_step=state['step'],metadata=test['metadata']))
            rows=[]
            for i,m in enumerate(test['metadata']):
                row={**m,'model':name,'seed':seed,'selected_step':state['step'],**{k:float(v[i]) for k,v in e.items()},
                     'predicted_T':values(pred[i]),'true_T':values(test['target'][i])}
                rows.append(row)
            write(folder/'per_sample.json',rows);write(folder/'metrics.json',summary)
            with (folder/'per_sample.csv').open('x',newline='') as f:
                fields=['id','group','subgroup','seed','model','selected_step','rotation_deg','translation_m','joint']+[f'pred_{i}{j}' for i in range(4) for j in range(4)]+[f'true_{i}{j}' for i in range(4) for j in range(4)]
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                for r in rows:
                    w.writerow({**{k:r[k] for k in fields if k in r},**{f'pred_{i}{j}':r['predicted_T'][i][j] for i in range(4) for j in range(4)},**{f'true_{i}{j}':r['true_T'][i][j] for i in range(4) for j in range(4)}})
            for group,s in summary['groups'].items():
                for metric in e:
                    for stat,value in s[metric].items():flat.append(dict(seed=seed,model=name,group=group,metric=metric,statistic=stat,value=value))
            x=test['features'][:256];a=test['observations'][:256,0]
            with torch.no_grad():
                for _ in range(5):model(x,a)
                times=[]
                for _ in range(30):
                    st=time.perf_counter();model(x,a);times.append(time.perf_counter()-st)
            inference.append(dict(seed=seed,model=name,batch_size=256,repetitions=30,mean_batch_seconds=sum(times)/len(times),median_batch_seconds=float(torch.tensor(times).median()),
                                  mean_seconds_per_pose=sum(times)/len(times)/256,peak_RSS_MB=peak_mb(),loss_not_needed_at_inference=True))
            # Measured CPU operator counts for a common forward (not optimizer steps).
            agg=Aggregation(name,cfg)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True,with_flops=True) as prof:
                with torch.no_grad():agg(residual(test['target'][:96],model(x[:96],a[:96]))).mean()
            events=[dict(operator=ev.key,count=ev.count,self_cpu_time_us=ev.self_cpu_time_total,supported_flops=ev.flops) for ev in prof.key_averages()]
            profiles.append(dict(seed=seed,model=name,batch_size=96,operators=events,operator_call_count=sum(ev['count'] for ev in events),
                                 supported_flops=sum(ev['supported_flops'] for ev in events),
                                 limitation='PyTorch FLOPs only cover supported matmul/convolution ops; counts/time include shared SE3 and aggregation, not a complete analytic FLOP total.'))
            print('EVAL',seed,name,'ID',summary['ID_macro'],'OOD',summary['OOD_macro'],flush=True)
    write(OUT/'geometric_comparison.json',results)
    with (OUT/'geometric_comparison.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    write(OUT/'inference_benchmark.json',dict(rows=inference,hardware='CPU; two torch threads, float64',checkpoint_locked=True))
    write(OUT/'forward_operator_profile.json',dict(rows=profiles))
    base=errors(test['target'],test['observations'][:,0]);write(OUT/'initial_observation_geometry.json',aggregate(base,test['metadata']))
    # Paired seed, not pooled individual predictions, is the uncertainty unit.
    gains=torch.tensor([1-results[str(s)]['D']['ID_macro']['joint']/results[str(s)]['control']['ID_macro']['joint'] for s in cfg['seeds']])
    mean=float(gains.mean());sd=float(gains.std(unbiased=True));ci=[mean-4.30265273*sd/math.sqrt(3),mean+4.30265273*sd/math.sqrt(3)]
    sign_k=int((gains>0).sum());sign_p=sum(math.comb(3,k) for k in range(sign_k,4))/8
    groupcomp=[]
    groupnames=list(results[str(cfg['seeds'][0])]['D']['groups'])
    for group in groupnames:
        row=dict(group=group)
        for metric in ['joint','rotation_deg','translation_m']:
            vals={name:sum(results[str(s)][name]['groups'][group][metric]['mean'] for s in cfg['seeds'])/3 for name in cfg['models']}
            row[metric]=dict(**vals,D_relative_gain=1-vals['D']/vals['control'])
        groupcomp.append(row)
    ood={name:sum(results[str(s)][name]['OOD_macro']['joint'] for s in cfg['seeds'])/3 for name in cfg['models']}
    oodgain=1-ood['D']/ood['control']
    # Bootstrap paired test rows after averaging errors across fixed trained seeds.
    avg={name:sum(per_errors[s][name]['joint'] for s in cfg['seeds'])/3 for name in cfg['models']}
    gen=torch.Generator().manual_seed(cfg['diagnostics']['bootstrap_seed']);boot=[]
    for _ in range(cfg['diagnostics']['bootstrap_replicates']):
        vals={name:[] for name in cfg['models']}
        for group in ID_GROUPS:
            ix=torch.tensor([i for i,m in enumerate(test['metadata']) if m['group']==group]);resample=ix[torch.randint(len(ix),(len(ix),),generator=gen)]
            for name in cfg['models']:vals[name].append(avg[name][resample].mean())
        boot.append(1-torch.stack(vals['D']).mean()/torch.stack(vals['control']).mean())
    boot=torch.stack(boot)
    tr={name:[json.loads((OUT/'formal'/f'seed_{s}'/name/'summary.json').read_text()) for s in cfg['seeds']] for name in cfg['models']}
    ratio=sum(r['total_training_wall_seconds'] for r in tr['D'])/sum(r['total_training_wall_seconds'] for r in tr['control'])
    max_regression=max(-row[m]['D_relative_gain'] for row in groupcomp for m in ['rotation_deg','translation_m'])
    criteria=dict(mean_ID_gain_at_least_2pct=mean>=.02,all_three_seed_ID_gains_positive=bool((gains>0).all()),
        paired_seed_t95_lower_positive=ci[0]>0,OOD_macro_gain_nonnegative=oodgain>=0,
        every_group_component_regression_at_most_5pct=max_regression<=.05,
        stable_numerics=all(r['nonfinite']==0 and r['SPD']['condition']==1 and r['maximum_gradient_norm']<=10000 for rr in tr.values() for r in rr),
        CPU_time_ratio_at_most_1_5=ratio<=1.5)
    stats=dict(paired_seed_relative_ID_gains=gains.tolist(),paired_seed_mean_gain=mean,paired_seed_gain_std=sd,
               descriptive_t95_CI=ci,one_sided_exact_sign_p=sign_p,OOD_macro_joint=ood,OOD_macro_relative_gain=oodgain,
               maximum_group_component_regression=max_regression,training_time_ratio_D_over_control=ratio,
               paired_test_bootstrap_95_CI=boot.quantile(torch.tensor([.025,.975])).tolist(),
               bootstrap_scope='Conditional on these six trained checkpoints; resample within ID groups and pair models; cannot replace seed-level uncertainty.',
               criteria_before_branch_check=criteria,all_performance_criteria_passed=all(criteria.values()),group_comparison=groupcomp,
               limitations='3 seeds on shared train/test datasets, small synthetic problem; exact sign test best p=.125; no broad significance or real-world claim.')
    write(OUT/'paired_statistics.json',stats)
    delta=avg['D']-avg['control'];idx=torch.argsort(delta)
    failure=[]
    for label,indices in [('D_worse',idx[-10:].flip(0)),('D_better',idx[:10]),('D_largest_absolute_errors',torch.argsort(avg['D'])[-10:].flip(0))]:
        for i in indices.tolist():failure.append(dict(category=label,**test['metadata'][i],D_joint=float(avg['D'][i]),control_joint=float(avg['control'][i]),D_minus_control=float(delta[i]),
            per_seed={str(s):{n:{k:float(v[i]) for k,v in per_errors[s][n].items()} for n in cfg['models']} for s in cfg['seeds']}))
    write(OUT/'failure_cases.json',dict(rows=failure,selection='Predefined both tails and absolute D worst; complete sample outputs retained. No causal assignment from isolated samples.'))
    print('STATISTICS',json.dumps({k:v for k,v in stats.items() if k not in ['group_comparison']}),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        write(OUT/'failure_evaluation.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
