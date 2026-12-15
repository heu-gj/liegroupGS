"""Natural unweighted evaluation after all9 locked; train weights never imported into evaluator."""
import time,statistics
from .common import *

def main():
    device=setup(gpu=False);lock=read(OUT/'selection_lock.json')
    assert all(sha(OUT/p)==h for p,h in lock['checkpoints'].items())
    sets={s:tensor_data(s,device) for s in ['train','val','test']};summaries={};metricrows=[];cost=[];checkpoints=[];rawerr={};reproduction=[]
    for seed in CFG['seeds']:
        summaries[str(seed)]={};rawerr[seed]={}
        for group in ['A','B','C']:
            prefix=f'formal/seed_{seed}/{group}';cp=load(OUT/prefix/'selected.pt');m=init_model(seed,group,device);m.load_state_dict(cp['model']);agg=Aggregation('control' if group=='C' else 'D',CFG).to(device)
            summaries[str(seed)][group]={};rawerr[seed][group]={}
            for split,data in sets.items():
                met,p,e=evaluate(m,data,agg);summaries[str(seed)][group][split]=met;rawerr[seed][group][split]={k:v.detach().cpu() for k,v in e.items()}
                save(f'evaluation/seed_{seed}/{group}/{split}_predictions.pt',dict(predictions=p.cpu(),target=data['target'].cpu(),errors={k:v.cpu() for k,v in e.items()},metadata=data['metadata'],selected_step=cp['step']))
                if split=='test':
                    csvwrite(f'evaluation/seed_{seed}/{group}/test_per_sample.csv',[dict(id=r['id'],group=r['group'],subgroup=r['subgroup'],seed=seed,model=group,
                        rotation_deg=float(e['rotation_deg'][i]),translation_m=float(e['translation_m'][i]),joint=float(e['joint'][i]),prediction=val(p[i]),target=val(data['target'][i])) for i,r in enumerate(data['metadata'])])
                for scope,ix in group_indices(data).items():
                    ix=ix.to(device)
                    vals={k:v[ix] for k,v in e.items()}
                    for k,v in vals.items():
                        metricrows.append(dict(seed=seed,model=group,split=split,scope=scope,metric=k,n=len(ix),mean=float(v.mean()),median=float(v.quantile(.5)),p90=float(v.quantile(.9)),p95=float(v.quantile(.95)),natural_unweighted=True))
                write(f'evaluation/seed_{seed}/{group}/{split}_metrics.json',met)
            tr=read(OUT/prefix/'summary.json');x=sets['test']['features'][:256];anchor=sets['test']['observations'][:256,0]
            with torch.no_grad():
                for _ in range(5):m(x,anchor)
                times=[]
                for _ in range(30):
                    start=time.perf_counter();m(x,anchor);times.append(time.perf_counter()-start)
            cost.append(dict(seed=seed,model=group,parameters=m.count(),physical_GPU=1,float64=True,training_wall_seconds=tr['training_wall_seconds'],
                synchronized_optimizer_seconds=tr['synchronized_optimizer_seconds'],mean_step_seconds=tr['mean_step_seconds'],
                diagnostics_callback_seconds=tr['diagnostics_callback_seconds'],validation_seconds=tr['validation_seconds'],checkpoint_seconds=tr['checkpoint_seconds'],
                comparable_wall_excluding_diagnostic_seconds=tr['historical_comparable_seconds'],peak_training_allocated_MiB=tr['peak_training_allocated_bytes']/2**20,
                peak_training_reserved_MiB=tr['peak_training_reserved_bytes']/2**20,process_RSS_MiB=tr['process_peak_RSS_MB'],
                inference_device='CPU_two_threads_float64',GPU_inference_unavailable='Physical CUDA1 occupied by another user after training; no other GPU used',inference_batch=256,inference_repetitions=30,inference_batch_mean_seconds=statistics.mean(times),inference_mean_us_per_pose=statistics.mean(times)/256*1e6,
                inference_loss_not_used=True))
            for p in sorted((OUT/prefix).glob('*.pt')):
                payload=load(p);isdict=isinstance(payload,dict);checkpoints.append(dict(path=str(p),seed=seed,model=group,size=p.stat().st_size,sha256=sha(p),
                    optimizer_state=isdict and 'optimizer' in payload,step=payload.get('step',0) if isdict else None,purpose=p.name))
            if group in ['A','C']:
                oldname='D' if group=='A' else 'control';orig=read(HIST/f'evaluation/seed_{seed}/{oldname}/metrics.json')
                current=summaries[str(seed)][group]['test']['geometry']
                reproduction.append(dict(seed=seed,group=group,current_selected_step=cp['step'],historical_selected_step=read(HIST/f'formal/seed_{seed}/{oldname}/summary.json')['selected_step'],
                    historical_ID=orig['ID_macro']['joint'],current_ID=current['ID_macro']['joint'],ID_difference=current['ID_macro']['joint']-orig['ID_macro']['joint'],
                    historical_OOD=orig['OOD_macro']['joint'],current_OOD=current['OOD_macro']['joint'],OOD_difference=current['OOD_macro']['joint']-orig['OOD_macro']['joint'],
                    note='Same initialized tensors/data/batches/budget; GPU vs original CPU; no replacing current control with old scores'))
            print('EVALUATED',seed,group,'ID',summaries[str(seed)][group]['test']['geometry']['ID_macro']['joint'],'OOD',summaries[str(seed)][group]['test']['geometry']['OOD_macro']['joint'],flush=True)
    write('selected_evaluation_summary.json',summaries);csvwrite('per_scale_metrics.csv',metricrows);csvwrite('runtime_comparison.csv',cost)
    write('checkpoint_manifest.json',dict(entries=checkpoints,count=len(checkpoints),selected_locked=True))
    write('historical_reproduction_comparison.json',dict(rows=reproduction))
    paired=[];overall=[]
    for split,scope in [('train','ID_macro'),('val','ID_macro'),('test','ID_macro'),('test','OOD_macro')]:
        for seed in CFG['seeds']:
            for group in ['A','B','C']:
                r=summaries[str(seed)][group][split]
                overall.append(dict(seed=seed,model=group,split=split,scope=scope,rotation_deg=r['geometry'][scope]['rotation_deg'],translation_m=r['geometry'][scope]['translation_m'],joint=r['geometry'][scope]['joint'],natural_unweighted_loss=r['unweighted_loss_by_group']['ID' if scope=='ID_macro' else 'OOD'],
                    loss_comparability='A/B same D, C different nonlinearity; cross-family absolute loss not performance'))
            for left,right in [('B','A'),('B','C'),('A','C')]:
                for metric in ['joint','rotation_deg','translation_m']:
                    a=summaries[str(seed)][left][split]['geometry'][scope][metric];b=summaries[str(seed)][right][split]['geometry'][scope][metric]
                    paired.append(dict(seed=seed,comparison=left+'-'+right,split=split,scope=scope,metric=metric,left_value=a,right_value=b,difference_left_minus_right=a-b,relative_gain_left=1-a/b))
    csvwrite('paired_seed_comparison.csv',paired);csvwrite('ID_OOD_comparison.csv',overall)
    stat=[]
    for comparison in ['B-A','B-C','A-C']:
        for split,scope in [('train','ID_macro'),('val','ID_macro'),('test','ID_macro'),('test','OOD_macro')]:
            for metric in ['joint','rotation_deg','translation_m']:
                rr=[r for r in paired if r['comparison']==comparison and r['split']==split and r['scope']==scope and r['metric']==metric]
                stat.append(dict(comparison=comparison,split=split,scope=scope,metric=metric,
                    paired_differences=[r['difference_left_minus_right'] for r in rr],difference_mean=statistics.mean(r['difference_left_minus_right'] for r in rr),difference_std=statistics.stdev(r['difference_left_minus_right'] for r in rr),
                    paired_gains=[r['relative_gain_left'] for r in rr],gain_mean=statistics.mean(r['relative_gain_left'] for r in rr),gain_std=statistics.stdev(r['relative_gain_left'] for r in rr),all_seeds_gain_positive=all(r['relative_gain_left']>0 for r in rr)))
    scales=[]
    for comparison in ['B-A','B-C','A-C']:
        left,right=comparison.split('-')
        for split in ['train','val','test']:
            names=summaries[str(CFG['seeds'][0])][left][split]['geometry']['groups']
            for scope in names:
                for metric in ['joint','rotation_deg','translation_m']:
                    vals={g:[summaries[str(s)][g][split]['geometry']['groups'][scope][metric]['mean'] for s in CFG['seeds']] for g in [left,right]}
                    gains=[1-a/b for a,b in zip(vals[left],vals[right])]
                    scales.append(dict(comparison=comparison,split=split,scope=scope,metric=metric,left_mean=statistics.mean(vals[left]),right_mean=statistics.mean(vals[right]),gain_mean=statistics.mean(gains),gain_std=statistics.stdev(gains),gains=gains))
    write('paired_statistics.json',dict(rows=stat,per_scale_comparisons=scales,seed_count=3,
          caveat='Descriptive paired mean/std only, shared historical dataset realization; historical test already seen in earlier stages; no significance or newly independent test claim.'))
    # Both tails retained, not only B improvements.
    failures=[]
    for comparison in ['B-A','B-C']:
        a,b=comparison.split('-');delta=sum(rawerr[s][a]['test']['joint']-rawerr[s][b]['test']['joint'] for s in CFG['seeds'])/3
        idx=torch.argsort(delta)
        for category,indices in [('left_worse',idx[-10:].flip(0)),('left_better',idx[:10])]:
            for i in indices.tolist():failures.append(dict(comparison=comparison,category=category,metadata=sets['test']['metadata'][i],difference_joint=float(delta[i]),per_seed={str(s):{g:{k:float(v[i]) for k,v in rawerr[s][g]['test'].items()} for g in [a,b]} for s in CFG['seeds']}))
    write('failure_cases.json',dict(rows=failures,all_samples_saved=True))
    print('EVALUATION_COMPLETE',flush=True)
if __name__=='__main__':main()
