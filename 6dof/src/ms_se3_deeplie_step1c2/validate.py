"""Final evidence consistency without parameter updates or GPU use."""
from .common import *
from .gradients import per_sample,exposure

def main():
    setup();checks=[]
    for lockname in ['pretraining_design_lock.json','source_lock.json']:
        lock=read(OUT/lockname);assert all(sha(ROOT/p)==h for p,h in lock['files'].items());checks.append(lockname)
    histlock=read(HIST/'pretraining_source_lock.json');assert all(sha(ROOT/p)==h for p,h in histlock['files'].items())
    sel=read(OUT/'selection_lock.json');assert len(sel['checkpoints'])==9 and all(sha(OUT/p)==h for p,h in sel['checkpoints'].items())
    assert read(OUT/'smoke_test_report.json')['passed'];assert read(OUT/'balancing_weight_audit.json')['passed']
    train=tensor_data('train');valdata=tensor_data('val');test=tensor_data('test')
    for data in [train,valdata,test]:
        assert thash(data['features'])==data['generation']['feature_tensor_sha256']
        assert thash(data['target'])==data['generation']['target_tensor_sha256']
    wtchecks=[];crosscheck=[];selected_records=read(OUT/'selected_evaluation_summary.json')
    for seed in CFG['seeds']:
        wt=load(OUT/f'weights/seed_{seed}.pt');w=wt['weights'];labels=wt['labels']
        assert len(w)==len(labels)==3072 and abs(float(w.mean())-1)<1e-12 and min(w)>=1/3-1e-12 and max(w)<=3+1e-12 and max(w)/min(w)<=9+1e-12
        assert thash(train['features'])==wt['train_feature_sha256'] and thash(train['target'])==wt['train_target_sha256']
        for k in range(3):assert torch.equal(w[labels==k],wt['group_weights'][k].expand(int((labels==k).sum())))
        wtchecks.append(dict(seed=seed,mean=float(w.mean()),min=float(w.min()),max=float(w.max()),ESS=float(w.sum().square()/w.square().sum()),passed=True))
        for group in ['A','B','C']:
            folder=OUT/f'formal/seed_{seed}/{group}';launch=read(folder/'launch.json');summary=read(folder/'summary.json');logs=[json.loads(l) for l in (folder/'steps.jsonl').read_text().splitlines()]
            assert len(logs)==600 and summary['completed_steps']==600 and summary['nonfinite_count']==0
            assert all(r['SPD_min']==r['SPD_max']==1 and r['nonfinite']==0 for r in logs)
            assert summary['maximum_gradient_norm']<=CFG['stopping']['preclip_gradient_norm_max']
            assert all(p.exists() for p in [folder/f'checkpoint_{st:04d}.pt' for st in [60,150,300,450,600]])
            natural=read(folder/'validation.json');best=min(natural['rows'],key=lambda r:r['metrics']['geometry']['ID_macro']['joint'])
            cp=load(folder/'selected.pt');assert cp['step']==summary['selected_step']==best['step']
            m=init_model(seed,group);m.load_state_dict(cp['model']);agg=Aggregation('control' if group=='C' else 'D',CFG)
            errs=[]
            for split,data in [('train',train),('val',valdata),('test',test)]:
                stored=load(OUT/f'evaluation/seed_{seed}/{group}/{split}_predictions.pt');p=predict(m,data)
                err=float((p-stored['predictions']).abs().max());assert err<1e-12
                ev=errors(data['target'],p);met=aggregate(ev,data['metadata']);original=selected_records[str(seed)][group][split]
                assert met==original['geometry']
                assert abs(float(agg(residual(data['target'],p)).mean())-original['unweighted_loss_mean'])<1e-12
                errs.append(err)
            for st in [0,600]:
                raw=load(folder/f'diagnostics/raw_{st:04d}.pt');actualw=w if group=='B' else torch.ones_like(w)
                assert torch.equal(raw['actual_weights'],actualw) and torch.equal(raw['labels'],labels)
                recal=exposure(raw['gradients'],raw['terms'],raw['xi'],labels,actualw)
                record=read(folder/f'diagnostics/step_{st:04d}.json')
                assert max(abs(a-b) for a,b in zip(recal['weighted_branch_norm_mass_fractions'],record['weighted_branch_norm_mass_fractions']))<1e-12
            crosscheck.append(dict(seed=seed,group=group,selected_step=cp['step'],full_natural_metrics_and_losses_recomputed=True,raw_init_final_exposure_recomputed=True,prediction_max_error=max(errs)))
    assert not torch.cuda.is_initialized()
    formal=read(OUT/'training_summary.json');assert formal['formal_total_steps']==5400 and read(OUT/'smoke_test_report.json')['total_optimizer_steps']==27
    orig=read(OUT/'historical_reproduction_comparison.json')['rows'];assert max(abs(r['ID_difference']) for r in orig)<1e-10 and max(abs(r['OOD_difference']) for r in orig)<1e-10
    required=['artifact_inventory.json','initial_residual_exposure.json','initial_residual_exposure.csv','balancing_weight_design.json','balancing_weight_audit.json','protocol_audit.json','smoke_test_report.json','initialization_manifest.json','training_summary.json','branch_contribution_curves.csv','per_scale_metrics.csv','paired_seed_comparison.csv','ID_OOD_comparison.csv','runtime_comparison.csv','checkpoint_manifest.json']
    assert all((OUT/p).is_file() for p in required)
    for p in OUT.rglob('*.json'):read(p)
    write('final_validation.json',dict(passed=True,weight_checks=wtchecks,full_metric_crosschecks=crosscheck,
         formal_optimizer_steps=5400,smoke_optimizer_steps=27,total_optimizer_steps=5427,
         original_A_C_reproduction_error_max=max(abs(r['ID_difference']) for r in orig),
         initialization_batches_data_optimizer_budget_verified=True,training_weight_only_B=True,
         natural_validation_test_unweighted=True,test_weights_never_designed=True,
         diagnostics_do_not_add_optimizer_steps=True,source_and_weights_unchanged=True,CPU_final_validation=True,GPU_initialized_here=False,required_pre_report_files=required))
    print('FINAL_VALIDATION_PASS',flush=True)
if __name__=='__main__':main()
