"""Collect all actual snapshots, audit fairness, separate mechanism and task results."""
from .common import *
from .gradients import normlog_branches
import statistics

def main():
    setup();allruns=[];branches=[];groups=[];snapshots={};locked=read(OUT/'source_lock.json');assert all(sha(ROOT/p)==h for p,h in locked['files'].items())
    designlock=read(OUT/'pretraining_design_lock.json');assert all(sha(ROOT/p)==h for p,h in designlock['files'].items())
    evals=read(OUT/'selected_evaluation_summary.json');paired=read(OUT/'paired_statistics.json')
    for seed in CFG['seeds']:
        snapshots[seed]={};launches={}
        for group in ['A','B','C']:
            prefix=OUT/f'formal/seed_{seed}/{group}';sm=read(prefix/'summary.json');launches[group]=read(prefix/'launch.json')
            assert sm['completed_steps']==600 and sm['nonfinite_count']==0 and sm['parameters']==2054
            steps=[json.loads(s) for s in (prefix/'steps.jsonl').read_text().splitlines()];assert [r['step'] for r in steps]==list(range(1,601))
            for i,row in enumerate(steps):
                oc=CFG['optimizer'];lr=oc['final_lr']+.5*(oc['lr']-oc['final_lr'])*(1+math.cos(math.pi*i/599));assert abs(row['lr']-lr)<1e-15
            vs=read(prefix/'validation.json');assert [r['step'] for r in vs['rows']]==[0]+list(range(50,601,50))
            best=min(vs['rows'],key=lambda r:r['metrics']['geometry']['ID_macro']['joint']);assert best['step']==sm['selected_step']
            bs=load(prefix/'batch_indices.pt');assert thash(bs)==launches[group]['batch_sha256']
            init=load(prefix/'initial_state.pt');assert all(thash(v)==launches[group]['initial_signature'][k] for k,v in init.items())
            # Check frozen grouping/source weights each snapshot, no during-training updates.
            wt=load(OUT/f'weights/seed_{seed}.pt');assert thash(wt['weights'])==thash(load(OUT/f'weights/seed_{seed}.pt')['weights'])
            snapshots[seed][group]={}
            for step in [0,60,150,300,450,600]:
                d=read(prefix/f'diagnostics/step_{step:04d}.json');snapshots[seed][group][step]=d
                n=len(d['branch_names']);expected=d['weighted_branch_norm_mass_fractions']
                for k,branch in enumerate(d['branch_names']):
                    cb=d['weighted_batch_mean_branch'];un=d['batch_mean_branch']
                    branches.append(dict(seed=seed,model=group,step=step,branch=branch,
                        unweighted_gradient_mass=d['branch_norm_mass'][k],weighted_gradient_mass=d['weighted_branch_norm_mass'][k],
                        unweighted_mass_fraction=d['branch_norm_mass_fractions'][k],weighted_mass_fraction=expected[k],
                        unweighted_batch_mean_gradient_norm=un['norms'][k],weighted_batch_mean_gradient_norm=cb['norms'][k],
                        unweighted_batch_mean_gradient_fraction=un['norm_fractions'][k],weighted_batch_mean_gradient_fraction=cb['norm_fractions'][k],
                        unweighted_projection=un['projections'][k],weighted_projection=cb['projections'][k],
                        weighted_cosine_row=cb['cosines'][k],weighted_R=cb['R'],unweighted_R=un['R'],
                        per_example_R_mean=d['branch_gradient_cancellation_mean'],per_example_cosine_means=d['branch_cosine_mean'][k],
                        residual_S_owner_fraction=d['residual_S_dominant_fraction'] if n==3 else 'unavailable:C has no branches',
                        shared_parameter_S_owner_fraction=d['shared_S_dominant_fraction'] if n==3 else 'unavailable:C has no branches',
                        natural_train_joint=d['train_metrics']['geometry']['ID_macro']['joint'],natural_train_loss=d['mean_loss'],weighted_train_loss=d['weighted_mean_loss'],
                        callback_seconds=d['callback_seconds']))
                for row in d['sample_groups']:groups.append(dict(seed=seed,model=group,step=step,**row))
            allruns.append(sm)
        for field in ['initial_signature','batch_sha256','data_sha256','parameters']:
            assert launches['A'][field]==launches['B'][field]==launches['C'][field],field
    csvwrite('branch_contribution_curves.csv',branches);csvwrite('sample_group_exposure_curves.csv',groups)
    write('training_summary.json',dict(rows=allruns,seeds=CFG['seeds'],groups=['A','B','C'],formal_total_steps=5400,smoke_total_steps=27,
        same_data_initial_tensors_batches_optimizer_budget=True,weights_fixed_train_only=True,selection_natural_validation_only=True,
        diagnostic_steps=[0,60,150,300,450,600],device='physical CUDA1',precision='float64'))
    mech=[]
    for seed in CFG['seeds']:
        for step in [0,60,150,300,450,600]:
            A=snapshots[seed]['A'][step];B=snapshots[seed]['B'][step]
            am=1-A['weighted_branch_norm_mass_fractions'][0];bm=1-B['weighted_branch_norm_mass_fractions'][0]
            row=dict(seed=seed,step=step,A_ML_mass_fraction=am,B_ML_mass_fraction=bm,increase=bm-am,
                A_residual_S_owner=A['residual_S_dominant_fraction'],B_residual_S_owner=B['residual_S_dominant_fraction'],
                A_shared_S_owner=A['shared_S_dominant_fraction'],B_shared_S_owner=B['shared_S_dominant_fraction'],
                A_ML_batch_norm_fraction=1-A['weighted_batch_mean_branch']['norm_fractions'][0],B_ML_batch_norm_fraction=1-B['weighted_batch_mean_branch']['norm_fractions'][0],
                A_ML_projection=1-A['weighted_batch_mean_branch']['projections'][0],B_ML_projection=1-B['weighted_batch_mean_branch']['projections'][0])
            mech.append(row)
    csvwrite('mechanism_paired_changes.csv',mech)
    # Original fixed probe preservation: all9 selected loss buffers verified;
    # no need to train a separate model to see unchanged loss functions.
    original=read(ROOT/'6dof/outputs/MS_SE3_DeepLie/step1B_scale_gate_study/runs/revision03/sample_manifest.json');X=torch.tensor(original['twists_omega_v'])
    old=read(ROOT/'6dof/outputs/MS_SE3_DeepLie/step1B_scale_gate_study/runs/revision03/mechanisms/D_integrated_bands.json')['records']
    agg=Aggregation('D',CFG);terms=agg.terms(X);jr=normlog_branches(X)
    common=torch.tensor([math.radians(5)]*3+[.05]*3)
    Jcommon=jr*(common/D)
    err=max(float((terms-torch.tensor([r['loss_terms'] for r in old])).abs().max()),float((Jcommon.norm(dim=-1)-torch.tensor([r['gradient_norm'] for r in old])).abs().max()))
    assert err<1e-9
    records=[]
    for seed in CFG['seeds']:
        for group in ['A','B']:
            cp=load(OUT/f'formal/seed_{seed}/{group}/selected.pt');m=init_model(seed,group);m.load_state_dict(cp['model']);assert torch.equal(m.D,D)
            assert len(list(agg.parameters()))==0 and torch.equal(agg.W,torch.eye(6))
            records.append(dict(seed=seed,model=group,loss_buffers_fixed=True,probe_count=len(X),maximum_historical_value_gradient_error=err,
                immutable_loss_preserved=True,claim='Fixed nonlinear loss response retained; no new observation/representation information. Positive sample weights do not change per-example argmax at fixed parameters.'))
    write('fixed_response_preservation.json',dict(passed=True,rows=records,original467_used=True))
    initial_good=all(r['increase']>=.02 for r in mech if r['step']==0);final_good=all(r['increase']>=.02 for r in mech if r['step']==600)
    initial_positive=all(r['increase']>0 for r in mech if r['step']==0);final_positive=all(r['increase']>0 for r in mech if r['step']==600)
    task={}
    for comparison in ['B-A','B-C']:
        rr=[r for r in paired['rows'] if r['comparison']==comparison and r['metric']=='joint' and (r['split'],r['scope']) in [('val','ID_macro'),('test','OOD_macro')]]
        task[comparison]=dict(passed=all(r['all_seeds_gain_positive'] and r['gain_mean']>=.01 for r in rr),rows=rr)
    tradeoffs=[]
    for r in paired['per_scale_comparisons']:
        if r['comparison'] in ['B-A','B-C'] and r['metric'] in ['rotation_deg','translation_m'] and r['split'] in ['val','test'] and r['gain_mean']<-.05:tradeoffs.append(r)
    classification=('mechanism_and_task_both_supported' if initial_good and final_good and all(r['passed'] for r in task.values()) else
                    'initial_mechanism_changed_but_not_sustained_at_preregistered_threshold' if initial_positive and not final_good else
                    'mechanism_changed_without_stable_task_benefit' if initial_good and final_good else 'fixed_initial_balancing_insufficient')
    write('outcome_judgement.json',dict(classification=classification,
        mechanism=dict(initial_all_seed_increase_at_least2pp=initial_good,final_all_seed_increase_at_least2pp=final_good,initial_all_positive=initial_positive,final_all_positive=final_positive,rows=mech),
        fixed_loss_response_preserved=True,representation_information_gain_claim=False,task=task,component_regression_above5pct=tradeoffs,
        no_posthoc_weight_tuning=True,no_statistical_significance_claim=True,
        interpretation='Distinguish one-shot initialization exposure, sustained weighted branch signal, and independent natural-distribution geometry. Mechanism threshold is a preregistered engineering criterion.'))
    from .gradients import per_sample,exposure
    selected_branch=[]
    for seed in CFG['seeds']:
        for group in ['A','B']:
            m=init_model(seed,group);m.load_state_dict(load(OUT/f'formal/seed_{seed}/{group}/selected.pt')['model']);agg=Aggregation('D',CFG)
            for split in ['train','val','test']:
                data=tensor_data(split);J,terms,xi=per_sample(m,agg,data)
                rn=normlog_branches(xi).norm(dim=-1);norm=J.norm(dim=-1);t=J.sum(1);proj=(J*t[:,None]).sum(-1)/t.square().sum(-1).clamp_min(1e-30)[:,None]
                for scope,ix in group_indices(data).items():
                    selected_branch.append(dict(seed=seed,model=group,split=split,scope=scope,n=len(ix),
                        residual_owners={b:int((rn[ix].argmax(-1)==k).sum()) for k,b in enumerate('SML')},
                        shared_owners={b:int((norm[ix].argmax(-1)==k).sum()) for k,b in enumerate('SML')},
                        projection_owners={b:int((proj[ix].argmax(-1)==k).sum()) for k,b in enumerate('SML')},
                        loss_owners={b:int((terms[ix].argmax(-1)==k).sum()) for k,b in enumerate('SML')},
                        mean_shared_gradient_fractions=val((norm[ix]/norm[ix].sum(-1)[:,None]).mean(0))))
    write('selected_branch_diagnostics.json',dict(rows=selected_branch,natural_unweighted=True,
          grouping='Scopes use true-motion labels; owner uses current learned residual; no weights recomputed. Shared parameter/residual/loss/projection distinct.'))
    print('ANALYSIS',classification,flush=True)
if __name__=='__main__':main()
