"""Fixed grouping transition audit and portable initial per-example records."""
from .common import *
from .gradients import normlog_branches,vector_stats

def main():
    setup();tr=tensor_data('train');initialrows=[];transitions=[];cross=[]
    for seed in CFG['seeds']:
        w=load(OUT/f'weights/seed_{seed}.pt');labels=w['labels'];raw=load(OUT/f'initial_diagnostics/seed_{seed}.pt');J=raw['branch_gradients'];norm=J.sum(1).norm(dim=-1);total=J.sum((0,1));totalnorm=total.square().sum()
        for i,meta in enumerate(tr['metadata']):
            branch=J[i];t=branch.sum(0);tn=t.square().sum()
            initialrows.append(dict(seed=seed,id=meta['id'],true_motion_group=meta['group'],frozen_sample_group='SML'[int(labels[i])],
                omega_rad=val(raw['residuals'][i,:3]),v_m=val(raw['residuals'][i,3:]),
                total_sample_parameter_gradient_norm=float(norm[i]),parameter_branch_norms=val(branch.norm(dim=-1)),
                branch_projections_on_sample_total=val(branch@t/tn.clamp_min(1e-30)),
                sample_projection_on_global_total=float(t@total/totalnorm) if totalnorm>1e-28 else None,
                fixed_weight=float(w['weights'][i])))
        for k,b in enumerate('SML'):
            ix=labels==k
            for g in ['small','medium','large']:
                ids=torch.tensor([m['group']==g for m in tr['metadata']]);cross.append(dict(seed=seed,frozen_sample_group=b,true_motion_group=g,n=int((ix&ids).sum()),
                    fraction_of_frozen_group=float((ix&ids).sum()/ix.sum())))
        for group in ['A','B','C']:
            for step in [0,600]:
                data=load(OUT/f'formal/seed_{seed}/{group}/diagnostics/raw_{step:04d}.pt');owner=normlog_branches(data['xi']).norm(dim=-1).argmax(-1)
                for k,b in enumerate('SML'):
                    ix=labels==k
                    for j,current in enumerate('SML'):
                        transitions.append(dict(seed=seed,model=group,step=step,frozen_initial_group=b,current_residual_owner=current,
                            n=int((ix&(owner==j)).sum()),frozen_group_total=int(ix.sum()),fraction=float((ix&(owner==j)).sum()/ix.sum()),
                            note='Current residual ownership is a D loss probe for all groups; C has no actual branches. Not used for weights or evaluation.'))
    csvwrite('initial_sample_exposure.csv',initialrows);csvwrite('frozen_group_true_motion_contingency.csv',cross);csvwrite('residual_group_transition.csv',transitions)
    write('supplement_audit.json',dict(training_only_analysis=True,grouping_fixed=True,initial_sample_count=len(initialrows),transition_count=len(transitions),
         caution='Upweighting initially high residuals changes emphasis on samples, not branch functions; labels become stale as errors shrink. Cannot conclude a sole causal reason without another intervention.'))
    print('SUPPLEMENT_PASS',flush=True)
if __name__=='__main__':main()
