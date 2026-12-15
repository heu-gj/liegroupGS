"""Loss deletion is diagnostic only: immutable predictors, validation-only ablations."""
from common import *
from torch.func import jacrev,vmap

def main():
    setup();agg=Aggregation('D',CFG);rows=[];curvature=[];predictcheck=[];taskpairs=[]
    X,meta=fixed();T=agg.terms(X);J=exact_jacobian(X)
    # Hessian can change after deletion; it is not a new trainable forward model.
    H=vmap(jacrev(jacrev(lambda u:agg.terms(u*D))))(X/D)
    for scope,indices in {'all_fixed467':torch.arange(len(X)),**{'fixed:'+g:torch.tensor([i for i,m in enumerate(meta) if m['group']==g]) for g in sorted({m['group'] for m in meta})}}.items():
        for subset,ks in SUBSETS.items():
            loss=T[indices][:,list(ks)].sum(-1);grad=J[indices][:,list(ks)].sum(1);h=H[indices][:,list(ks)].sum(1);eig=torch.linalg.eigvalsh(h)
            stack=J[indices][:,list(ks)]
            sv=torch.linalg.svdvals(stack);cut=torch.maximum(torch.ones(len(indices))*1e-12,sv[:,0]*1e-8);rank=(sv>cut[:,None]).sum(-1)
            full=T[indices].sum(-1);fullgrad=J[indices].sum(1)
            relative=float((full-loss).sum()/full.sum()) if float(full.sum())>1e-28 else None
            row=dict(scope=scope,seed=None,model='frozen_D_function',subset=subset,n=len(indices),diagnostic=True,
                ablation_kind='original beta preserved; terms deleted without renormalization',mean_loss=float(loss.mean()),
                aggregate_value_fraction_removed=relative,mean_gradient_norm=float(grad.norm(dim=-1).mean()),
                relative_total_gradient_change=float((grad-fullgrad).norm()/fullgrad.norm()),
                negative_Hessian_count=int((eig[:,-1]*0+eig[:,0]<-1e-8).sum()),Hessian_min_eigenvalue=float(eig.min()),
                stacked_J_rank_counts={str(k):int((rank==k).sum()) for k in range(4)},task_error='unavailable: loss-only motion probes have no predictor target estimation task',
                extra_training=False)
            rows.append(row)
            curvature.append(dict(scope=scope,subset=subset,minimum_eigenvalue=float(eig.min()),negative_samples=int((eig[:,0]<-1e-8).sum()),n=len(indices)))
    validation=load(C/'datasets/val.pt');natural=read(C2/'selected_evaluation_summary.json')
    for seed in SEEDS:
        for model in ['A','B','C']:
            cp=load(C2/f'formal/seed_{seed}/{model}/selected.pt');m=Predictor(CFG,seed);m.load_state_dict(cp['model']);signature=m.signature()
            stored=load(C2/f'evaluation/seed_{seed}/{model}/val_predictions.pt')
            with torch.no_grad():pred=torch.cat([m(validation['features'][i:i+256],validation['observations'][i:i+256,0]) for i in range(0,len(validation['target']),256)])
            assert torch.equal(pred,stored['predictions']) or torch.allclose(pred,stored['predictions'],atol=1e-12,rtol=1e-12)
            e=errors(validation['target'],pred);geom=aggregate(e,validation['metadata']);assert geom==natural[str(seed)][model]['val']['geometry']
            X=residual(validation['target'],pred);terms=agg.terms(X);jac=exact_jacobian(X)
            for scope,ix in scope_masks(validation['metadata']).items():
                for subset,ks in SUBSETS.items():
                    L=terms[ix][:,list(ks)].sum(-1);g=jac[ix][:,list(ks)].sum(1)
                    # No subset appears anywhere in Predictor.forward; confirm all7
                    # calls leave prediction identical on identical observations.
                    with torch.no_grad():again=m(validation['features'][ix],validation['observations'][ix,0])
                    p_error=float((again-pred[ix]).abs().max());assert p_error<1e-12
                    row=dict(scope='val:'+scope,seed=seed,model=model,subset=subset,n=len(ix),diagnostic=True,
                        ablation_kind='loss deletion only, unchanged frozen prediction; C uses D only as diagnostic',mean_loss=float(L.mean()),
                        mean_gradient_norm=float(g.norm(dim=-1).mean()),prediction_max_difference=p_error,
                        rotation_deg=float(e['rotation_deg'][ix].mean()),translation_m=float(e['translation_m'][ix].mean()),joint=float(e['joint'][ix].mean()),
                        joint_change_from_original=0.,task_metric_scope='unweighted validation diagnostic, not single-scale training result',extra_training=False)
                    rows.append(row)
            assert m.signature()==signature
            predictcheck.append(dict(seed=seed,model=model,selected_step=cp['step'],all7_validation_predictions_unchanged=True,
                    independent_scale_predictors_exist=False,original_geometric_validation=geom['ID_macro']))
            for scope in ['ID_macro','OOD_macro']:
                for split in ['val','test']:
                    g=natural[str(seed)][model][split]['geometry'].get(scope)
                    if g is not None:taskpairs.append(dict(seed=seed,model=model,split=split,scope=scope,**g,
                         source='existing frozen Step1C.2 result reused; no new test/OOD scale ablation',selected_step=cp['step']))
    csvwrite('scale_ablation_results.csv',rows);csvwrite('original_task_metrics.csv',taskpairs)
    write('scale_ablation_details.json',dict(curvature=curvature,predictor_checks=predictcheck,
        no_test_or_OOD_scale_ablations=True,validation_only_loss_deletion=True,
        unanswerable='Full D versus strongest independently trained single-scale S/M/L with matched resources: no such checkpoints exist; loss deletion cannot answer.',
        no_new_weights_or_selection=True,scalar_sum_objective_does_change_after_loss_deletion=True))
    fixedX,fixedmeta=fixed();fixedterms=agg.terms(fixedX)
    groups={}
    for i,info in enumerate(fixedmeta):
        if not info.get('scan'):groups.setdefault(info['group'],[]).append(i)
    invariant=[]
    for group,ids in groups.items():
        for i,j in zip(ids,ids[1:]):
            energies_i=torch.stack(agg.energies(fixedX[i]));energies_j=torch.stack(agg.energies(fixedX[j]))
            if torch.allclose(energies_i,energies_j,atol=1e-10,rtol=1e-12):
                error=float((fixedterms[i]-fixedterms[j]).abs().max())
                invariant.append(dict(group=group,id_i=fixedmeta[i]['id'],id_j=fixedmeta[j]['id'],max_scalar_response_difference=error,
                    rotation_axis_or_translation_direction_difference=float((fixedX[i]-fixedX[j]).norm())))
    write('same_energy_direction_probes.json',dict(pairs=invariant,
         assertion='All scalar branches depend only on qR and qT; equal modal energies erase axis/sign differences, modulo floating-point residuals. Shared pose representation still retains them.'))
    print('ABLATION_PASS',len(rows),flush=True)
if __name__=='__main__':main()
