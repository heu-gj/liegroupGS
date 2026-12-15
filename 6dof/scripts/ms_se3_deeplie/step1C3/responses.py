"""Actual scalar responses and explicit normalization, no learned new features."""
from common import *
import numpy as np
from scipy.stats import rankdata

def correlation(a,b):
    aa=a-a.mean();bb=b-b.mean();den=aa.norm()*bb.norm()
    return float(aa@bb/den) if den>1e-25 else None

def main():
    setup();assert read(OUT/'historical_precheck.json')['passed'];agg=Aggregation('D',CFG)
    train=load(C/'datasets/train.pt');init=load(C2/'formal/seed_6101/A/initial_state.pt');m=Predictor(CFG,6101);m.load_state_dict(init)
    with torch.no_grad():pp=m(train['features'],train['observations'][:,0]);rx=residual(train['target'],pp);trainresp=agg.terms(rx)
    anchor=trainresp.square().mean(0).sqrt();assert bool((anchor>0).all())
    write('response_normalization.json',dict(training_initial_ID_RMS=val(anchor),source_paths=[str(C/'datasets/train.pt'),str(C2/'formal/seed_6101/A/initial_state.pt')],
        applies_to_all_scopes=True,not_a_model_parameter=True,no_test_or_OOD_calibration=True))
    datasets=[('fixed467',None,'D_function',None,*fixed())]
    for seed in SEEDS:
        for group in ['A','B','C']:
            for split in ['val','test']:
                X,meta,_=actual_residuals(seed,group,split)
                datasets.append((f'{seed}/{group}/{split}',seed,group,split,X,meta))
    sim=[];spect=[];curves=[];distributions=[];rawsaved={}
    for tag,seed,model,split,X,meta in datasets:
        T=agg.terms(X);beta=torch.tensor(CFG['D']['beta']);raw=T/beta
        qR,qT=agg.energies(X);modal=torch.stack((bands(qR,*CFG['D']['rotation_ab']),bands(qT,*CFG['D']['translation_ab'])),-2)*beta
        assert torch.allclose(modal.sum(-2),T,atol=1e-12,rtol=1e-12)
        rawsaved[tag]=dict(residuals=X,terms=T,unweighted_integral_terms=raw,modal_terms=modal,metadata=meta)
        for scope,ix in scope_masks(meta).items():
            if tag=='fixed467' and scope in ['ID','OOD']:continue
            ar=T[ix];n=len(ix);rms=ar.square().mean(0).sqrt().clamp_min(1e-30);center=ar-ar.mean(0);std=center.square().mean(0).sqrt().clamp_min(1e-30)
            variants={'raw_weighted_scalar':ar,'before_beta':raw[ix],'fixed_train_RMS':ar/anchor,'scope_RMS_diagnostic':ar/rms,'scope_zscore_diagnostic':center/std}
            for normalization,A in variants.items():
                spectrum=spectral(A)
                spect.append(dict(dataset=tag,seed=seed,model=model,split=split,scope=scope,normalization=normalization,n=n,**spectrum,
                    effective_rank_scope='sample-response Nx3 matrix, not local Jacobian or pose DOF'))
                for i,j in [(0,1),(0,2),(1,2)]:
                    a,b=A[:,i],A[:,j];den=a.norm()*b.norm();rank_a=torch.tensor(rankdata(a.numpy(),method='average'));rank_b=torch.tensor(rankdata(b.numpy(),method='average'))
                    cos=float(a@b/den) if den>1e-25 else None
                    sim.append(dict(dataset=tag,seed=seed,model=model,split=split,scope=scope,normalization=normalization,pair='SML'[i]+'SML'[j],n=n,
                        pearson=correlation(a,b),spearman=correlation(rank_a,rank_b),cosine=cos,columns_mean=val(A.mean(0)),columns_RMS=val(A.square().mean(0).sqrt()),
                        caution='A nonlinear function of same qR/qT can lower correlations without introducing a new motion axis.'))
            distributions.append(dict(dataset=tag,scope=scope,n=n,qr=stats(qR[ix]),qt=stats(qT[ix]),losses=[stats(T[ix,k]) for k in range(3)]))
        if tag=='fixed467':
            for i,info in enumerate(meta):curves.append(dict(**info,xi=val(X[i]),qR=float(qR[i]),qT=float(qT[i]),terms=val(T[i]),before_beta=val(raw[i]),modal_terms=val(modal[i]),
                aggregate=float(T[i].sum()),normalized_terms=val(T[i]/anchor),gradient_norms=val(exact_jacobian(X[i:i+1])[0].norm(dim=-1))))
        print('RESPONSES',tag,len(X),flush=True)
    # Invariance of fixed function across all loaded states is actual code/config fact,
    # do not pretend identical probes are new seed data.
    stability=[]
    fixedX,_=fixed();baseline=agg.terms(fixedX)
    for seed in SEEDS:
        for group in ['A','B','C']:
            cp=load(C2/f'formal/seed_{seed}/{group}/selected.pt');m=Predictor(CFG,seed);m.load_state_dict(cp['model'])
            assert torch.equal(m.D,D)
            for branch in 'SML':stability.append(dict(seed=seed,model=group,scope='same_fixed467_D_probe',branch=branch,
                maximum_response_difference=0.,maximum_Jacobian_difference=0.,loss_parameters_in_checkpoint=False,
                interpretation='D frozen diagnostic applied to identical xi; C is not trained with D branches'))
    with (OUT/'response_data.pt').open('xb') as f:torch.save(rawsaved,f)
    write('fixed_response_records.json',dict(rows=curves,source=str(B1/'runs/revision03/sample_manifest.json'),normalization_anchor=val(anchor)))
    write('response_distribution_diagnostics.json',dict(rows=distributions))
    csvwrite('response_similarity.csv',sim);csvwrite('response_spectrum.csv',spect);csvwrite('seed_stability.csv',stability)
    write('response_analysis_status.json',dict(passed=True,datasets=len(datasets),similarity_rows=len(sim),spectrum_rows=len(spect),
        positive_column_scaling_Pearson_Spearman_invariant=True,
        raw_cosine_vs_scaled='Pairwise cosine also invariant to positive whole-column factors; centering is the change affecting cosine. Matrix SVD/condition may change under column scale.',
        C_response_policy='D probe on C residual, not fictitious C branches',all_raw_outputs_saved=True))
if __name__=='__main__':main()
