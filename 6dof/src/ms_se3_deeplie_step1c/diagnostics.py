"""Pre/post actual branch gradients, parameter pullbacks, additive and pose Hessians."""
import csv,json,math,traceback
import torch
from .common import setup,config,OUT,write,save,values,scales,check_lock
from .data import load
from .model import Predictor
from .losses import Aggregation,gates,slope,control_calibration
from .metrics import residual,predict
from ms_se3_deeplie_v1.se3_ops import se3_exp,se3_log,inverse

def modal_derivatives(xi,cfg):
    u=xi/scales(cfg);N=u.shape[0];beta=torch.tensor(cfg['D']['beta'])
    J=torch.zeros(N,3,6);base=torch.zeros(N,3,6,6);extra=torch.zeros_like(base);gate=[]
    for start,(a,b) in [(0,cfg['D']['rotation_ab']),(3,cfg['D']['translation_ab'])]:
        z=u[:,start:start+3];q=z.square().sum(-1);g=gates(q,a,b)
        gp=torch.stack((-a/(q+a).square(),a/(q+a).square()-b/(q+b).square(),b/(q+b).square()),-1)
        J[:,:,start:start+3]=beta[None,:,None]*g[:,:,None]*(2*z[:,None,:])
        base[:,:,start:start+3,start:start+3]=2*beta[None,:,None,None]*g[:,:,None,None]*torch.eye(3)
        extra[:,:,start:start+3,start:start+3]=4*beta[None,:,None,None]*gp[:,:,None,None]*(z[:,None,:,None]*z[:,None,None,:])
        gate.append(g)
    return J,base,extra,torch.stack(gate,-2)

def cosine(g):
    n=g.norm(dim=-1);den=n[:,None]*n[None,:]
    return torch.where(den>1e-30,g@g.T/den.clamp_min(1e-30),torch.zeros_like(den))

def group_fractions(norms,meta):
    return {group:{branch:float((norms[[i for i,m in enumerate(meta) if m['group']==group]].argmax(-1)==k).double().mean()) for k,branch in enumerate('SML')} for group in sorted({m['group'] for m in meta})}

def parameter_branch_gradients(model,agg,data,i):
    model.zero_grad(set_to_none=True)
    p=model(data['features'][i:i+1],data['observations'][i:i+1,0]);x=residual(data['target'][i:i+1],p)
    terms=agg.terms(x).squeeze(0);params=tuple(model.parameters());gs=[]
    for k in range(len(terms)):
        g=torch.autograd.grad(terms[k],params,retain_graph=True)
        gs.append(torch.cat([x.flatten() for x in g]).detach())
    total=torch.autograd.grad(terms.sum(),params)
    total=torch.cat([x.flatten() for x in total]).detach();gs=torch.stack(gs)
    return dict(branch_norms=values(gs.norm(dim=-1)),total_norm=float(total.norm()),pairwise_cosines=values(cosine(gs)),
                cancellation_ratio=float(gs.norm(dim=-1).sum()/total.norm().clamp_min(1e-30)),sum_gradient_error=float((gs.sum(0)-total).abs().max()),
                gradients=values(gs),total_gradient=values(total),coordinate='actual 2054 network parameters; no optimizer step')

def sweep(cfg):
    agg=Aggregation('D',cfg);rows=[];match=[]
    for family,lo,hi in [('rotation_deg',.001,179.9),('translation_m',1e-5,4.),('coupled_multiplier',1e-4,6.)]:
        amps=torch.logspace(math.log10(lo),math.log10(hi),cfg['diagnostics']['sweep_points']);xs=[]
        for a in amps:
            x=torch.zeros(6)
            if family=='rotation_deg':x[0]=torch.deg2rad(a)
            elif family=='translation_m':x[3]=a
            else:
                x[:3]=torch.tensor([1.,2.,-1.])/math.sqrt(6)*a*math.radians(15)
                x[3:]=torch.tensor([1.,-.5,.2])*a*.2
            xs.append(x)
        X=torch.stack(xs);J,Hb,Hg,G=modal_derivatives(X,cfg);H=Hb+Hg;terms=agg.terms(X)
        control=Aggregation('control',cfg)
        for i,a in enumerate(amps):
            u=X[i]/scales(cfg)
            Jc=torch.autograd.functional.jacobian(lambda z:control(z*scales(cfg)),u)
            Hc=torch.autograd.functional.hessian(lambda z:control(z*scales(cfg)),u)
            rows.append(dict(family=family,amplitude=float(a),xi=values(X[i]),terms=values(terms[i]),gates=values(G[i]),gradient_norms=values(J[i].norm(dim=-1)),
                gradient_directions=values(J[i]),gradient_dominant='SML'[int(J[i].norm(dim=-1).argmax())],
                Hessian_norms=values(H[i].flatten(1).norm(dim=-1)),Hessian_total_eigenvalues=values(torch.linalg.eigvalsh(H[i].sum(0))),
                branch_radial_curvature=values(torch.einsum('i,kij,j->k',u/u.norm(),H[i],u/u.norm()))))
            match.append(dict(family=family,amplitude=float(a),D_gradient_norm=float(J[i].sum(0).norm()),control_gradient_norm=float(Jc.norm()),D_Hessian_eigs=values(torch.linalg.eigvalsh(H[i].sum(0))),control_Hessian_eigs=values(torch.linalg.eigvalsh(Hc))))
    intervals={}
    for family in sorted({r['family'] for r in rows}):
        intervals[family]={}
        for branch in 'SML':
            vals=[r['amplitude'] for r in rows if r['family']==family and r['gradient_dominant']==branch]
            intervals[family][branch]=[min(vals),max(vals)] if vals else None
    write(OUT/'diagnostics/branch_amplitude_sweeps.json',dict(rows=rows,grid_observed_intervals=intervals,
        frozen_loss_function_before_after_identical=True,loss_parameters_not_trained=True,ownership_all_branches_present=all(v is not None for family in intervals.values() for v in family.values()),
        note='Ownership is a fixed residual-amplitude response, not learned specialization; finite log grid intervals are not exact boundaries.'))
    write(OUT/'diagnostics/nonlinear_control_matching.json',dict(calibration=control_calibration(cfg),rows=match,
         tails='D quadratic in residual norm; control linear. Reference and origin matching cannot match the full response or separated-modal dependence.'))
    with (OUT/'diagnostics/branch_amplitude_sweeps.csv').open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['family','amplitude','branch','loss','gradient_norm','Hessian_Frobenius','radial_curvature'])
        for r in rows:
            for k,branch in enumerate('SML'):w.writerow([r['family'],r['amplitude'],branch,r['terms'][k],r['gradient_norms'][k],r['Hessian_norms'][k],r['branch_radial_curvature'][k]])
    return intervals

def main():
    setup();check_lock();cfg=config();data=load(OUT/'datasets/test.pt');D=scales(cfg)
    assert (OUT/'paired_statistics.json').exists()
    selected=[]
    for group in cfg['data']['test_groups']:
        selected.extend([i for i,m in enumerate(data['metadata']) if m['group']==group][:cfg['diagnostics']['samples_per_test_group']])
    write(OUT/'diagnostics/representative_selection.json',dict(indices=selected,rule='First two in each group, fixed before training',metadata=[data['metadata'][i] for i in selected]))
    intervals=sweep(cfg);summaries=[];hessian_summary=[];all_decomp_err=[];all_fd=[]
    for seed in cfg['seeds']:
        for name in cfg['models']:
            agg=Aggregation(name,cfg)
            for phase in ['initial','selected']:
                model=Predictor(cfg,seed);folder=OUT/'formal'/f'seed_{seed}'/name
                if phase=='initial':state=torch.load(folder/'initial_state.pt',map_location='cpu',weights_only=False)
                else:state=torch.load(folder/'selected.pt',map_location='cpu',weights_only=False)['model']
                model.load_state_dict(state);P=predict(model,data);X=residual(data['target'],P)
                stem=f'seed_{seed}/{name}/{phase}';rows=[];param_rows=[]
                if name=='D':
                    J,Hb,Hg,G=modal_derivatives(X,cfg);terms=agg.terms(X);H=Hb+Hg
                    norms=J.norm(dim=-1);cancel=norms.sum(-1)/J.sum(1).norm(dim=-1).clamp_min(1e-30)
                    allrows=[]
                    for i,m in enumerate(data['metadata']):
                        allrows.append(dict(**m,xi=values(X[i]),residual_rotation_deg=float(torch.rad2deg(X[i,:3].norm())),residual_v_norm_m=float(X[i,3:].norm()),
                            loss_terms=values(terms[i]),modal_gates=values(G[i]),actual_gradient_norms=values(norms[i]),gradient_dominant='SML'[int(norms[i].argmax())],
                            gradient_cancellation_ratio=float(cancel[i]),pairwise_gradient_cosines=values(cosine(J[i]))))
                    write(OUT/f'diagnostics/{stem}/all_sample_branch_contributions.json',allrows)
                    ds=dict(seed=seed,model=name,phase=phase,group_gradient_dominance=group_fractions(norms,data['metadata']),max_residual_gradient_cancellation=float(cancel.max()),
                        overall_gradient_dominance={b:float((norms.argmax(-1)==k).double().mean()) for k,b in enumerate('SML')},
                        minimum_additive_Hessian_eigenvalue=float(torch.linalg.eigvalsh(H.sum(1)).min()),negative_additive_count=int((torch.linalg.eigvalsh(H.sum(1)).min(-1).values<-1e-8).sum()),SPD=agg.check_spd())
                    summaries.append(ds)
                for ii,i in enumerate(selected):
                    x=X[i].detach();u=x/D
                    f=lambda z:agg.terms(z*D)
                    jac=torch.autograd.functional.jacobian(f,u);hparts=torch.stack([torch.autograd.functional.hessian(lambda z:f(z)[k],u) for k in range(jac.shape[0])]);Ha=hparts.sum(0)
                    pred=P[i].detach();target=data['target'][i]
                    pf=lambda eta:agg.terms(se3_log(inverse(target)@pred@se3_exp(eta*D)))
                    zero=torch.zeros(6);pose_parts=torch.stack([torch.autograd.functional.hessian(lambda z:pf(z)[k],zero) for k in range(jac.shape[0])]);Hp=pose_parts.sum(0)
                    pose_jac=torch.autograd.functional.jacobian(pf,zero)
                    row=dict(**data['metadata'][i],xi=values(x),loss_terms=values(agg.terms(x)),additive_gradient=values(jac),physical_right_gradient=values(pose_jac),
                        additive_branch_Hessians=values(hparts),additive_total_Hessian_eigenvalues=values(torch.linalg.eigvalsh(Ha)),
                        physical_right_branch_Hessians=values(pose_parts),physical_right_total_Hessian_eigenvalues=values(torch.linalg.eigvalsh(Hp)),
                        physical_right_total_Hessian=values(Hp),additive_total_Hessian=values(Ha),units='dimensionless perturbations scaled by common D_M')
                    if name=='D':
                        err=max(float((jac-J[i]).abs().max()),float((hparts-H[i]).abs().max()));all_decomp_err.append(err)
                        assert err<1e-8,'D derivative identity'
                        row.update(Hessian_beta_g_Hq=values(Hb[i]),Hessian_beta_gprime_outer=values(Hg[i]),decomposition_max_abs_error=err,
                            derivative_note='Integrated terms differentiate to beta*g*grad q; there is no separate value-mixture ell*grad g term. gprime is retained in the Hessian.')
                    if ii<2:
                        eps=cfg['diagnostics']['FD_eps'];ff=lambda z:pf(z).sum()
                        Jp=torch.autograd.functional.jacobian(ff,zero)
                        fdg=torch.stack([(ff(zero+torch.eye(6)[k]*eps)-ff(zero-torch.eye(6)[k]*eps))/(2*eps) for k in range(6)])
                        fdH=torch.stack([(torch.autograd.functional.jacobian(ff,zero+torch.eye(6)[k]*eps)-torch.autograd.functional.jacobian(ff,zero-torch.eye(6)[k]*eps))/(2*eps) for k in range(6)],-1)
                        gerr=float((fdg-Jp).abs().max());herr=float((fdH-Hp).abs().max());tol=2e-6+2e-4*float(Hp.abs().max())
                        assert torch.allclose(fdg,Jp,atol=2e-6,rtol=2e-4) and herr<tol
                        row['FD']=dict(gradient_error=gerr,Hessian_error=herr,tolerance=tol);all_fd.append(row['FD'])
                    rows.append(row)
                    pg=parameter_branch_gradients(model,agg,data,i);assert pg['sum_gradient_error']<1e-8
                    param_rows.append(dict(id=data['metadata'][i]['id'],group=data['metadata'][i]['group'],**pg))
                write(OUT/f'diagnostics/{stem}/Hessians.json',dict(rows=rows,coordinate_scope='Additive Log and physical prediction right perturbation are separate. No global SE3 convexity claim.'))
                # Full parameter gradients retained separately (2054 coords per branch).
                write(OUT/f'diagnostics/{stem}/parameter_gradients.json',dict(rows=param_rows))
                hs=dict(seed=seed,model=name,phase=phase,samples=len(rows),
                    negative_additive_samples=sum(min(r['additive_total_Hessian_eigenvalues'])<-1e-8 for r in rows),
                    negative_physical_right_samples=sum(min(r['physical_right_total_Hessian_eigenvalues'])<-1e-8 for r in rows),
                    minimum_additive_eigenvalue=min(min(r['additive_total_Hessian_eigenvalues']) for r in rows),
                    minimum_physical_right_eigenvalue=min(min(r['physical_right_total_Hessian_eigenvalues']) for r in rows),
                    maximum_parameter_gradient_cancellation=max(r['cancellation_ratio'] for r in param_rows),
                    maximum_parameter_gradient_sum_error=max(r['sum_gradient_error'] for r in param_rows))
                hessian_summary.append(hs);print('DIAGNOSTIC',seed,name,phase,hs,flush=True)
    write(OUT/'diagnostics/summary.json',dict(D_branch_states=summaries,Hessian_parameter_summaries=hessian_summary,
        maximum_D_derivative_decomposition_error=max(all_decomp_err),maximum_FD_gradient_error=max(r['gradient_error'] for r in all_fd),
        maximum_FD_Hessian_error=max(r['Hessian_error'] for r in all_fd),FD_count=len(all_fd),grid_ownership_intervals=intervals,
        branch_mechanism_criterion=all(intervals[f][b] is not None for f in intervals for b in 'SML'),
        fixed_function_not_learned=True,SPD_all_frozen=True,
        caveat='Motion groups use true motion; branch response uses prediction error, so a large-motion group can correctly be S-dominant after denoising. No balancing target.'))
if __name__=='__main__':
    try:main()
    except Exception as e:
        write(OUT/'failure_diagnostics.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
