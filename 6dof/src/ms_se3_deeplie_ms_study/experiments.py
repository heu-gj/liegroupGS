"""Phase E: paired sweeps, signed derivatives, gate-vs-expert decomposition."""
import json,math
import torch
from torch.func import jacrev,vmap
from ms_se3_deeplie_v1 import se3_exp,se3_log
from ms_se3_deeplie_v1.synthetic import motion_cases
from .mechanisms import StudyMechanism,NAMES
from .common import ROOT,OUT,write,values
D=torch.tensor([math.radians(5)]*3+[.05]*3,dtype=torch.float64)

def samples(cfg):
    arrays=[];meta=[];n=cfg['scan_points_per_curve']
    # Piecewise analytic continuous sweep functions, sampled on a dense fixed log grid.
    for family,lo,hi in [('pure_tx',*cfg['translation_scan_m']),('pure_rx',*cfg['rotation_scan_deg']),('coupled',*cfg['coupled_scan_multiplier'])]:
        amps=torch.logspace(math.log10(lo),math.log10(hi),n)
        for i,a in enumerate(amps):
            x=torch.zeros(6)
            if family=='pure_tx':x[3]=a
            elif family=='pure_rx':x[0]=a*math.pi/180
            else:
                x[:3]=torch.tensor([1.,2.,-1.])/math.sqrt(6)*a*math.radians(15)
                x[3:]=torch.tensor([1.,-.5,.2])*a*.2
            arrays.append(x);meta.append({'id':f'{family}_{i}','group':family,'scan':True,'amplitude':float(a),'units':{'pure_tx':'m','pure_rx':'deg','coupled':'multiplier'}[family]})
    # Same geometry system as frozen Step1B, endpoints read only in memory.
    for s in motion_cases(44921):
        from ms_se3_deeplie_v1.se3_ops import relative_right
        arrays.append(se3_log(relative_right(s['T_ref'],s['T'])))
        meta.append({'id':'B_'+s['id'],'group':s['group'],'scan':False})
    gen=torch.Generator().manual_seed(cfg['seed']+1)
    for kind,rot,trans in [('small_translation',0,.005),('medium_translation',0,.2),('large_translation',0,1.6),
                           ('small_rotation',1,0),('medium_rotation',15,0),('large_rotation',120,0),
                           ('small_rot_large_translation',1,1.6),('large_rot_small_translation',120,.005)]:
        for i in range(12):
            axis=torch.randn(3,generator=gen);axis/=axis.norm()
            v=torch.randn(3,generator=gen);v/=v.norm()
            arrays.append(torch.cat((axis*math.radians(rot),v*trans)))
            meta.append({'id':f'{kind}_{i}','group':kind,'scan':False})
    return torch.stack(arrays),meta

def derivatives(model,X):
    # Work in common [5deg,50mm] coordinates for all mechanisms.
    Y=X/D
    f=lambda y:model.loss_terms(y*D)
    g=lambda y:model.gates(y*D)
    own=lambda y:model.own_losses(y*D)
    chunks=[]
    for yy in Y.split(48):
        terms=vmap(f)(yy).detach()
        gates=vmap(g)(yy).detach()
        J=vmap(jacrev(f))(yy).detach()
        H=vmap(jacrev(jacrev(f)))(yy).detach()
        if model.kind=='mixture':
            gd=vmap(jacrev(g))(yy).detach();ed=vmap(jacrev(own))(yy).detach();e=vmap(own)(yy).detach()
            own_term=gates[...,None]*ed
            gate_term=e[...,None]*gd
        else:
            own_term=J.clone();gate_term=torch.zeros_like(J)
        for data in [terms,gates,J,H,own_term,gate_term]:
            if not bool(torch.isfinite(data).all()):raise FloatingPointError('Nonfinite model derivative')
        chunks.append((terms,gates,J,H,own_term,gate_term))
    return [torch.cat([c[i] for c in chunks]) for i in range(6)]

def dominance(v,axis=-1):
    return v.argmax(axis)

def experiment(cfg):
    X,meta=samples(cfg)
    write('sample_manifest.json',{'twists_omega_v':values(X),'metadata':meta,'actual_physical_translation':'norm(Exp(xi)[:3,3]), not necessarily norm(v)',
                                  'scan_grid':'81 log-spaced samples per analytic amplitude function, same points for all models; no result-based sampling or selection'})
    result={};all_summaries=[]
    for name in NAMES:
        model=StudyMechanism(name,cfg)
        terms,gates,J,H,own,route=derivatives(model,X)
        radial=(J*X[:,None,:]/D).sum(-1)
        totalH=H.sum(1);eigs=torch.linalg.eigvalsh(totalH)
        jnorm=J.norm(dim=-1);hnorm=H.flatten(-2).norm(dim=-1)
        ownnorm=own.norm(dim=-1);routenorm=route.norm(dim=-1)
        cancel=(jnorm.sum(-1)/(J.sum(1).norm(dim=-1).clamp_min(1e-30)))
        own_route_error=float((J-own-route).abs().max())
        if own_route_error>1e-9:raise AssertionError('Gate product rule mismatch')
        records=[]
        for i,m in enumerate(meta):
            records.append({**m,'loss_terms':values(terms[i]),'loss':float(terms[i].sum()),'gates':values(gates[i]),
                'gradients_common_units':values(J[i]),'gradient_norm':values(jnorm[i]),'signed_radial_gradient':values(radial[i]),
                'Hessians_common_units':values(H[i]),'Hessian_frobenius_norm':values(hnorm[i]),
                'Hessian_trace':values(H[i].diagonal(dim1=-2,dim2=-1).sum(-1)),
                'expert_gradient_terms':values(own[i]),'gate_gradient_terms':values(route[i]),
                'expert_gradient_norm':values(ownnorm[i]),'gate_gradient_norm':values(routenorm[i]),
                'total_Hessian_eigenvalues':values(eigs[i]),
                'negative_Hessian_eigenvalue_count':int((eigs[i]<-cfg['curvature_eigenvalue_tol']).sum()),
                'total_signed_radial_gradient':float(radial[i].sum()),
                'gradient_cancellation_ratio_sum_norm_over_total_norm':float(cancel[i]),
                'loss_dominant':model.labels[int(terms[i].abs().argmax())],
                'gradient_dominant':model.labels[int(jnorm[i].argmax())],
                'Hessian_dominant':model.labels[int(hnorm[i].argmax())],
                'gate_dominant':model.labels[int(gates[i].argmax())]})
        summaries=[]
        for group in sorted({m['group'] for m in meta}):
            ix=[i for i,m in enumerate(meta) if m['group']==group]
            r={'group':group,'count':len(ix)}
            for key,source in [('loss',terms.abs()),('gradient',jnorm),('Hessian',hnorm),('gate',gates)]:
                winners=source[ix].argmax(-1)
                r[key+'_dominance_fraction']={label:float((winners==k).double().mean()) for k,label in enumerate(model.labels)}
            r['negative_radial_gradient_count']=sum(records[i]['total_signed_radial_gradient'] < -1e-8 for i in ix)
            r['negative_curvature_sample_count']=sum(records[i]['negative_Hessian_eigenvalue_count']>0 for i in ix)
            summaries.append(r)
        extra={}
        if model.name=='C_joint_9_experts':
            ps=model.parts(X);extra={'rotation_gate_marginals':values(ps['gate_rotation']),
                                    'translation_gate_marginals':values(ps['gate_translation'])}
        if model.kind=='integrated':
            ps=model.parts(X);extra={'rotation_derivative_gate':values(ps['gate_rotation']),
                                    'translation_derivative_gate':values(ps['gate_translation']),
                                    'illustrative_gate_display':'arithmetic mean of modal slope gates; actual terms/gradients are derivatives of F and not this display mean'}
        data={'mechanism':name,'labels':model.labels,'kind':model.kind,'records':records,'group_summaries':summaries,
              'decomposition_max_abs':own_route_error,'full_input_gradient_included':True,
              'global_summary':{'sample_count':len(X),'negative_radial_gradient_count':int((radial.sum(-1)<-1e-8).sum()),
                                'negative_curvature_sample_count':int((eigs.min(-1).values<-cfg['curvature_eigenvalue_tol']).sum()),
                                'minimum_Hessian_eigenvalue':float(eigs.min()),'max_gate_gradient_norm':float(routenorm.max()),
                                'max_cancellation_ratio':float(cancel.max())},**extra}
        write(f'mechanisms/{name}.json',data)
        result[name]=data
        all_summaries.append({'mechanism':name,**data['global_summary']})
        print('EXPERIMENT',name,data['global_summary'],flush=True)
    write('aggregation_comparison.json',{'summaries':all_summaries,'sample_count':len(X),
          'mechanism_capacity':'All retain exact same pose code and group representation; nonlinear aggregation expands scalar loss family beyond constant SPD, not pose information.',
          'no_gate_balance_targets':True,'definitions':cfg['dominance_definition']})
    ablations=[]
    pick=torch.tensor([[.01,0,0,.005,0,0],[math.radians(15),0,0,.2,0,0],[math.radians(120),0,0,1.6,0,0],[.01,0,0,1.6,0,0],[2.,0,0,.005,0,0]])
    for name in NAMES:
        model=StudyMechanism(name,cfg)
        if len(model.labels)==1:continue
        for i,x in enumerate(pick):
            for k in range(len(model.labels)):
                mask=[1.]*len(model.labels);mask[k]=0.
                for renorm in ([False] if model.kind=='integrated' else [False,True]):
                    func=lambda y:model.ablation_terms(y*D,mask,renormalize=renorm).sum()
                    base=lambda y:model.loss_terms(y*D).sum()
                    y=x/D;loss=func(y);grad=jacrev(func)(y);H=jacrev(jacrev(func))(y)
                    ablations.append({'mechanism':name,'probe':i,'disabled':model.labels[k],
                                      'mode':'mask_renormalize_gate' if renorm else 'drop_contribution_keep_gate',
                                      'full_loss':float(base(y)),'loss_after':float(loss),
                                      'gradient_norm_after':float(grad.norm()),'radial_gradient_after':float(grad@y),
                                      'Hessian_eigenvalues_after':values(torch.linalg.eigvalsh(H)),
                                      'changes_total_weights':renorm,'new_refit':False})
    write('branch_ablation.json',{'rows':ablations,'D_ablation_note':'D term deletion does not preserve proven total curvature bound; negative curvature after removal is reported. Re-normalizing displayed gates is undefined for the integrated objective.'})
    # No parameter fitting: temperature robustness for B/C at the same fixed probes.
    sensitivity=[]
    for temp in cfg['temperature_sensitivity_no_selection']:
        for name in ['B_feature_softmax','C_joint_9_experts']:
            model=StudyMechanism(name,cfg,temperature=temp)
            data=derivatives(model,pick)
            for i in range(len(pick)):
                terms,gates,J,H,own,gate=data
                sensitivity.append({'temperature':temp,'mechanism':name,'probe':i,'gates':values(gates[i]),
                                    'loss':float(terms[i].sum()),'radial_gradient':float(J[i].sum(0)@(pick[i]/D)),
                                    'Hessian_eigen_min':float(torch.linalg.eigvalsh(H[i].sum(0)).min())})
    write('temperature_sensitivity.json',{'rows':sensitivity,'no_temperature_selected_after_results':True})
    return result,X,meta
