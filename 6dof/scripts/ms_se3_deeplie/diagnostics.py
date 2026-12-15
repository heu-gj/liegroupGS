"""Complete Step1B diagnostics, all comparisons use deterministic same samples.

Imported by the runner. No optimization. Losses and spectral pathologies are
reported without performance gates; only mathematical/numerical checks gate.
"""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import torch
from torch import autograd
from ms_se3_deeplie_v1 import *
from ms_se3_deeplie_v1.analytical import vec
from ms_se3_deeplie_v1.se3_ops import inverse,relative_right,relative_left
from ms_se3_deeplie_v1.model import NeuralPoseEncoder
from ms_se3_deeplie_v1.synthetic import motion_cases,covariance_populations,amplitude_sweeps
from ms_se3_deeplie_v1.local_geometry import right_jacobian,jacobian_statistics,covariance_statistics,pullback
from ms_se3_deeplie_v1.metrics import quadratic

AXES=['rx','ry','rz','tx','ty','tz']
D=torch.tensor([math.radians(5)]*3+[.05]*3,dtype=torch.float64)

def tolist(a):return a.detach().tolist()
def maximum(a):
    if not bool(torch.isfinite(a).all()):raise FloatingPointError('nonfinite diagnostic tensor')
    return float(a.detach().abs().max())
def error(a,b):return maximum(a-b)
def cov(z):return covariance_statistics(z.detach())

def fresh_models(cfg):
    q=MSSE3DeepLie(cfg).double()
    ncfg={k:v for k,v in cfg['neural_baseline'].items() if k not in ['enabled','status']}
    neural=NeuralPoseEncoder(**ncfg).double()
    single=SingleMetric(matrix=q.equivalent_metric().detach()).double()
    return {'analytical':AnalyticalSE3Representation(),'single_equivalent':single,
            'three_quadratic':q,'scale_separated':MSSE3ScaleSeparated(cfg).double(),
            'neural_untrained':neural}


def lifted_pose_metric(t,A):
    """SPD W(T) on vec(T); J^T W(T) J=A for exact right-local z.

    At I, B=[vec(H_i)], P=(B^T B)^-1 B^T. W0=P^T A P + (I-BP).
    At T, pull W0 back by L(T^-1). Complement weight is fixed positive 1.
    Units are inherited from A; homogeneous constant coordinates have no
    physical tangent variation. This local lift is not a new loss branch.
    """
    rep=AnalyticalSE3Representation()
    b=rep.generators()@vec(torch.eye(4))
    b=b.T
    p=torch.linalg.solve(b.T@b,b.T)
    complement=torch.eye(16)-b@p
    w0=p.T@A@p+complement
    transport=rep.motion_matrix(inverse(t))
    return transport.T@w0@transport


def local_geometry_report(cfg):
    models=fresh_models(cfg);q=models['three_quadratic'];sep=models['scale_separated']
    samples=motion_cases(cfg['seed'])
    anchor_indices=[0,8,16,24,32,40,48,56,80,103,127]
    records=[];branches=[];curvatures=[]
    for index in anchor_indices:
        sample=samples[index];t=sample['T'];a=sample['T_ref']
        for name,model in models.items():
            j=right_jacobian(model.encode,t)
            I=torch.eye(j.shape[0])
            row={'model':name,'sample_id':sample['id'],'pose':tolist(t),'J_right_Dx6':tolist(j),
                 'raw_J':jacobian_statistics(j),
                 'dimensionless_J_5deg_50mm':jacobian_statistics(j,coordinate_scales=D),
                 'W_definition':f'I{j.shape[0]}','encoder_pullback_G_JtWJ':tolist(j.T@j),
                 'encoder_pullback_eigenvalues':tolist(torch.linalg.eigvalsh(j.T@j)),
                 'encoder_pullback_condition':float(torch.linalg.cond(j.T@j))}
            if name in ['single_equivalent','three_quadratic','scale_separated']:
                A=model.metric() if isinstance(model,SingleMetric) else (model.equivalent_metric() if name=='three_quadratic' else model.local_origin_metric())
                W=lifted_pose_metric(t,A)
                G=pullback(j,W)
                row.update({'local_lifted_W_definition':'W(T)=L(T^-1)^T [P^T A P + (I-BP)] L(T^-1), full formula in architecture_design.md',
                            'local_lifted_W':tolist(W),'local_lifted_G_JtWJ':tolist(G),
                            'local_lifted_G_vs_A_error':error(G,A),
                            'local_lifted_W_eigen_min':float(torch.linalg.eigvalsh(W).min()),
                            'local_lifted_G_eigenvalues':tolist(torch.linalg.eigvalsh(G)),
                            'loss_origin_metric_only':name=='scale_separated'})
                if error(G,A)>1e-8:raise AssertionError('Lifted metric tangent mismatch')
            records.append(row)
        xi=se3_log(relative_right(a,t))
        zero=torch.zeros(6)
        for name in ['single_equivalent','three_quadratic','scale_separated','neural_untrained']:
            model=models[name]
            if name=='neural_untrained':
                zref=model.encode(a).detach()
                f=lambda delta:(model.encode(t@se3_exp(delta*D))-zref).square().sum()
                coord=None
            else:
                f=lambda delta:model(a,t@se3_exp(delta*D))['loss']
                coord=autograd.functional.hessian(lambda x:model.from_twist(x)['loss'],xi)
            grad=autograd.functional.jacobian(f,zero)
            H=autograd.functional.hessian(f,zero)
            if not bool(torch.isfinite(H).all() and torch.isfinite(grad).all()):raise FloatingPointError('nonfinite physical Hessian')
            eig=torch.linalg.eigvalsh(H)
            curvatures.append({'model':name,'sample_id':sample['id'],'xi_Log_ref_inv_T':tolist(xi),
                               'right_retraction_dimensionless_Hessian':tolist(H),'eigenvalues':tolist(eig),
                               'negative_eigenvalue_count_tol_1e-8':int((eig < -1e-8).sum()),
                               'gradient_dimensionless':tolist(grad),'rotation_diagonal':tolist(H.diag()[:3]),
                               'translation_diagonal':tolist(H.diag()[3:]),
                               'rotation_translation_cross_norm':float(H[:3,3:].norm()),
                               'additive_xi_Hessian':None if coord is None else tolist(coord),
                               'curvature_caveat':'Global log-coordinate convexity does not guarantee positive retraction Hessian away from zero; negative curvature is recorded, not hidden.'})
        for name in ['three_quadratic','scale_separated']:
            model=models[name]
            for k,b in enumerate(cfg['branch_scales']):
                fb=lambda x:model.from_twist(x)['weighted_branch_loss'][k]
                H=autograd.functional.hessian(fb,xi)
                H0=autograd.functional.hessian(fb,zero)
                F=1/model.coordinate_scales[k]
                W=model.metrics[k]()
                # normalized residual Jacobian in additive xi coordinates
                residualJ=torch.diag(F)
                M=residualJ.T@W@residualJ
                branches.append({'model':name,'branch':b['name'],'sample_id':sample['id'],
                                 'D_diagonal_rad_m':tolist(model.coordinate_scales[k]),
                                 'normalized_residual_J_Dinv':tolist(residualJ),
                                 'dimensionless_residual_W':tolist(W),'residual_pullback_JtWJ':tolist(M),
                                 'weighted_branch_Hessian_at_zero':tolist(H0),
                                 'weighted_branch_Hessian_at_sample_xi':tolist(H),
                                 'sample_Hessian_eigenvalues':tolist(torch.linalg.eigvalsh(H)),
                                 'sample_Hessian_condition':float(torch.linalg.cond(H)),
                                 'at_zero_expected_2alphaA_error':error(H0,2*model.alpha[k]*M),
                                 'nonlinear_Hessian_not_equal_pullback':name=='scale_separated'})
    # All main methods share z; neural is observational only, never used as a performance gate.
    candidate=[r for r in records if r['model']!='neural_untrained']
    neural=[r for r in records if r['model']=='neural_untrained']
    origin=[];zero=torch.zeros(6);identity=torch.eye(4)
    for name in ['single_equivalent','three_quadratic','scale_separated']:
        model=models[name];H=autograd.functional.hessian(lambda u:model(identity,se3_exp(u*D))['loss'],zero)
        origin.append({'model':name,'Hessian_dimensionless':tolist(H),'eigenvalues':tolist(torch.linalg.eigvalsh(H)),
                       'condition':float(torch.linalg.cond(H))})
    return {'passed':all(r['raw_J']['numeric_rank']==6 for r in candidate) and all(min(r['eigenvalues'])>0 for r in origin),
            'model_J_records':records,'branch_individual_geometry':branches,
            'actual_pose_retraction_loss_curvature':curvatures,'origin_curvature':origin,
            'candidate_J_ranks':sorted({r['raw_J']['numeric_rank'] for r in candidate}),
            'neural_untrained_J_ranks_observed':sorted({r['raw_J']['numeric_rank'] for r in neural}),
            'neural_checkpoint':'none; fresh seed, never trained',
            'metric_scope':'G=Jz^T W_latent Jz and Jxi^T W6 Jxi are explicitly separate from full loss Hessian.'}


def effective_rank_report(cfg,geometry):
    populations=covariance_populations();models=fresh_models(cfg);rows=[];branch=[];loss_variance=[]
    for pop,p in populations.items():
        poses=p['poses'];identity=torch.eye(4).expand_as(poses)
        # Reconstruct principal residual from matrices, not nonprincipal input twists.
        xi=se3_log(poses)
        for name,m in models.items():
            z=m.encode(poses)
            rows.append({'model':name,'population':pop,'statistics':cov(z),
                         'distribution':'axis-uniform, angle-uniform on [0,pi], not Haar' if pop.startswith('rich') else pop,
                         'no_training':True})
        for name in ['three_quadratic','scale_separated']:
            m=models[name];out=m(identity,poses)
            for k in range(3):
                u=out['normalized_branch_residual'][:,k];feature=out['whitened_branch_features'][:,k]
                branch.append({'model':name,'population':pop,'branch':['S','M','L'][k],
                               'feature_definition':'chol(Wk)^T Dk^-1 Log(T), six-dimensional loss feature, not independent pose encoder',
                               'normalized_residual_covariance':cov(u),'whitened_residual_covariance':cov(feature),
                               'coordinate_variance':tolist(feature.var(0,unbiased=True)),
                               'rotation_variance_sum':float(feature[:,:3].var(0,unbiased=True).sum()),
                               'translation_variance_sum':float(feature[:,3:].var(0,unbiased=True).sum())})
            loss_variance.append({'model':name,'population':pop,
                                  'branch_loss_mean':tolist(out['branch_loss'].mean(0)),
                                  'branch_loss_variance':tolist(out['branch_loss'].var(0,unbiased=True))})
    return {'passed':all(x['statistics']['zero_variance_degenerate'] for x in rows if x['population']=='constant_identity'),
            'latent_covariance_records':rows,'branch_residual_feature_covariance_records':branch,
            'branch_loss_variance':loss_variance,
            'Jacobian_effective_rank_records':[{'model':r['model'],'sample':r['sample_id'],
                 'J_singular_values':r['raw_J']['singular_values'],
                 'J_singular_entropy_rank':r['raw_J']['singular_value_entropy_effective_rank'],
                 'J_energy_entropy_rank':r['raw_J']['squared_singular_value_entropy_effective_rank'],
                 'J_numeric_rank':r['raw_J']['numeric_rank']} for r in geometry['model_J_records']],
            'definitions':{'latent_covariance_entropy_rank':'exp(H(lambda / sum lambda)), over poses; zero variance -> null',
                           'J_energy_entropy_rank':'exp(H(s^2/sum(s^2))), local D x 6 J',
                           'J_numeric_rank':'threshold count, not entropy'},
            'targets_are_engineering_only':True,
            'warning':'Identical shared pose z for single/quadratic/nonlinear means identical pose covariance; nonlinear LOSS does not repair latent covariance rank.'}


def quadratic_equivalence_report(cfg):
    torch.manual_seed(cfg['seed']+4)
    rows=[];q=MSSE3DeepLie(cfg).double()
    settings=[('identity_initialized',q)]
    qp=MSSE3DeepLie(cfg).double()
    with torch.no_grad():
        for k,m in enumerate(qp.metrics):m.raw_lower.add_(torch.linspace(-.12,.16,21)*(k+1))
    settings.append(('perturbed_offdiagonal_SPD_no_training',qp))
    for setting,m in settings:
        for i in range(24):
            xi=torch.randn(6)*D*(i+1)/2
            xi.requires_grad_(True)
            out=m.from_twist(xi);A=m.equivalent_metric()
            single=SingleMetric(matrix=A.detach()).double()
            eq=quadratic(xi,A)
            grad=autograd.grad(out['loss'],xi,retain_graph=True)[0]
            gradeq=autograd.grad(eq,xi,retain_graph=True)[0]
            h=autograd.functional.hessian(lambda x:m.from_twist(x)['loss'],xi)
            heq=2*A
            gm=autograd.grad(out['loss'],tuple(m.parameters()),retain_graph=True)
            ge=autograd.grad(eq,tuple(m.parameters()),retain_graph=True)
            value_error=error(out['loss'],eq)
            r={'setting':setting,'sample':i,'xi':tolist(xi),'multi_loss':float(out['loss']),
               'equivalent_loss':float(eq),'equivalent_SingleMetric_loss':float(single.from_twist(xi)['loss']),
               'loss_error':value_error,'gradient_error':error(grad,gradeq),'hessian_error':error(h,heq),
               'metric_parameter_gradient_error':max(error(a,b) for a,b in zip(gm,ge)),
               'W_equivalent':tolist(A)}
            if value_error>1e-10+1e-12*abs(float(eq)) or r['gradient_error']>1e-9 or r['hessian_error']>1e-9 or r['metric_parameter_gradient_error']>1e-9:
                raise AssertionError('Quadratic equivalence identity violated')
            rows.append(r)
    # At different inputs no single constant quadratic metric fits nonlinear curvature.
    m=MSSE3ScaleSeparated(cfg).double();nonlinear=[]
    originH=2*m.local_origin_metric()
    for direction in [torch.tensor([0.,0.,0.,1.,0.,0.]),torch.tensor([1.,0.,0.,0.,0.,0.]),torch.tensor([.2,-.1,.3,.4,.2,-.1])]:
        for magnitude in [.01,.05,.2,.8,2.]:
            x=direction*magnitude
            a=m.from_twist(x)['loss'];b=m.from_twist(2*x)['loss']
            nonlinear.append({'direction':tolist(direction),'magnitude':magnitude,
                              'loss':float(a),'loss_at_2x':float(b),'homogeneous_quadratic_ratio_L2x_over_4Lx':float(b/(4*a)),
                              'Hessian_vs_origin_max_abs':error(m.xi_hessian(x),originH)})
    return {'passed':True,'equivalence_exact_for_constant_weights_even_when_metrics_learnable':True,
            'rows':rows,'formula':'A_eq=sum(alpha_k enabled_k Dk^-T Wk Dk^-1)',
            'conclusion':'当前三度量二次形式只是单一正定度量的重参数化，尚不能证明具有独立多尺度表达能力。',
            'qualification':'Learning can alter parameter-space optimization geometry, not the set of fixed loss functions; input-dependent gates would break the constant-weight identity.',
            'nonlinear_quadratic_refutation':nonlinear,
            'local_nonlinear_origin_equivalent_only':tolist(m.local_origin_metric())}


def per_branch_gradients(m,xi):
    x=xi.detach().clone().requires_grad_(True)
    out=m.from_twist(x);gs=[]
    for k in range(3):gs.append(autograd.grad(out['weighted_branch_loss'][k],x,retain_graph=True)[0])
    g=torch.stack(gs);dim=g*D
    norms=dim.norm(dim=-1)
    fractions=norms/norms.sum().clamp_min(1e-30)
    total=autograd.grad(out['loss'],x)[0]
    return {'branch_gradient_raw_rad_m':tolist(g),'branch_gradient_common_unit':tolist(dim),
            'branch_gradient_common_unit_norm':tolist(norms),'branch_gradient_norm_fraction':tolist(fractions),
            'total_gradient_raw':tolist(total),'gradient_sum_identity_error':error(g.sum(0),total)}


def synthetic_report(cfg):
    models=fresh_models(cfg);rep=models['analytical'];q=models['three_quadratic'];sep=models['scale_separated'];neural=models['neural_untrained']
    samples=motion_cases(cfg['seed']);rows=[]
    for index,s in enumerate(samples):
        a,b=s['T_ref'],s['T'];h=relative_right(a,b);g=relative_left(a,b);xi=se3_log(h)
        net=torch.eye(4);right_op=torch.eye(16);left_op=torch.eye(16);current=a
        for f in s['factors']:
            net=net@f
            right_op=rep.motion_matrix(f,action='right')@right_op
            world=current@f@inverse(current)
            left_op=rep.motion_matrix(world)@left_op
            current=current@f
        neural_r=neural.encode(b)-rep.act(g,neural.encode(a))
        item={'id':s['id'],'group':s['group'],'input_relative_T':tolist(h),'xi_principal':tolist(xi),
              'twist_v_norm_m':float(xi[3:].norm()),'actual_translation_distance_m':float(h[:3,3].norm()),
              'rotation_deg':float(xi[:3].norm()*180/math.pi),'physical_right_chain_endpoint_error':error(a@net,b),
              'left_chain_matrix_error':error(left_op,rep.motion_matrix(g)),
              'right_chain_antihomomorphism_error':error(right_op,rep.motion_matrix(net,action='right')),
              'shared_encoder_equivariance_error':error(rep.act(g,rep.encode(a)),rep.encode(b)),
              'shared_chain_encoded_closure_error':error(left_op@rep.encode(a),rep.encode(b)),
              'true_closed_cycle_error':error(rep.motion_matrix(inverse(g))@left_op,torch.eye(16)),
              'neural_untrained_action_compatibility_RMS':float(neural_r.square().mean().sqrt()),
              'neural_no_group_representation_claim':True,
              'analytical_response_norm':float((rep.encode(b)-rep.encode(a)).norm()),
              'neural_response_norm':float((neural.encode(b)-neural.encode(a)).norm()),'factors':len(s['factors'])}
        for name in ['single_equivalent','three_quadratic','scale_separated']:
            model=models[name];out=model.from_twist(xi)
            entry={'loss':float(out['loss'])}
            if name!='single_equivalent':
                w=out['weighted_branch_loss'];den=w.sum()
                grads=per_branch_gradients(model,xi)
                entry.update({'branch_loss':tolist(out['branch_loss']),'weighted_branch_loss':tolist(w),
                              'loss_fraction':tolist(w/den.clamp_min(1e-30)),
                              'attenuation':tolist(out['branch_attenuation']),**grads})
            item[name]=entry
        rows.append(item)
    amplitudes=[]
    for s in amplitude_sweeps():
        x=s['xi'];qout=q.from_twist(x);out=sep.from_twist(x)
        H=sep.xi_hessian(x);eig=torch.linalg.eigvalsh(H)
        amplitudes.append({**{k:v for k,v in s.items() if k!='xi'},'xi':tolist(x),
                           'scale_separated_loss':float(out['loss']),'quadratic_loss':float(qout['loss']),
                           'scale_separated_branch_losses':tolist(out['branch_loss']),
                           'scale_separated_branch_attenuation':tolist(out['branch_attenuation']),
                           'scale_separated_branch_q':tolist(out['branch_quadratic']),
                           'scale_separated_loss_fraction':tolist(out['weighted_branch_loss']/out['loss'].clamp_min(1e-30)),
                           'scale_separated_Hessian_eigenvalues':tolist(eig),
                           'scale_separated_common_unit_Hessian':tolist(D[:,None]*H*D[None,:]),
                           **per_branch_gradients(sep,x)})
    grouped=[]
    for name in sorted({s['group'] for s in samples}):
        subset=[r for r in rows if r['group']==name]
        arr=torch.tensor([r['scale_separated']['loss_fraction'] for r in subset])
        gr=torch.tensor([r['scale_separated']['branch_gradient_norm_fraction'] for r in subset])
        grouped.append({'group':name,'count':len(subset),'mean_loss_fraction':tolist(arr.mean(0)),
                        'mean_gradient_fraction':tolist(gr.mean(0)),
                        'S_loss_dominant_fraction':float((arr.argmax(-1)==0).double().mean()),
                        'S_gradient_dominant_fraction':float((gr.argmax(-1)==0).double().mean())})
    gates=[]
    for i,b in enumerate(cfg['branch_scales']):
        gates.append({'branch':b['name'],'translation_half_curvature_transition_q1_m':b['translation_m'],
                      'rotation_q1_transition_deg':b['rotation_deg'],
                      'gradient_attenuation_at_q1':1/math.sqrt(2),
                      'radial_Hessian_attenuation_at_q1':1/(2**1.5)})
    return {'passed':all(r['left_chain_matrix_error']<1e-10 and r['right_chain_antihomomorphism_error']<1e-10 and r['true_closed_cycle_error']<1e-10 for r in rows),
            'case_count':len(rows),'samples':rows,'amplitude_sweeps':amplitudes,'group_activation_summary':grouped,
            'scale_transitions':gates,'response_criterion':'largest local sensitivity/gradient, and robust attenuation/curvature transition. No accuracy best-branch claim without a task/noise model.',
            'honest_mechanism_verdict':'Distinct nonlinear transition radii and amplitude-dependent Hessians exist. Equal-alpha nested scales produce S-dominance rather than clean S/M/L ownership; nonquadratic scale response is not exclusive scale routing.',
            'underlying_shared_representation_has_not_changed':True}


def gradients_report(cfg):
    models=fresh_models(cfg);rows=[];hrows=[];params=[]
    chosen=[motion_cases(cfg['seed'])[i] for i in [0,8,16,24,32,40,48,56,80,103,127]]
    for sample in chosen:
        a,b=sample['T_ref'],sample['T'];zero=torch.zeros(12)
        for name in ['single_equivalent','three_quadratic','scale_separated','neural_untrained']:
            model=models[name]
            def f(delta):
                aa=a@se3_exp(delta[:6]*D);bb=b@se3_exp(delta[6:]*D)
                if name=='neural_untrained':return (model.encode(bb)-model.encode(aa)).square().sum()
                return model(aa,bb)['loss']
            g=autograd.functional.jacobian(f,zero)
            for eps in cfg['FD_eps_rad_or_m']:
                for endpoint in range(2):
                    for axis in [3,4,5,0,1,2]:
                        i=endpoint*6+axis;d=torch.eye(12)[i]*eps
                        fd=(f(d)-f(-d))/(2*eps);difference=abs(float(fd-g[i]));tolerance=cfg['FD_atol']+cfg['FD_rtol']*abs(float(g[i]))
                        r={'sample':sample['id'],'model':name,'endpoint':['ref','target'][endpoint],
                           'axis':AXES[axis],'physical_scale_rad_or_m':float(D[axis]),
                           'epsilon_dimensionless':eps,'autograd':float(g[i]),'central_fd':float(fd),
                           'abs_error':difference,'tolerance':tolerance,'passed':difference<=tolerance}
                        rows.append(r)
                        if not r['passed']:raise AssertionError(f'Physical endpoint FD failed {r}')
            # Hessian is checked via central differences of Autograd gradients.
            H=autograd.functional.hessian(f,zero)
            eps=1e-4;columns=[]
            for i in range(12):
                d=torch.eye(12)[i]*eps
                gp=autograd.functional.jacobian(f,d);gm=autograd.functional.jacobian(f,-d)
                columns.append((gp-gm)/(2*eps))
            fdH=torch.stack(columns,-1)
            tolerance=1e-6+1e-4*maximum(H)
            hr={'sample':sample['id'],'model':name,'Hessian_FD_max_abs':error(H,fdH),
                'tolerance':tolerance,'passed':error(H,fdH)<=tolerance,
                'eigenvalues':tolist(torch.linalg.eigvalsh(H))}
            hrows.append(hr)
            if not hr['passed']:raise AssertionError(f'Hessian FD failed {hr}')
    for name in ['three_quadratic','scale_separated']:
        m=models[name]
        x=torch.tensor([.3,-.2,.1,.2,-.1,.2])
        for k,metric in enumerate(m.metrics):
            out=m.from_twist(x);g=autograd.grad(out['weighted_branch_loss'][k],metric.raw_lower)[0]
            original=metric.raw_lower.detach().clone()
            for i in range(len(g)):
                eps=1e-5
                with torch.no_grad():metric.raw_lower.copy_(original);metric.raw_lower[i]+=eps
                plus=m.from_twist(x)['weighted_branch_loss'][k].detach()
                with torch.no_grad():metric.raw_lower.copy_(original);metric.raw_lower[i]-=eps
                minus=m.from_twist(x)['weighted_branch_loss'][k].detach()
                with torch.no_grad():metric.raw_lower.copy_(original)
                fd=(plus-minus)/(2*eps)
                tolerance=1e-7+1e-5*abs(float(g[i]))
                r={'model':name,'branch':['S','M','L'][k],'packed_parameter':i,
                   'autograd':float(g[i]),'central_fd':float(fd),'abs_error':abs(float(g[i]-fd)),
                   'tolerance':tolerance,'passed':abs(float(g[i]-fd))<=tolerance}
                params.append(r)
                if not r['passed']:raise AssertionError(f'Metric parameter FD failed {r}')
    return {'passed':True,'physical_endpoint_axis_checks':rows,'physical_endpoint_Hessian_checks':hrows,
            'metric_parameter_checks':params,'axis_count':len(rows),'Hessian_count':len(hrows),
            'parameters_checked':len(params),'both_endpoints_kept_in_graph':True,
            'epsilon_scope':'Endpoint eps dimensionless, physical perturbation=eps*[5deg,50mm]; parameter eps additive packed-Cholesky coordinates.',
            'identity_gradient_zero_expected':True,'near_pi_derivative_scope':'Probes at pi +/- 0.001rad, difference steps do not cross Log cut; no global smoothness at pi claim.',
            'optimizer_steps':0}


def checkpoint_report(cfg,out):
    models=fresh_models(cfg);entries=[];x=torch.tensor([.1,-.2,.3,.2,-.1,.4]);T=se3_exp(x);a=se3_exp(torch.tensor([.3,.1,-.2,.1,-.1,.2]))
    directory=out/'checkpoints';directory.mkdir(exist_ok=True)
    for name,m in models.items():
        state=m.state_dict()
        # Nontrivial metric state: fixed perturbation, no training; restore exact.
        if hasattr(m,'metrics'):
            with torch.no_grad():
                for k,metric in enumerate(m.metrics):metric.raw_lower.add_(torch.linspace(-.02,.03,21)*(k+1))
        if name=='single_equivalent':
            with torch.no_grad():m.metric.raw_lower.add_(torch.linspace(-.01,.01,21))
        path=directory/f'{name}_cpu_initialization.pt'
        payload={'state_dict':m.state_dict(),'config':cfg,'model_name':name,'training_steps':0,
                 'artifact_kind':'fixed_initialization_serialization_test_not_trained_checkpoint','dtype':'float64'}
        torch.save(payload,path)
        restored=fresh_models(cfg)[name]
        read=torch.load(path,map_location='cpu',weights_only=True)
        restored.load_state_dict(read['state_dict'],strict=True)
        ze=error(m.encode(T),restored.encode(T))
        le=None
        if name in ['single_equivalent','three_quadratic','scale_separated']:
            before=m(a,T);after=restored(a,T);le=error(before['loss'],after['loss'])
        exact=max([ze]+([le] if le is not None else []))==0
        if not exact:raise AssertionError('Checkpoint restore changed predictions')
        entries.append({'model':name,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'training_steps':0,'artifact_kind':payload['artifact_kind'],'encode_reload_max_abs':ze,
                        'loss_reload_max_abs':le,'strict_state_dict':True,'weights_only_safe_load':True,
                        'parameters':sum(p.numel() for p in m.parameters()),'restored_state_equal':all(torch.equal(v,restored.state_dict()[k]) for k,v in m.state_dict().items())})
    return {'passed':True,'entries':entries,'historical_checkpoints_loaded':False,
            'new_checkpoints_not_trained_models':True,'optimizer_state':'none: no optimizer or optimizer step exists'}
