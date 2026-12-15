"""Phase F: independent finite differences, group tests, invariance and curvature."""
import json,math,torch
from torch.func import jacrev
from ms_se3_deeplie_v1 import (se3_exp,se3_log,se3_relative,se3_adjoint,
    AnalyticalSE3Representation,MSSE3DeepLie,MSSE3ScaleSeparated,SingleMetric)
from ms_se3_deeplie_v1.se3_ops import hat6,inverse
from ms_se3_deeplie_v1.synthetic import motion_cases
from ms_se3_deeplie_v1.lie_generators import relation_errors
from ms_se3_deeplie_v1.local_geometry import right_jacobian,jacobian_statistics,covariance_statistics
from .common import ROOT,write,values
from .mechanisms import NAMES,StudyMechanism
from .experiments import D,derivatives

def err(a,b):return float((a-b).detach().abs().max())
def validation(cfg):
    rep=AnalyticalSE3Representation();eye=torch.eye(4);group=[];Js=[]
    for i,s in enumerate(motion_cases(44921)):
        a,b=s['T_ref'],s['T'];h=se3_relative(a,b);g=se3_relative(a,b,action='left')
        row={'id':s['id'],'left_action':err(rep.act(g,rep.encode(a)),rep.encode(b)),
             'right_action':err(rep.act(h,rep.encode(a),action='right'),rep.encode(b)),
             'right_relative':err(a@h,b),'left_relative':err(g@a,b),
             'Exp_Log':err(se3_exp(se3_log(h)),h),
             'Adjoint':err(a@se3_exp(se3_log(h))@inverse(a),se3_exp(se3_adjoint(a)@se3_log(h))),
             'left_group':err(rep.motion_matrix(g@h),rep.motion_matrix(g)@rep.motion_matrix(h)),
             'right_antigroup':err(rep.motion_matrix(g@h,action='right'),rep.motion_matrix(h,action='right')@rep.motion_matrix(g,action='right'))}
        if max(v for k,v in row.items() if k!='id')>1e-10:raise AssertionError('group identity failed')
        group.append(row)
        if i%12==0:
            J=right_jacobian(rep.encode,b)
            st=jacobian_statistics(J,coordinate_scales=D)
            Js.append({'id':s['id'],'statistics':st})
            if st['numeric_rank']!=6:raise AssertionError('shared J rank lost')
    origin=[];FD=[];HFD=[];decomp=[];invariance=[];physicsFD=[]
    probes=[torch.zeros(6),torch.tensor([1e-8,-2e-8,1e-8,1e-8,2e-8,-1e-8]),
            torch.tensor([.03,-.02,.01,.005,-.002,.001]),
            torch.tensor([.25,-.12,.16,.2,-.1,.08]),
            torch.tensor([1.3,-.8,.5,1.6,-.7,.4]),
            torch.tensor([math.pi-.002,0.,0.,.1,-.08,.2])]
    base=json.loads((ROOT/'6dof/configs/ms_se3_deeplie_v1/step1B.json').read_text());legacy=[SingleMetric(matrix=MSSE3DeepLie(base).equivalent_metric().detach()).double(),MSSE3DeepLie(base).double(),MSSE3ScaleSeparated(base).double()]
    legacy_errors=[]
    for name,old in zip(NAMES[:3],legacy):
        new=StudyMechanism(name,cfg)
        for x in probes:
            legacy_errors.append({'mechanism':name,'loss_error':err(new.from_twist(x)['loss'],old.from_twist(x)['loss']),
                'grad_error':err(jacrev(lambda z:new.from_twist(z)['loss'])(x),jacrev(lambda z:old.from_twist(z)['loss'])(x))})
    if max(max(r['loss_error'],r['grad_error']) for r in legacy_errors)>1e-9:raise AssertionError('baseline reproduction error')
    for name in NAMES:
        model=StudyMechanism(name,cfg)
        f=lambda y:model.loss_terms(y*D).sum()
        for pi,x in enumerate(probes):
            y=x/D;g=jacrev(f)(y);H=jacrev(jacrev(f))(y)
            if not torch.isfinite(g).all() or not torch.isfinite(H).all():raise FloatingPointError(name)
            if pi==0:
                eig=torch.linalg.eigvalsh(H)
                if float(eig.min())<=0:raise AssertionError('origin metric not positive')
                origin.append({'mechanism':name,'loss_at_zero':float(f(y)),'gradient_at_zero':values(g),
                               'Hessian_at_zero':values(H),'eigenvalues':values(eig),
                               'pi_cut_globally_smooth_claim':False})
            for eps in cfg['FD_eps_dimensionless']:
                for j in range(6):
                    e=torch.eye(6)[j]*eps
                    fd=(f(y+e)-f(y-e))/(2*eps)
                    tolerance=cfg['FD_tolerance']['gradient_atol']+cfg['FD_tolerance']['gradient_rtol']*abs(float(g[j]))
                    r={'mechanism':name,'probe':pi,'axis':['rx','ry','rz','tx','ty','tz'][j],
                       'eps_common_units':eps,'autograd':float(g[j]),'central_difference':float(fd),
                       'error':abs(float(g[j]-fd)),'tolerance':tolerance,'passed':abs(float(g[j]-fd))<=tolerance}
                    FD.append(r)
                    if not r['passed']:raise AssertionError(f'Gradient FD {r}')
            eps=1e-5
            fdH=torch.stack([(jacrev(f)(y+torch.eye(6)[j]*eps)-jacrev(f)(y-torch.eye(6)[j]*eps))/(2*eps) for j in range(6)],-1)
            tolerance=cfg['FD_tolerance']['Hessian_atol']+cfg['FD_tolerance']['Hessian_rtol']*float(H.abs().max())
            r={'mechanism':name,'probe':pi,'error':err(H,fdH),'tolerance':tolerance,'passed':err(H,fdH)<=tolerance}
            HFD.append(r)
            if not r['passed']:raise AssertionError(f'Hessian FD {r}')
            # Product-rule gate gradient and second derivative identities, no detach in model.
            terms,ga,J,Hterms,own,route=derivatives(model,x[None])
            if model.kind=='mixture':
                gf=lambda z:model.gates(z*D);ef=lambda z:model.own_losses(z*D)
                gval=gf(y);eval=ef(y);jg=jacrev(gf)(y);je=jacrev(ef)(y)
                hg=jacrev(jacrev(gf))(y);he=jacrev(jacrev(ef))(y)
                expected=gval[:,None,None]*he+eval[:,None,None]*hg+jg[:,:,None]*je[:,None,:]+je[:,:,None]*jg[:,None,:]
                difference=err(expected,Hterms[0]);gradient_err=err(J[0],own[0]+route[0])
                decomp.append({'mechanism':name,'probe':pi,'Hessian_product_rule_error':difference,
                               'gradient_product_rule_error':gradient_err,'route_gradient_norm':float(route.norm()),
                               'frozen_gate_only_gradient_error_vs_full':float(route.sum(1).norm())})
                if difference>1e-8 or gradient_err>1e-9:raise AssertionError('gate product rule failed')
        # Paired world left-change invariance, distinguish Adjoint conjugation.
        a=se3_exp(torch.tensor([.3,-.2,.4,.5,.1,-.2]));b=a@se3_exp(torch.tensor([.2,-.1,.3,.4,-.2,.1]));world=se3_exp(torch.tensor([-.4,.1,.3,1.,-.7,.4]))
        v=model(a,b);wv=model(world@a,world@b)
        left_error=err(v['loss'],wv['loss']);gate_error=err(v['gates'],wv['gates'])
        if left_error>1e-9 or gate_error>1e-10:raise AssertionError('left-world invariant residual loss failed')
        h=se3_relative(a,b);frame=se3_exp(torch.tensor([.4,-.3,.2,2.,-1.,.5]));conjugate=inverse(frame)@h@frame
        invariance.append({'mechanism':name,'common_world_left_loss_error':left_error,
                           'common_world_left_gate_error':gate_error,
                           'Adjoint_conjugation_loss_difference':abs(float(model.from_twist(se3_log(h))['loss']-model.from_twist(se3_log(conjugate))['loss'])),
                           'Adjoint_invariant_claim':False})
        for pi in [2,3,5]:
            x=probes[pi];target=a@se3_exp(x);zero=torch.zeros(12)
            def pf(u):return model(a@se3_exp(u[:6]*D),target@se3_exp(u[6:]*D))['loss']
            # Frozen Step1B SE3 uses new_tensor constants unsupported by torch.func
            # in this installed torch version; classic autograd preserves exact code.
            g=torch.autograd.functional.jacobian(pf,zero);H=torch.autograd.functional.hessian(pf,zero);eps=1e-5
            errors=[]
            for j in range(12):
                v=torch.eye(12)[j]*eps;fd=(pf(v)-pf(-v))/(2*eps)
                tolerance=cfg['FD_tolerance']['gradient_atol']+cfg['FD_tolerance']['gradient_rtol']*abs(float(g[j]))
                r={'mechanism':name,'probe':pi,'endpoint':'ref' if j<6 else 'target','axis':j%6,
                   'error':abs(float(fd-g[j])),'tolerance':tolerance,'passed':abs(float(fd-g[j]))<=tolerance}
                errors.append(r)
                if not r['passed']:raise AssertionError(f'Endpoint derivative {r}')
            fdH=torch.stack([(torch.autograd.functional.jacobian(pf,zero+torch.eye(12)[j]*eps)-torch.autograd.functional.jacobian(pf,zero-torch.eye(12)[j]*eps))/(2*eps) for j in range(12)],-1)
            tol=cfg['FD_tolerance']['Hessian_atol']+cfg['FD_tolerance']['Hessian_rtol']*float(H.abs().max())
            if err(fdH,H)>tol:raise AssertionError('pose Hessian FD failed')
            physicsFD.append({'mechanism':name,'probe':pi,'axis_checks':errors,
                              'pose_Hessian_common_units_eigenvalues':values(torch.linalg.eigvalsh(H)),
                              'pose_Hessian_FD_error':err(H,fdH),'tolerance':tol})
    # Exact null: equal beta integrates partition to a quadratic; must be rejected as scale gain claim.
    equal=StudyMechanism('D_integrated_bands',cfg,beta=[1.,1.,1.])
    null=[]
    d=equal.scales[1]
    for x in probes:
        null.append(err(equal.from_twist(x)['loss'],(x/d).square().sum()))
    if max(null)>1e-10:raise AssertionError('integrated equal-beta null failed')
    # D curvature analytic bound only for fixed positive metrics, additive Log coordinates.
    bound=cfg['integrated_response_beta'][2]-(cfg['integrated_response_beta'][0]-cfg['integrated_response_beta'][2])/8
    write('math_validation.json',{'passed':True,'group_rows':group,'group_bracket_relations':relation_errors(rep.generators()),
          'Jacobian_rank_records':Js,'origin_rows':origin,'baseline_reproduction':legacy_errors,
          'invariance_rows':invariance,'gradient_product_rule_rows':decomp,
          'integrated_equal_beta_quadratic_null_max_abs':max(null),
          'D_radial_derivative_lower_bound':bound,'D_xi_total_Hessian_PD_claim':'fixed modal metrics, positive definite and all finite xi; principal Log cut and pose-retraction Hessian excluded',
          'no_global_geometric_stability_from_J_rank':True})
    write('gradient_audit.json',{'passed':True,'additive_log_axis_FD':FD,'additive_log_Hessian_FD':HFD,
          'physical_endpoint_checks':physicsFD,'FD_criteria_fixed_in_config':cfg['FD_tolerance'],
          'no_gate_gradients_detached':True,'no_training':True})
    return {'gradient_axis_count':len(FD),'Hessian_count':len(HFD),'physical_endpoint_axis_count':sum(len(r['axis_checks']) for r in physicsFD)}
