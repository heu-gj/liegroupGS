"""Additional explanatory diagnostics, no criterion/parameter change or fitting."""
import json,math
import torch
from torch.func import jacrev
from ms_se3_deeplie_v1 import se3_exp,se3_log
from ms_se3_deeplie_v1.local_geometry import covariance_statistics
from .common import CODE,OUT,write,values
from .mechanisms import StudyMechanism,partition,integral_bands
from .spd_study import trace_spectral
from .experiments import D

def run():
    cfg=json.loads((CODE/'study_config.json').read_text());m=StudyMechanism('D_integrated_bands',cfg)
    rows=[]
    for x in [torch.zeros(6),torch.tensor([.2,-.1,.3,.2,-.1,.1]),torch.tensor([2.,-.5,.2,1.6,.2,-.1])]:
        z=x/D
        qfuncs=[lambda y:(y[:3]*D[:3]/m.scales[1,:3]).square().sum(),
                lambda y:(y[3:]*D[3:]/m.scales[1,3:]).square().sum()]
        modal=[]
        for mode,qfn,a,b in [('rotation',qfuncs[0],m.scales[0,0]/m.scales[1,0],m.scales[2,0]/m.scales[1,0]),
                             ('translation',qfuncs[1],m.scales[0,3]/m.scales[1,3],m.scales[2,3]/m.scales[1,3])]:
            q=qfn(z);g=partition(q,a,b);dg=jacrev(lambda s:partition(s,a,b))(q)
            jq=jacrev(qfn)(z);hq=jacrev(jacrev(qfn))(z)
            grad=m.beta[:,None]*g[:,None]*jq
            base=m.beta[:,None,None]*g[:,None,None]*hq
            extra=m.beta[:,None,None]*dg[:,None,None]*jq[None,:,None]*jq[None,None,:]
            direct=jacrev(lambda y:m.beta*integral_bands(qfn(y),a,b))(z)
            directH=jacrev(jacrev(lambda y:m.beta*integral_bands(qfn(y),a,b)))(z)
            if float((grad-direct).abs().max())>1e-10 or float((base+extra-directH).abs().max())>1e-9:raise AssertionError('Integrated gate derivative decomposition wrong')
            modal.append({'mode':mode,'q':float(q),'derivative_partition_gate':values(g),
                          'branch_gradient_beta_g_gradq':values(grad),
                          'branch_Hessian_beta_g_Hq':values(base),
                          'branch_Hessian_beta_gprime_gradq_outer':values(extra),
                          'gradient_error':float((grad-direct).abs().max()),'Hessian_error':float((base+extra-directH).abs().max())})
        rows.append({'xi':values(x),'modal_decomposition':modal})
    write('integrated_derivative_decomposition.json',{'passed':True,'rows':rows,
          'D_not_a_g_times_expert_value_mixture':'D integrates a slope gate, so its explicit value-mixture gate-gradient term is not applicable; its gate derivative enters the Hessian and is included exactly.',
          'not_detaching_gates':True})
    # Deterministic metric parameter possibilities; no fitted weights.
    stress=[]
    for logscale in [-8.,-4.,0.,4.,8.]:
        x=torch.tensor([.2,-.1,.15,.25,-.1,.05]);u=x[None,:]/m.scales
        base_q=u.square().sum(-1)
        Ws=torch.exp(torch.tensor(logscale))*torch.eye(6)[None].expand(3,-1,-1)
        q=torch.einsum('ki,kij,kj->k',u,Ws,u)
        from ms_se3_deeplie_v1.metrics import pseudo_huber
        stress.append({'case':'unbounded_joint_uniform_shrink','logscale':logscale,'W_eigen':math.exp(logscale),
                       'fixed_alpha_Huber_loss':float(pseudo_huber(q).mean()),'identity_loss':float(pseudo_huber(base_q).mean()),
                       'performance_improvement_claim':False})
    # Metrics can absorb all physical scales: A_k equal => equal likelihoods.
    Ws=torch.diag_embed((m.scales/m.scales[1]).square())
    x=torch.tensor([.2,-.1,.15,.25,-.1,.05]);u=x[None]/m.scales
    q=torch.einsum('ki,kij,kj->k',u,Ws,u)
    logits=-q/2+torch.linalg.slogdet(Ws).logabsdet/2-m.scales.log().sum(-1)
    stress.append({'case':'W_absorbs_D_exactly','W_diagonal':values(Ws.diagonal(dim1=-2,dim2=-1)),
                   'q_equal':values(q),'Gaussian_responsibilities':values(torch.softmax(logits,-1)),
                   'reason':'All physical A_k=Dk^-T Wk Dk^-1 identical. Equal responsibilities here demonstrate degeneracy, not forced balanced activation.'})
    # A bounded trace-preserving stress fixture; no optimizer update.
    for t in [-2.,0.,2.]:
        W=trace_spectral(torch.diag(torch.linspace(-t,t,6)))
        stress.append({'case':'trace6_bounded_perturbation','strength':t,'W_eigen':values(torch.linalg.eigvalsh(W)),
                       'condition':float(torch.linalg.cond(W)),
                       'fixed_alpha_Huber_loss':float(pseudo_huber(torch.einsum('ki,ij,kj->k',u,W,u)).mean())})
    write('frozen_vs_variable_metric_diagnostics.json',{'rows':stress,'no_optimization':True,'identity_frozen_in_primary_comparison':True})
    # Secondary tie diagnostic leaves primary argmax and sample labels untouched.
    tie=[];d=json.loads((OUT/'mechanisms/D_integrated_bands.json').read_text())
    for r in d['records']:
        if r['group']=='medium_rotation':
            norms=r['gradient_norm'];sort=sorted(norms,reverse=True)
            tie.append({'id':r['id'],'primary_winner':r['gradient_dominant'],'norms':norms,
                        'top_two_relative_gap':(sort[0]-sort[1])/max(sort[0],1e-30),
                        'interpretation':'15deg probe is an analytical S/M gradient tie under beta=[1,.5,.25]; do not call arbitrary argmax a decisive S preference.'})
    # Radial curvature per branch, distinguish full Frobenius from active direction.
    radial=[]
    for r in d['records']:
        if not r['scan']:continue
        if r['group']=='pure_tx':v=torch.tensor([0.,0.,0.,1.,0.,0.])
        elif r['group']=='pure_rx':v=torch.tensor([1.,0.,0.,0.,0.,0.])
        else:v=torch.tensor([1.,2.,-1.,1.,-.5,.2]);v/=v.norm()
        H=torch.tensor(r['Hessians_common_units'])
        radial.append({'id':r['id'],'group':r['group'],'amplitude':r['amplitude'],
                       'branch_directional_curvature_vHv':values(torch.einsum('i,kij,j->k',v,H,v)),
                       'full_Hessian_norm_winner':r['Hessian_dominant'],
                       'inactive_mode_contribution_caveat':'Full six-axis Frobenius norm includes sensitivity in the unexcited rotation/translation mode; its S branch remains active at zero residual in that mode.'})
    write('ownership_ties_and_directional_curvature.json',{'medium_rotation_ties':tie,'scan_directional_curvature':radial,
              'primary_metrics_unchanged':True,'not_all_Hessian_ownership_specialized':True})
    # Covariance vs J rank preserved; gates do not alter shared code.
    gen=torch.Generator().manual_seed(cfg['seed']+11)
    rich=torch.randn(256,6,generator=gen)*torch.tensor([.5,.5,.5,.4,.4,.4])
    line=torch.zeros(128,6);line[:,3]=torch.linspace(-1,1,128)
    write('shared_covariance_rank_diagnostic.json',{
        'same_code_for_every_candidate':True,'rich_synthetic':covariance_statistics(m.encode(se3_exp(rich))),
        'single_translation':covariance_statistics(m.encode(se3_exp(line))),
        'zero_pose_population':covariance_statistics(m.encode(torch.eye(4).expand(128,4,4))),
        'not_a_gate_performance_metric':True})
if __name__=='__main__':
    from .common import cpu_setup
    cpu_setup();run()
