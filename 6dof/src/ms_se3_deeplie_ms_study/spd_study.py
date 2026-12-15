"""Deterministic SPD stress paths and differentiable protected alternatives."""
import math
import torch
from .common import write,values

def spectral_box(H,lower=.5,upper=2.):
    H=(H+H.T)/2
    I=torch.eye(H.shape[0],dtype=H.dtype)
    S=torch.linalg.solve(I+torch.matrix_exp(-H),I)
    return lower*I+(upper-lower)*S

def trace_spectral(H):
    """W=I+0.25(K-tr(K)/6 I), K=tanh(H) in matrix sense.

    eig(K) in (-1,1) => eig(centered K) in (-2,2); eig(W) in (.5,1.5),
    trace exactly 6, cond <3. No zero uniform shrinking direction.
    """
    n=H.shape[0];I=torch.eye(n,dtype=H.dtype)
    K=2*torch.linalg.solve(I+torch.matrix_exp(-2*(H+H.T)/2),I)-I
    return I+.25*(K-K.trace()/n*I)

def stats(W,x):
    e=torch.linalg.eigvalsh(W)
    return {'eigenvalues':values(e),'trace':float(W.trace()),'logdet':float(torch.linalg.slogdet(W).logabsdet),
            'condition':float(e.max()/e.min()),'quadratic_probe_loss':float(x@W@x)}

def run():
    x=torch.tensor([.7,-.2,.1,.5,-.3,.8]);rows=[]
    q,_=torch.linalg.qr(torch.arange(36,dtype=torch.float64).reshape(6,6)/20+torch.eye(6))
    for path in ['uniform_scale','anisotropic_condition']:
        for logscale in torch.linspace(-12,12,81):
            eigen=torch.exp(logscale).expand(6).clone() if path=='uniform_scale' else torch.exp(torch.linspace(-float(logscale),float(logscale),6))
            B=q@torch.diag(eigen)@q.T
            H=q@torch.diag(eigen.log())@q.T
            methods={'unbounded_SPD':B+1e-6*torch.eye(6),
                     'trace_normalized':6*B/B.trace(),
                     'logdet_regularized':B+1e-6*torch.eye(6),
                     'spectral_box':spectral_box(H),
                     'trace_plus_spectral':trace_spectral(H),
                     'condition_only_uniform_scale_unfixed':torch.exp(logscale)*torch.eye(6),
                     'frozen_identity':torch.eye(6)}
            for method,W in methods.items():
                s=stats(W,x)
                s['logdet_only_penalty']=-s['logdet']
                s['trace_logdet_identity_penalty']=s['trace']-s['logdet']-6
                rows.append({'path':path,'logscale':float(logscale),'method':method,**s})
    # Values and first/second gradients verified at a nondegenerate symmetric point.
    H=(torch.arange(36).reshape(6,6).double()-17)/200
    H=(H+H.T)/2;H.requires_grad_(True)
    gradients={}
    for label,fn in [('spectral_box',spectral_box),('trace_plus_spectral',trace_spectral)]:
        ok=torch.autograd.gradcheck(fn,(H,),atol=1e-6,rtol=1e-4)
        second=torch.autograd.gradgradcheck(lambda z:(x@fn(z)@x),(H,),atol=1e-6,rtol=1e-4)
        gradients[label]={'gradcheck':ok,'gradgradcheck':second}
        if not ok or not second:raise AssertionError('SPD autograd failed')
    write('spd_weight_stability.json',{'passed':True,'rows':rows,'gradient_checks':gradients,
        'main_gate_experiments':'frozen W=I; differentiable feasible SPD examples are stress-tested without optimizer steps',
        'frozen_vs_learnable':'Fixed deterministic perturbations of Cholesky/eigen coordinates show possible loss shrinkage; no learned improvement or training trajectory is claimed.',
        'conclusions':{'trace_normalization':'fixes trace and uniform shrink, does not bound smallest eigenvalue or condition; directional shrink still possible',
                       'logdet_only':'penalizes collapse but encourages unbounded expansion; regularizer not a hard spectral constraint',
                       'trace_logdet':'coercive around I, finite penalty cannot establish a hard eigenvalue/condition bound or identify task geometry',
                       'spectral_box':'hard eigen bounds prevent zero/inf but loss can still prefer lower bound',
                       'condition_only':'uniform shrink leaves condition=1; insufficient',
                       'trace_plus_spectral':'smooth trace6 and eigen in (.5,1.5), condition<3; anisotropy bounded, no scale-free shrink; still requires proper task and controls',
                       'influence_on_scales':'frozen or bounded dimensionless W protects physical D interpretation; unrestricted W can absorb or erase branch scales'},
        'formulas':{'spectral_box':'l I+(u-l)(I+exp(-H))^-1',
                    'trace_spectral':'I+0.25(K-tr(K)/6 I), K=2(I+exp(-2 sym H))^-1-I'},
        'optimizer_steps':0})
    return rows
