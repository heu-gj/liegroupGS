"""Exact per-sample shared-network reverse mode, checked against full autograd."""
from .common import *
def normlog_branches(xi):
    u=xi/D.to(xi.device);J=torch.zeros(len(u),3,6,device=u.device,dtype=u.dtype)
    for start,(a,b) in [(0,CFG['D']['rotation_ab']),(3,CFG['D']['translation_ab'])]:
        z=u[:,start:start+3];q=z.square().sum(-1)
        J[:,:,start:start+3]=xi.new_tensor(CFG['D']['beta'])[None,:,None]*gates(q,a,b)[:,:,None]*2*z[:,None,:]
    return J

def mlp_reverse(model,x,v):
    with torch.no_grad():
        w1,b1,w2,b2,w3,b3=tuple(model.net.parameters())
        z1=x@w1.T+b1;h1=torch.nn.functional.silu(z1);z2=h1@w2.T+b2;h2=torch.nn.functional.silu(z2)
        def prime(z):s=z.sigmoid();return s*(1+z*(1-s))
        g2=(v@w3)*prime(z2)[:,None];g1=(g2@w2)*prime(z1)[:,None]
        return torch.cat(((g1[...,None]*x[:,None,None]).flatten(2),g1,(g2[...,None]*h1[:,None,None]).flatten(2),g2,(v[...,None]*h2[:,None,None]).flatten(2),v),-1)

def per_sample(model,agg,data,batch=128):
    Js=[];Ts=[];Xs=[]
    for ix in torch.arange(len(data['target']),device=data['target'].device).split(batch):
        x=data['features'][ix]
        with torch.no_grad():raw=model.net(x).detach()
        raw.requires_grad_(True);p=data['observations'][ix,0]@se3_exp(raw*model.D)
        xi=residual(data['target'][ix],p);terms=agg.terms(xi)
        v=torch.stack([torch.autograd.grad(terms[:,k].sum(),raw,retain_graph=True)[0] for k in range(terms.shape[-1])],1)
        gg=mlp_reverse(model,x,v)
        Js.append(gg.detach().cpu());Ts.append(terms.detach().cpu());Xs.append(xi.detach().cpu())
    return torch.cat(Js),torch.cat(Ts),torch.cat(Xs)

def check_exact(model,agg,data):
    sub={k:v[:3] if isinstance(v,torch.Tensor) else v for k,v in data.items()};J,_,_=per_sample(model,agg,sub)
    errs=[]
    for i in range(3):
        ts=agg.terms(residual(data['target'][i:i+1],model(data['features'][i:i+1],data['observations'][i:i+1,0])))[0]
        for k in range(len(ts)):
            g=torch.autograd.grad(ts[k],tuple(model.parameters()),retain_graph=True)
            flat=torch.cat([v.flatten() for v in g]).detach().cpu();errs.append(float((flat-J[i,k]).abs().max()))
    assert max(errs)<1e-9,max(errs)
    return max(errs)

def vector_stats(v):
    norms=v.norm(dim=-1);t=v.sum(0);tn=t.norm();den=norms.sum()
    cos=v@v.T/(norms[:,None]*norms[None]).clamp_min(1e-30)
    return dict(norms=val(norms),norm_fractions=val(norms/den.clamp_min(1e-30)),
        projections=val(v@t/tn.square().clamp_min(1e-30)),cosines=val(cos),R=float(tn/den.clamp_min(1e-30)),
        valid=bool(tn>1e-14))

def exposure(J,terms,xi,labels,w):
    # J N,K,P. Group total-gradient mass and integrated loss branches separate.
    total=J.sum(1);norm=total.norm(dim=-1);P=total.sum(0);pn=P.square().sum();rows=[]
    branch_norm=J.norm(dim=-1);mass=branch_norm.sum(0);wmass=(branch_norm*w[:,None]).sum(0)
    for k,b in enumerate('SML'):
        ix=labels==k;N=int(ix.sum());g=total[ix];wg=g*w[ix,None]
        rows.append(dict(sample_group=b,n=N,gradient_mass=float(norm[ix].sum()),mean_single_gradient=float(norm[ix].mean()) if N else None,
            weighted_gradient_mass=float((norm[ix]*w[ix]).sum()),weighted_mean_single_gradient=float((norm[ix]*w[ix]).mean()) if N else None,
            group_gradient_sum_norm=float(g.sum(0).norm()),weighted_group_gradient_sum_norm=float(wg.sum(0).norm()),
            group_projection_on_total=float(g.sum(0)@P/pn) if pn>1e-28 else None,
            weight_mean=float(w[ix].mean()) if N else None))
    residual_norm=normlog_branches(xi).norm(dim=-1)
    return dict(sample_groups=rows,branch_names=list('SML') if J.shape[1]==3 else ['single'],
        branch_norm_mass=val(mass),weighted_branch_norm_mass=val(wmass),
        branch_norm_mass_fractions=val(mass/mass.sum()),weighted_branch_norm_mass_fractions=val(wmass/wmass.sum()),
        mean_loss=float(terms.sum(-1).mean()),weighted_mean_loss=float((w*terms.sum(-1)).mean()),
        batch_mean_branch=vector_stats(J.mean(0)),weighted_batch_mean_branch=vector_stats((J*w[:,None,None]).mean(0)),
        sample_group_mean_gradients=vector_stats(torch.stack([total[labels==k].sum(0)/len(total) for k in range(3)])),
        weighted_sample_group_mean_gradients=vector_stats(torch.stack([(total[labels==k]*w[labels==k,None]).sum(0)/len(total) for k in range(3)])),
        residual_S_dominant_fraction=float((residual_norm.argmax(-1)==0).double().mean()),
        shared_S_dominant_fraction=float((branch_norm.argmax(-1)==0).double().mean()) if J.shape[1]==3 else None,
        branch_gradient_cancellation_mean=float((total.norm(dim=-1)/branch_norm.sum(-1).clamp_min(1e-30)).mean()),
        branch_cosine_mean=val((J@J.transpose(-1,-2)/(branch_norm[:,:,None]*branch_norm[:,None,:]).clamp_min(1e-30)).mean(0)),
        modal_gate_means=val(Aggregation('D',CFG).modal_gates(xi).mean(0)),
        group_counts=torch.bincount(labels,minlength=3).tolist())
