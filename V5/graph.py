"""V5.2. Four local motion channels and a supervised visual gate."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.spatial.transform import Rotation
from geometry import adj, check, equations, exp6, observe, refine, sim3, skew

ARMS=('direct','solver','one','plain','lie')
LEARNED=('one','plain','lie')


def prepare(z):
    check(z)
    unit=float(np.median(z['depth']))
    T=z['c2w'].astype(float).copy()
    T[:,:3,3]/=unit
    return T,unit,observe(z,T)


def pool(n,i,data):
    out=np.zeros((n,)+data.shape[1:])
    np.add.at(out,i,data)
    return out


def features(T,K,edges,arm):
    i,j,X,_,_,cosine=edges
    J,y,w=equations(T,K,edges)
    n=len(T)
    gap=np.abs(j-i)
    near=1/(1+np.exp(np.clip(6*(X[...,2]-1),-20,20)))
    short=np.broadcast_to(1/(1+gap[:,None]),w.shape)
    bins=np.stack((near,1-near,short,1-short),axis=-1)
    if arm=='one': bins=np.ones_like(bins)*.5
    weights=bins*w[...,None]
    A=J[...,:6]
    H=pool(n,i,np.einsum('emc,emij,emik->ecjk',weights,A,A,optimize=True))
    g=pool(n,i,np.einsum('emc,emij,emi->ecj',weights,A,y,optimize=True))
    damp=.002*np.trace(H,axis1=-1,axis2=-2)/6+1.
    own=np.linalg.solve(H+damp[:,:,None,None]*np.eye(6),g[...,None])[...,0]
    G=np.linalg.inv(T)[i]@T[j]
    transported=own[j] if arm=='plain' else own[j]@adj(G).transpose(0,2,1)
    weight=w.sum(1)*(1+.25*cosine)/gap
    total=pool(n,i,weight)
    other=pool(n,i,transported*weight[:,None,None])/np.maximum(total[:,None,None],1e-9)
    proposals=np.concatenate([own,.5*(own-other),np.zeros((n,1,6))],axis=1)
    proposals/=np.maximum(1,np.linalg.norm(proposals,axis=-1,keepdims=True)/.02)
    def avg(x):
        return pool(n,i,x*weight)/np.maximum(total,1e-9)
    residual=np.linalg.norm(y,axis=-1)
    node=np.column_stack((np.log1p(total),avg(cosine),avg(gap),avg(w.mean(1)),
             avg((w*residual).sum(1)/np.maximum(w.sum(1),1e-8)),
             np.linalg.norm(own,axis=-1)*100,np.linalg.norm(other,axis=-1)*100))
    return node,proposals


def target(T,gt):
    aligned,scale,_,_=sim3(T,gt)
    dt=np.linalg.inv(aligned)@gt
    w=Rotation.from_matrix(dt[:,:3,:3]).as_rotvec()
    W=skew(w)
    h=.5*np.linalg.norm(w,axis=1)[:,None,None]
    safe=np.maximum(h,1e-4)
    coef=np.where(h<1e-4,1/12+h*h/180,(1-safe/np.tan(safe))/(4*safe**2))
    invJ=np.eye(3)-.5*W+coef*(W@W)
    return np.column_stack(((invJ@dt[:,:3,3:4])[...,0]/scale,w))


def fit(examples,seed=42):
    """Small two-layer network trained on per-source teacher corrections. Analytic backprop."""
    X,P,Y=[np.concatenate(x,axis=0) for x in zip(*examples)]
    mu=X.mean(0)
    sd=np.maximum(X.std(0),1e-4)
    X=np.column_stack((np.clip((X-mu)/sd,-5,5),np.ones(len(X))))
    P=P*100
    Y=Y*100
    rng=np.random.default_rng(seed)
    h=12
    cut=X.shape[1]*h
    def unpack(u):
        return u[:cut].reshape(-1,h),u[cut:].reshape(h+1,9)
    def loss(u):
        a,b=unpack(u)
        t=np.tanh(X@a)
        t1=np.column_stack((t,np.ones(len(t))))
        w=softmax(t1@b,axis=1)
        e=(P*w[...,None]).sum(1)-Y
        root=np.sqrt(e*e+.05**2)
        value=root.sum()/len(X)+.0002*(u@u)
        dw=(P*(e/root)[:,None]).sum(2)/len(X)
        dl=w*(dw-(w*dw).sum(1,keepdims=True))
        grad_b=t1.T@dl
        grad_a=X.T@((dl@b[:-1].T)*(1-t**2))
        return value, np.r_[grad_a.ravel(),grad_b.ravel()]+.0004*u
    u=rng.normal(0,.05,cut+(h+1)*9)
    opt=minimize(loss,u,jac=True,method='L-BFGS-B',options={'maxiter':120})
    if not np.isfinite(opt.fun) or opt.status not in (0,1):
        raise ValueError(opt.message)
    a,b=unpack(opt.x)
    return dict(mu=mu,sd=sd,a=a,b=b,iterations=opt.nit,loss=opt.fun)


def predict(z,prepared,arm,model=None):
    if arm=='direct': return z['c2w'].copy()
    T,unit,edges=prepared
    K=z['K']
    if arm in LEARNED:
        X,P=features(T,K,edges,arm)
        x=np.clip((X-model['mu'])/model['sd'],-5,5)
        t=np.tanh(x@model['a'][:-1]+model['a'][-1])
        w=softmax(t@model['b'][:-1]+model['b'][-1],axis=1)
        T=T@exp6((P*w[...,None]).sum(1))
    elif arm!='solver':
        raise ValueError(arm)
    T=refine(T,K,edges)
    T[:,:3,3]*=unit
    return T


def train(windows,seed):
    samples={arm:[] for arm in LEARNED}
    rng=np.random.default_rng(seed)
    for z,gt in windows:
        T,unit,edges=prepare(z)
        for k in range(3):
            # Same frozen image tracks and jitter for every arm.
            d=rng.normal(size=(len(T),2,3))
            d/=np.linalg.norm(d,axis=2,keepdims=True)
            mag=rng.random()**2 if k else 0.
            d*=np.array([.02,np.deg2rad(5)])[None,:,None]*mag
            noisy=T@exp6(d.reshape(len(T),6))
            y=target(noisy,gt)
            for arm in LEARNED:
                samples[arm].append((*features(noisy,z['K'],edges,arm),y))
    return {arm:fit(rows,seed) for arm,rows in samples.items()}
