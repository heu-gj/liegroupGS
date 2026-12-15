"""Frozen analytic candidates. Inputs/outputs are mathematical coordinates, not neural encoders."""
from common import *
THETA=float(D[0]); LENGTH=float(D[3]); RADII=torch.tensor([.05,.2,.8],dtype=DT)
POINTS=torch.diag(RADII) # three non-collinear, fixed virtual reference points in meters
ETA=1.
CFG=read(ROOT/'6dof/src/ms_se3_deeplie_step1c/config_v1.json')
DELTA2=2*((.5625+.55)/2)**2/(1-((.5625+.55)/2)**2)
NAMES=['baseline','A','B','C','D']

def ph(q):return 2*q/(torch.sqrt(1+q/DELTA2)+1)
def normalize_pose(t):
    # Legal uniform translation automorphism (R,t)->(R,t/LENGTH).
    return from_rt(t[...,:3,:3],t[...,:3,3]/LENGTH)
def points(t):return torch.einsum('...ij,kj->...ki',t[...,:3,:3],POINTS)+t[...,:3,3].unsqueeze(-2)
def a_feature(t):return ((points(t)-POINTS)/LENGTH).flatten(-2)

def metric_b(u):
    q=u.square().sum(-1);a=torch.cat((u[...,3:],u[...,:3]),-1)
    c=ETA*q/(1+q).square()
    return torch.eye(6,dtype=u.dtype)+c[...,None,None]*a[..., :,None]*a[...,None,:]
def b_feature_u(u):
    # Exact symmetric square root of I+c aa^T, no eigenvector derivatives.
    q=u.square().sum(-1);a=torch.cat((u[...,3:],u[...,:3]),-1);c=ETA*q/(1+q).square()
    b=c/(torch.sqrt(1+c*q)+1)
    return u+b[...,None]*a*(a*u).sum(-1,keepdim=True)

# Orthonormal Frobenius basis of Sym(4), retaining one bottom-right constant per branch.
_SYM=[]
for i in range(4):
    e=torch.zeros(4,4,dtype=DT);e[i,i]=1;_SYM.append(e)
for i,j in itertools.combinations(range(4),2):
    e=torch.zeros(4,4,dtype=DT);e[i,j]=e[j,i]=1/math.sqrt(2);_SYM.append(e)
SYM=torch.stack(_SYM)
def svec(s):return torch.einsum('...ij,kij->...k',s,SYM)
def unsvec(s):return torch.einsum('...k,kij->...ij',s,SYM)

def moment_seeds():
    qs=[]
    # Predefined shape ratios and orientations; no data-fit or label-dependent selection.
    rotations=[torch.eye(3,dtype=DT),so3_exp(torch.tensor([.3,.4,-.2],dtype=DT)),so3_exp(torch.tensor([-.2,.5,.7],dtype=DT))]
    for i,r in enumerate(RADII):
        p=POINTS[i]/LENGTH;R=rotations[i]
        cov=(r/LENGTH)**2*(R@torch.diag(torch.tensor([1.,2.,4.],dtype=DT))@R.T)
        q=torch.cat((torch.cat((cov+p[:,None]*p[None,:],p[:,None]),-1),torch.cat((p,torch.ones(1,dtype=DT)))[None,:]),-2)
        qs.append(q/q.trace()) # fixed coordinate normalization; never normalize moved states
    return torch.stack(qs)
Q=moment_seeds()
def moments(t):
    h=normalize_pose(t)
    return h.unsqueeze(-3)@Q@h.transpose(-1,-2).unsqueeze(-3)
def c_feature(t):return svec(moments(t)-Q).flatten(-2)
def d_feature(t):
    return torch.cat(((t[...,:3,:3]-torch.eye(3,dtype=t.dtype)).flatten(-2)/(math.sqrt(2)*THETA),t[...,:3,3]/LENGTH),-1)
def feature(name,t):
    if name=='baseline':return se3_log(t)/D
    if name=='A':return a_feature(t)
    if name=='B':return b_feature_u(se3_log(t)/D)
    if name=='C':return c_feature(t)
    if name=='D':return d_feature(t)
    raise ValueError(name)
def loss(name,t):return ph(feature(name,t).square().sum(-1))
def branch_features(name,t):
    f=feature(name,t)
    if name=='A':return list(f.reshape(*f.shape[:-1],3,3).unbind(-2))
    if name=='C':return list(f.reshape(*f.shape[:-1],3,10).unbind(-2))
    return [f]
def old_d_terms(t):
    u=se3_log(t)/D
    return torch.tensor([1.,.5,.25],dtype=DT)*(bands(u[...,:3].square().sum(-1),1/3,3)+bands(u[...,3:].square().sum(-1),1/4,4))

def frame_from_points(p):
    x=p[...,1,:]-p[...,0,:];x=x/x.norm(dim=-1,keepdim=True)
    tmp=p[...,2,:]-p[...,0,:];y=tmp-(x*tmp).sum(-1,keepdim=True)*x;y=y/y.norm(dim=-1,keepdim=True)
    z=torch.linalg.cross(x,y)
    return torch.stack((x,y,z),-1)
FRAME0=frame_from_points(POINTS)
def decode_points(p):
    r=frame_from_points(p)@FRAME0.T
    return from_rt(r,p[...,0,:]-(r@POINTS[0,:,None]).squeeze(-1))
def a_decode(f):return decode_points(f.reshape(*f.shape[:-1],3,3)*LENGTH+POINTS)
def c_decode(f):
    m=unsvec(f.reshape(*f.shape[:-1],3,10))+Q
    p=m[...,:3,3]/m[...,3,3,None]*LENGTH
    return decode_points(p)
def d_decode(f):return from_rt(f[...,:9].reshape(*f.shape[:-1],3,3)*math.sqrt(2)*THETA+torch.eye(3,dtype=f.dtype),f[...,9:]*LENGTH)
def decode(name,f):
    if name=='A':return a_decode(f)
    if name=='C':return c_decode(f)
    if name=='D':return d_decode(f)
    if name=='baseline':return se3_exp(f*D)
    raise ValueError('B has no audited global inverse/transported group action')
def left_action(name,g,f):
    if name=='A':
        p=f.reshape(*f.shape[:-1],3,3)*LENGTH+POINTS
        p=torch.einsum('...ij,...kj->...ki',g[...,:3,:3],p)+g[...,:3,3].unsqueeze(-2)
        return ((p-POINTS)/LENGTH).flatten(-2)
    if name=='C':
        m=unsvec(f.reshape(*f.shape[:-1],3,10))+Q;h=normalize_pose(g)
        return svec(h.unsqueeze(-3)@m@h.transpose(-1,-2).unsqueeze(-3)-Q).flatten(-2)
    if name=='D':return d_feature(g@d_decode(f))
    if name=='baseline':return se3_log(g@se3_exp(f*D))/D # chart action, discontinuous at pi
    raise ValueError(name)
def right_action(name,h,f):
    # Exact on the joint rigid orbit for A/C; not an ambient linear representation.
    return feature(name,decode(name,f)@h)
def c_rho(g):
    h=normalize_pose(g)
    images=h@SYM@h.T
    return svec(images).T

def probes():
    x,meta,path=fixture();extra=[
      ('identity',[0]*6),('tiny',[1e-12,-2e-12,3e-12,1e-12,-1e-12,2e-12]),
      ('pi_minus',[math.pi-1e-7,0,0,.1,-.2,.3]),('exact_pi',[math.pi,0,0,.1,-.2,.3]),
      ('pi_plus',[math.pi+1e-7,0,0,.1,-.2,.3]),('two_pi_chart_singular',[2*math.pi,0,0,.1,.2,-.1])]
    xx=torch.cat((x,torch.tensor([v for _,v in extra],dtype=DT)))
    mm=meta+[dict(id='edge_'+n,group='analytic_edge',edge=n) for n,_ in extra]
    return xx,mm,path
