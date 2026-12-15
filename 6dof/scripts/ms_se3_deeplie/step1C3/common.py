"""Isolated CPU read-only geometry diagnostics. Historical math imported unchanged."""
import os,sys,json,csv,hashlib,math,time,itertools,resource
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[4];CODE=Path(__file__).resolve().parent
OUT=ROOT/'6dof/outputs/MS_SE3_DeepLie/step1C.3';os.environ['MPLCONFIGDIR']=str(OUT/'plot_cache')
sys.path.insert(0,str(ROOT/'6dof/src'))
import torch
from ms_se3_deeplie_step1c.losses import Aggregation,bands,gates
from ms_se3_deeplie_step1c.model import Predictor
from ms_se3_deeplie_step1c.metrics import residual,errors,aggregate
from ms_se3_deeplie_v1.se3_ops import se3_exp,se3_log,inverse,adjoint,hat6
from ms_se3_deeplie_v1.analytical import AnalyticalSE3Representation
HIST=ROOT/'6dof/outputs/MS_SE3_DeepLie';C2=HIST/'step1C.2';C1=HIST/'step1C.1';C=HIST/'step1C';B1=HIST/'step1B_scale_gate_study';B=HIST/'step1B'
CFG=json.loads((ROOT/'6dof/src/ms_se3_deeplie_step1c/config_v1.json').read_text());SEEDS=CFG['seeds']
D=torch.tensor([math.radians(15)]*3+[.2]*3,dtype=torch.float64)
SUBSETS={'S':(0,),'M':(1,),'L':(2,),'S+M':(0,1),'S+L':(0,2),'M+L':(1,2),'S+M+L':(0,1,2)}

def setup():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    def forbidden(*a,**k):raise RuntimeError('Step1C.3 forbids optimizer steps')
    torch.optim.Adam.step=forbidden;torch.optim.SGD.step=forbidden
    assert not torch.cuda.is_initialized()
def read(p):return json.loads(Path(p).read_text())
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def thash(t):return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
def val(x):return x.detach().tolist()
def write(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def csvwrite(name,rows):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def cr(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def stats(x):
    z=torch.as_tensor(x,dtype=torch.float64).flatten();z=z[torch.isfinite(z)]
    if not len(z):return dict(n=0,mean=None,std=None,min=None,max=None,median=None,p5=None,p95=None)
    q=z.quantile(torch.tensor([.05,.5,.95]))
    return dict(n=len(z),mean=float(z.mean()),std=float(z.std(unbiased=False)),min=float(z.min()),max=float(z.max()),p5=float(q[0]),median=float(q[1]),p95=float(q[2]))
def spectral(A,atol=1e-12,rtol=1e-8):
    sv=torch.linalg.svdvals(A);top=float(sv[0]) if len(sv) else 0.;cut=max(atol,rtol*top);rank=int((sv>cut).sum())
    p=sv/sv.sum() if float(sv.sum())>0 else sv
    eff=float(torch.exp(-(p[p>0]*p[p>0].log()).sum())) if float(sv.sum())>0 else None
    pe=sv.square()/sv.square().sum() if float(sv.square().sum())>0 else sv
    eff2=float(torch.exp(-(pe[pe>0]*pe[pe>0].log()).sum())) if float(sv.square().sum())>0 else None
    # Nonzero-spectrum conditioning differs from injectivity into R6.
    cond=float(sv[0]/sv[rank-1]) if rank else None
    return dict(shape=list(A.shape),numeric_rank=rank,singular_values=val(sv),singular_entropy_rank=eff,squared_singular_entropy_rank=eff2,
         nonzero_spectrum_condition=cond,full_min_dim_condition=float(sv[0]/sv[-1]) if rank==min(A.shape) and rank else None,
         rank_cutoff=cut,atol=atol,rtol=rtol,input_six_DOF_injective=rank==6)
def rowbasis(A):
    _,s,vh=torch.linalg.svd(A,full_matrices=False);tol=max(1e-12,1e-8*float(s[0])) if len(s) else 1e-12
    return vh[s>tol].T

def subspace(A,B):
    QA,QB=rowbasis(A),rowbasis(B);ra,rb=QA.shape[1],QB.shape[1]
    if not ra or not rb:return dict(rank_a=ra,rank_b=rb,angles_deg=[],shared_projection_fraction=None,unique_projected_fraction_a=None,unique_projected_fraction_b=None,union_rank=spectral(torch.cat([A,B]))['numeric_rank'],new_directions_from_b=None)
    s=torch.linalg.svdvals(QA.T@QB).clamp(0,1);angles=torch.rad2deg(torch.acos(s));overlap=float(s.square().sum())
    union=spectral(torch.cat([A,B]))['numeric_rank']
    return dict(rank_a=ra,rank_b=rb,angles_deg=val(angles),shared_projection_fraction=overlap/min(ra,rb),
        unique_projected_fraction_a=1-overlap/ra,unique_projected_fraction_b=1-overlap/rb,union_rank=union,new_directions_from_b=union-ra,
        caution='Projection fractions measure energy overlap, not a count of independent physical axes; rank increase separately recorded.')

def scope_masks(meta):
    r={'all':torch.arange(len(meta))}
    for g in sorted({m['group'] for m in meta}):r['group:'+g]=torch.tensor([i for i,m in enumerate(meta) if m['group']==g])
    for label,inid in [('ID',True),('OOD',False)]:
        ix=[i for i,m in enumerate(meta) if (m['group'] in ['small','medium','large'])==inid]
        if ix:r[label]=torch.tensor(ix)
    return r

def fixed():
    s=read(B1/'runs/revision03/sample_manifest.json')
    return torch.tensor(s['twists_omega_v']),s['metadata']

def actual_residuals(seed,model,split):
    p=C2/f'evaluation/seed_{seed}/{model}/{split}_predictions.pt';d=load(p)
    return residual(d['target'],d['predictions']),d['metadata'],d

def exact_jacobian(X):
    # Analytic derivative of the imported unchanged D scalar terms w.r.t u=xi/D.
    u=X/D;J=torch.zeros(len(X),3,6)
    for start,(a,b) in [(0,CFG['D']['rotation_ab']),(3,CFG['D']['translation_ab'])]:
        z=u[:,start:start+3];q=z.square().sum(-1)
        J[:,:,start:start+3]=torch.tensor(CFG['D']['beta'])[None,:,None]*gates(q,a,b)[:,:,None]*2*z[:,None,:]
    return J
