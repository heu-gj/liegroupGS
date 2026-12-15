"""Step 1D.1: CPU-only, fixed mathematical probes; no predictor or optimizer."""
import os,sys,json,csv,hashlib,math,time,itertools,resource
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[4]; CODE=Path(__file__).resolve().parent
HIST=ROOT/'6dof/outputs/MS_SE3_DeepLie'; OUT=HIST/'step1D.1'; PREV=HIST/'step1D.0'
sys.path.insert(0,str(ROOT/'6dof/src'))
import torch
from ms_se3_deeplie_v1.se3_ops import *
from ms_se3_deeplie_v1.analytical import vec,kron,AnalyticalSE3Representation
from ms_se3_deeplie_step1c.losses import bands,gates
DT=torch.float64; D=torch.tensor([math.radians(15)]*3+[.2]*3,dtype=DT)
ATOL=1e-9; RTOL=1e-8; FD_STEP=2e-6

def setup():
    torch.set_default_dtype(DT);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    def forbidden(*a,**k):raise RuntimeError('Step1D.1 forbids optimizer steps')
    torch.optim.Adam.step=forbidden;torch.optim.SGD.step=forbidden
    assert not torch.cuda.is_initialized()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def val(x):return x.detach().tolist() if isinstance(x,torch.Tensor) else x
def write(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def text(name,s):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:f.write(s)
def csvwrite(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def stats(x):
    x=torch.as_tensor(x,dtype=DT).flatten()
    return dict(n=x.numel(),min=float(x.min()),median=float(x.median()),max=float(x.max()),mean=float(x.mean())) if x.numel() else {}
def spectral(A):
    s=torch.linalg.svdvals(A);cut=max(1e-12,RTOL*float(s[0]));r=int((s>cut).sum())
    def er(s):
        if float(s.sum())==0:return 0.
        p=s/s.sum();p=p[p>0];return float(torch.exp(-(p*p.log()).sum()))
    return dict(shape=list(A.shape),numeric_rank=r,singular_values=val(s),singular_entropy_rank=er(s),squared_singular_entropy_rank=er(s*s),rank_cutoff=cut,
      condition_full_input=float(s[0]/s[-1]) if A.shape[-1]<=A.shape[-2] and r==A.shape[-1] else None,full_six_dof=r==6)
def rowbasis(A):
    _,s,v=torch.linalg.svd(A,full_matrices=False)
    return v[s>max(1e-12,RTOL*float(s[0]))].T

def subspace(A,B):
    qa,qb=rowbasis(A),rowbasis(B);ra,rb=qa.shape[1],qb.shape[1]
    if min(ra,rb):
        s=torch.linalg.svdvals(qa.T@qb).clamp(0,1);angles=val(torch.rad2deg(torch.acos(s)));overlap=float((s*s).sum())
    else:angles=[];overlap=0.
    union=spectral(torch.cat([A,B]))['numeric_rank']
    return dict(rank_a=ra,rank_b=rb,principal_angles_deg=angles,overlap_trace=overlap,shared_dimension=int(sum(a<.001 for a in angles)),
       unique_projected_fraction_a=1-overlap/ra if ra else None,unique_projected_fraction_b=1-overlap/rb if rb else None,union_rank=union,new_directions_from_b=union-ra)
def fixture():
    p=HIST/'step1B_scale_gate_study/runs/revision03/sample_manifest.json';s=read(p)
    return torch.tensor(s['twists_omega_v'],dtype=DT),s['metadata'],p

OLD_CODE=ROOT/"6dof/scripts/ms_se3_deeplie/step1D0"
sys.path.append(str(OLD_CODE))
