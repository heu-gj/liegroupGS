import os,sys,json,math,hashlib,platform,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
ROOT=Path('/data1/users/zhangqun/projects/LiePoseGS');OUT=ROOT/'outputs/GridCell_SE3/step01_prototype';PREV=ROOT/'outputs/GridCell_SE3/step00_replica_audit';CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from gridcell.grid_cell_3d import GridCell3D,PositionNormalizer
from gridcell.grid_pose_encoding import GridPoseEncoding
from gridcell.rotation_encoding import *
from gridcell.se3_interface import *
DATA=ROOT/'6dof/data/processed/replica_office0_6dof_v2/transforms.json'

def setup():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
    def forbidden(*a,**k):raise RuntimeError('Step01 forbids all optimizer steps')
    torch.optim.Optimizer.step=forbidden;torch.optim.Adam.step=forbidden;torch.optim.AdamW.step=forbidden;torch.optim.SGD.step=forbidden
    assert not torch.cuda.is_initialized()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def native(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [native(v) for v in x]
    return x
def write(name,x):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(native(x),f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def text(name,s):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:f.write(s)
def stats(v):
    x=np.asarray(native(v),dtype=float).ravel()
    if not x.size:return dict(n=0)
    assert np.isfinite(x).all()
    return dict(n=len(x),min=float(x.min()),median=float(np.median(x)),mean=float(x.mean()),p95=float(np.quantile(x,.95)),max=float(x.max()))
def maxerr(x,y):return float((x-y).abs().max())
def spectrum(J):
    s=torch.linalg.svdvals(J);cut=max(1e-12,float(s.max())*1e-9);positive=s[s>cut];energy=positive.square();energy=energy/energy.sum();amplitude=positive/positive.sum();rank=len(positive)
    return dict(singular_values=s.tolist(),numerical_rank=rank,cutoff=cut,min_singular_value=float(s.min()),max_singular_value=float(s.max()),condition_number_full_columns=float(s.max()/s.min()) if rank==J.shape[-1] else None,condition_number_nonzero=float(positive.max()/positive.min()) if rank else None,energy_entropy_effective_rank=float(torch.exp(-(energy*energy.log()).sum())) if rank else 0.,singular_entropy_effective_rank=float(torch.exp(-(amplitude*amplitude.log()).sum())) if rank else 0.,axis_response_norms=J.norm(dim=-2).tolist())
def covariance_spectrum(z):
    z=z-z.mean(0);s=torch.linalg.svdvals(z);p=s.square();p=p/p.sum();p=p[p>1e-16]
    return dict(sample_count=len(z),feature_dimension=z.shape[-1],numerical_rank=int((s>max(1e-12,float(s.max())*1e-9)).sum()),singular_values=s.tolist(),energy_entropy_effective_rank=float(torch.exp(-(p*p.log()).sum())),interpretation='Centered sample feature covariance, not a pointwise Jacobian rank')
def load_frozen():
    cfg=read(OUT/'frequency_design.json');receipt=read(OUT/'design_freeze.json');assert sha(OUT/'frequency_design.json')==receipt['frequency_design_sha256'];return cfg,GridCell3D.from_config(cfg)
def dataset_groups():
    """No test pose extraction. Manifest parsing/hashing is not model evaluation."""
    sp=read(PREV/'split_proposal.json');assert sp['status']=='proposal_only_not_applied'
    ids=sp['recommended']['frame_ids'];manifest=read(DATA);frames={f['frame_id']:f for f in manifest['frames'] if f['frame_id'] in set(ids['train']+ids['val'])}
    return {g:(ids[g],torch.tensor([frames[i]['T_c2w'] for i in ids[g]])) for g in ('train','val')}
def synthetic_poses(seed=2026112801,n=96):
    gen=torch.Generator().manual_seed(seed);axes=torch.randn(n,3,generator=gen);axes/=axes.norm(dim=-1,keepdim=True);angles=torch.rand(n,generator=gen)*math.pi
    t=torch.randn(n,3,generator=gen)*2;T=from_rt(so3_exp(axes*angles[:,None]),t)
    edge_axes=torch.tensor([[1.,0,0],[0,1.,0],[0,0,1.],[1.,2.,-3.] ]);edge_axes/=edge_axes.norm(dim=-1,keepdim=True)
    edgeangles=torch.tensor([0.,1e-12,1e-7,.01,math.pi/2,math.pi-1e-8,math.pi,math.pi+1e-8]);a=(edge_axes[:,None,:]*edgeangles[None,:,None]).reshape(-1,3)
    return torch.cat((T,from_rt(so3_exp(a),torch.zeros(len(a),3))),0)
