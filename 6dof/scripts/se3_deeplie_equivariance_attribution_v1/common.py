import os,json,csv,hashlib,math
from pathlib import Path
import numpy as np,torch
from src.cameras.se3 import inverse,se3_exp,se3_log,so3_log,so3_exp,rotation_geodesic,hat
ROOT=Path('/data1/users/zhangqun/projects/LiePoseGS/6dof');NS='se3_deeplie_equivariance_attribution_v1';OUT=ROOT/'outputs'/NS;CFG=ROOT/'configs'/NS;SCRIPT=ROOT/'scripts'/NS
PRE=ROOT/'outputs/se3_deeplie_pretrain_v1';B4=ROOT/'outputs/se3_deeplie_constraint_audit_v1';C4=ROOT/'outputs/se3_deeplie_crossview_loop_v1';D1=ROOT/'outputs/se3_deeplie_diagnosis_v1'
SCALES=[.05,.05,.05,math.radians(5),math.radians(5),math.radians(5)]
def read(p):return json.loads(Path(p).read_text())
def native(v):
 if isinstance(v,dict):return {k:native(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [native(x) for x in v]
 if isinstance(v,torch.Tensor):return native(v.detach().cpu().numpy())
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 return v
def write(p,v):
 with Path(p).open('x') as f:json.dump(native(v),f,indent=2,allow_nan=False);f.write('\n')
def csvwrite(p,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(native(rows))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def teacher(kind,seed):
 from src.se3_deeplie_pretrain_v1.model import PoseRepresentation
 manifest=read(OUT/'checkpoint_manifest.json');e=next(e for e in manifest['entries'] if e['kind']==kind and e['seed']==seed)
 assert sha(e['path'])==e['sha256']
 ck=torch.load(e['path'],map_location='cpu',weights_only=True);m=PoseRepresentation(kind,**ck['normalization'],**{k:ck['config']['model'][k] for k in ['width','latent_dim']});m.load_state_dict(ck['model'],strict=True);m=m.double().eval().requires_grad_(False);return m

def enc(m,T,S):
 if m.kind=='A':return m.encode(T)
 return m.encoder(m.normalizer.features(T))@S.T

def act(m,g,z,S):
 # Exact rearrangement of existing model.action; checked against original each run.
 v=(z@S).reshape(z.shape[:-1]+(4,4));h=m.normalizer.left(g)
 return (h.unsqueeze(-3)@v.unsqueeze(-1)).squeeze(-1).flatten(-2)@S.T

def residual(m,S,O,Ti,Tj):return enc(m,Tj,S)-act(m,Ti@O@inverse(Ti),enc(m,Ti,S),S)
def angle(T):return torch.linalg.vector_norm(so3_log(T[...,:3,:3]),dim=-1)*180/math.pi

def exact_pose(T):
 """Read-only probe copy: map rounded train rotations onto SO3 via existing Log/Exp."""
 Q=T.clone();Q[...,:3,:3]=so3_exp(so3_log(T[...,:3,:3]));return Q

def transform(xi):
 return se3_exp(xi)
def dist(x,w=None):
 x=np.asarray(x,dtype=float).reshape(-1);w=np.ones(len(x)) if w is None else np.asarray(w,dtype=float);keep=w>0;x=x[keep];w=w[keep]
 if not len(x):return {'n':0,'weight':0}
 ix=np.argsort(x);xx=x[ix];cdf=(np.cumsum(w[ix])-.5*w[ix])/w.sum()
 return {'n':len(x),'weight':float(w.sum()),'mean':float(np.average(x,weights=w)),'RMS':float(np.sqrt(np.average(x*x,weights=w))),'p10':float(np.interp(.1,cdf,xx)),'median':float(np.interp(.5,cdf,xx)),'p90':float(np.interp(.9,cdf,xx)),'max':float(x.max())}

def perturbation(rng,n,d,deg,ta=None,ra=None):
 ta=rng.normal(size=(n,3)) if ta is None else np.broadcast_to(np.asarray(ta,dtype=float),(n,3)).copy();ra=rng.normal(size=(n,3)) if ra is None else np.broadcast_to(np.asarray(ra,dtype=float),(n,3)).copy();ta/=np.linalg.norm(ta,axis=-1,keepdims=True);ra/=np.linalg.norm(ra,axis=-1,keepdims=True)
 xi=torch.tensor(np.c_[ta*np.asarray(d).reshape(-1,1),ra*np.asarray(deg).reshape(-1,1)*math.pi/180],dtype=torch.float64);h=se3_exp(xi);xi[:,:3]*=torch.as_tensor(d).reshape(-1,1)/h[:,:3,3].norm(dim=-1,keepdim=True).clamp_min(1e-15);return se3_exp(xi),xi

def assert_frozen(m):assert all(not p.requires_grad and p.grad is None for p in m.parameters())
