import json,csv,math,hashlib,time,os
from pathlib import Path
import numpy as np,torch
from src.cameras.se3 import inverse,se3_exp,se3_log,so3_exp,so3_log,rotation_geodesic,hat
from src.se3_deeplie_v1.representation import PoseRepresentation,physical_embedding
ROOT=Path('/data1/users/zhangqun/projects/LiePoseGS');SIX=ROOT/'6dof';NS='replica_6dof_continuation_audit_v1';OUT=SIX/'outputs'/NS;CFG=SIX/'configs'/NS;PRE=SIX/'outputs/se3_deeplie_pretrain_v1';IM=SIX/'outputs/se3_deeplie_equivariance_improve_v1';D1=SIX/'outputs/se3_deeplie_diagnosis_v1';D2=SIX/'outputs/se3_deeplie_equivariance_attribution_v1'
SCALE=[.05]*3+[math.radians(5)]*3

def read(p):return json.loads(Path(p).read_text())
def native(x):
 if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [native(v) for v in x]
 if isinstance(x,torch.Tensor):return native(x.detach().cpu().numpy())
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 return x

def write(p,d):
 with Path(p).open('x') as f:json.dump(native(d),f,indent=2,allow_nan=False);f.write('\n')
def csvwrite(p,rows):
 if not rows:return
 with Path(p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(native(rows))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def load_model(path):
 ck=torch.load(path,weights_only=True,map_location='cpu');kind=ck.get('kind','C');m=PoseRepresentation(kind,**ck['normalization'],width=64,latent_dim=16);m.load_state_dict(ck['model'],strict=True);return m.double().eval().requires_grad_(False),ck

def enc(m,T,S):
 if m.kind=='A':return m.encode(T)
 return m.encoder(m.normalizer.features(T))@S.T

def act(m,g,z,S):
 v=(z@S).reshape(z.shape[:-1]+(4,4));h=m.normalizer.left(g);return (h.unsqueeze(-3)@v.unsqueeze(-1)).squeeze(-1).flatten(-2)@S.T

def spec(X,center=True):
 x=X.double();C=(x-x.mean(0)) if center else x;cv=C.T@C/max(1,len(C)-1);lam=torch.linalg.eigvalsh(cv).clamp_min(0).flip(0);total=lam.sum();p=lam/total.clamp_min(1e-30);h=-(p*p.clamp_min(1e-30).log()).sum();return {'count':len(x),'covariance':cv,'eigenvalues_descending':lam,'total_variance':float(total),'effective_rank':float(h.exp()) if total>1e-30 else 0.,'participation_ratio':float(1/p.square().sum().clamp_min(1e-30)) if total>1e-30 else 0.,'largest_eigen_fraction':float(p[0]),'top2_fraction':float(p[:2].sum()),'top3_fraction':float(p[:3].sum()),'numeric_rank_relative1e7':int((lam>lam.max()*1e-7).sum()) if total>1e-30 else 0}

def jac(m,t,S):return torch.autograd.functional.jacobian(lambda u:enc(m,t@se3_exp(u*t.new_tensor(SCALE)),S),torch.zeros(6,dtype=torch.float64))

def stats(x):
 a=np.asarray(x,dtype=float);return {'n':len(a),'min':float(a.min()),'median':float(np.median(a)),'mean':float(a.mean()),'p90':float(np.quantile(a,.9)),'max':float(a.max())} if len(a) else {'n':0}
