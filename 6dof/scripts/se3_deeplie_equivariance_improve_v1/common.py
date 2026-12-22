import os,json,csv,math,hashlib,time,copy
from functools import lru_cache
from pathlib import Path
import numpy as np,torch
from src.cameras.se3 import inverse,se3_exp,se3_log,so3_exp,so3_log,rotation_geodesic
from src.se3_deeplie_v1.representation import PoseRepresentation,physical_embedding
from src.se3_deeplie_v1.losses import representation_loss
from src.se3_deeplie_pretrain_v1.common import state_digest
ROOT=Path('/data1/users/zhangqun/projects/LiePoseGS/6dof');NS='se3_deeplie_equivariance_improve_v1';OUT=ROOT/'outputs'/NS;CFG=ROOT/'configs'/NS;SCRIPT=ROOT/'scripts'/NS;PRE=ROOT/'outputs/se3_deeplie_pretrain_v1';D1=ROOT/'outputs/se3_deeplie_diagnosis_v1';D2=ROOT/'outputs/se3_deeplie_equivariance_attribution_v1'
SCALES=[.05]*3+[math.radians(5)]*3
GPU_UUID='GPU-a37b4a9f-8755-d5a4-2720-a7ecfc600ba5'
def read(p):return json.loads(Path(p).read_text())
def native(x):
 if isinstance(x,dict):return {k:native(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [native(v) for v in x]
 if isinstance(x,torch.Tensor):return native(x.detach().cpu().numpy())
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 return x
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(native(v),f,indent=2,allow_nan=False);f.write('\n')
def csvwrite(p,rows):
 if not rows:return
 with Path(p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(native(rows))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def cpu_data():return torch.load(PRE/'frozen_data.pt',weights_only=True,map_location='cpu')
@lru_cache(maxsize=1)
def protocol():return read(CFG/'protocol.json')
def make_model(normal):return PoseRepresentation('C',**normal,width=64,latent_dim=16)
def initial(seed,normal):
 torch.manual_seed(seed);return make_model(normal)
def clone_initial(seed,device='cpu',dtype=torch.float32):
 ck=torch.load(OUT/f'data/initial_seed{seed}.pt',weights_only=True,map_location='cpu');m=make_model(ck['normalization']);m.load_state_dict(ck['model'],strict=True);return m.to(device=device,dtype=dtype)
def E(m,T,S):return m.encoder(m.normalizer.features(T))@S.T
def action(m,g,z,S):
 v=(z@S).reshape(z.shape[:-1]+(4,4));h=m.normalizer.left(g);return (h.unsqueeze(-3)@v.unsqueeze(-1)).squeeze(-1).flatten(-2)@S.T

def loss(m,pair,mask,lam):
 c=protocol();base,parts=representation_loss(m,pair[:,0],pair[:,1],c['original_loss_weights'],c['variance_floor']);S=m.gauge();zi=E(m,pair[:,0],S);zj=E(m,pair[:,1],S);pred=action(m,pair[:,1]@inverse(pair[:,0]),zi,S)
 # Fixed scalar physical-motion normalization, not learned or latent-dependent.
 with torch.no_grad():a=physical_embedding(m.normalizer,pair[:,0]);b=physical_embedding(m.normalizer,pair[:,1]);v=(b-a).square().mean(-1);w=1/(v+c['extra_eq_physical_floor'])
 eq=(w*(pred-zj).square().mean(-1)*mask).sum()/mask.sum().clamp_min(1)
 return base+lam*eq,{'base':base,'extra_equivariance':eq,**parts}

def learned_checkpoint(p,device='cpu',dtype=torch.float64):
 ck=torch.load(p,weights_only=True,map_location='cpu');m=make_model(ck['normalization']);m.load_state_dict(ck['model'],strict=True);return m.to(device=device,dtype=dtype).eval().requires_grad_(False),ck

def exact(T):
 Q=T.clone();Q[...,:3,:3]=so3_exp(so3_log(T[...,:3,:3]));return Q

def device_guard():
 import subprocess
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 row=next(r for r in rows.splitlines() if GPU_UUID in r);parts=[p.strip() for p in row.split(',')];assert parts[0]=='1' and int(parts[2])>6000 and int(parts[3])<50,row
 assert torch.cuda.is_available() and torch.cuda.device_count()==1 and os.environ.get('CUDA_VISIBLE_DEVICES')==GPU_UUID
 torch.cuda.set_per_process_memory_fraction(.10,0);return {'physical_gpu':1,'uuid':GPU_UUID,'logical_device':'cuda:0','nvidia_smi_row':row,'torch_name':torch.cuda.get_device_name(0),'allocated_before':torch.cuda.memory_allocated()}
