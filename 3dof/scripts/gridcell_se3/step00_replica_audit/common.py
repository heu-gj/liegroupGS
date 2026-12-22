"""Read-only Replica/GridCell-SE3 Step00 audit. Writes only authorized new namespaces."""
import os,sys,json,csv,hashlib,math,time,itertools
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
ROOT=Path('/data1/users/zhangqun/projects/LiePoseGS');CODE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/GridCell_SE3/step00_replica_audit'
NEW_LOGICAL=[ROOT/'src/gridcell',ROOT/'scripts/gridcell_se3',ROOT/'configs/gridcell_se3',ROOT/'outputs/GridCell_SE3',ROOT/'results/GridCell_SE3']
NEW_REAL={p.resolve() for p in NEW_LOGICAL}
EXTERNAL=Path('/shares/zhangqun/Camera_pose_representation/replica_dataset')
DATA=ROOT/'6dof/data/processed/replica_office0_6dof_v2'
PYTHON='/data1/users/zhangqun/conda-envs/py310/bin/python'
sys.path.insert(0,str(ROOT/'6dof/src'))
import numpy as np
import torch
from ms_se3_deeplie_v1.se3_ops import se3_exp,se3_log,inverse,adjoint,so3_log,rotation_geodesic,hat3
from PIL import Image

def setup():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
    def forbidden(*a,**k):raise RuntimeError('Step00 forbids optimizer updates')
    torch.optim.Adam.step=forbidden;torch.optim.SGD.step=forbidden
    assert not torch.cuda.is_initialized()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def native(x):
    if isinstance(x,torch.Tensor):return x.detach().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):native(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [native(v) for v in x]
    return x
def write(name,d):
    p=OUT/name;p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x') as f:json.dump(native(d),f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def text(name,s):
    p=OUT/name;p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x') as f:f.write(s)
def csvwrite(name,rows):
    with (OUT/name).open('x',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(native(v),ensure_ascii=False) if isinstance(v,(dict,list,np.ndarray,torch.Tensor)) else v for k,v in r.items()})
def stats(x):
    z=np.asarray(x,dtype=float).ravel()
    if not z.size:return dict(n=0)
    assert np.isfinite(z).all()
    return dict(n=z.size,min=float(z.min()),p05=float(np.quantile(z,.05)),median=float(np.median(z)),mean=float(z.mean()),std=float(z.std()),p90=float(np.quantile(z,.9)),p95=float(np.quantile(z,.95)),max=float(z.max()),rms=float(np.sqrt(np.mean(z*z))))
def spectral(x):
    s=np.linalg.svd(x,compute_uv=False);tol=max(1e-12,1e-8*s[0]);p=s*s/max(np.sum(s*s),1e-30);p=p[p>0]
    return dict(singular_values=s.tolist(),numerical_rank=int(np.sum(s>tol)),cutoff=float(tol),energy_entropy_rank=float(np.exp(-np.sum(p*np.log(p)))) if p.size else 0.)
